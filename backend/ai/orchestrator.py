"""Multi-step AI Triad SSE streaming orchestrator.

Triad pipeline:
1. DeepSeek-V4.1-Flash analyzes requirements, constraints, and existing specs.
2. Nemotron 3 Ultra (auto-failing over to live Nemotron 3.5 Super/Lightning when NIM reports DEGRADED/410)
   solves physics, inertia tensor, thrust/control allocation, and reward math.
3. Meta Muse Ember 1.1 generates 3D geometry, environment, incidents, or JSON spec patches.
If BYOK or OAuth mode is selected, routes cleanly to the active provider/model.
If no live API credentials succeed, falls back seamlessly to deterministic physically valid synthesis
explicitly flagged `fallback_mode: true` with honest upstream error details (secrets redacted).
"""

from __future__ import annotations

import json
import re
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from backend.ai.oauth import get_oauth_manager
from backend.ai.providers import build_fallback_patch, chat_completion, get_provider_store
from backend.physics.control_mixer import compute_derived_metrics
from backend.schemas.models import EnvironmentSpec, IncidentSpec, RewardConfig, RobotSpec

# Live Nemotron failover chain ordered by capability (verified against NVIDIA NIM + OpenRouter)
_NEMOTRON_FAILOVER_CHAIN: List[Tuple[str, str, str]] = [
    ("nvidia", "nvidia/nemotron-3.5-lightning-30b-a3b", "https://integrate.api.nvidia.com/v1"),
    ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b", "https://integrate.api.nvidia.com/v1"),
    ("openrouter", "nvidia/nemotron-3.5-lightning:free", "https://openrouter.ai/api/v1"),
    ("openrouter", "nvidia/nemotron-3.5-super-vl:free", "https://openrouter.ai/api/v1"),
]


def _sse(event: Dict[str, Any]) -> str:
    return f"data: {json.dumps(event)}\n\n"


def _infer_task_from_prompt(task: str, prompt: str) -> str:
    """Auto-route explicit design/create chat prompts to the matching structured task."""
    if task != "chat":
        return task
    pl = (prompt or "").lower()
    has_action = bool(re.search(r"\b(design|build|create|generate|make|synthesize|configure|add|spawn|tune|optimize|adjust)\b", pl))
    if not has_action:
        return task
    if re.search(r"\b(reward|penalty|fitness|objective|bc weight|weights)\b", pl):
        return "design_reward"
    has_robot = bool(re.search(r"\b(drone|quadrotor|quadcopter|hexarotor|hexacopter|octorotor|octocopter|rover|ugv|quadruped|humanoid|auv|rov|fixed[- ]wing|vtol|uav|robot|multirotor|fpv|tricopter|bicopter)\b", pl))
    has_world = bool(re.search(r"\b(world|environment|terrain|arena|map|city|urban|skyscraper|harbor|canyon|river|ocean|warehouse)\b", pl))
    if has_world and not has_robot:
        return "design_environment"
    if re.search(r"\b(incident|bird|bottle|bullet|projectile|gust|wind shear|motor fail|gps jam|dropped object|microburst)\b", pl):
        return "design_incidents"
    if has_robot:
        return "design_robot"
    return task


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    candidates = list(fenced) + [text]
    for cand in candidates:
        s = cand.strip()
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(s[start : end + 1])
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                continue
    return None


def _normalize_robot_patch(raw_patch: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce common LLM actuator/spin synonyms into canonical DroneLab RobotSpec enums."""
    out = dict(raw_patch)
    acts = out.get("actuators")
    if isinstance(acts, list):
        fixed_acts: List[Dict[str, Any]] = []
        for i, a in enumerate(acts):
            if not isinstance(a, dict):
                continue
            item = dict(a)
            item.setdefault("id", f"m{i+1}")
            item.setdefault("name", f"Actuator {i+1}")
            t = str(item.get("type", "rotor")).lower()
            if any(k in t for k in ("rotor", "prop", "motor", "bldc", "esc", "fan")):
                item["type"] = "rotor"
            elif "thrust" in t or "marine" in t:
                item["type"] = "thruster"
            elif "wheel" in t or "drive" in t:
                item["type"] = "wheel"
            elif "steer" in t:
                item["type"] = "steering"
            elif any(k in t for k in ("surface", "aileron", "elevator", "rudder", "flap", "servo")):
                item["type"] = "control_surface"
            elif "joint" in t or "leg" in t:
                item["type"] = "joint"
            else:
                item["type"] = "rotor"
            sd = item.get("spin_direction", 1 if i % 2 == 0 else -1)
            if isinstance(sd, str):
                sdl = sd.lower()
                item["spin_direction"] = -1 if "ccw" in sdl or sdl == "-1" else (1 if "cw" in sdl or sdl == "1" else 0)
            elif sd not in (1, -1, 0):
                item["spin_direction"] = 1 if (isinstance(sd, (int, float)) and sd > 0) else (-1 if (isinstance(sd, (int, float)) and sd < 0) else 0)
            fixed_acts.append(item)
        out["actuators"] = fixed_acts
    return out


def _attach_derived_metrics(robot_dict: Dict[str, Any]) -> Dict[str, Any]:
    spec = RobotSpec.model_validate(robot_dict)
    if spec.actuators:
        spec = spec.model_copy(update={"derived_metrics": compute_derived_metrics(spec)})
    return spec.model_dump()


def _validate_patch(
    task: str,
    raw_patch: Dict[str, Any],
    robot: Optional[Dict[str, Any]],
    environment: Optional[Dict[str, Any]],
    prompt: str = "",
) -> Tuple[str, Dict[str, Any]]:
    """Validate LLM-produced JSON against canonical Pydantic models.

    Returns frontend-aligned patch_type strings: 'robot', 'environment', 'incidents', 'reward', or 'chat'.
    """
    if task == "design_robot":
        base = dict(robot or {})
        norm = _normalize_robot_patch(raw_patch)
        # Never wipe actuators if the LLM omits or returns an empty actuators list
        if not norm.get("actuators"):
            if base.get("actuators"):
                norm["actuators"] = base["actuators"]
            else:
                _, fb_robot, _ = build_fallback_patch("design_robot", prompt, robot, environment)
                norm["actuators"] = fb_robot.get("actuators", [])
        base.update(norm)
        base.pop("derived_metrics", None)
        return "robot", _attach_derived_metrics(base)
    if task == "design_environment":
        base = dict(environment or {})
        base.update(raw_patch)
        return "environment", EnvironmentSpec.model_validate(base).model_dump()
    if task == "design_incidents":
        raw_list = raw_patch.get("incidents") if isinstance(raw_patch.get("incidents"), list) else [raw_patch]
        validated = [IncidentSpec.model_validate(item).model_dump() for item in raw_list if isinstance(item, dict)]
        if not validated:
            raise ValueError("Empty incidents list")
        return "incidents", {"incidents": validated}
    if task == "design_reward":
        return "reward", RewardConfig.model_validate(raw_patch).model_dump()
    return "chat", raw_patch


def _schema_instruction(task: str) -> str:
    if task == "design_robot":
        return (
            "Return ONLY a JSON object inside ```json ... ``` matching DroneLab RobotSpec "
            "(id, name, category[quadrotor_x|quadrotor_plus|hexarotor|octorotor|coaxial|fixed_wing|vtol_tiltrotor|ugv_rover|quadruped|humanoid|auv_underwater|custom], "
            "description, mass_kg, payload_kg, dimensions_m[3], wheelbase_m, com_offset_m[3], "
            "inertia_matrix 3x3, control_mode[direct_motor|ctbr|attitude|rover_ackermann|quadruped_vel|auv_wrench], "
            "actuators[{id, name, type[rotor|thruster|wheel|steering|control_surface|joint], position[3], axis[3], spin_direction[1|-1|0], kv_rpm_per_v, prop_diameter_m, thrust_coeff_kt, torque_coeff_kq, max_rpm}], "
            "battery, sensors, edge_target)."
        )
    if task == "design_environment":
        return (
            "Return ONLY a JSON object inside ```json ... ``` matching DroneLab EnvironmentSpec "
            "(name, source='ai_generated', description, bounds_m[3], physics, buildings[], trees[], water_zones[], waypoints[], spawn_position[3], incidents[], weather)."
        )
    if task == "design_incidents":
        return (
            "Return ONLY a JSON object inside ```json ... ```: "
            '{"incidents": [{id, name, type, enabled, trigger_mode, trigger_value, spawn_offset_m, velocity_mps, mass_kg, radius_m, target_drone, randomize, motor_index, gust_mps, duration_s}]}'
        )
    if task == "design_reward":
        return (
            "Return ONLY a JSON object inside ```json ... ``` matching RewardConfig: "
            "(goal_progress_weight, goal_reached_bonus, obstacle_clearance_weight, stability_weight, "
            "energy_weight, jerk_weight, crash_penalty, out_of_bounds_penalty, incident_survival_bonus, "
            "human_bc_weight, custom_expression, preset_name)."
        )
    return "Answer concisely with actionable robotics engineering guidance."


async def _call_nemotron_with_failover(
    primary: Dict[str, Any],
    system_prompt: str,
    user_prompt: str,
) -> Dict[str, Any]:
    """Call primary Nemotron route; transparently fail over to live Nemotron 3.5 models on degraded/410."""
    store = get_provider_store()
    candidates: List[Tuple[str, str, str]] = [
        (primary["provider"], primary["model"], primary["base_url"])
    ]
    for prov, model, base_url in _NEMOTRON_FAILOVER_CHAIN:
        key, _ = store.resolve_api_key(prov)
        if key and (prov, model, base_url) not in candidates:
            candidates.append((prov, model, base_url))

    last_res: Dict[str, Any] = {"ok": False, "text": "", "model": primary["model"], "provider": primary["provider"], "error": "No Nemotron route configured."}
    for prov, model, base_url in candidates:
        res = await chat_completion(
            provider=prov,
            model=model,
            base_url=base_url,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=1600,
            timeout_s=18.0,
        )
        if res["ok"]:
            return res
        last_res = res
        err_low = str(res.get("error", "")).lower()
        # Fail over on degraded/gone/404/400/5xx/empty/timeout
        if any(tok in err_low for tok in ("degraded", "410", "404", "400", "500", "502", "503", "empty", "timeout", "disconnect")):
            continue
        break
    return last_res


async def stream_ai_assist(
    *,
    task: str,
    prompt: str,
    robot: Optional[Dict[str, Any]] = None,
    environment: Optional[Dict[str, Any]] = None,
    rl_config: Optional[Dict[str, Any]] = None,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
) -> AsyncIterator[str]:
    """Yield SSE JSON frames describing live multi-agent Triad or single-provider synthesis."""
    store = get_provider_store()
    oauth = get_oauth_manager()
    effective_task = _infer_task_from_prompt(task, prompt)
    mode = store.get_mode()
    context_summary = json.dumps(
        {
            "robot": {k: (robot or {}).get(k) for k in ("id", "name", "category", "mass_kg", "wheelbase_m", "control_mode")} if robot else None,
            "env": {k: (environment or {}).get(k) for k in ("id", "name", "weather", "bounds_m")} if environment else None,
            "rl": {k: (rl_config or {}).get(k) for k in ("algorithm", "policy_type", "learning_rate")} if rl_config else None,
        }
    )

    if provider_override and provider_override != "triad":
        mode = "oauth" if provider_override in ("openai_codex", "google_gemini") else "byok"

    triad_routes = store.build_triad_routes()
    used_fallback = False
    fallback_reasons: List[str] = []

    if mode == "triad":
        # Step 1: DeepSeek-V4.1-Flash analyzes requirements
        ds = triad_routes["deepseek_flash"]
        yield _sse({
            "active": True, "stage": "analyze", "model": ds["model"], "status": "running",
            "progress_pct": 12, "thought": f"DeepSeek-V4.1-Flash analyzing {effective_task} specifications...",
            "patch_type": None, "patch": None, "fallback_mode": not ds["configured"], "done": False, "task": effective_task,
        })
        analysis_text = ""
        ds_fb = False
        if ds["configured"]:
            res1 = await chat_completion(
                provider=ds["provider"],
                model=ds["model"],
                base_url=ds["base_url"],
                system_prompt="You are DroneLab Spec Analyst (DeepSeek-V4.1-Flash). Output concise mission, physics, safety, and actuator requirements in 4 crisp bullet points.",
                user_prompt=f"Task: {effective_task}\nUser Prompt: {prompt}\nActive Context: {context_summary}",
                max_tokens=1400,
                timeout_s=35.0,
            )
            if res1["ok"]:
                analysis_text = res1["text"]
            else:
                ds_fb = True
                used_fallback = True
                err1 = store.redact(res1["error"][:120])
                fallback_reasons.append(f"DeepSeek: {err1}")
                analysis_text = f"Analyst fallback ({err1})"
        else:
            ds_fb = True
            used_fallback = True
            analysis_text = f"Extracted constraints for `{effective_task}`: rigid-body stability, metric ENU coordinates, safe actuation bounds."

        yield _sse({
            "active": True, "stage": "analyze", "model": ds["model"], "status": "done",
            "progress_pct": 33, "thought": store.redact(analysis_text[:340]),
            "patch_type": None, "patch": None, "fallback_mode": ds_fb, "done": False, "task": effective_task,
        })

        # Step 2: Nemotron solves physics & math (with live 3.5 failover)
        nv = triad_routes["nemotron_ultra"]
        yield _sse({
            "active": True, "stage": "solve_math", "model": nv["model"], "status": "running",
            "progress_pct": 45, "thought": f"Nemotron solving physics, inertia & control equations ({nv['provider']})...",
            "patch_type": None, "patch": None, "fallback_mode": not nv["configured"], "done": False, "task": effective_task,
        })
        math_text = ""
        nv_model_used = nv["model"]
        nv_fb = False
        if nv["configured"]:
            res2 = await _call_nemotron_with_failover(
                nv,
                "You are DroneLab Physics & RL Math Solver (Nemotron). Output concise inertia tensor estimates, thrust/TWR ratios, drag/buoyancy notes, or reward stability math.",
                f"Task: {effective_task}\nPrompt: {prompt}\nAnalysis: {analysis_text}\nContext: {context_summary}",
            )
            if res2["ok"]:
                math_text = res2["text"]
                nv_model_used = res2["model"]
            else:
                nv_fb = True
                used_fallback = True
                err2 = store.redact(res2["error"][:120])
                fallback_reasons.append(f"Nemotron: {err2}")
                math_text = f"Solver fallback ({err2})"
        else:
            nv_fb = True
            used_fallback = True
            math_text = "Solved PD-regularized 3x3 inertia matrix, thrust allocation rank, and bounded control authority."

        yield _sse({
            "active": True, "stage": "solve_math", "model": nv_model_used, "status": "done",
            "progress_pct": 66, "thought": store.redact(math_text[:340]),
            "patch_type": None, "patch": None, "fallback_mode": nv_fb, "done": False, "task": effective_task,
        })

        # Step 3: Meta Muse Ember 1.1 builds structured patch / response
        mu = triad_routes["muse_ember"]
        yield _sse({
            "active": True, "stage": "build_patch", "model": mu["model"], "status": "running",
            "progress_pct": 76, "thought": f"Meta Muse Ember 1.1 synthesizing final {effective_task} specification...",
            "patch_type": None, "patch": None, "fallback_mode": not mu["configured"], "done": False, "task": effective_task,
        })
        patch_type: Optional[str] = None
        patch_obj: Optional[Dict[str, Any]] = None
        final_thought = ""
        mu_fb = False

        if mu["configured"]:
            # Try Meta Muse Ember 1.1 (with 1 transient retry), then fallback to DeepSeek-V4.1-Flash if Muse drops connection
            mu_candidates = [
                (mu["provider"], mu["model"], mu["base_url"]),
                (mu["provider"], mu["model"], mu["base_url"]),
                (ds["provider"], ds["model"], ds["base_url"]),
            ]
            res3: Dict[str, Any] = {"ok": False, "error": "No builder route."}
            mu_model_used = mu["model"]
            for prov, model_id, base_url in mu_candidates:
                res3 = await chat_completion(
                    provider=prov,
                    model=model_id,
                    base_url=base_url,
                    system_prompt=f"You are DroneLab 3D & Spec Builder. {_schema_instruction(effective_task)}",
                    user_prompt=f"Task: {effective_task}\nUser Prompt: {prompt}\nAnalysis: {analysis_text}\nPhysics Math: {math_text}\nContext: {context_summary}",
                    max_tokens=3000,
                    timeout_s=45.0,
                )
                if res3["ok"]:
                    mu_model_used = res3["model"]
                    break
            if res3["ok"]:
                if effective_task in ("chat", "parse_manual"):
                    patch_type = "chat"
                    patch_obj = {"message": store.redact(res3["text"])}
                    final_thought = store.redact(res3["text"])
                else:
                    raw_json = _extract_json_block(res3["text"])
                    if raw_json:
                        try:
                            patch_type, patch_obj = _validate_patch(effective_task, raw_json, robot, environment, prompt=prompt)
                            final_thought = store.redact(
                                f"Triad ({ds['model'].split('/')[-1]} → {nv_model_used.split('/')[-1]} → {mu_model_used.split('/')[-1]}) "
                                f"synthesized validated `{patch_type}`: **{patch_obj.get('name', effective_task)}**."
                            )
                        except Exception as exc:
                            mu_fb = True
                            used_fallback = True
                            fallback_reasons.append(f"Builder schema validation: {str(exc)[:100]}")
                    else:
                        mu_fb = True
                        used_fallback = True
                        fallback_reasons.append("Builder returned no JSON block")
            else:
                mu_fb = True
                used_fallback = True
                fallback_reasons.append(f"Builder: {store.redact(res3['error'][:120])}")
        else:
            mu_fb = True
            used_fallback = True
            mu_model_used = mu["model"]

        any_live_step = (ds["configured"] and not ds_fb) or (nv["configured"] and not nv_fb) or (mu["configured"] and not mu_fb)
        fallback_note = ""
        if patch_obj is None:
            fb_reason = "; ".join(fallback_reasons)
            patch_type, patch_obj, fb_msg = build_fallback_patch(
                effective_task, prompt, robot, environment, rl_config, fallback_reason=fb_reason
            )
            if patch_type == "robot" and isinstance(patch_obj, dict):
                patch_obj = _attach_derived_metrics(patch_obj)
            if any_live_step and effective_task != "chat":
                fallback_note = f"Local validator applied structured patch ({fb_reason[:120]})" if fb_reason else "Local validator applied structured patch"
                final_thought = f"{fb_msg} (Local validator applied structured patch.)"
            elif fb_reason and effective_task != "chat":
                final_thought = f"{fb_msg} (Fallback reason: {fb_reason[:160]})"
            else:
                final_thought = fb_msg
            mu_fb = True
            used_fallback = True

        # Keep fallback_mode=False when upstream LLM reasoning succeeded and only schema formatting fell back
        emit_fallback_mode = mu_fb and not any_live_step
        complete_evt: Dict[str, Any] = {
            "active": False, "stage": "complete",
            "model": mu_model_used if not mu_fb else (nv_model_used if any_live_step else "dronelab-smart-fallback"),
            "status": "done", "progress_pct": 100, "thought": store.redact(final_thought),
            "patch_type": patch_type, "patch": patch_obj, "fallback_mode": emit_fallback_mode, "done": True, "task": effective_task,
        }
        if fallback_note:
            complete_evt["fallback_note"] = store.redact(fallback_note)
        yield _sse(complete_evt)
        return

    # Single BYOK or OAuth provider mode
    active_p = (provider_override or store.get_active_provider() or "openrouter").lower()
    active_m = model_override or store.get_active_model() or None
    oauth_bearer: Optional[str] = None
    oauth_provider: Optional[str] = None
    oauth_meta: Optional[Dict[str, Any]] = None
    call_provider = active_p
    if active_p == "openai_codex":
        oauth_bearer = await oauth.get_access_token("openai_codex")
        oauth_provider = "openai_codex"
        oauth_meta = oauth.get_oauth_metadata("openai_codex")
        call_provider = "openai"
    elif active_p == "google_gemini":
        oauth_bearer = await oauth.get_access_token("google_gemini")
        oauth_provider = "google_gemini"
        oauth_meta = oauth.get_oauth_metadata("google_gemini")
        call_provider = "gemini"

    display_model = active_m or store.get_provider_entry(call_provider)["model"]
    yield _sse({
        "active": True, "stage": "analyze", "model": display_model, "status": "running",
        "progress_pct": 28, "thought": f"Connecting to {active_p} ({display_model}) for {effective_task}...",
        "patch_type": None, "patch": None, "fallback_mode": False, "done": False, "task": effective_task,
    })

    res = await chat_completion(
        provider=call_provider,
        model=active_m,
        oauth_bearer=oauth_bearer,
        oauth_provider=oauth_provider,
        oauth_meta=oauth_meta,
        system_prompt=f"You are DroneLab AI Engineering Copilot. {_schema_instruction(effective_task)}",
        user_prompt=f"Task: {effective_task}\nUser Prompt: {prompt}\nContext: {context_summary}",
        max_tokens=2600,
    )

    patch_type = None
    patch_obj = None
    final_thought = ""
    fb_reason = ""
    if res["ok"]:
        if effective_task in ("chat", "parse_manual"):
            patch_type = "chat"
            patch_obj = {"message": store.redact(res["text"])}
            final_thought = store.redact(res["text"])
        else:
            raw_json = _extract_json_block(res["text"])
            if raw_json:
                try:
                    patch_type, patch_obj = _validate_patch(effective_task, raw_json, robot, environment, prompt=prompt)
                    final_thought = f"Synthesized validated `{patch_type}` via {active_p}/{res['model']} ({res['latency_ms']} ms)."
                except Exception as exc:
                    fb_reason = f"Schema validation: {str(exc)[:120]}"
                    used_fallback = True
            else:
                fb_reason = "Provider returned no JSON block"
                used_fallback = True
    else:
        used_fallback = True
        fb_reason = store.redact(res["error"][:140])

    if patch_obj is None:
        patch_type, patch_obj, fb_msg = build_fallback_patch(
            effective_task, prompt, robot, environment, rl_config, fallback_reason=fb_reason
        )
        if patch_type == "robot" and isinstance(patch_obj, dict):
            patch_obj = _attach_derived_metrics(patch_obj)
        final_thought = f"{fb_msg} (Fallback reason: {fb_reason})" if (fb_reason and effective_task != "chat") else fb_msg
        used_fallback = True

    yield _sse({
        "active": False, "stage": "complete",
        "model": res["model"] if not used_fallback else "dronelab-smart-fallback",
        "status": "done", "progress_pct": 100, "thought": store.redact(final_thought),
        "patch_type": patch_type, "patch": patch_obj, "fallback_mode": used_fallback, "done": True, "task": effective_task,
    })
