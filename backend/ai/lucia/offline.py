"""Built-in local command planner & conversational engineering assistant.

Used when no external or local LLM is reachable so Lucia remains genuinely helpful:
- Direct commands execute real DroneLab tools (CAD import, robot/motor/battery tuning,
  worlds, courses, weather, physics, incidents, rewards, training, datasets).
- Greetings, status/diagnostics, robotics Q&A, and setup questions receive concise,
  workspace-aware answers without ever dumping raw HTTP 404 walls.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional

from backend.ai.lucia.attachments import MESH_EXTS, Attachment
from backend.ai.providers import build_fallback_patch
from backend.catalog import search_robots
from backend.gis import list_presets

_NUMBER = r"(-?\d+(?:\.\d+)?)"

_WEATHER = {
    "rain": "rain",
    "rainy": "rain",
    "fog": "fog",
    "foggy": "fog",
    "night": "night",
    "overcast": "overcast",
    "cloudy": "overcast",
    "clear": "clear",
    "sunny": "clear",
}

_GREETING_RE = re.compile(
    r"^\s*(?:"
    r"hi+|hello+|hey+|yo+|hiya|howdy|hola|sup|greetings|"
    r"good\s+(?:morning|afternoon|evening|day)|"
    r"你好|您好|嗨|哈喽"
    r")(?:[\s,!?.~]*(?:lucia|there|bot|assistant))?[\s,!?.~]*$",
    re.IGNORECASE,
)

_THANKS_RE = re.compile(
    r"^\s*(?:thanks?|thank\s+you|thx|ty|cheers|cool|nice|great|awesome|ok|okay|got\s+it|bye|goodbye|see\s+ya|谢谢|好的)[\s,!?.~]*$",
    re.IGNORECASE,
)

_HELP_RE = re.compile(
    r"\b(?:what\s+can\s+you\s+do|who\s+are\s+you|help|commands?|how\s+do\s+i\s+use|capabilities|features)\b|^\s*\?\s*$",
    re.IGNORECASE,
)

_SETUP_RE = re.compile(
    r"\b(?:api\s*key|openrouter|nvidia\s*key|openai|anthropic|claude|gemini|oauth|sign\s*in|log\s*in|"
    r"ollama|lm\s*studio|relay|404|offline|connect\s+(?:ai|llm|model|provider)|configure\s+(?:ai|key|llm)|"
    r"language\s+model)\b",
    re.IGNORECASE,
)

_STATUS_RE = re.compile(
    r"\b(?:status|summary|overview|workspace|diagnostics?|flyable|flight\s*ready|health\s*check|"
    r"what(?:'s| is)\s+(?:loaded|active|current))\b",
    re.IGNORECASE,
)

_CONVERSATIONAL_Q_RE = re.compile(
    r"^\s*(?:how\s+do\s+i|how\s+to|why\s+|what\s+is\s+|what\s+are\s+|explain\s+|can\s+you\s+explain|tell\s+me\s+about)\b",
    re.IGNORECASE,
)


def _find(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def _action(tool: str, **args: Any) -> Dict[str, Any]:
    return {"tool": tool, "args": {k: v for k, v in args.items() if v is not None}}


def _match_catalog_robot(text: str) -> Optional[str]:
    m = re.search(r"\b(?:load|switch\s+to|select|pick|use)\s+(?:the\s+)?([a-z0-9][a-z0-9 _\-/.]{2,40})", text)
    if not m:
        return None
    query = re.sub(r"\b(?:robot|drone|quad|platform|please)\b", "", m.group(1)).strip(" .,!?")
    if len(query) < 2:
        return None
    matches = search_robots(query)
    if not matches:
        return None
    # Require a close name/id token hit so unrelated sentences don't accidentally swap the robot
    q_low = query.lower()
    for r in matches[:5]:
        if q_low in r.name.lower() or q_low in r.id.lower():
            return r.id
    return None


def plan_offline(message: str, attachments: List[Attachment], ctx: Any = None) -> List[Dict[str, Any]]:
    del ctx  # reserved for future context-aware planning
    text = message.lower().strip()
    actions: List[Dict[str, Any]] = []

    for att in attachments:
        ext = att.path.suffix.lower()
        if att.kind == "manual":
            actions.append(_action("read_manual", attachment_id=att.id))
        elif ext in MESH_EXTS and re.search(r"\b(world|environment|scene|map|arena|terrain)\b", text):
            actions.append(_action("import_world", attachment_id=att.id))
        else:
            units = None
            if ext in MESH_EXTS:
                m = re.search(r"\b(mm|millimet|cm|centimet|inch)", text)
                if m:
                    units = {"mm": "mm", "millimet": "mm", "cm": "cm", "centimet": "cm", "inch": "in"}[m.group(1)]
            actions.append(_action("import_cad", attachment_id=att.id, units=units))

    # Conversational greetings, thanks, help, and AI-setup questions should be answered directly
    # by respond_offline() rather than triggering accidental workspace reads.
    if not actions and (_GREETING_RE.match(message) or _THANKS_RE.match(message) or _HELP_RE.search(message) or _SETUP_RE.search(message)):
        return []

    if re.search(r"\b(clear|delete|wipe|reset)\b.*\bdataset\b", text):
        actions.append(_action("clear_dataset"))
    elif re.search(r"\bexport\b.*\bdataset\b|\bdataset\b.*\bexport\b", text):
        fmt = next((f for f in ("parquet", "csv", "npz", "lerobot_zip", "jsonl") if f.split("_")[0] in text), "jsonl")
        actions.append(_action("export_dataset", format=fmt))
    elif re.search(r"\bcollect\b.*\b(data|transitions|rollouts?)\b", text):
        envs = _find(r"(\d+)\s*(?:envs|environments)", text)
        steps = _find(r"(\d+)\s*steps", text)
        actions.append(_action("collect_data", num_envs=envs, steps_per_env=steps))
    elif re.search(r"\bdataset\b", text) and not actions and not _CONVERSATIONAL_Q_RE.search(text):
        actions.append(_action("get_dataset"))

    if re.search(r"\bexport\b.*\burdf\b", text):
        actions.append(_action("export_urdf"))

    if re.search(r"\b(list|show|browse)\b.*\b(catalog|robots|drones)\b", text):
        actions.append(_action("search_robot_catalog", query=""))
    elif re.search(r"\b(list|show|browse)\b.*\b(presets|worlds|environments)\b", text):
        actions.append(_action("list_environment_presets"))

    count_words = {"quad": 4, "hexa": 6, "octo": 8}
    if re.search(r"\b(design|create|make|new)\b", text) and re.search(
        r"\b(drone|quad\w*|hexa\w*|octo\w*|rover|ugv|quadruped|auv|fixed[- ]wing|robot|fpv)\b", text
    ) and not attachments:
        actions.append(_action("design_robot", description=message))
    else:
        cat_id = _match_catalog_robot(text) if not attachments else None
        if cat_id is not None:
            actions.append(_action("load_catalog_robot", robot_id=cat_id))

        rotors = _find(r"(\d+)\s*(?:rotors|motors|arms)\b", text)
        if rotors is None and re.search(r"\b(place|layout|add)\b.*\b(motors|rotors)\b", text):
            rotors = next((n for word, n in count_words.items() if word in text), 4)
        if rotors is not None and 3 <= rotors <= 16:
            actions.append(_action("layout_rotors", count=int(rotors)))

        kv = _find(r"\bkv\s*(?:to|=|of|:)?\s*" + _NUMBER, text) or _find(_NUMBER + r"\s*kv\b", text)
        prop_in = _find(_NUMBER + r"\s*(?:inch|in|\")\s*prop", text)
        prop_m = _find(r"\bprop(?:eller)?\s*(?:diameter)?\s*(?:to|=)?\s*" + _NUMBER + r"\s*m\b", text)
        rpm = _find(r"\bmax\s*rpm\s*(?:to|=|of)?\s*" + _NUMBER, text)
        twr = _find(r"\b(?:twr|thrust[- ]to[- ]weight)\s*(?:ratio)?\s*(?:to|=|of)?\s*" + _NUMBER, text)
        if any(v is not None for v in (kv, prop_in, prop_m, rpm, twr)):
            actions.append(_action(
                "configure_motors",
                kv_rpm_per_v=kv,
                prop_diameter_m=round(prop_in * 0.0254, 4) if prop_in else prop_m,
                max_rpm=rpm,
                thrust_to_weight=twr,
            ))

        mass = _find(r"\b(?:mass|weight|weighs?)\s*(?:to|=|of|:)?\s*" + _NUMBER + r"\s*kg", text)
        payload = _find(r"\bpayload\s*(?:to|=|of|:)?\s*" + _NUMBER + r"\s*kg", text)
        if mass is not None or payload is not None:
            actions.append(_action("update_robot", mass_kg=mass, payload_kg=payload))

        cells = _find(r"\b(\d+)\s*s\s*(?:battery|lipo|pack)?\b", text) if re.search(r"battery|lipo|pack|\d+\s*s\b", text) else None
        mah = _find(_NUMBER + r"\s*mah", text)
        if (cells is not None and 1 <= cells <= 24) or mah is not None:
            actions.append(_action("configure_battery", cells_s=int(cells) if cells else None, capacity_mah=mah))

        lidar_on = True if re.search(r"\b(enable|turn on)\b.*\blidar\b", text) else (
            False if re.search(r"\b(disable|turn off)\b.*\blidar\b", text) else None
        )
        cam_on = True if re.search(r"\b(enable|turn on)\b.*\bcamera\b", text) else (
            False if re.search(r"\b(disable|turn off)\b.*\bcamera\b", text) else None
        )
        lidar_rays = _find(r"(\d+)\s*lidar\s*rays?", text)
        if any(v is not None for v in (lidar_on, cam_on, lidar_rays)):
            actions.append(_action(
                "configure_sensors",
                lidar_enabled=lidar_on,
                camera_enabled=cam_on,
                lidar_rays=int(lidar_rays) if lidar_rays is not None else None,
            ))

    preset = next((p for p in list_presets() if p.id.replace("_", " ") in text or p.name.lower() in text), None)
    if preset is not None:
        actions.append(_action("load_environment_preset", preset_id=preset.id))
    course = next((c for c in ("slalom", "corridor", "urban canyon", "pillars") if c in text), None)
    if course is None and re.search(r"\b(obstacle )?course\b", text):
        course = "pillars"
    if course:
        n = _find(r"(\d+)\s*(?:obstacles|gates|pillars)", text)
        actions.append(_action("build_course", course_type=course.replace(" ", "_"), num_obstacles=n))
    elif (
        preset is None
        and not attachments
        and re.search(r"\b(design|build|create|generate|make)\b", text)
        and re.search(r"\b(world|environment|city|urban|forest|arena|harbor|terrain)\b", text)
    ):
        actions.append(_action("design_environment", description=message))

    if re.search(r"\b(remove|clear|delete)\b.*\b(buildings?|obstacles?)\b", text):
        actions.append(_action("edit_objects", remove=["buildings"]))
    elif re.search(r"\b(remove|clear|delete)\b.*\btrees?\b", text):
        actions.append(_action("edit_objects", remove=["trees"]))
    elif re.search(r"\b(remove|clear|delete)\b.*\bincidents?\b", text):
        actions.append(_action("edit_objects", remove=["incidents"]))

    wind = _find(r"\bwind\s*(?:speed)?\s*(?:to|=|of|at)?\s*" + _NUMBER, text) or _find(_NUMBER + r"\s*m/?s\s*wind", text)
    gravity = _find(r"\bgravity\s*(?:to|=|of)?\s*" + _NUMBER, text)
    turbulence = _find(r"\bturbulence\s*(?:to|=|of)?\s*" + _NUMBER, text)
    if any(v is not None for v in (wind, gravity, turbulence)):
        actions.append(_action(
            "set_physics",
            wind_mps=[wind, 0.0, 0.0] if wind is not None else None,
            gravity_mps2=gravity,
            turbulence_intensity=turbulence,
        ))
    weather = next((value for word, value in _WEATHER.items() if re.search(rf"\b{word}\b", text)), None)
    if weather and not any(a["tool"] in ("design_environment", "clear_dataset", "edit_objects") for a in actions):
        actions.append(_action("set_weather", weather=weather))

    if re.search(r"\b(add|trigger|simulate|create)\b.*\b(incident|bird|bottle|bullet|projectile|gust|motor fail\w*|gps jam\w*)\b", text):
        _, patch, _ = build_fallback_patch("design_incidents", message)
        actions.append(_action("add_incidents", incidents=patch.get("incidents", [])))

    if re.search(r"\b(tune|set|update|make|adjust|optimize)\b.*\breward\b|\breward\b.*\b(safe\w*|fast|speed|rac\w*|eco|energy|smooth)\b", text):
        _, patch, _ = build_fallback_patch("design_reward", message)
        patch.pop("custom_expression", None)
        actions.append(_action("set_reward", **patch))
    lr = _find(r"\b(?:learning rate|lr)\s*(?:to|=|of)?\s*(\d+(?:\.\d+)?(?:e-?\d+)?)", text)
    algo = next((a for a in ("ppo", "sac", "td3", "bc_dagger") if re.search(rf"\b{a}\b", text)), None)
    if lr is not None or (algo and re.search(r"\b(use|switch|set|train with)\b", text)):
        actions.append(_action("configure_training", learning_rate=lr, algorithm=algo))

    if re.search(r"\b(start|begin|run)\b.*\btrain", text):
        actions.append(_action("start_training"))
    elif re.search(r"\breset\b.*\b(episode|sim|simulation)\b", text):
        actions.append(_action("simulation_control", action="reset_episode"))
    elif re.search(r"\b(start|run)\b.*\bpreview\b", text):
        actions.append(_action("simulation_control", action="preview"))
    elif re.search(r"\b(stop|halt)\b", text):
        actions.append(_action("simulation_control", action="stop"))
    elif re.search(r"\bpause\b", text):
        actions.append(_action("simulation_control", action="pause"))

    # Read-only inspection commands (skip for open-ended "how/why/what is..." questions so respond_offline answers richly)
    if not actions and not _CONVERSATIONAL_Q_RE.search(text) and not _STATUS_RE.search(text):
        if re.search(r"\b(inspect|show|get|check)\b.*\b(control|training|rl)\b", text):
            actions.append(_action("get_control_settings"))
        elif re.search(r"\b(inspect|show|get)\b.*\b(robot|drone|motor|mass|spec)\b", text):
            actions.append(_action("get_robot"))
        elif re.search(r"\b(inspect|show|get)\b.*\b(world|environment|wind|map|scene)\b", text):
            actions.append(_action("get_environment"))
    return actions


def _snapshot_workspace(ctx: Any) -> Dict[str, Any]:
    """Read live robot, environment, and RL state defensively for conversational answers."""
    info: Dict[str, Any] = {
        "robot_name": "Active Drone",
        "category": "quadrotor_x",
        "mass_kg": 0.0,
        "payload_kg": 0.0,
        "actuators": 0,
        "kv": None,
        "prop_in": None,
        "cells_s": None,
        "capacity_mah": None,
        "twr": None,
        "max_thrust_n": None,
        "endurance_min": None,
        "env_name": "Active World",
        "weather": "clear",
        "wind_speed": 0.0,
        "gravity": 9.81,
        "buildings": 0,
        "trees": 0,
        "incidents": 0,
        "waypoints": 0,
        "algorithm": None,
        "policy": None,
        "rl_mode": None,
        "transitions": None,
        "episodes": None,
    }
    if ctx is None:
        return info
    try:
        r = ctx.robot
        info["robot_name"] = r.name
        info["category"] = r.category
        info["mass_kg"] = float(r.mass_kg)
        info["payload_kg"] = float(r.payload_kg)
        info["actuators"] = len(r.actuators)
        if r.actuators:
            first = r.actuators[0]
            info["kv"] = float(first.kv_rpm_per_v)
            info["prop_in"] = round(float(first.prop_diameter_m) / 0.0254, 1)
        info["cells_s"] = int(r.battery.cells_s)
        info["capacity_mah"] = float(r.battery.capacity_mah)
        if r.derived_metrics is not None:
            info["twr"] = round(float(r.derived_metrics.hover_twr), 2)
            info["max_thrust_n"] = round(float(r.derived_metrics.max_total_thrust_n), 1)
            info["endurance_min"] = round(float(r.derived_metrics.est_endurance_min), 1)
    except Exception:
        pass
    try:
        e = ctx.env
        info["env_name"] = e.name
        info["weather"] = e.weather
        w = e.physics.wind_mps
        info["wind_speed"] = round(math.sqrt(w[0] ** 2 + w[1] ** 2 + w[2] ** 2), 1)
        info["gravity"] = round(float(e.physics.gravity_mps2), 2)
        info["buildings"] = len(e.buildings)
        info["trees"] = len(e.trees)
        info["incidents"] = len(e.incidents)
        info["waypoints"] = len(e.waypoints)
    except Exception:
        pass
    try:
        rl = ctx.app.state.rl_manager
        if rl is not None:
            info["algorithm"] = rl.config.algorithm
            info["policy"] = rl.config.policy_type
            info["rl_mode"] = rl.get_status().get("mode")
            ds = rl.dataset.summary()
            info["transitions"] = ds.get("total_transitions")
            info["episodes"] = ds.get("episodes")
    except Exception:
        pass
    return info


def _workspace_line(ws: Dict[str, Any]) -> str:
    twr_str = f", TWR {ws['twr']}" if ws["twr"] is not None else ""
    batt_str = f", {ws['cells_s']}S" if ws["cells_s"] else ""
    return (
        f"**{ws['robot_name']}** ({ws['mass_kg']:.2f} kg{batt_str}{twr_str}) "
        f"in **{ws['env_name']}** ({ws['weather']}, wind {ws['wind_speed']:.1f} m/s)"
    )


def respond_offline(message: str, ctx: Any = None, *, relay_unavailable: bool = False) -> str:
    """Generate a friendly, workspace-aware built-in Lucia response (never a raw 404 wall)."""
    del relay_unavailable  # connection details belong cleanly in ConnectionSettings, not error walls
    ws = _snapshot_workspace(ctx)
    low = (message or "").strip().lower()

    if _GREETING_RE.match(message or ""):
        return (
            f"Hi! I'm **Lucia**, your DroneLab engineering assistant.\n\n"
            f"Your workspace currently has {_workspace_line(ws)}.\n\n"
            f"Here are a few things I can do for you right now:\n"
            f"- **Design or tune your drone** — e.g. *design a light 5-inch racing quad* or *set motor kv to 1950 and 6S battery*\n"
            f"- **Import CAD or datasheets** — drop an STL, GLB, STEP, URDF, or PDF here and say *import this in mm*\n"
            f"- **Shape the 3D world** — e.g. *build a slalom course with 20 obstacles* or *make it foggy with 8 m/s wind*\n"
            f"- **Configure training & data** — e.g. *tune the reward for safety*, *use PPO*, or *export dataset as csv*\n\n"
            f"*Built-in local assistant is active. Open **Settings (⚙)** anytime to connect an API key, ChatGPT/Gemini sign-in, or local Ollama for open-ended AI reasoning.*"
        )

    if _THANKS_RE.match(message or ""):
        return "You're welcome! Let me know if you want to adjust the drone, build a new course, tune weather/incidents, or inspect training metrics."

    if _SETUP_RE.search(message or ""):
        return (
            "You can connect a live language model to Lucia in four ways (open **Settings ⚙** at the top right of this panel):\n\n"
            "1. **My key (API Key)** — Add a key for **NVIDIA NIM**, **OpenRouter**, **Anthropic Claude**, **OpenAI**, **Google Gemini**, **DeepSeek**, or **Qwen** (or put `NVIDIA_API_KEY` / `OPENROUTER_API_KEY` / any provider key in `.env` or `~/DroneLab_Workspace/.env`).\n"
            "2. **Sign in (OAuth)** — Sign in with **ChatGPT / Codex** or **Google Gemini CLI**, or import your local CLI login in one click.\n"
            "3. **Local LLM (Free & Private)** — Run **Ollama** (`ollama serve` on `127.0.0.1:11434`) or **LM Studio** (`127.0.0.1:1234`); Lucia detects local servers automatically.\n"
            "4. **Custom Relay** — Set `DRONELAB_LUCIA_RELAY_URL` to your own deployed DroneLab server (`DRONELAB_PUBLIC_MODE=1`).\n\n"
            "Even without an external model, all direct drone, world, CAD, reward, and dataset commands work locally right now."
        )

    if _HELP_RE.search(message or ""):
        return (
            f"I'm **Lucia**, DroneLab's robotics engineering assistant. Currently loaded: {_workspace_line(ws)}.\n\n"
            "**What I can run locally right now:**\n"
            "- **Robot & propulsion**: *design a 3 kg hexacopter*, *set mass to 1.4 kg*, *set motor kv to 1950*, *set 6S 4500 mAh battery*, *place 6 rotors*, *export urdf*\n"
            "- **CAD & manuals**: drag & drop `.stl`, `.glb`, `.step`, `.urdf`, `.pdf`, or `.yaml` files\n"
            "- **3D world & weather**: *build a slalom course with 15 obstacles*, *set wind to 8*, *make it rainy*, *add a bird strike*\n"
            "- **Training & datasets**: *tune reward for safety*, *use SAC with lr 0.0003*, *start training*, *export dataset as parquet*\n\n"
            "**Safety modes**: **Plan** previews changes before applying, **Auto** runs safe edits and asks before destructive actions, and **Undo changes** reverts robot/world/RL edits.\n\n"
            "*Connect an API key, OAuth sign-in, or local Ollama in **Settings (⚙)** to unlock multi-step AI synthesis.*"
        )

    if _STATUS_RE.search(message or "") or re.search(r"\b(twr|thrust|endurance|mass|weight|battery|kv|prop|spec|specs)\b", low):
        lines = [f"### Workspace Status\n"]
        motor_desc = f"{ws['actuators']} actuators"
        if ws["kv"] and ws["prop_in"]:
            motor_desc += f" ({ws['kv']:.0f} KV, {ws['prop_in']}\" props)"
        batt_desc = f"{ws['cells_s']}S {ws['capacity_mah']:.0f} mAh" if ws["cells_s"] and ws["capacity_mah"] else "N/A"
        lines.append(f"- **Robot**: **{ws['robot_name']}** (`{ws['category']}`) — {ws['mass_kg']:.2f} kg (+ {ws['payload_kg']:.2f} kg payload), {motor_desc}, {batt_desc}")
        if ws["twr"] is not None:
            twr_note = (
                "low thrust margin — consider raising TWR above 2.0"
                if ws["twr"] < 1.6
                else ("agile / high-thrust margin" if ws["twr"] >= 2.5 else "healthy hover margin")
            )
            lines.append(
                f"- **Propulsion**: Hover TWR **{ws['twr']}** ({twr_note}), max thrust **{ws['max_thrust_n']} N**, est. endurance **{ws['endurance_min']} min**"
            )
        lines.append(
            f"- **World**: **{ws['env_name']}** — weather `{ws['weather']}`, wind **{ws['wind_speed']:.1f} m/s**, gravity {ws['gravity']} m/s², "
            f"{ws['buildings']} buildings, {ws['trees']} trees, {ws['waypoints']} waypoints, {ws['incidents']} incidents"
        )
        if ws["algorithm"]:
            lines.append(
                f"- **Training & Data**: `{ws['algorithm']}` / `{ws['policy']}` ({ws['rl_mode']}), "
                f"{ws['transitions']} transitions across {ws['episodes']} episodes"
            )
        lines.append("\nTry *set TWR to 2.6*, *set wind to 6*, or *tune reward for safety* to adjust anything immediately.")
        return "\n".join(lines)

    if re.search(r"\b(ppo|sac|td3|dagger|bc|reward|train\w*|sim2real|pid|control|wind|vortex|ground effect|thermal|lidar|cad|urdf)\b", low):
        tips: List[str] = []
        if re.search(r"\b(ppo|sac|td3|dagger|bc|train\w*|reward)\b", low):
            tips.append(
                f"- **RL Training**: Active setup is `{ws['algorithm'] or 'ppo'}` / `{ws['policy'] or 'edge_mlp'}`. "
                "Use **PPO** for stable on-policy flight control, **SAC/TD3** for sample-efficient continuous control, or **BC/DAgger** to imitate manual pilot overrides."
            )
            tips.append("- **Quick commands**: *use ppo with lr 0.0003*, *tune the reward for safety*, *start training*, or *export dataset as parquet*.")
        if re.search(r"\b(wind|vortex|ground effect|sim2real|pid|control|thermal)\b", low):
            tips.append(
                f"- **Flight Physics**: Current world has **{ws['wind_speed']:.1f} m/s** wind and `{ws['weather']}` weather on **{ws['robot_name']}** "
                f"(TWR {ws['twr'] if ws['twr'] is not None else 'N/A'}). Keep TWR >= 2.0 before testing strong gusts (> 8 m/s) or motor-failure incidents."
            )
            tips.append("- **Quick commands**: *set wind to 8*, *set turbulence to 0.35*, *add a wind gust incident*, or *set twr to 2.5*.")
        if re.search(r"\b(cad|urdf|stl|step|mesh|lidar|sensor)\b", low):
            tips.append("- **CAD & Sensors**: Drop an STL/OBJ/GLB/STEP/URDF/SDF/MJCF file into this panel and tell me the units (e.g. *import this in mm*), then say *place 4 rotors* or *enable lidar*.")
        return (
            "\n".join(tips)
            + "\n\n*For deeper custom engineering Q&A, connect an API key, OAuth sign-in, or local Ollama in **Settings (⚙)**.*"
        )

    return (
        f"I'm running in **built-in local assistant** mode right now (active workspace: {_workspace_line(ws)}).\n\n"
        "I can execute direct commands immediately — for example:\n"
        "- *design a light 5-inch racing quad with a 4S pack*\n"
        "- *set motor kv to 1950 and 5 inch prop* or *set mass to 1.5 kg*\n"
        "- *build a slalom course with 20 obstacles* or *make it foggy with 8 m/s wind*\n"
        "- *tune the reward for safety*, *add a bird strike*, or *export dataset as csv*\n"
        "- *status* (live drone TWR, battery, world & training diagnostics)\n\n"
        "For open-ended conversation and multi-step AI planning, open **Settings (⚙)** above to add an API key, sign in with ChatGPT/Gemini, or start local Ollama."
    )


OFFLINE_HELP = respond_offline("help")
