"""Multi-architecture closed-loop evaluation suite for <=2B HF LLMs, neural policies, and decision models."""

from __future__ import annotations

import gc
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from backend.catalog import get_default_robot
from backend.schemas.models import DomainRandomizationConfig, RewardConfig, RobotSpec
from backend.config import RUNS_DIR
from backend.control.dynamic_controller import ControlEngineeringConfig
from backend.gis import get_default_environment, get_preset_by_id
from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.engine import PhysicsEngine
from backend.rl.dataset import DatasetPipeline
from backend.rl.headless_trainer import normalize_obs_with_stats
from backend.rl.marine_training import marine_episode_conditions, marine_reward_default
from backend.rl.local_llm_experiment import (
    DEFAULT_LOCAL_1B_MODEL_ID,
    HFLocalLLMRunner,
    LocalLLMRunnerProtocol,
    get_mps_memory_mb,
    get_process_rss_mb,
    run_local_1b_experiment,
)
from backend.rl.model_registry import (
    MAX_MODEL_PARAMS,
    get_model_entry,
    validate_hf_repo_param_cap,
    validate_param_cap,
)
from backend.rl.policies import (
    BaseActorCritic,
    build_policy,
    count_parameters,
    infer_policy_type,
    load_edge_policy,
    select_device,
)
from backend.rl.reward import compute_reward
from backend.rl.vec_env import _default_reward_for_task

_NEURAL_AND_DECISION_ARCHS = {
    "edge_mlp": "neural_policy",
    "edge_gru": "neural_policy",
    "lidar_cnn": "neural_policy",
    "hf_backbone_adapter": "neural_policy",
    "decision_transformer": "decision_model",
    "tcn_decision": "decision_model",
}


def _derive_eval_control_config(robot: Any, env: Any, task: str) -> ControlEngineeringConfig:
    try:
        from backend.control.adaptive_control import derive_context_control_config

        cfg, _ = derive_context_control_config(robot=robot, env=env, task=task)
        return cfg
    except Exception:
        return ControlEngineeringConfig()


def _extract_adapted_control_dict(
    policy: Optional[BaseActorCritic],
    fallback_cfg: ControlEngineeringConfig,
) -> Dict[str, Any]:
    if policy is not None:
        if hasattr(policy, "to_control_config"):
            try:
                cfg_obj = policy.to_control_config()
                if hasattr(cfg_obj, "to_dict"):
                    return cfg_obj.to_dict()
            except Exception:
                pass
        if hasattr(policy, "control_prior") and hasattr(policy.control_prior, "cfg"):
            cfg_obj = policy.control_prior.cfg
            if hasattr(cfg_obj, "to_dict"):
                out = dict(cfg_obj.to_dict())
                if hasattr(policy, "residual_scale"):
                    try:
                        out["residual_scale"] = round(float(getattr(policy, "residual_scale").item()), 4)
                    except Exception:
                        pass
                return out
    return fallback_cfg.to_dict()


def _eval_neural_or_decision_model(
    model_id: str,
    *,
    robot: Any,
    env: Any,
    task: str,
    max_steps: int,
    seed: int,
    device: str,
    use_control_prior: bool,
    control_config: ControlEngineeringConfig,
    artifact_path: Optional[str] = None,
    reward_config: Optional[RewardConfig] = None,
) -> Dict[str, Any]:
    rss_before = get_process_rss_mb()
    rss_peak = rss_before
    t_load0 = time.perf_counter()

    obs_rms: Optional[Dict[str, np.ndarray]] = None
    engine = PhysicsEngine(robot.model_copy(deep=True), env.model_copy(deep=True))

    if artifact_path is not None:
        policy, obs_rms, _ = load_edge_policy(artifact_path)
    else:
        entry = get_model_entry(model_id)
        arch_name = entry.model_id if entry is not None else model_id
        policy = build_policy(
            arch_name,
            obs_dim=engine.obs_dim,
            action_dim=engine.action_dim,
            hidden_dims=[64, 64],
            use_control_prior=use_control_prior,
            control_mode=robot.control_mode,
            lidar_max_range_m=float(robot.sensors.lidar_max_range_m),
            lidar_fov_deg=float(robot.sensors.lidar_fov_deg),
            control_config=control_config,
        )

    req_dev = (device or "auto").lower()
    # Small edge neural/decision policies avoid MPS dispatch overhead under 'auto'
    target_dev = torch.device("cpu") if req_dev == "auto" else select_device(req_dev)
    policy = policy.to(target_dev).eval()
    load_time_s = round(time.perf_counter() - t_load0, 4)

    param_count = count_parameters(policy)
    validate_param_cap(param_count, model_id)
    arch = infer_policy_type(policy)
    entry = get_model_entry(arch) or get_model_entry(model_id)
    family = entry.family if entry is not None else _NEURAL_AND_DECISION_ARCHS.get(arch, "neural_policy")
    class_name = type(getattr(policy, "backbone", policy)).__name__

    reward_cfg = reward_config or _default_reward_for_task(task)
    is_marine = engine.robot.category in ("auv_underwater", "usv_surface")
    if is_marine:
        reward_cfg = marine_reward_default(reward_config)
        engine.marine_randomization = marine_episode_conditions(DomainRandomizationConfig(), seed, 0, 0, evaluation=True)
    obs = engine.reset(seed=int(seed) % (2 ** 64))
    sd0 = engine.get_state_dict()
    init_dist_goal = float(sd0.get("dist_goal_m", 10.0))
    prev_dist_goal = init_dist_goal
    min_clearance = float(sd0.get("min_lidar_m", 25.0))

    latencies_ms: List[float] = []
    agl_samples: List[float] = []
    total_reward = 0.0
    reward_components: Dict[str, float] = {}
    collisions = 0
    waypoints_reached = 0
    sim_steps = 0
    completed = False

    mps_alloc_mb, _ = get_mps_memory_mb()
    rss_peak = max(rss_peak, get_process_rss_mb())

    for _ in range(max(1, int(max_steps))):
        norm_obs = normalize_obs_with_stats(obs, obs_rms)
        t0 = time.perf_counter()
        with torch.no_grad():
            obs_t = torch.as_tensor(norm_obs, dtype=torch.float32, device=target_dev).unsqueeze(0)
            act_t, _, _ = policy.act(obs_t, deterministic=True)
            act_np = act_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        next_obs, next_sd = engine.step(
            act_np,
            dt=FIXED_CONTROL_DT,
            fixed_step=True,
            render_vision=False,
        )
        next_agl = max(0.0, float(engine.pos[2]) - engine.terrain_height(float(engine.pos[0]), float(engine.pos[1])))
        agl_samples.append(next_agl)
        rew, components = compute_reward(
            reward_cfg,
            prev_dist_goal=prev_dist_goal,
            state_dict=next_sd,
            events=next_sd.get("events"),
            bounds_m=engine.env.bounds_m,
            robot_category=engine.robot.category,
        )
        prev_dist_goal = float(next_sd.get("dist_goal_m", 0.0))
        total_reward += float(rew)
        for component, value in components.items():
            reward_components[component] = reward_components.get(component, 0.0) + value
        sim_steps += 1
        min_clearance = min(min_clearance, float(next_sd.get("min_lidar_m", 25.0)))

        for ev in next_sd.get("events", []):
            if isinstance(ev, dict) and ev.get("kind") == "waypoint_reached":
                waypoints_reached += 1

        obs = next_obs
        if next_sd.get("crashed", False):
            collisions += 1
            break
        if is_marine and next_sd.get("task_completed", False):
            completed = True
            break

    rss_peak = max(rss_peak, get_process_rss_mb())
    cur_mps, _ = get_mps_memory_mb()
    mps_alloc_mb = max(mps_alloc_mb, cur_mps)

    mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_lat = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    goal_progress_m = init_dist_goal - prev_dist_goal
    task_l = str(task or "obstacle_avoidance").lower()
    if collisions > 0:
        success_rate = 0.0
    elif is_marine:
        success_rate = float(completed)
    elif task_l in ("flight_control", "incident_recovery"):
        success_rate = 1.0 if sim_steps >= max(1, int(max_steps)) else 0.0
    else:
        success_rate = 1.0 if (waypoints_reached > 0 or goal_progress_m >= 1.5) else 0.0

    adapted_cfg = _extract_adapted_control_dict(policy, control_config)

    del policy
    gc.collect()
    if target_dev.type == "mps" and torch.backends.mps.is_available() and hasattr(torch.mps, "empty_cache"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass

    return {
        "model_id": model_id,
        "family": family,
        "architecture": class_name,
        "policy_type": arch,
        "param_count": int(param_count),
        "within_2b_cap": int(param_count) <= MAX_MODEL_PARAMS,
        "device": str(target_dev),
        "dtype": "torch.float32",
        "load_time_s": load_time_s,
        "mean_latency_ms": round(mean_lat, 3),
        "p95_latency_ms": round(p95_lat, 3),
        "rss_peak_mb": round(rss_peak, 2),
        "mps_allocated_mb": round(mps_alloc_mb, 2),
        "sim_steps": int(sim_steps),
        "total_reward": round(total_reward, 4),
        "reward_components": {key: round(value, 4) for key, value in reward_components.items()},
        "goal_progress_m": round(goal_progress_m, 3),
        "final_dist_goal_m": round(prev_dist_goal, 3),
        "min_clearance_m": round(min_clearance, 3),
        "min_agl_m": round(float(min(agl_samples)) if agl_samples else 0.0, 3),
        "collisions": int(collisions),
        "crash_rate": round(1.0 if collisions > 0 else 0.0, 4),
        "success_rate": round(success_rate, 4),
        "waypoints_reached": int(waypoints_reached),
        "adapted_control_config": adapted_cfg,
    }


def _eval_hf_llm_model(
    model_id: str,
    *,
    preset_id: str,
    task: str,
    max_steps: int,
    decision_stride: int,
    seed: int,
    device: str,
    use_control_bridge: bool,
    control_config: ControlEngineeringConfig,
    tmp_dir: Path,
    external_runner: Optional[LocalLLMRunnerProtocol] = None,
    robot: Optional[RobotSpec] = None,
    reward_config: Optional[RewardConfig] = None,
) -> Dict[str, Any]:
    runner: LocalLLMRunnerProtocol
    owned_runner = external_runner is None
    if external_runner is not None:
        runner = external_runner
        validate_param_cap(int(runner.param_count), runner.model_id)
    else:
        validate_hf_repo_param_cap(model_id)
        runner = HFLocalLLMRunner(
            model_id=model_id,
            device_pref=device,
            auto_load_lora=(model_id == DEFAULT_LOCAL_1B_MODEL_ID and use_control_bridge),
        )

    try:
        safe_name = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in model_id)
        ds = DatasetPipeline(
            jsonl_path=tmp_dir / f"{safe_name}.jsonl",
            exports_dir=tmp_dir / "exports",
        )
        rep = run_local_1b_experiment(
            model_id=model_id,
            preset_id=preset_id,
            max_steps=max_steps,
            decision_stride=decision_stride,
            run_bc_distill=False,
            use_control_bridge=use_control_bridge,
            seed=seed,
            device=device,
            control_config=control_config,
            output_json=tmp_dir / f"{safe_name}_report.json",
            dataset_pipeline=ds,
            model_runner=runner,
            robot=robot,
            reward_config=reward_config or _default_reward_for_task(task),
        )
        collisions = int(rep.get("collisions", 0))
        sim_steps = int(rep.get("sim_steps", 0))
        goal_progress = float(rep.get("goal_progress_m", 0.0))
        waypoints = int(rep.get("waypoints_reached", 0))
        task_l = str(task or "obstacle_avoidance").lower()
        if collisions > 0:
            success_rate = 0.0
        elif task_l in ("flight_control", "incident_recovery"):
            success_rate = 1.0 if sim_steps >= max(1, int(max_steps)) else 0.0
        else:
            success_rate = 1.0 if (waypoints > 0 or goal_progress >= 1.5) else 0.0

        return {
            "model_id": rep["model_id"],
            "family": "hf_llm",
            "architecture": rep["architecture"],
            "policy_type": None,
            "param_count": int(rep["param_count"]),
            "within_2b_cap": int(rep["param_count"]) <= MAX_MODEL_PARAMS,
            "device": str(rep["device"]),
            "dtype": str(rep["dtype"]),
            "load_time_s": float(rep["load_time_s"]),
            "mean_latency_ms": float(rep["mean_latency_ms"]),
            "p95_latency_ms": float(rep["p95_latency_ms"]),
            "rss_peak_mb": float(rep["rss_peak_mb"]),
            "mps_allocated_mb": float(rep["mps_allocated_mb"]),
            "sim_steps": sim_steps,
            "total_reward": float(rep["total_reward"]),
            "reward_components": rep.get("reward_components", {}),
            "goal_progress_m": goal_progress,
            "final_dist_goal_m": float(rep["final_dist_goal_m"]),
            "min_clearance_m": float(rep["min_clearance_m"]),
            "min_agl_m": float(rep["min_agl_m"]),
            "collisions": collisions,
            "crash_rate": round(1.0 if collisions > 0 else 0.0, 4),
            "success_rate": round(success_rate, 4),
            "waypoints_reached": waypoints,
            "valid_json_rate": float(rep.get("valid_json_rate", 0.0)),
            "structured_json_rate": float(rep.get("structured_json_rate", 0.0)),
            "adapted_control_config": rep.get("adapted_control_config") or control_config.to_dict(),
        }
    finally:
        if owned_runner:
            del runner
            gc.collect()
            if torch.backends.mps.is_available() and hasattr(torch.mps, "empty_cache"):
                try:
                    torch.mps.empty_cache()
                except Exception:
                    pass


def run_multi_model_eval_suite(
    model_ids: Optional[Sequence[str]] = None,
    *,
    preset_id: str = "urban_corridor",
    task: str = "obstacle_avoidance",
    max_steps: int = 90,
    decision_stride: int = 15,
    seed: int = 42,
    device: str = "auto",
    use_control_prior: bool = True,
    use_control_bridge: bool = True,
    control_config: Optional[ControlEngineeringConfig] = None,
    policy_artifacts: Optional[Dict[str, str]] = None,
    hf_runners: Optional[Dict[str, LocalLLMRunnerProtocol]] = None,
    include_hardware_default: bool = True,
    save_to_workspace: bool = True,
    output_json: Optional[Path] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    robot: Optional[RobotSpec] = None,
    reward_config: Optional[RewardConfig] = None,
) -> Dict[str, Any]:
    """Run closed-loop PhysicsEngine evaluations across HF LLMs, neural policies, and decision models."""
    robot = robot or get_default_robot()
    env = get_preset_by_id(preset_id) or get_default_environment()
    eff_ctrl_cfg = control_config or _derive_eval_control_config(robot, env, task)

    resolved_ids: List[str] = []
    if model_ids is not None:
        resolved_ids = [str(m).strip() for m in model_ids if str(m).strip()]
    else:
        resolved_ids = ["decision_transformer", "tcn_decision", "edge_gru", "edge_mlp"]
        if hf_runners:
            for k in hf_runners.keys():
                if k not in resolved_ids:
                    resolved_ids.insert(0, k)

    if include_hardware_default:
        try:
            from backend.rl.hardware_selector import resolve_model_selection

            hw_sel = resolve_model_selection(selection_mode="auto", requested_device=device, robot=robot)
            if hw_sel.model_id not in resolved_ids:
                resolved_ids.append(hw_sel.model_id)
        except ImportError:
            pass

    if not resolved_ids:
        raise ValueError("No models specified for multi-model evaluation")

    # Pre-validate HF repo parameter caps before allocating any heavy weights
    artifacts = dict(policy_artifacts or {})
    runners = dict(hf_runners or {})
    for mid in resolved_ids:
        if mid in artifacts or mid in _NEURAL_AND_DECISION_ARCHS or Path(mid).suffix in (".safetensors", ".pt", ".json", ".onnx"):
            continue
        entry = get_model_entry(mid)
        if entry is not None:
            validate_param_cap(entry.param_count, mid)
        elif mid not in runners:
            validate_hf_repo_param_cap(mid)

    results: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="dronelab_eval_suite_") as tmp_s:
        tmp_dir = Path(tmp_s)
        total = len(resolved_ids)
        for idx, mid in enumerate(resolved_ids):
            if progress_cb:
                pct = round(5.0 + 90.0 * (idx / float(max(1, total))), 1)
                progress_cb(pct, f"Evaluating {mid} ({idx + 1}/{total})...")

            entry = get_model_entry(mid)
            is_artifact_file = mid in artifacts or Path(mid).suffix in (".safetensors", ".pt", ".json", ".onnx")
            is_neural_or_decision = (
                is_artifact_file
                or mid.lower() in _NEURAL_AND_DECISION_ARCHS
                or (entry is not None and entry.family in ("neural_policy", "decision_model"))
            )

            if is_neural_or_decision and mid not in runners:
                art_path = artifacts.get(mid) or (mid if Path(mid).exists() else None)
                row = _eval_neural_or_decision_model(
                    mid,
                    robot=robot,
                    env=env,
                    task=task,
                    max_steps=max_steps,
                    seed=seed,
                    device=device,
                    use_control_prior=use_control_prior,
                    control_config=eff_ctrl_cfg,
                    artifact_path=art_path,
                    reward_config=reward_config,
                )
            else:
                row = _eval_hf_llm_model(
                    mid,
                    preset_id=env.id,
                    task=task,
                    max_steps=max_steps,
                    decision_stride=decision_stride,
                    seed=seed,
                    device=device,
                    use_control_bridge=use_control_bridge,
                    control_config=eff_ctrl_cfg,
                    tmp_dir=tmp_dir,
                    external_runner=runners.get(mid),
                    robot=robot,
                    reward_config=reward_config,
                )
            results.append(row)

    best_reward_row = max(results, key=lambda r: float(r["total_reward"]))
    fastest_row = min(results, key=lambda r: float(r["mean_latency_ms"]))

    out_path: Optional[Path] = None
    if output_json is not None:
        out_path = Path(output_json).expanduser().resolve()
    elif save_to_workspace:
        out_path = (RUNS_DIR / "multi_model_eval.json").resolve()

    report: Dict[str, Any] = {
        "preset_id": env.id,
        "task": str(task),
        "seed": int(seed),
        "max_steps": int(max_steps),
        "decision_stride": int(decision_stride),
        "max_param_cap": MAX_MODEL_PARAMS,
        "num_models": len(results),
        "models": results,
        "summary": {
            "all_within_2b_cap": all(bool(r["within_2b_cap"]) for r in results),
            "families": sorted({str(r["family"]) for r in results}),
            "best_reward_model": best_reward_row["model_id"],
            "fastest_latency_model": fastest_row["model_id"],
            "zero_collision_models": [r["model_id"] for r in results if int(r["collisions"]) == 0],
        },
        "created_at": int(time.time()),
        "report_path": str(out_path) if out_path is not None else None,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if progress_cb:
        progress_cb(100.0, f"Multi-model evaluation completed ({len(results)} models)")

    return report


__all__ = ["run_multi_model_eval_suite"]
