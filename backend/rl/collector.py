"""Synchronized high-throughput HeadlessDataCollector producing Schema v2.0 trajectories."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from backend.physics.constants import FIXED_CONTROL_DT
from backend.rl.dataset import DatasetPipeline, validate_dataset_integrity
from backend.rl.vec_env import VectorizedDroneEnv


def _invoke_policy(
    policy_or_fn: Any,
    obs_batch: np.ndarray,
    action_dim: int,
) -> np.ndarray:
    n = obs_batch.shape[0]
    if policy_or_fn is None:
        return np.zeros((n, action_dim), dtype=np.float32)

    if hasattr(policy_or_fn, "act") and hasattr(policy_or_fn, "parameters"):
        import torch

        try:
            dev = next(policy_or_fn.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=dev)
            act_t, _, _ = policy_or_fn.act(obs_t, deterministic=False)
            act_np = act_t.detach().cpu().numpy().astype(np.float32)
        return np.clip(act_np, -1.0, 1.0)

    if hasattr(policy_or_fn, "actor_only") and hasattr(policy_or_fn, "parameters"):
        import torch

        try:
            dev = next(policy_or_fn.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=dev)
            act_t = policy_or_fn.actor_only(obs_t)
            act_np = act_t.detach().cpu().numpy().astype(np.float32)
        return np.clip(act_np, -1.0, 1.0)

    raw = policy_or_fn(obs_batch)
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 1 and n == 1:
        arr = arr.reshape(1, -1)
    if arr.shape != (n, action_dim):
        raise ValueError(f"Policy returned shape {arr.shape}, expected ({n}, {action_dim})")
    return np.clip(arr, -1.0, 1.0)


class HeadlessDataCollector:
    """Collects synchronized Schema v2.0 transitions from VectorizedDroneEnv."""

    @staticmethod
    def collect(
        vec_env: VectorizedDroneEnv,
        policy_or_fn: Optional[Callable[[np.ndarray], np.ndarray] | Any],
        num_steps_per_env: int,
        output_path: Optional[str | Path] = None,
        dataset_pipeline: Optional[DatasetPipeline] = None,
        clear_existing: bool = False,
        seed: Optional[int] = None,
        control_source: str = "ai_policy",
        vision_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        n_envs = vec_env.num_envs
        steps_per_env = max(1, int(num_steps_per_env))

        out_p: Optional[Path] = Path(output_path) if output_path is not None else None
        if clear_existing:
            if dataset_pipeline is not None:
                dataset_pipeline.clear()
            if out_p is not None and out_p.exists():
                if dataset_pipeline is None or out_p.resolve() != dataset_pipeline.jsonl_path.resolve():
                    out_p.unlink()

        write_separate_jsonl = out_p is not None and (
            dataset_pipeline is None or out_p.resolve() != dataset_pipeline.jsonl_path.resolve()
        )
        if out_p is not None:
            out_p.parent.mkdir(parents=True, exist_ok=True)

        # Global monotonic episode allocator across all N workers
        next_ep_id = 0
        global_step_offset = 0
        if dataset_pipeline is not None and not clear_existing:
            existing_eps = dataset_pipeline.list_episodes()
            if existing_eps:
                next_ep_id = max(int(e.get("episode", 0)) for e in existing_eps) + 1
            global_step_offset = int(dataset_pipeline.summary().get("total_transitions", 0))

        def _alloc_episode() -> int:
            nonlocal next_ep_id
            eid = next_ep_id
            next_ep_id += 1
            return eid

        env_ep_ids: List[int] = [_alloc_episode() for _ in range(n_envs)]
        env_ep_steps: List[int] = [0 for _ in range(n_envs)]
        episodes_completed = 0

        obs, _ = vec_env.reset(seed=seed)
        t_start = time.perf_counter()

        collected_rows: List[Dict[str, Any]] = []
        file_handle = out_p.open("a", encoding="utf-8") if write_separate_jsonl and out_p is not None else None
        try:
            global_step = global_step_offset
            for _ in range(steps_per_env):
                actions = _invoke_policy(policy_or_fn, obs, vec_env.action_dim)
                next_obs, rewards, terminated, truncated, infos = vec_env.step(
                    actions, vision_indices=vision_indices
                )
                now_ts = round(time.time(), 4)

                for i in range(n_envs):
                    info_i = infos[i]
                    term_i = bool(terminated[i])
                    trunc_i = bool(truncated[i])
                    done_i = term_i or trunc_i

                    if done_i:
                        true_next_obs = np.asarray(
                            info_i.get("terminal_observation", next_obs[i]),
                            dtype=np.float32,
                        )
                        term_info = info_i.get("terminal_info", info_i)
                        state = term_info.get("state", info_i.get("state", {}))
                        dr_info = term_info.get(
                            "domain_randomization", info_i.get("domain_randomization", {})
                        )
                    else:
                        true_next_obs = next_obs[i]
                        state = info_i.get("state", {})
                        dr_info = info_i.get("domain_randomization", {})

                    env_ep_steps[i] += 1
                    global_step += 1
                    ep_step_i = env_ep_steps[i]
                    sim_time_s = round(
                        float(state.get("t", ep_step_i * FIXED_CONTROL_DT)), 4
                    )

                    rec: Dict[str, Any] = {
                        "schema_version": "2.0",
                        "env_id": int(i),
                        "step": int(global_step),
                        "episode": int(env_ep_ids[i]),
                        "episode_step": int(ep_step_i),
                        "sim_time_s": sim_time_s,
                        "dt_s": round(float(FIXED_CONTROL_DT), 6),
                        "timestamp": now_ts,
                        "control_source": str(control_source),
                        "task": str(vec_env.task),
                        "obs": [round(float(x), 4) for x in obs[i]],
                        "action": [round(float(x), 4) for x in actions[i]],
                        "reward": round(float(rewards[i]), 5),
                        "next_obs": [round(float(x), 4) for x in true_next_obs],
                        "done": done_i,
                        "terminated": term_i,
                        "truncated": trunc_i,
                        "position": state.get("position", [0.0, 0.0, 0.0]),
                        "velocity": state.get("velocity", [0.0, 0.0, 0.0]),
                        "quaternion": state.get("quaternion", [1.0, 0.0, 0.0, 0.0]),
                        "angular_velocity": state.get("angular_velocity", [0.0, 0.0, 0.0]),
                        "actuator_outputs": state.get("actuator_outputs", []),
                        "motor_rpms": state.get("motor_rpms", []),
                        "lidar_ranges": state.get("lidar_ranges", []),
                        "min_lidar_m": float(state.get("min_lidar_m", 25.0)),
                        "dist_goal_m": float(state.get("dist_goal_m", 0.0)),
                        "power_w": float(state.get("power_w", 0.0)),
                        "crashed": bool(state.get("crashed", False)),
                        "crash_reason": str(state.get("crash_reason", "")),
                        "in_water": bool(state.get("in_water", False)),
                        "task_completed": bool(state.get("task_completed", False)),
                        "waypoints_completed": int(state.get("waypoints_completed") or 0),
                        "total_waypoints": int(state.get("total_waypoints") or 0),
                        "domain_context": dict(state.get("domain_context") or {}),
                        "sensors": state.get("sensors", {}),
                        "contacts": {
                            "count": int(state.get("contact_count", 0)),
                            "impulse_n_s": float(state.get("contact_impulse_n_s", 0.0)),
                        },
                        "events": list(state.get("events", [])),
                        "domain_randomization": dict(dr_info),
                    }

                    if dataset_pipeline is not None:
                        dataset_pipeline.record(rec)
                    if file_handle is not None:
                        file_handle.write(json.dumps(rec) + "\n")
                    if dataset_pipeline is None and file_handle is None:
                        collected_rows.append(rec)

                    if done_i:
                        episodes_completed += 1
                        env_ep_ids[i] = _alloc_episode()
                        env_ep_steps[i] = 0

                obs = next_obs
        finally:
            if file_handle is not None:
                file_handle.close()
            if dataset_pipeline is not None:
                dataset_pipeline.flush()

        elapsed_s = max(1e-6, time.perf_counter() - t_start)
        total_collected = n_envs * steps_per_env

        if dataset_pipeline is not None:
            integrity = dataset_pipeline.check_integrity()
            resolved_out = str(out_p or dataset_pipeline.jsonl_path)
        elif out_p is not None:
            integrity = validate_dataset_integrity(out_p)
            resolved_out = str(out_p)
        else:
            integrity = validate_dataset_integrity(collected_rows)
            resolved_out = None

        return {
            "ok": bool(integrity.get("valid", False)),
            "total_collected": total_collected,
            "num_envs": n_envs,
            "steps_per_env": steps_per_env,
            "episodes_started": next_ep_id,
            "episodes_completed": episodes_completed,
            "elapsed_s": round(elapsed_s, 4),
            "steps_per_sec": round(total_collected / elapsed_s, 2),
            "dt_s": FIXED_CONTROL_DT,
            "output_path": resolved_out,
            "integrity": integrity,
        }


__all__ = ["HeadlessDataCollector"]
