"""Headless parallel rollout throughput & bit-exact physics equivalence benchmark."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def verify_bit_exact_equivalence(
    preset_id: str = "urban_corridor",
    seed: int = 777,
    steps: int = 30,
) -> Dict[str, Any]:
    """Verify VectorizedDroneEnv (serial & multiprocess) matches standalone PhysicsEngine bit-for-bit."""
    from backend.catalog import get_default_robot
    from backend.gis import get_default_environment, get_preset_by_id
    from backend.physics.constants import FIXED_CONTROL_DT
    from backend.physics.engine import PhysicsEngine
    from backend.rl.vec_env import VectorizedDroneEnv
    from backend.schemas.models import DomainRandomizationConfig

    robot = get_default_robot()
    env = get_preset_by_id(preset_id) or get_default_environment()

    ref = PhysicsEngine(robot.model_copy(deep=True), env.model_copy(deep=True))
    obs_ref0 = ref.reset(seed=seed)

    results: Dict[str, Any] = {}
    for backend_mode, n_envs in (("serial", 1), ("multiprocess", 2)):
        with VectorizedDroneEnv(
            robot=robot,
            env=env,
            num_envs=n_envs,
            max_episode_steps=max(steps + 20, 100),
            domain_rand=DomainRandomizationConfig(enabled=False),
            base_seed=seed,
            backend=backend_mode,
            render_vision=False,
        ) as venv:
            assert abs(venv.dt - FIXED_CONTROL_DT) < 1e-12
            obs_vec, _ = venv.reset(seed=seed)
            obs_match = bool(np.array_equal(obs_vec[0], obs_ref0))
            state_match = True

            # Re-run standalone reference from same seed
            stand = PhysicsEngine(robot.model_copy(deep=True), env.model_copy(deep=True))
            stand.reset(seed=seed)
            for k in range(steps):
                act = np.array(
                    [0.08 * np.sin(k * 0.2), 0.12 * np.cos(k * 0.15), -0.05, 0.04],
                    dtype=np.float32,
                )
                o_ref, sd_ref = stand.step(act, dt=FIXED_CONTROL_DT, fixed_step=True)
                o_vec, _, term, trunc, infos = venv.step(np.tile(act, (n_envs, 1)))
                if term[0] or trunc[0]:
                    break
                if not np.array_equal(o_vec[0], o_ref):
                    obs_match = False
                if infos[0]["state"] != sd_ref:
                    state_match = False

            diags = venv.get_worker_diagnostics()
            torch_isolated = all(not d.get("torch_loaded", False) for d in diags)
            results[backend_mode] = {
                "num_envs": n_envs,
                "obs_bit_exact": obs_match,
                "state_bit_exact": state_match,
                "torch_isolated": torch_isolated,
            }

    all_ok = all(
        v["obs_bit_exact"] and v["state_bit_exact"] and v["torch_isolated"]
        for v in results.values()
    )
    return {"passed": all_ok, "details": results}


def benchmark_rollout(
    num_envs: int,
    backend_mode: str,
    steps_per_env: int = 240,
    preset_id: str = "urban_corridor",
    seed: int = 42,
) -> Dict[str, Any]:
    """Measure steady-state and end-to-end rollout throughput for a given (N, backend)."""
    from backend.catalog import get_default_robot
    from backend.gis import get_default_environment, get_preset_by_id
    from backend.physics.constants import FIXED_CONTROL_DT
    from backend.rl.vec_env import VectorizedDroneEnv
    from backend.schemas.models import DomainRandomizationConfig

    robot = get_default_robot()
    env = get_preset_by_id(preset_id) or get_default_environment()
    dr_cfg = DomainRandomizationConfig(enabled=(num_envs > 1), seed=seed)

    t_e2e_start = time.perf_counter()
    venv = VectorizedDroneEnv(
        robot=robot,
        env=env,
        num_envs=num_envs,
        max_episode_steps=max(steps_per_env + 10, 300),
        domain_rand=dr_cfg,
        base_seed=seed,
        backend=backend_mode,
        render_vision=False,
    )
    try:
        venv.reset(seed=seed)
        acts = np.zeros((num_envs, venv.action_dim), dtype=np.float32)
        # Warmup 4 steps
        for _ in range(4):
            venv.step(acts)

        t_ss_start = time.perf_counter()
        for k in range(steps_per_env):
            acts[:, 0] = 0.05 * np.sin(k * 0.1)
            venv.step(acts)
        ss_elapsed_s = max(1e-6, time.perf_counter() - t_ss_start)
    finally:
        venv.close()
    e2e_elapsed_s = max(1e-6, time.perf_counter() - t_e2e_start)

    total_transitions = num_envs * steps_per_env
    sim_time_total_s = total_transitions * FIXED_CONTROL_DT
    return {
        "num_envs": num_envs,
        "backend": backend_mode,
        "steps_per_env": steps_per_env,
        "total_transitions": total_transitions,
        "steady_state_elapsed_s": round(ss_elapsed_s, 4),
        "steady_state_steps_per_sec": round(total_transitions / ss_elapsed_s, 2),
        "end_to_end_elapsed_s": round(e2e_elapsed_s, 4),
        "end_to_end_steps_per_sec": round(total_transitions / e2e_elapsed_s, 2),
        "realtime_speedup_x": round(sim_time_total_s / ss_elapsed_s, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark DroneLab parallel VectorizedDroneEnv throughput.")
    parser.add_argument("--preset-id", default="urban_corridor", help="Environment preset ID")
    parser.add_argument("--steps-per-env", type=int, default=240, help="Steady-state rollout steps per env")
    parser.add_argument("--seed", type=int, default=42, help="Base seed")
    args = parser.parse_args(argv)

    equiv = verify_bit_exact_equivalence(preset_id=args.preset_id, seed=777, steps=30)

    runs: List[Dict[str, Any]] = [
        benchmark_rollout(1, "serial", steps_per_env=args.steps_per_env, preset_id=args.preset_id, seed=args.seed),
        benchmark_rollout(2, "multiprocess", steps_per_env=args.steps_per_env, preset_id=args.preset_id, seed=args.seed),
        benchmark_rollout(4, "multiprocess", steps_per_env=args.steps_per_env, preset_id=args.preset_id, seed=args.seed),
    ]

    base_tps = runs[0]["steady_state_steps_per_sec"]
    for r in runs:
        r["speedup_vs_n1"] = round(r["steady_state_steps_per_sec"] / max(1e-6, base_tps), 2)

    print("=== DroneLab Parallel Rollout Benchmark ===")
    print(f"{'N':>3} | {'Backend':<12} | {'Total Steps':>11} | {'Steady (steps/s)':>16} | {'E2E (steps/s)':>13} | {'Speedup':>7} | {'Realtime':>8}")
    print("-" * 86)
    for r in runs:
        print(
            f"{r['num_envs']:>3} | {r['backend']:<12} | {r['total_transitions']:>11} | "
            f"{r['steady_state_steps_per_sec']:>16.2f} | {r['end_to_end_steps_per_sec']:>13.2f} | "
            f"{r['speedup_vs_n1']:>6.2f}x | {r['realtime_speedup_x']:>7.2f}x"
        )
    print()
    print(json.dumps({"equivalence": equiv, "benchmarks": runs}, indent=2))
    return 0 if equiv["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
