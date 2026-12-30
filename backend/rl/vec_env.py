"""Headless, unthrottled, parallel VectorizedDroneEnv (serial & isolated spawn multiprocess)."""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import runpy
import sys
import traceback
import types
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

# Critical Worker Isolation: when invoked as a spawned worker via runpy,
# stub `backend.rl` BEFORE any `backend.rl.*` submodule import so `backend/rl/__init__.py`
# (which pulls in trainer/router/torch) is NEVER executed in worker subprocesses.
if __name__ == "__dronelab_worker__":
    _rl_dir = str(Path(__file__).resolve().parent)
    _root_dir = str(Path(__file__).resolve().parent.parent.parent)
    if _root_dir not in sys.path:
        sys.path.insert(0, _root_dir)
    if "backend.rl" not in sys.modules:
        import backend  # noqa: F401

        _rl_pkg = types.ModuleType("backend.rl")
        _rl_pkg.__path__ = [_rl_dir]
        _rl_pkg.__package__ = "backend.rl"
        sys.modules["backend.rl"] = _rl_pkg

from backend.physics.constants import (
    FIXED_CONTROL_DT,
    FIXED_CONTROL_HZ,
    FIXED_PHYSICS_HZ,
    FIXED_SUBSTEP_DT,
)
from backend.physics.control_mixer import _quat_to_euler
from backend.physics.engine import PhysicsEngine
from backend.rl.domain_rand import DomainRandomizer
from backend.rl.reward import compute_reward
from backend.rl.marine_training import marine_episode_conditions, marine_reward_default
from backend.schemas.models import (
    DomainRandomizationConfig,
    EnvironmentSpec,
    RewardConfig,
    RobotSpec,
)

if __name__ != "__dronelab_worker__":
    import gymnasium as gym


def _default_reward_for_task(task: str) -> RewardConfig:
    t = (task or "obstacle_avoidance").lower()
    if t == "flight_control":
        return RewardConfig(
            preset_name="flight_control",
            goal_progress_weight=2.5,
            stability_weight=0.85,
            jerk_weight=0.22,
        )
    if t == "incident_recovery":
        return RewardConfig(
            preset_name="incident_recovery",
            stability_weight=0.6,
            incident_survival_bonus=15.0,
        )
    if t == "waypoint_nav":
        return RewardConfig(preset_name="waypoint_nav")
    return RewardConfig(
        preset_name="obstacle_avoidance",
        obstacle_clearance_weight=1.2,
    )


def _episode_seed(base_seed: int, env_id: int, episode_idx: int) -> int:
    if episode_idx <= 0:
        return int(base_seed) + int(env_id)
    return int(base_seed) + int(env_id) + int(episode_idx) * 10007


def _render_synthetic_camera(
    engine: PhysicsEngine, width: int = 64, height: int = 48
) -> np.ndarray:
    """Lightweight deterministic software RGB projection from PhysicsEngine state & LiDAR."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    roll, pitch, yaw = _quat_to_euler(engine.quat)
    horizon_row = int(np.clip(height * 0.5 + pitch * (height * 0.45), 2, height - 2))

    # Sky gradient above horizon, terrain ground gradient below
    sky_top = np.array([75, 130, 200], dtype=np.float32)
    sky_hor = np.array([175, 205, 235], dtype=np.float32)
    for r in range(horizon_row):
        alpha = r / max(1, horizon_row)
        col = sky_top * (1.0 - alpha) + sky_hor * alpha
        img[r, :, :] = col.astype(np.uint8)

    gnd_hor = np.array([95, 115, 78], dtype=np.float32)
    gnd_bot = np.array([58, 72, 48], dtype=np.float32)
    for r in range(horizon_row, height):
        alpha = (r - horizon_row) / max(1, height - horizon_row)
        col = gnd_hor * (1.0 - alpha) + gnd_bot * alpha
        img[r, :, :] = col.astype(np.uint8)

    # Project LiDAR depth columns across camera horizontal FOV
    ranges = np.asarray(engine.lidar_ranges, dtype=np.float32)
    max_r = max(2.0, float(engine._lidar_max_range()))
    marine = engine.robot.category == "auv_underwater" and engine.in_water
    if marine:
        optics = engine.get_sensor_dict()
        visibility = float(optics.get("optical_visibility_m", 2.0))
        daylight = float(optics.get("ambient_light_fraction", 0.0))
        backscatter = float(optics.get("marine_snow", 0.0))
        fog = np.array([5, 19, 28], dtype=np.float32)
        img[:] = fog + np.array([6, 34, 49]) * daylight
        if ranges.size:
            hit_ranges = ranges[np.linspace(0, ranges.size - 1, width).astype(int)]
            beam = np.maximum(0.14, 1 - 0.8 * np.abs(np.linspace(-1, 1, width)))
            for col, distance in enumerate(hit_ranges):
                if distance >= min(visibility, max_r):
                    continue
                transmission = math.exp(-2 * float(distance) / visibility) * beam[col]
                band = max(1, int(height * 0.32 * (1 - distance / visibility)))
                img[horizon_row-band:horizon_row+band, col] = fog + transmission * np.array([145, 146, 119])
        rng = np.random.default_rng(round(engine.t / FIXED_CONTROL_DT))
        count = int(width * height * backscatter * 0.045)
        rows = rng.integers(0, height, count)
        cols = rng.integers(0, width, count)
        img[rows, cols] = np.clip(img[rows, cols].astype(float) + rng.uniform(14, 68, (count, 1)), 0, 255)
        return img
    if ranges.size > 0:
        cols_idx = np.linspace(0, ranges.size - 1, width).astype(np.int64)
        col_ranges = np.clip(ranges[cols_idx], 0.1, max_r)
        for c in range(width):
            d = float(col_ranges[c])
            if d < max_r * 0.95:
                proximity = 1.0 - d / max_r
                bar_half = max(2, int(proximity * height * 0.45))
                r0 = max(0, horizon_row - bar_half)
                r1 = min(height, horizon_row + bar_half)
                shade = int(np.clip(60 + 180 * proximity, 40, 240))
                img[r0:r1, c, 0] = shade
                img[r0:r1, c, 1] = max(30, shade // 2)
                img[r0:r1, c, 2] = 45

    # Draw goal bearing reticle
    goal = engine.current_goal()
    rel = goal - engine.pos
    goal_ang = math.atan2(float(rel[1]), float(rel[0])) - yaw
    goal_ang = (goal_ang + math.pi) % (2.0 * math.pi) - math.pi
    fov_rad = math.radians(max(30.0, float(engine.robot.sensors.camera_fov_deg)))
    if np.linalg.norm(rel) > 1e-6 and abs(goal_ang) <= 0.5 * fov_rad:
        gx = int(np.clip((0.5 - goal_ang / fov_rad) * (width - 1), 1, width - 2))
        gy = int(np.clip(horizon_row - float(rel[2]) * 0.8, 1, height - 2))
        img[gy - 1 : gy + 2, gx - 1 : gx + 2] = np.array([30, 240, 90], dtype=np.uint8)

    # Subtle roll indicator shift on border pixel checksum (deterministic)
    if abs(roll) > 0.01:
        img[0, 0, 2] = int(np.clip(128 + roll * 40.0, 0, 255))
    return img


class _EnvSlot:
    """Single environment slot owned by serial runner or worker subprocess."""

    def __init__(
        self,
        env_id: int,
        base_robot: RobotSpec,
        base_env: EnvironmentSpec,
        max_episode_steps: int,
        reward_cfg: RewardConfig,
        dr_cfg: DomainRandomizationConfig,
        base_seed: int,
        compute_workload: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.env_id = int(env_id)
        self.base_robot = base_robot.model_copy(deep=True)
        self.base_env = base_env.model_copy(deep=True)
        self.max_episode_steps = max(1, int(max_episode_steps))
        self.reward_cfg = reward_cfg
        self.dr_cfg = dr_cfg
        self.base_seed = int(base_seed)
        self.compute_workload = compute_workload
        self.randomizer = DomainRandomizer(dr_cfg)

        self.episode_idx: int = 0
        self.episode_step: int = 0
        self.prev_dist_goal: float = 10.0
        self.dr_params: Dict[str, Any] = {}
        self.engine = PhysicsEngine(
            self.base_robot.model_copy(deep=True),
            self.base_env.model_copy(deep=True),
        )

    def reset(self, seed: Optional[int] = None, episode_idx: int = 0) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
        if seed is not None and episode_idx == 0:
            self.base_seed = int(seed) - self.env_id
        self.episode_idx = int(episode_idx)
        self.episode_step = 0

        use_seed = int(seed) if seed is not None else _episode_seed(self.base_seed, self.env_id, self.episode_idx)

        if self.dr_cfg.enabled:
            r_inst, e_inst, dr_params = self.randomizer.randomize_instance(
                self.base_robot,
                self.base_env,
                self.dr_cfg,
                env_id=self.env_id,
                episode_idx=self.episode_idx,
            )
            r_inst.battery.initial_soc = float(dr_params.get("initial_soc", 1.0))
            self.engine.robot = r_inst
            self.engine.env = e_inst
            self.engine._rebuild_robot_cache()
            self.engine._rebuild_env_cache()
            self.dr_params = dr_params
        else:
            self.dr_params = {
                "enabled": False,
                "seed": int(self.dr_cfg.seed),
                "env_id": self.env_id,
                "episode_idx": self.episode_idx,
            }
        if self.base_robot.category in ("auv_underwater", "usv_surface"):
            conditions = marine_episode_conditions(self.dr_cfg, int(self.dr_cfg.seed) ^ self.base_seed, self.env_id, self.episode_idx)
            self.engine.marine_randomization = conditions
            self.dr_params["marine"] = dict(conditions)
        obs = self.engine.reset(seed=use_seed % (2 ** 64))

        if self.compute_workload is not None:
            self.engine.set_compute_thermal_input(
                self.engine.thermal.config.compute_input.model_copy(update=self.compute_workload),
            )
        state_dict = self.engine.get_state_dict()
        self.prev_dist_goal = float(state_dict.get("dist_goal_m", 10.0))
        info: Dict[str, Any] = {
            "env_id": self.env_id,
            "episode_idx": self.episode_idx,
            "episode_step": 0,
            "sim_time_s": float(state_dict.get("t", 0.0)),
            "dt_s": FIXED_CONTROL_DT,
            "seed": use_seed,
            "state": state_dict,
            "sensors": state_dict.get("sensors", {}),
            "domain_randomization": dict(self.dr_params),
        }
        return obs, info, dict(self.dr_params)

    def step(
        self, action: np.ndarray, want_vision: bool = False
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        step_dr = dict(self.dr_params)
        next_obs, state_dict = self.engine.step(
            action,
            dt=FIXED_CONTROL_DT,
            fixed_step=True,
            render_vision=want_vision,
        )

        frame_rgb: Optional[np.ndarray] = None
        if want_vision and self.engine.robot.sensors.camera_enabled:
            frame_rgb = _render_synthetic_camera(self.engine)
            self.engine.sensors.camera_frame = frame_rgb
            self.engine.sensors._last_dict["camera_frame_shape"] = list(frame_rgb.shape)
            state_dict["sensors"] = self.engine.get_sensor_dict()

        rew, breakdown = compute_reward(
            self.reward_cfg,
            prev_dist_goal=self.prev_dist_goal,
            state_dict=state_dict,
            events=state_dict.get("events"),
            bounds_m=self.engine.env.bounds_m,
            robot_category=self.engine.robot.category,
        )
        self.prev_dist_goal = float(state_dict.get("dist_goal_m", 0.0))
        self.episode_step += 1

        terminated = bool(state_dict.get("crashed", False) or state_dict.get("task_completed", False))
        truncated = (not terminated) and (self.episode_step >= self.max_episode_steps)
        done = terminated or truncated

        info: Dict[str, Any] = {
            "env_id": self.env_id,
            "episode_idx": self.episode_idx,
            "episode_step": self.episode_step,
            "sim_time_s": float(state_dict.get("t", self.episode_step * FIXED_CONTROL_DT)),
            "dt_s": FIXED_CONTROL_DT,
            "state": state_dict,
            "sensors": state_dict.get("sensors", {}),
            "domain_context": dict(state_dict.get("domain_context") or {}),
            "reward_breakdown": breakdown,
            "reward_components": breakdown,
            "domain_randomization": step_dr,
        }
        if frame_rgb is not None:
            info["camera_frame"] = frame_rgb

        if done:
            terminal_obs = next_obs.copy()
            terminal_info = {
                "env_id": self.env_id,
                "episode_idx": self.episode_idx,
                "episode_step": self.episode_step,
                "sim_time_s": info["sim_time_s"],
                "dt_s": FIXED_CONTROL_DT,
                "state": state_dict,
                "sensors": state_dict.get("sensors", {}),
                "domain_context": dict(state_dict.get("domain_context") or {}),
                "reward_breakdown": breakdown,
                "reward_components": breakdown,
                "terminated": terminated,
                "truncated": truncated,
                "domain_randomization": step_dr,
            }
            if frame_rgb is not None:
                terminal_info["camera_frame"] = frame_rgb

            next_ep = self.episode_idx + 1
            next_seed = _episode_seed(self.base_seed, self.env_id, next_ep)
            reset_obs, reset_info, new_dr = self.reset(seed=next_seed, episode_idx=next_ep)
            next_obs = reset_obs
            info["episode_done"] = True
            info["terminal_observation"] = terminal_obs
            info["terminal_info"] = terminal_info
            info["reset_state"] = reset_info["state"]
            info["reset_domain_randomization"] = new_dr

        return next_obs, float(rew), terminated, truncated, info


def _worker_main(conn: Any, init_payload: Dict[str, Any]) -> None:
    """Isolated worker subprocess loop (NO torch / MPS imports)."""
    try:
        robot = RobotSpec.model_validate(init_payload["robot_dict"])
        env = EnvironmentSpec.model_validate(init_payload["env_dict"])
        reward_cfg = RewardConfig.model_validate(init_payload["reward_cfg_dict"])
        dr_cfg = DomainRandomizationConfig.model_validate(init_payload["dr_cfg_dict"])
        env_ids: List[int] = list(init_payload["env_ids"])
        max_ep_steps = int(init_payload["max_episode_steps"])
        base_seed = int(init_payload["base_seed"])

        slots = [
            _EnvSlot(
                env_id=eid,
                base_robot=robot,
                base_env=env,
                max_episode_steps=max_ep_steps,
                reward_cfg=reward_cfg,
                dr_cfg=dr_cfg,
                base_seed=base_seed,
                compute_workload=init_payload.get("compute_workload"),
            )
            for eid in env_ids
        ]
        conn.send(("ready", {"pid": os.getpid(), "torch_loaded": "torch" in sys.modules, "env_ids": env_ids}))

        while True:
            try:
                cmd, payload = conn.recv()
            except EOFError:
                break

            if cmd == "close":
                break
            elif cmd == "ping":
                conn.send(("ok", {"pid": os.getpid(), "torch_loaded": "torch" in sys.modules, "env_ids": env_ids}))
            elif cmd == "reset":
                seeds = payload["seeds"]
                obs_list = []
                info_list = []
                for slot, s in zip(slots, seeds):
                    o, inf, _ = slot.reset(seed=s, episode_idx=0)
                    obs_list.append(o)
                    info_list.append(inf)
                conn.send(("ok", (np.stack(obs_list, axis=0), info_list)))
            elif cmd == "step":
                acts = payload["actions"]
                vis_flags = payload["vision_flags"]
                obs_list = []
                rew_list = []
                term_list = []
                trunc_list = []
                info_list = []
                for idx, slot in enumerate(slots):
                    o, r, tm, tr, inf = slot.step(acts[idx], want_vision=bool(vis_flags[idx]))
                    obs_list.append(o)
                    rew_list.append(r)
                    term_list.append(tm)
                    trunc_list.append(tr)
                    info_list.append(inf)
                conn.send(
                    (
                        "ok",
                        (
                            np.stack(obs_list, axis=0),
                            np.asarray(rew_list, dtype=np.float32),
                            np.asarray(term_list, dtype=bool),
                            np.asarray(trunc_list, dtype=bool),
                            info_list,
                        ),
                    )
                )
            elif cmd == "step_n":
                acts_seq = payload["actions_seq"]  # [T, local_N, act_dim]
                vis_flags = payload["vision_flags"]
                t_steps = acts_seq.shape[0]
                local_n = len(slots)
                obs_dim = slots[0].engine.obs_dim
                obs_seq = np.zeros((t_steps, local_n, obs_dim), dtype=np.float32)
                rew_seq = np.zeros((t_steps, local_n), dtype=np.float32)
                term_seq = np.zeros((t_steps, local_n), dtype=bool)
                trunc_seq = np.zeros((t_steps, local_n), dtype=bool)
                infos_seq: List[List[Dict[str, Any]]] = []
                for t in range(t_steps):
                    step_infos: List[Dict[str, Any]] = []
                    for idx, slot in enumerate(slots):
                        o, r, tm, tr, inf = slot.step(acts_seq[t, idx], want_vision=bool(vis_flags[idx]))
                        obs_seq[t, idx] = o
                        rew_seq[t, idx] = r
                        term_seq[t, idx] = tm
                        trunc_seq[t, idx] = tr
                        step_infos.append(inf)
                    infos_seq.append(step_infos)
                conn.send(("ok", (obs_seq, rew_seq, term_seq, trunc_seq, infos_seq)))
            else:
                conn.send(("error", f"Unknown worker command: {cmd}"))
    except Exception:
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


if __name__ == "__dronelab_worker__":
    _init_conn, _init_payload = globals()["_DRONELAB_WORKER_INIT"]
    _worker_main(_init_conn, _init_payload)


class VectorizedDroneEnv:
    """Gymnasium-compatible batched environment over N parallel PhysicsEngine instances."""

    def __init__(
        self,
        robot: RobotSpec,
        env: EnvironmentSpec,
        num_envs: int = 4,
        max_episode_steps: int = 500,
        task: str = "obstacle_avoidance",
        reward_cfg: Optional[RewardConfig] = None,
        domain_rand: Optional[DomainRandomizationConfig] = None,
        base_seed: int = 42,
        backend: Literal["auto", "serial", "multiprocess"] = "auto",
        render_vision: bool = False,
        compute_workload: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.base_robot = robot.model_copy(deep=True)
        self.base_env = env.model_copy(deep=True)
        self.num_envs = max(1, int(num_envs))
        self.max_episode_steps = max(1, int(max_episode_steps))
        self.task = str(task or "obstacle_avoidance")
        if robot.category in ("auv_underwater", "usv_surface"):
            self.reward_cfg = marine_reward_default(reward_cfg)
        else:
            self.reward_cfg = reward_cfg.model_copy(deep=True) if reward_cfg is not None else _default_reward_for_task(self.task)
        self.domain_rand = domain_rand.model_copy(deep=True) if domain_rand is not None else DomainRandomizationConfig()
        self.base_seed = int(base_seed)
        self.render_vision = bool(render_vision)
        self.compute_workload = compute_workload

        # Fixed physics constants contract
        self.dt = FIXED_CONTROL_DT
        self.control_hz = FIXED_CONTROL_HZ
        self.physics_hz = FIXED_PHYSICS_HZ
        self.substep_dt = FIXED_SUBSTEP_DT

        # Probe dimensions using lightweight mixer/sensor spec
        probe = _EnvSlot(
            env_id=0,
            base_robot=self.base_robot,
            base_env=self.base_env,
            max_episode_steps=self.max_episode_steps,
            reward_cfg=self.reward_cfg,
            dr_cfg=DomainRandomizationConfig(enabled=False),
            base_seed=self.base_seed,
        )
        self.obs_dim = int(probe.engine.obs_dim)
        self.action_dim = int(probe.engine.action_dim)

        self.single_observation_space = gym.spaces.Box(
            low=-10.0, high=10.0, shape=(self.obs_dim,), dtype=np.float32
        )
        self.single_action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            low=-10.0, high=10.0, shape=(self.num_envs, self.obs_dim), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.num_envs, self.action_dim), dtype=np.float32
        )

        req_backend = (backend or "auto").lower()
        if req_backend == "auto":
            self.backend = "multiprocess" if self.num_envs >= 2 else "serial"
        elif req_backend in ("serial", "multiprocess"):
            self.backend = req_backend
        else:
            raise ValueError(f"Unsupported backend: {backend!r}")

        self._closed = False
        self._slots: List[_EnvSlot] = []
        self._workers: List[Tuple[Any, Any, List[int]]] = []  # (proc, parent_conn, env_ids)
        self._worker_diagnostics: List[Dict[str, Any]] = []

        if self.backend == "serial":
            self._slots = [
                _EnvSlot(
                    env_id=i,
                    base_robot=self.base_robot,
                    base_env=self.base_env,
                    max_episode_steps=self.max_episode_steps,
                    reward_cfg=self.reward_cfg,
                    dr_cfg=self.domain_rand,
                    base_seed=self.base_seed,
                    compute_workload=compute_workload,
                )
                for i in range(self.num_envs)
            ]
        else:
            self._spawn_workers()

    def _spawn_workers(self) -> None:
        num_workers = min(self.num_envs, os.cpu_count() or 4)
        chunks: List[List[int]] = [[] for _ in range(num_workers)]
        for eid in range(self.num_envs):
            chunks[eid % num_workers].append(eid)
        chunks = [c for c in chunks if c]

        ctx = mp.get_context("spawn")
        worker_script = str(Path(__file__).resolve())
        robot_dict = self.base_robot.model_dump()
        env_dict = self.base_env.model_dump()
        reward_cfg_dict = self.reward_cfg.model_dump()
        dr_cfg_dict = self.domain_rand.model_dump()

        for env_ids in chunks:
            parent_conn, child_conn = ctx.Pipe()
            init_payload = {
                "robot_dict": robot_dict,
                "env_dict": env_dict,
                "reward_cfg_dict": reward_cfg_dict,
                "dr_cfg_dict": dr_cfg_dict,
                "compute_workload": self.compute_workload,
                "env_ids": env_ids,
                "max_episode_steps": self.max_episode_steps,
                "base_seed": self.base_seed,
            }
            proc = ctx.Process(
                target=runpy.run_path,
                args=(worker_script,),
                kwargs={
                    "init_globals": {"_DRONELAB_WORKER_INIT": (child_conn, init_payload)},
                    "run_name": "__dronelab_worker__",
                },
                daemon=True,
            )
            proc.start()
            child_conn.close()
            self._workers.append((proc, parent_conn, env_ids))

        # Wait for all workers to finish init in parallel
        for _, conn, _ in self._workers:
            status, data = conn.recv()
            if status != "ready":
                self.close()
                raise RuntimeError(f"Worker startup failed: {data}")
            self._worker_diagnostics.append(data)

    def get_worker_diagnostics(self) -> List[Dict[str, Any]]:
        """Query live worker process diagnostics (PID, torch isolation, env IDs)."""
        if self.backend != "multiprocess":
            return [{"pid": os.getpid(), "backend": "serial", "env_ids": list(range(self.num_envs))}]
        for _, conn, _ in self._workers:
            conn.send(("ping", None))
        out: List[Dict[str, Any]] = []
        for _, conn, _ in self._workers:
            status, data = conn.recv()
            if status != "ok":
                raise RuntimeError(f"Worker ping error: {data}")
            out.append(data)
        return out

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        if self._closed:
            raise RuntimeError("VectorizedDroneEnv is closed")
        use_base = int(seed) if seed is not None else self.base_seed
        if seed is not None:
            self.base_seed = use_base

        if self.backend == "serial":
            obs_list: List[np.ndarray] = []
            info_list: List[Dict[str, Any]] = []
            for i, slot in enumerate(self._slots):
                o, inf, _ = slot.reset(seed=use_base + i, episode_idx=0)
                obs_list.append(o)
                info_list.append(inf)
            return np.stack(obs_list, axis=0).astype(np.float32), info_list

        for _, conn, env_ids in self._workers:
            conn.send(("reset", {"seeds": [use_base + eid for eid in env_ids]}))

        obs_batch = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)
        infos: List[Dict[str, Any]] = [{} for _ in range(self.num_envs)]
        for _, conn, env_ids in self._workers:
            status, data = conn.recv()
            if status != "ok":
                raise RuntimeError(f"Worker reset failed: {data}")
            w_obs, w_infos = data
            for local_i, eid in enumerate(env_ids):
                obs_batch[eid] = w_obs[local_i]
                infos[eid] = w_infos[local_i]
        return obs_batch, infos

    def _normalize_actions(self, actions: np.ndarray | Sequence[Sequence[float]] | Sequence[float]) -> np.ndarray:
        arr = np.asarray(actions, dtype=np.float32)
        if arr.ndim == 1 and self.num_envs == 1:
            arr = arr.reshape(1, -1)
        if arr.shape != (self.num_envs, self.action_dim):
            raise ValueError(
                f"Expected actions shape ({self.num_envs}, {self.action_dim}), got {arr.shape}"
            )
        return arr

    def _vision_flags(self, vision_indices: Optional[Sequence[int]]) -> List[bool]:
        if self.render_vision:
            return [True] * self.num_envs
        if not vision_indices:
            return [False] * self.num_envs
        vset = {int(i) for i in vision_indices}
        return [i in vset for i in range(self.num_envs)]

    def step(
        self,
        actions: np.ndarray | Sequence[Sequence[float]] | Sequence[float],
        vision_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        if self._closed:
            raise RuntimeError("VectorizedDroneEnv is closed")
        acts = self._normalize_actions(actions)
        vis_flags = self._vision_flags(vision_indices)

        if self.backend == "serial":
            obs_list: List[np.ndarray] = []
            rew_list: List[float] = []
            term_list: List[bool] = []
            trunc_list: List[bool] = []
            info_list: List[Dict[str, Any]] = []
            for i, slot in enumerate(self._slots):
                o, r, tm, tr, inf = slot.step(acts[i], want_vision=vis_flags[i])
                obs_list.append(o)
                rew_list.append(r)
                term_list.append(tm)
                trunc_list.append(tr)
                info_list.append(inf)
            return (
                np.stack(obs_list, axis=0).astype(np.float32),
                np.asarray(rew_list, dtype=np.float32),
                np.asarray(term_list, dtype=bool),
                np.asarray(trunc_list, dtype=bool),
                info_list,
            )

        for _, conn, env_ids in self._workers:
            conn.send(
                (
                    "step",
                    {
                        "actions": acts[env_ids],
                        "vision_flags": [vis_flags[eid] for eid in env_ids],
                    },
                )
            )

        obs_batch = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)
        rews = np.zeros((self.num_envs,), dtype=np.float32)
        terms = np.zeros((self.num_envs,), dtype=bool)
        truncs = np.zeros((self.num_envs,), dtype=bool)
        infos: List[Dict[str, Any]] = [{} for _ in range(self.num_envs)]
        for _, conn, env_ids in self._workers:
            status, data = conn.recv()
            if status != "ok":
                raise RuntimeError(f"Worker step failed: {data}")
            w_obs, w_rew, w_term, w_trunc, w_infos = data
            for local_i, eid in enumerate(env_ids):
                obs_batch[eid] = w_obs[local_i]
                rews[eid] = w_rew[local_i]
                terms[eid] = w_term[local_i]
                truncs[eid] = w_trunc[local_i]
                infos[eid] = w_infos[local_i]
        return obs_batch, rews, terms, truncs, infos

    def step_n(
        self,
        actions_seq: np.ndarray,
        vision_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[List[Dict[str, Any]]]]:
        """Execute a precomputed [T, N, action_dim] action batch across workers in one IPC roundtrip."""
        if self._closed:
            raise RuntimeError("VectorizedDroneEnv is closed")
        seq = np.asarray(actions_seq, dtype=np.float32)
        if seq.ndim != 3 or seq.shape[1] != self.num_envs or seq.shape[2] != self.action_dim:
            raise ValueError(
                f"Expected actions_seq shape (T, {self.num_envs}, {self.action_dim}), got {seq.shape}"
            )
        t_steps = seq.shape[0]
        vis_flags = self._vision_flags(vision_indices)

        if self.backend == "serial":
            obs_seq = np.zeros((t_steps, self.num_envs, self.obs_dim), dtype=np.float32)
            rew_seq = np.zeros((t_steps, self.num_envs), dtype=np.float32)
            term_seq = np.zeros((t_steps, self.num_envs), dtype=bool)
            trunc_seq = np.zeros((t_steps, self.num_envs), dtype=bool)
            infos_seq: List[List[Dict[str, Any]]] = []
            for t in range(t_steps):
                o, r, tm, tr, inf = self.step(seq[t], vision_indices=vision_indices)
                obs_seq[t] = o
                rew_seq[t] = r
                term_seq[t] = tm
                trunc_seq[t] = tr
                infos_seq.append(inf)
            return obs_seq, rew_seq, term_seq, trunc_seq, infos_seq

        for _, conn, env_ids in self._workers:
            conn.send(
                (
                    "step_n",
                    {
                        "actions_seq": seq[:, env_ids, :],
                        "vision_flags": [vis_flags[eid] for eid in env_ids],
                    },
                )
            )

        obs_seq = np.zeros((t_steps, self.num_envs, self.obs_dim), dtype=np.float32)
        rew_seq = np.zeros((t_steps, self.num_envs), dtype=np.float32)
        term_seq = np.zeros((t_steps, self.num_envs), dtype=bool)
        trunc_seq = np.zeros((t_steps, self.num_envs), dtype=bool)
        infos_seq = [[{} for _ in range(self.num_envs)] for _ in range(t_steps)]

        for _, conn, env_ids in self._workers:
            status, data = conn.recv()
            if status != "ok":
                raise RuntimeError(f"Worker step_n failed: {data}")
            w_obs, w_rew, w_term, w_trunc, w_infos = data
            for local_i, eid in enumerate(env_ids):
                obs_seq[:, eid, :] = w_obs[:, local_i, :]
                rew_seq[:, eid] = w_rew[:, local_i]
                term_seq[:, eid] = w_term[:, local_i]
                trunc_seq[:, eid] = w_trunc[:, local_i]
                for t in range(t_steps):
                    infos_seq[t][eid] = w_infos[t][local_i]

        return obs_seq, rew_seq, term_seq, trunc_seq, infos_seq

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for proc, conn, _ in self._workers:
            try:
                conn.send(("close", None))
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        for proc, _, _ in self._workers:
            try:
                proc.join(timeout=2.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=1.0)
            except Exception:
                pass
        self._workers.clear()

    def __enter__(self) -> "VectorizedDroneEnv":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = ["VectorizedDroneEnv"]
