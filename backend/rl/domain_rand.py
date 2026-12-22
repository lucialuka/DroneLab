"""Deterministic DomainRandomizer for parallel sim-to-real DroneLab rollouts."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from backend.physics.control_mixer import compute_derived_metrics
from backend.schemas.models import (
    BuildingSpec,
    DomainRandomizationConfig,
    EnvironmentSpec,
    RobotSpec,
    TreeSpec,
)


def _norm_range(vals: Sequence[float], default_lo: float, default_hi: float) -> Tuple[float, float]:
    if len(vals) >= 2:
        a, b = float(vals[0]), float(vals[1])
        return (a, b) if a <= b else (b, a)
    if len(vals) == 1:
        a = float(vals[0])
        return a, a
    return default_lo, default_hi


def _sample_env_terrain_height(env: EnvironmentSpec, x: float, y: float) -> float:
    ter = env.terrain
    g = int(ter.grid_size)
    if g < 2 or len(ter.heights) != g * g:
        return 0.0
    size_m = max(10.0, float(ter.size_m))
    half = 0.5 * size_m
    cell = size_m / float(g - 1)
    u = float(np.clip((x + half) / cell, 0.0, g - 1.0001))
    v = float(np.clip((y + half) / cell, 0.0, g - 1.0001))
    c0, r0 = int(math.floor(u)), int(math.floor(v))
    c1, r1 = min(g - 1, c0 + 1), min(g - 1, r0 + 1)
    fu, fv = u - c0, v - r0
    h00 = float(ter.heights[r0 * g + c0])
    h10 = float(ter.heights[r0 * g + c1])
    h01 = float(ter.heights[r1 * g + c0])
    h11 = float(ter.heights[r1 * g + c1])
    h0 = h00 * (1.0 - fu) + h10 * fu
    h1 = h01 * (1.0 - fu) + h11 * fu
    return float(h0 * (1.0 - fv) + h1 * fv)


def _point_to_obb_distance_2d(
    px: float,
    py: float,
    bx: float,
    by: float,
    sx: float,
    sy: float,
    theta: float,
) -> float:
    """Exact 2D Euclidean distance from point (px, py) to rotated building footprint OBB."""
    hx = max(0.5, sx) * 0.5
    hy = max(0.5, sy) * 0.5
    dx = px - bx
    dy = py - by
    c = math.cos(theta)
    s = math.sin(theta)
    xl = dx * c + dy * s
    yl = -dx * s + dy * c
    qx = max(abs(xl) - hx, 0.0)
    qy = max(abs(yl) - hy, 0.0)
    return math.hypot(qx, qy)


def _is_spawn_collision_free(
    env: EnvironmentSpec,
    pos: Sequence[float],
    min_clearance_m: float = 1.8,
) -> bool:
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    half_x = max(10.0, float(env.bounds_m[0]) * 0.5 - 3.0) if len(env.bounds_m) >= 1 else 90.0
    half_y = max(10.0, float(env.bounds_m[1]) * 0.5 - 3.0) if len(env.bounds_m) >= 2 else 90.0
    max_z = max(20.0, float(env.bounds_m[2]) - 2.0) if len(env.bounds_m) >= 3 else 75.0
    if abs(px) > half_x or abs(py) > half_y or pz > max_z:
        return False

    th = _sample_env_terrain_height(env, px, py)
    if pz < th + 0.6:
        return False

    for b in env.buildings:
        bz = float(b.position[2])
        hz = max(0.5, float(b.size[2]))
        if bz - min_clearance_m <= pz <= bz + hz + min_clearance_m:
            d2d = _point_to_obb_distance_2d(
                px,
                py,
                float(b.position[0]),
                float(b.position[1]),
                float(b.size[0]),
                float(b.size[1]),
                float(getattr(b, "rotation_y", 0.0) or 0.0),
            )
            if d2d < min_clearance_m:
                return False

    for tr in env.trees:
        tz = float(tr.position[2])
        h = max(2.0, float(tr.height_m))
        r = max(0.8, float(tr.radius_m))
        if tz - min_clearance_m <= pz <= tz + h + 1.5 * r:
            if math.hypot(px - float(tr.position[0]), py - float(tr.position[1])) < r + min_clearance_m:
                return False

    return True


def _clears_protected_points(
    protected_pts: Sequence[Sequence[float]],
    bx: float,
    by: float,
    sx: float,
    sy: float,
    theta: float,
    min_dist_m: float = 2.5,
) -> bool:
    for pt in protected_pts:
        px, py = float(pt[0]), float(pt[1])
        if _point_to_obb_distance_2d(px, py, bx, by, sx, sy, theta) < min_dist_m:
            return False
    return True


class DomainRandomizer:
    """Deterministic per-(env_id, episode_idx) physics, battery, spawn, and obstacle randomizer."""

    MIN_WAYPOINT_CLEARANCE_M: float = 2.5

    def __init__(self, default_config: DomainRandomizationConfig | None = None) -> None:
        self.default_config = default_config or DomainRandomizationConfig()

    def randomize_instance(
        self,
        base_robot: RobotSpec,
        base_env: EnvironmentSpec,
        cfg: DomainRandomizationConfig | None = None,
        env_id: int = 0,
        episode_idx: int = 0,
    ) -> Tuple[RobotSpec, EnvironmentSpec, Dict[str, Any]]:
        """Clone specs safely and return (robot, env, domain_rand_params) without mutating inputs."""
        active_cfg = cfg if cfg is not None else self.default_config
        robot = base_robot.model_copy(deep=True)
        env = base_env.model_copy(deep=True)

        if not active_cfg.enabled:
            params: Dict[str, Any] = {
                "enabled": False,
                "seed": int(active_cfg.seed),
                "env_id": int(env_id),
                "episode_idx": int(episode_idx),
                "wind_mps": [round(float(x), 4) for x in env.physics.wind_mps[:3]],
                "turbulence_intensity": round(float(env.physics.turbulence_intensity), 4),
                "mass_scale": 1.0,
                "mass_kg": round(float(robot.mass_kg), 5),
                "payload_kg": round(float(robot.payload_kg), 5),
                "battery_sag_scale": 1.0,
                "internal_resistance_ohm": round(float(robot.battery.internal_resistance_ohm), 5),
                "initial_soc": 1.0,
                "spawn_position": [round(float(x), 4) for x in env.spawn_position[:3]],
                "obstacle_jitter_m": 0.0,
                "extra_obstacles_added": 0,
            }
            return robot, env, params

        seed_seq = np.random.SeedSequence(
            [max(0, int(active_cfg.seed)), max(0, int(env_id)), max(0, int(episode_idx))]
        )
        rng = np.random.default_rng(seed_seq)

        # 1. Wind & turbulence
        w_lo, w_hi = _norm_range(active_cfg.wind_range_mps, -4.0, 4.0)
        wx = float(rng.uniform(w_lo, w_hi))
        wy = float(rng.uniform(w_lo, w_hi))
        wz_bound = min(1.0, 0.2 * max(abs(w_lo), abs(w_hi)))
        wz = float(rng.uniform(-wz_bound, wz_bound)) if wz_bound > 0.0 else 0.0
        env.physics.wind_mps = [round(wx, 4), round(wy, 4), round(wz, 4)]

        t_lo, t_hi = _norm_range(active_cfg.turbulence_range, 0.05, 0.45)
        t_lo = max(0.0, t_lo)
        t_hi = max(t_lo, t_hi)
        turb = float(rng.uniform(t_lo, t_hi))
        env.physics.turbulence_intensity = round(turb, 4)

        # 2. Mass, payload, and scaled inertia
        m_lo, m_hi = _norm_range(active_cfg.mass_scale_range, 0.85, 1.15)
        m_lo = max(0.25, m_lo)
        m_hi = max(m_lo, m_hi)
        mass_scale = float(rng.uniform(m_lo, m_hi))
        robot.mass_kg = round(max(0.05, float(base_robot.mass_kg) * mass_scale), 5)
        robot.payload_kg = round(max(0.0, float(base_robot.payload_kg) * mass_scale), 5)
        robot.inertia_matrix = [
            [round(float(v) * mass_scale, 7) for v in row]
            for row in base_robot.inertia_matrix
        ]
        robot.derived_metrics = compute_derived_metrics(robot)

        # 3. Battery internal resistance & initial SoC
        s_lo, s_hi = _norm_range(active_cfg.battery_sag_scale_range, 0.8, 1.4)
        s_lo = max(0.1, s_lo)
        s_hi = max(s_lo, s_hi)
        sag_scale = float(rng.uniform(s_lo, s_hi))
        robot.battery.internal_resistance_ohm = round(
            max(0.001, float(base_robot.battery.internal_resistance_ohm) * sag_scale),
            5,
        )

        soc_lo, soc_hi = _norm_range(active_cfg.initial_soc_range, 0.65, 1.0)
        soc_lo = float(np.clip(soc_lo, 0.05, 1.0))
        soc_hi = float(np.clip(max(soc_lo, soc_hi), soc_lo, 1.0))
        init_soc = float(rng.uniform(soc_lo, soc_hi))

        # 4. Collision-free spawn position jitter
        base_sp = [float(x) for x in base_env.spawn_position[:3]]
        while len(base_sp) < 3:
            base_sp.append(2.5)
        jitter = max(0.0, float(active_cfg.spawn_jitter_m))
        chosen_sp = list(base_sp)
        if jitter > 0.0:
            for _ in range(24):
                dx = float(rng.uniform(-jitter, jitter))
                dy = float(rng.uniform(-jitter, jitter))
                dz = float(rng.uniform(-0.35 * jitter, 0.35 * jitter))
                cand = [base_sp[0] + dx, base_sp[1] + dy, base_sp[2] + dz]
                if _is_spawn_collision_free(env, cand, min_clearance_m=1.8):
                    chosen_sp = cand
                    break
        env.spawn_position = [round(float(x), 4) for x in chosen_sp]

        # Protected points: realized spawn + base spawn + all waypoints
        protected_pts: List[List[float]] = [env.spawn_position, base_sp]
        for wp in env.waypoints:
            if len(wp) >= 2:
                protected_pts.append([float(wp[0]), float(wp[1])])

        # 5. Obstacle jitter (synthetic buildings & trees)
        obs_jitter = max(0.0, float(active_cfg.obstacle_jitter_m))
        if obs_jitter > 0.0:
            jittered_buildings: List[BuildingSpec] = []
            for b in env.buildings:
                b_copy = b.model_copy(deep=True)
                bx0, by0, bz0 = float(b.position[0]), float(b.position[1]), float(b.position[2])
                sx, sy = float(b.size[0]), float(b.size[1])
                theta0 = float(getattr(b, "rotation_y", 0.0) or 0.0)
                for _ in range(16):
                    nbx = bx0 + float(rng.uniform(-obs_jitter, obs_jitter))
                    nby = by0 + float(rng.uniform(-obs_jitter, obs_jitter))
                    nth = theta0 + float(rng.uniform(-0.25, 0.25))
                    if _clears_protected_points(
                        protected_pts,
                        nbx,
                        nby,
                        sx,
                        sy,
                        nth,
                        min_dist_m=self.MIN_WAYPOINT_CLEARANCE_M,
                    ):
                        nbz = _sample_env_terrain_height(env, nbx, nby) if len(env.terrain.heights) == env.terrain.grid_size ** 2 else bz0
                        b_copy.position = [round(nbx, 3), round(nby, 3), round(nbz, 3)]
                        b_copy.rotation_y = round(nth, 4)
                        break
                jittered_buildings.append(b_copy)
            env.buildings = jittered_buildings

            jittered_trees: List[TreeSpec] = []
            for tr in env.trees:
                tr_copy = tr.model_copy(deep=True)
                tx0, ty0, tz0 = float(tr.position[0]), float(tr.position[1]), float(tr.position[2])
                tr_r = max(0.8, float(tr.radius_m))
                for _ in range(12):
                    ntx = tx0 + float(rng.uniform(-obs_jitter, obs_jitter))
                    nty = ty0 + float(rng.uniform(-obs_jitter, obs_jitter))
                    if all(
                        math.hypot(ntx - pt[0], nty - pt[1]) - tr_r >= self.MIN_WAYPOINT_CLEARANCE_M
                        for pt in protected_pts
                    ):
                        ntz = _sample_env_terrain_height(env, ntx, nty) if len(env.terrain.heights) == env.terrain.grid_size ** 2 else tz0
                        tr_copy.position = [round(ntx, 3), round(nty, 3), round(ntz, 3)]
                        break
                jittered_trees.append(tr_copy)
            env.trees = jittered_trees

        # 6. Extra additive BuildingSpec obstacles (works on both synthetic and real-world scenes)
        extra_n = max(0, int(active_cfg.extra_obstacles))
        added_count = 0
        if extra_n > 0:
            half_x = max(12.0, float(env.bounds_m[0]) * 0.5 - 5.0) if len(env.bounds_m) >= 1 else 60.0
            half_y = max(12.0, float(env.bounds_m[1]) * 0.5 - 5.0) if len(env.bounds_m) >= 2 else 60.0
            xs_pts = [pt[0] for pt in protected_pts]
            ys_pts = [pt[1] for pt in protected_pts]
            x_min = max(-half_x, min(xs_pts) - 18.0)
            x_max = min(half_x, max(xs_pts) + 18.0)
            y_min = max(-half_y, min(ys_pts) - 18.0)
            y_max = min(half_y, max(ys_pts) + 18.0)
            if x_max - x_min < 12.0:
                x_min, x_max = max(-half_x, -25.0), min(half_x, 25.0)
            if y_max - y_min < 12.0:
                y_min, y_max = max(-half_y, -25.0), min(half_y, 25.0)

            has_synth_terrain = (
                not env.real_world_scene_id
                and env.terrain.grid_size >= 2
                and len(env.terrain.heights) == env.terrain.grid_size ** 2
            )
            for k in range(extra_n):
                for _ in range(40):
                    bx = float(rng.uniform(x_min, x_max))
                    by = float(rng.uniform(y_min, y_max))
                    sx = float(rng.uniform(2.0, 6.0))
                    sy = float(rng.uniform(2.0, 6.0))
                    sz = float(rng.uniform(6.0, 22.0))
                    theta = float(rng.uniform(-math.pi, math.pi))
                    if _clears_protected_points(
                        protected_pts,
                        bx,
                        by,
                        sx,
                        sy,
                        theta,
                        min_dist_m=self.MIN_WAYPOINT_CLEARANCE_M,
                    ):
                        bz = _sample_env_terrain_height(env, bx, by) if has_synth_terrain else 0.0
                        env.buildings.append(
                            BuildingSpec(
                                id=f"dr_obs_{env_id}_{episode_idx}_{k}",
                                position=[round(bx, 3), round(by, 3), round(bz, 3)],
                                size=[round(sx, 3), round(sy, 3), round(sz, 3)],
                                rotation_y=round(theta, 4),
                                color="#475569",
                                kind="dr_obstacle",
                            )
                        )
                        added_count += 1
                        break

        params = {
            "enabled": True,
            "seed": int(active_cfg.seed),
            "env_id": int(env_id),
            "episode_idx": int(episode_idx),
            "wind_mps": list(env.physics.wind_mps[:3]),
            "turbulence_intensity": float(env.physics.turbulence_intensity),
            "mass_scale": round(mass_scale, 4),
            "mass_kg": float(robot.mass_kg),
            "payload_kg": float(robot.payload_kg),
            "battery_sag_scale": round(sag_scale, 4),
            "internal_resistance_ohm": float(robot.battery.internal_resistance_ohm),
            "initial_soc": round(init_soc, 4),
            "spawn_position": list(env.spawn_position[:3]),
            "obstacle_jitter_m": round(obs_jitter, 4),
            "extra_obstacles_added": added_count,
            "total_buildings": len(env.buildings),
        }
        return robot, env, params


__all__ = ["DomainRandomizer"]
