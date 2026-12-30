"""Structured RL reward calculator with AST-safe custom math expression evaluator."""

from __future__ import annotations

import ast
import math
from functools import lru_cache
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from backend.schemas.models import RewardConfig
from backend.rl.reward_profiles import (
    NEW_TAILORED_CASE_IDS,
    REWARD_PROFILES_BY_ID,
    validate_profile_overrides,
)

_SAFE_FUNCS: Dict[str, Callable[..., Any]] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "clamp": lambda x, lo, hi: max(lo, min(hi, x)),
    "clip": lambda x, lo, hi: max(lo, min(hi, x)),
    "exp": lambda x: math.exp(max(-30.0, min(30.0, float(x)))),
    "log": lambda x: math.log(max(1e-8, float(x))),
    "sqrt": lambda x: math.sqrt(max(0.0, float(x))),
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "tanh": math.tanh,
    "atan2": math.atan2,
}

_ALLOWED_VARS = {
    "dist_goal",
    "progress",
    "min_lidar",
    "speed",
    "tilt_rad",
    "power_w",
    "jerk",
    "crashed",
    "in_water",
    "incident_dist",
}

_ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b if abs(b) > 1e-8 else 0.0,
    ast.Mod: lambda a, b: a % b if abs(b) > 1e-8 else 0.0,
    ast.Pow: lambda a, b: a ** max(-4.0, min(4.0, b)),
}

_ALLOWED_UNARYOPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
    ast.Not: lambda a: 1.0 if not a else 0.0,
}

_ALLOWED_CMPOPS = {
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
}


def validate_reward_expression(expr: str) -> ast.Expression:
    """Parse and strictly validate a custom reward expression AST."""
    if not expr or not expr.strip():
        raise ValueError("Empty expression")
    if len(expr) > 400:
        raise ValueError("Reward expression too long (max 400 chars)")
    tree = ast.parse(expr.strip(), mode="eval")
    allowed_op_nodes = (
        tuple(_ALLOWED_BINOPS.keys())
        + tuple(_ALLOWED_UNARYOPS.keys())
        + tuple(_ALLOWED_CMPOPS.keys())
        + (ast.And, ast.Or)
    )
    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.Constant, ast.Load)) or isinstance(node, allowed_op_nodes):
            continue
        if isinstance(node, ast.Name):
            if node.id not in _ALLOWED_VARS and node.id not in _SAFE_FUNCS:
                raise ValueError(f"Disallowed variable or identifier: '{node.id}'")
            continue
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            continue
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
            continue
        if isinstance(node, ast.Compare) and all(type(op) in _ALLOWED_CMPOPS for op in node.ops):
            continue
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            continue
        if isinstance(node, ast.IfExp):
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS and not node.keywords:
            continue
        raise ValueError(f"Disallowed syntax in reward expression: {type(node).__name__}")
    return tree


def _eval_node(node: ast.AST, env: Dict[str, float]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return float(node.value)
        raise ValueError("Only numeric/boolean constants are allowed.")
    if isinstance(node, ast.Name):
        if node.id in env:
            return float(env[node.id])
        raise ValueError(f"Unknown variable: {node.id}")
    if isinstance(node, ast.UnaryOp):
        return float(_ALLOWED_UNARYOPS[type(node.op)](_eval_node(node.operand, env)))
    if isinstance(node, ast.BinOp):
        left = float(_eval_node(node.left, env))
        right = float(_eval_node(node.right, env))
        return float(_ALLOWED_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.BoolOp):
        vals = [_eval_node(v, env) for v in node.values]
        if isinstance(node.op, ast.And):
            return 1.0 if all(vals) else 0.0
        return 1.0 if any(vals) else 0.0
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_node(comp, env)
            if not _ALLOWED_CMPOPS[type(op)](left, right):
                return 0.0
            left = right
        return 1.0
    if isinstance(node, ast.IfExp):
        cond = _eval_node(node.test, env)
        return _eval_node(node.body if cond else node.orelse, env)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS[node.func.id]
        args = [float(_eval_node(a, env)) for a in node.args]
        return float(fn(*args))
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def safe_eval_reward(expr: str, vars_dict: Dict[str, float]) -> float:
    """Safely evaluate a user-provided Python reward expression."""
    if not expr or not expr.strip():
        return 0.0
    tree = validate_reward_expression(expr)
    clean_env = {k: float(vars_dict.get(k, 0.0)) for k in _ALLOWED_VARS}
    val = float(_eval_node(tree, clean_env))
    if not math.isfinite(val):
        return 0.0
    return float(max(-100.0, min(100.0, val)))


def _quat_tilt_rad(quat: Any) -> float:
    try:
        w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
        # Body Z axis dot world Z axis: R[2,2] = 1 - 2(x^2 + y^2)
        cos_t = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
        return math.acos(cos_t)
    except Exception:
        return 0.0


@lru_cache(maxsize=128)
def _tailored_settings(case_id, weights, enabled, shaping):
    return validate_profile_overrides(case_id, dict(weights), dict(enabled), dict(shaping))


def _clamp_case_weight(case_weights: Dict[str, float], cid: str) -> float:
    raw = case_weights.get(cid, 1.0)
    try:
        w = float(raw)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(w):
        return 1.0
    return max(0.0, min(10.0, w))


def _resolve_active_cases(reward_cfg: RewardConfig, preset: str) -> List[str]:
    ordered: List[str] = []
    seen: set[str] = set()
    for cid in getattr(reward_cfg, "selected_cases", None) or []:
        key = str(cid or "").strip().lower()
        if key and key in REWARD_PROFILES_BY_ID and key not in seen:
            seen.add(key)
            ordered.append(key)
    if ordered:
        return ordered
    fallback = reward_cfg.case_id or (preset if preset in NEW_TAILORED_CASE_IDS else None)
    if fallback:
        key = str(fallback).strip().lower()
        if key in REWARD_PROFILES_BY_ID:
            return [key]
    return []


def _tailored_reward(
    case_id: str,
    reward_cfg: RewardConfig,
    state: Dict[str, Any],
    values: Dict[str, float],
    *,
    goal_reached: bool,
    task_done: bool,
    survived_incident: bool,
    safety_penalty: float,
    bounds_penalty: float,
    custom_term: float,
    case_weight: float = 1.0,
    include_terminals: bool = True,
    effective_crash_penalty: float = -35.0,
) -> Tuple[float, Dict[str, float]]:
    prof_spec = REWARD_PROFILES_BY_ID[case_id]
    valid_cids = set(prof_spec.component_map().keys())
    valid_shaping = set(prof_spec.shaping_params.keys())
    filt_weights = {k: v for k, v in reward_cfg.component_weights.items() if k in valid_cids}
    filt_enabled = {k: v for k, v in reward_cfg.component_enabled.items() if k in valid_cids}
    filt_shaping = {k: v for k, v in reward_cfg.shaping_params.items() if k in valid_shaping}

    profile, weights, enabled, shaping, _ = _tailored_settings(
        case_id,
        tuple(sorted(filt_weights.items())),
        tuple(sorted(filt_enabled.items())),
        tuple(sorted(filt_shaping.items())),
    )
    battery = state.get("battery") or {}
    thermal = state.get("thermal") or {}
    compute = state.get("compute_budget") or {}
    domain_ctx = state.get("domain_context") if isinstance(state.get("domain_context"), dict) else {}
    depth_m = float(domain_ctx.get("depth_m", 0.0) or 0.0)
    seabed_alt_m = float(domain_ctx.get("altitude_above_seabed_m", state.get("agl_m", 0.0)) or 0.0)
    on_road = bool(domain_ctx.get("on_road", False))
    on_sidewalk = bool(domain_ctx.get("on_sidewalk", False))
    road_offset_m = abs(float(domain_ctx.get("road_offset_m", 0.0) or 0.0))
    min_depth_m = shaping.get("min_depth_m", 2.0)
    max_depth_m = shaping.get("max_depth_m", 40.0)
    if profile.id == "marine_bathymetry_nav":
        goal = state.get("goal_position", [0.0, 0.0, 0.0])
        level = domain_ctx.get("water_level_z")
        if level is not None:
            # Legal deep targets still need an attainable depth envelope.
            max_depth_m = max(max_depth_m, float(level) - float(goal[2]) + 1.0)
    min_seabed_clearance_m = shaping.get("min_seabed_clearance_m", 2.5)
    if domain_ctx.get("surface_craft"):
        min_depth_m, max_depth_m = 0.0, float(domain_ctx.get("hull_height_m", 0.5))
        min_seabed_clearance_m = max_depth_m
    max_lane_offset_m = shaping.get("max_lane_offset_m", 1.75)
    dist = values["dist_goal"]
    progress = values["progress"]
    tilt = values["tilt_rad"]
    jerk = values["jerk"]
    speed = values["speed"]
    power = values["power_w"]
    clearance = max(0.0, values["min_lidar"])
    pos = np.asarray(state.get("position", [0, 0, 0]), dtype=float)
    vel = np.asarray(state.get("velocity", [0, 0, 0]), dtype=float)
    offset = np.asarray(state.get("goal_position", [0, 0, 0]), dtype=float) - pos
    omega = float(np.linalg.norm(state.get("angular_velocity", [0, 0, 0])))
    accel = np.asarray(state.get("acceleration", [0, 0, 0]), dtype=float)
    direction = offset / max(0.01, float(np.linalg.norm(offset)))
    target_speed = shaping.get("target_speed_mps", 8.0)
    safe_distance = shaping.get("clearance_m", 2.5)
    shortfall = max(0.0, safe_distance - clearance)
    thermal_limit = shaping.get("max_temp_c", 85.0)
    motor_temp = float(thermal.get("motor_temp_c", 20.0))
    battery_temp = float(thermal.get("battery_temp_c", battery.get("temp_c", 20.0)))
    compute_temp = float(thermal.get("compute_junction_temp_c", 20.0))
    latency = float(thermal.get("added_latency_ms", state.get("compute_latency_ms", 0.0)))
    latency = max(latency, float(compute.get("effective_latency_ms", 0.0)) - float(compute.get("control_period_ms", 0.0)))
    soc_pct = float(battery.get("soc_pct", 100.0 * state.get("battery_soc", 1.0)))
    reserve_penalty = max(0.0, shaping.get("min_soc_reserve_pct", 20) - soc_pct) / 100.0
    terminal_v = float(battery.get("terminal_voltage_v", state.get("battery_voltage_v", 0.0)))
    cutoff_v = float(state.get("battery_cutoff_v", 0.0))
    sag = max(0.0, float(battery.get("voltage_sag_v", 0.0)))
    agl = float(state.get("agl_m", pos[2]))
    heading_w, heading_x, heading_y, heading_z = state.get("quaternion", [1.0, 0.0, 0.0, 0.0])
    yaw = math.atan2(2 * (heading_w * heading_z + heading_x * heading_y), 1 - 2 * (heading_y**2 + heading_z**2))
    goal_yaw = math.atan2(float(offset[1]), float(offset[0]))
    crashed_flag = values["crashed"] > 0.5
    crash_term_val = values["crashed"] if include_terminals else 0.0

    raw = {
        "position_hold": math.exp(-dist / shaping.get("hover_radius_m", 0.35)),
        "attitude_level": -(tilt**2 + 0.2 * omega**2 + max(0.0, tilt - math.radians(shaping.get("max_tilt_deg", 12))) ** 2),
        "control_jerk": -(jerk**2),
        "hover_efficiency": -power / max(20.0, float(state.get("hover_power_w", 120.0))) - reserve_penalty,
        "thermal_margin": -max(0.0, max(motor_temp, battery_temp, compute_temp) - thermal_limit),
        "track_progress": progress / max(0.01, float(state.get("control_dt_s", 1 / 30))),
        "apex_speed": min(float(np.dot(vel, direction)), target_speed),
        "gate_clearance": -(shortfall**2),
        "thermal_burst": -max(0.0, motor_temp - thermal_limit),
        "crash_barrier": -50.0 * crash_term_val,
        "goal_progress": progress,
        "arrival_precision": 30.0 * float(goal_reached) + 15.0 * float(task_done),
        "obstacle_clearance": min(clearance / safe_distance, 1.0),
        "energy_per_meter": -power / max(speed, 0.5) / 100.0 - reserve_penalty,
        "smooth_tracking": -0.5 * tilt - 0.2 * jerk,
        "delivery_progress": progress,
        "sway_damping": -(tilt**2 + float(np.dot(accel[:2], accel[:2])) + max(0.0, tilt - math.radians(shaping.get("max_tilt_deg", 18))) ** 2),
        "touchdown_precision": -abs(float(vel[2])) if agl < 1.0 else 0.0,
        "battery_reserve": -reserve_penalty,
        "motor_thermal": -max(0.0, motor_temp - 90.0),
        "standoff_accuracy": math.exp(-abs(dist - shaping.get("standoff_m", 6.0)) / 1.5),
        "camera_yaw_lock": math.cos(yaw - goal_yaw),
        "gimbal_smoothness": -(omega**2 + jerk**2),
        "structure_buffer": -(shortfall**2),
        "compute_thermal": -max(0.0, compute_temp - float(state.get("compute_throttle_temp_c", 82.0))),
        "clearance_shaping": min(clearance / safe_distance, 1.0),
        "collision_barrier": -1.0 / (clearance + 0.1) - 45.0 * crash_term_val,
        "replan_smoothness": -(jerk**2 + 0.3 * omega**2),
        "compute_latency_guard": -speed * latency / 1000.0,
        "incident_survival": 1.0 - values["crashed"] + 20.0 * float(survived_incident),
        "upright_recovery": math.cos(tilt) - 0.2 * omega,
        "safe_altitude_floor": -max(0.0, shaping.get("min_agl_m", 2.0) - agl) - abs(float(vel[2])),
        "thermal_fault_limit": -max(0.0, motor_temp - thermal_limit),
        "voltage_sag_guard": -max(0.0, cutoff_v + 0.5 - terminal_v) - reserve_penalty,
        "range_progress": progress,
        "wh_per_km": -power * float(state.get("control_dt_s", 1 / 30)) / max(progress, 0.05) / 3.6,
        "c_rate_sag": -(float(battery.get("c_rate", 0.0)) ** 2 + sag) - reserve_penalty,
        "multi_node_thermal": -sum(max(0.0, temp - limit) for temp, limit in (
            (motor_temp, thermal_limit), (battery_temp, min(55.0, thermal_limit)), (compute_temp, thermal_limit),
        )),
        "cruise_smoothness": -(jerk**2 + 0.2 * abs(float(state.get("action_accel", 0.0)))),
        # Multi-domain profiles: marine, humanoid, autonomous vehicle
        "subsea_progress": progress + 1.5 * float(goal_reached) + 4.0 * float(task_done),
        "depth_envelope": -(max(0.0, min_depth_m - depth_m) + max(0.0, depth_m - max_depth_m)),
        "seabed_clearance": -max(0.0, min_seabed_clearance_m - seabed_alt_m) ** 2 - min(2.0, float(state.get("contact_impulse_n_s", 0.0))),
        "current_stability": -(tilt**2 + 0.25 * omega**2 + 0.25 * max(0.0, speed - target_speed) ** 2),
        "energy_efficiency": -power / max(20.0, float(state.get("hover_power_w", 120.0))) - reserve_penalty,
        "walk_progress": progress,
        "upright_balance": math.cos(tilt) - 0.5 * (tilt**2 + 0.2 * omega**2) - max(0.0, tilt - math.radians(shaping.get("max_tilt_deg", 18.0))) ** 2,
        "pedestrian_clearance": min(clearance / safe_distance, 1.0) - (0.35 if (on_road and not on_sidewalk) else 0.0) - 0.5 * (shortfall**2),
        "gait_smoothness": -(jerk**2 + 0.2 * omega**2),
        "route_progress": progress,
        "lane_adherence": math.exp(-road_offset_m / max(0.25, max_lane_offset_m)) if on_road else -0.5 * min(4.0, road_offset_m + 1.0),
        "urban_clearance": min(clearance / safe_distance, 1.0) - (shortfall**2) - (0.6 if on_sidewalk else 0.0),
        "speed_compliance": -max(0.0, speed - target_speed) - 0.25 * abs(speed - target_speed),
        "steering_smoothness": -(jerk**2 + 0.2 * abs(float(state.get("action_accel", 0.0))) + 0.1 * omega**2),
    }

    components: Dict[str, float] = {}
    for c in profile.components:
        if not include_terminals and c.id == "crash_barrier":
            continue
        if not enabled[c.id]:
            val = 0.0
        elif c.id == "crash_barrier":
            val = weights[c.id] * raw[c.id]
        elif c.id == "collision_barrier":
            if include_terminals and crashed_flag:
                val = case_weight * weights[c.id] * (-1.0 / (clearance + 0.1)) + weights[c.id] * (-45.0)
            else:
                val = case_weight * weights[c.id] * raw[c.id]
        else:
            val = case_weight * weights[c.id] * raw[c.id]
        if crashed_flag and val > 0.0:
            # Never allow survival/hold/progress bonuses to offset a crash penalty
            val = 0.0
        components[c.id] = val

    if include_terminals:
        if crashed_flag:
            if "crash_barrier" in components:
                components["crash_barrier"] = min(components["crash_barrier"], safety_penalty, effective_crash_penalty)
            elif "collision_barrier" in components:
                components["collision_barrier"] = min(components["collision_barrier"], safety_penalty, effective_crash_penalty)
            else:
                components["crash"] = min(safety_penalty, effective_crash_penalty)
        elif "crash_barrier" not in components and "collision_barrier" not in components:
            components["crash"] = safety_penalty
        components["oob"] = bounds_penalty
        if reward_cfg.custom_expression:
            components["custom"] = min(0.0, custom_term) if crashed_flag else custom_term

    components = {name: term if math.isfinite(term) else 0.0 for name, term in components.items()}
    total = float(sum(components.values()))
    if include_terminals and crashed_flag:
        total = min(total, effective_crash_penalty)
    return total, {name: round(term, 4) for name, term in components.items()}


def compute_reward_with_objectives(
    reward_cfg: RewardConfig,
    prev_dist_goal: float,
    state_dict: Dict[str, Any],
    events: list[Dict[str, Any]] | None = None,
    bounds_m: list[float] | None = None,
    robot_category: str = "quadrotor_x",
) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    """Compute weighted structured reward (single or multi-goal) + per-objective totals."""
    dist_goal = float(state_dict.get("dist_goal_m", 0.0))
    progress = float(prev_dist_goal - dist_goal)
    progress = max(-3.0, min(3.0, progress))

    min_lidar = float(state_dict.get("min_lidar_m", 25.0))
    vel = state_dict.get("velocity", [0.0, 0.0, 0.0])
    speed = float(np.linalg.norm(np.asarray(vel, dtype=np.float64)))
    tilt_rad = _quat_tilt_rad(state_dict.get("quaternion", [1.0, 0.0, 0.0, 0.0]))
    power_w = float(state_dict.get("power_w", 0.0))
    jerk = float(state_dict.get("jerk", 0.0))
    action_accel = float(state_dict.get("action_accel", 0.0))
    crashed = 1.0 if state_dict.get("crashed", False) else 0.0
    crashed_flag = crashed > 0.5
    in_water = 1.0 if state_dict.get("in_water", False) else 0.0
    incident_dist = float(state_dict.get("min_incident_dist_m", 999.0))

    ev_list = events if events is not None else state_dict.get("events", [])
    goal_reached = any(e.get("kind") == "waypoint_reached" for e in ev_list if isinstance(e, dict))
    task_done = any(e.get("kind") == "task_completed" for e in ev_list if isinstance(e, dict))
    reached = next((e for e in ev_list if isinstance(e, dict) and e.get("kind") in
                    ("waypoint_reached", "route_node_reached") and "distance_to_reached_m" in e), None)
    if reached:
        progress = max(-3.0, min(3.0, prev_dist_goal - float(reached["distance_to_reached_m"])))
    elif state_dict.get("mission_has_goal") is False:
        progress = 0.0
    survived_inc = any(e.get("kind") == "incident_cleared" for e in ev_list if isinstance(e, dict))

    # Strict crash penalty: always <= -35.0 across both legacy and tailored/multi-goal paths
    effective_crash_penalty = min(float(reward_cfg.crash_penalty), -35.0)
    r_crash = effective_crash_penalty if crashed_flag else 0.0
    if in_water > 0.5 and robot_category not in ("auv_underwater", "usv_surface", "custom"):
        r_crash += 0.5 * reward_cfg.out_of_bounds_penalty
    if robot_category == "auv_underwater":
        rating_fraction = float((state_dict.get("domain_context") or {}).get("depth_rating_fraction") or 0.0)
        r_crash -= 2.0 * min(1.0, max(0.0, (rating_fraction - 0.90) / 0.10)) ** 2

    r_oob = 0.0
    if bounds_m and len(bounds_m) >= 3:
        pos = state_dict.get("position", [0.0, 0.0, 0.0])
        hx = float(bounds_m[0]) * 0.5 - 3.0
        hy = float(bounds_m[1]) * 0.5 - 3.0
        if abs(float(pos[0])) >= hx or abs(float(pos[1])) >= hy:
            r_oob = reward_cfg.out_of_bounds_penalty * 0.05

    values = {
        "dist_goal": dist_goal, "progress": progress, "min_lidar": min_lidar,
        "speed": speed, "tilt_rad": tilt_rad, "power_w": power_w, "jerk": jerk,
        "crashed": crashed, "in_water": in_water, "incident_dist": incident_dist,
    }
    r_custom = 0.0
    if reward_cfg.custom_expression and reward_cfg.custom_expression.strip():
        try:
            r_custom = safe_eval_reward(reward_cfg.custom_expression, values)
        except Exception:
            r_custom = 0.0
    if crashed_flag and r_custom > 0.0:
        r_custom = 0.0

    preset = str(getattr(reward_cfg, "preset_name", "balanced_flight") or "balanced_flight").lower().strip()
    active_cases = _resolve_active_cases(reward_cfg, preset)
    domains = {
        "marine_bathymetry_nav": {"auv_underwater", "usv_surface"},
        "humanoid_urban_locomotion": {"humanoid", "quadruped"},
        "av_urban_driving": {"ugv_rover"},
    }
    active_cases = [case for case in active_cases if case not in domains or robot_category in domains[case]]
    case_weights = getattr(reward_cfg, "case_weights", None) or {}

    if len(active_cases) == 1:
        cid = active_cases[0]
        w_case = _clamp_case_weight(case_weights, cid)
        total, comps = _tailored_reward(
            cid,
            reward_cfg,
            state_dict,
            values,
            goal_reached=goal_reached,
            task_done=task_done,
            survived_incident=survived_inc,
            safety_penalty=r_crash,
            bounds_penalty=r_oob,
            custom_term=r_custom,
            case_weight=w_case,
            include_terminals=True,
            effective_crash_penalty=effective_crash_penalty,
        )
        obj_sum = sum(
            v for k, v in comps.items() if k not in ("crash", "oob", "custom", "crash_barrier")
        )
        return float(total), comps, {cid: round(float(obj_sum), 4)}

    if len(active_cases) > 1:
        merged_components: Dict[str, float] = {}
        objective_totals: Dict[str, float] = {}
        total_sum = 0.0
        for cid in active_cases:
            w_i = _clamp_case_weight(case_weights, cid)
            obj_total, obj_comps = _tailored_reward(
                cid,
                reward_cfg,
                state_dict,
                values,
                goal_reached=goal_reached,
                task_done=task_done,
                survived_incident=survived_inc,
                safety_penalty=0.0,
                bounds_penalty=0.0,
                custom_term=0.0,
                case_weight=w_i,
                include_terminals=False,
                effective_crash_penalty=effective_crash_penalty,
            )
            for comp_name, comp_val in obj_comps.items():
                merged_components[f"{cid}:{comp_name}"] = round(float(comp_val), 4)
            objective_totals[cid] = round(float(obj_total), 4)
            total_sum += float(obj_total)

        # Shared terminal crash and OOB penalties applied ONCE
        merged_components["crash"] = round(float(r_crash), 4)
        merged_components["oob"] = round(float(r_oob), 4)
        total_sum += float(r_crash) + float(r_oob)
        if reward_cfg.custom_expression and reward_cfg.custom_expression.strip():
            merged_components["custom"] = round(float(r_custom), 4)
            total_sum += float(r_custom)
        if crashed_flag:
            total_sum = min(total_sum, effective_crash_penalty)
        if not math.isfinite(total_sum):
            total_sum = effective_crash_penalty if crashed_flag else 0.0
        return float(total_sum), merged_components, objective_totals

    # Legacy reward path
    r_progress = reward_cfg.goal_progress_weight * progress
    r_goal = (reward_cfg.goal_reached_bonus if goal_reached else 0.0) + (
        0.5 * reward_cfg.goal_reached_bonus if task_done else 0.0
    )

    r_survival = 0.0
    r_recovery = 0.0

    if preset == "obstacle_avoidance":
        clearance_margin = 3.5
        if min_lidar < clearance_margin:
            pen_frac = (clearance_margin - max(0.0, min_lidar)) / clearance_margin
            r_obs = -reward_cfg.obstacle_clearance_weight * (pen_frac + 0.5 * pen_frac * pen_frac)
        else:
            r_obs = 0.06 * reward_cfg.obstacle_clearance_weight * min(
                1.0, (min_lidar - clearance_margin) / 5.0 + 0.3
            )
        r_survival = 0.08 if not crashed_flag else 0.0
        r_stab = -reward_cfg.stability_weight * (tilt_rad * tilt_rad)
    elif preset == "flight_control":
        ang_vel = state_dict.get("angular_velocity", [0.0, 0.0, 0.0])
        ang_speed = float(np.linalg.norm(np.asarray(ang_vel, dtype=np.float64)))
        clearance_margin = 4.0
        if min_lidar < clearance_margin:
            r_obs = -reward_cfg.obstacle_clearance_weight * ((clearance_margin - min_lidar) / clearance_margin)
        else:
            r_obs = 0.05 * reward_cfg.obstacle_clearance_weight
        r_hover = (
            0.16 * math.exp(-0.22 * dist_goal) + 0.10 * math.exp(-0.45 * speed)
            if not crashed_flag
            else 0.0
        )
        r_stab = -reward_cfg.stability_weight * (
            tilt_rad * tilt_rad + 0.12 * ang_speed * ang_speed
        ) + (0.10 * math.exp(-4.0 * tilt_rad * tilt_rad) if not crashed_flag else 0.0)
        r_survival = (0.08 if not crashed_flag else 0.0) + r_hover
    elif preset == "incident_recovery":
        clearance_margin = 4.0
        if min_lidar < clearance_margin:
            r_obs = -reward_cfg.obstacle_clearance_weight * ((clearance_margin - min_lidar) / clearance_margin)
        else:
            r_obs = 0.05 * reward_cfg.obstacle_clearance_weight
        wind_vec = state_dict.get("wind_mps", [0.0, 0.0, 0.0])
        wind_speed = float(np.linalg.norm(np.asarray(wind_vec, dtype=np.float64)))
        failed_motors = state_dict.get("failed_motors", []) or []
        gps_jammed = bool(state_dict.get("gps_jammed", False))
        has_active_disturbance = (
            len(failed_motors) > 0
            or gps_jammed
            or wind_speed > 4.5
            or incident_dist < 10.0
        )
        if not crashed_flag:
            r_survival = 0.40 if has_active_disturbance else 0.12
            r_recovery = 0.22 * math.exp(-3.5 * tilt_rad * tilt_rad)
        r_stab = -reward_cfg.stability_weight * (tilt_rad * tilt_rad) + r_recovery
    else:
        clearance_margin = 4.0
        if min_lidar < clearance_margin:
            r_obs = -reward_cfg.obstacle_clearance_weight * ((clearance_margin - min_lidar) / clearance_margin)
        else:
            r_obs = 0.05 * reward_cfg.obstacle_clearance_weight
        r_stab = -reward_cfg.stability_weight * (tilt_rad * tilt_rad)

    r_energy = -reward_cfg.energy_weight * (power_w / 250.0)
    r_jerk = -reward_cfg.jerk_weight * (jerk + 0.25 * action_accel)
    r_inc = reward_cfg.incident_survival_bonus if survived_inc else 0.0

    if crashed_flag:
        r_progress = min(0.0, r_progress)
        r_goal = 0.0
        r_obs = min(0.0, r_obs)
        r_stab = min(0.0, r_stab)
        r_survival = 0.0
        r_recovery = 0.0
        r_inc = 0.0

    total = r_progress + r_goal + r_obs + r_stab + r_survival + r_energy + r_jerk + r_crash + r_oob + r_inc + r_custom
    if crashed_flag:
        total = min(total, effective_crash_penalty)
    if not math.isfinite(total):
        total = effective_crash_penalty if crashed_flag else 0.0

    breakdown = {
        "progress": round(r_progress, 4),
        "goal_bonus": round(r_goal, 4),
        "clearance": round(r_obs, 4),
        "stability": round(r_stab, 4),
        "survival": round(r_survival, 4),
        "recovery": round(r_recovery, 4),
        "energy": round(r_energy, 4),
        "jerk": round(r_jerk, 4),
        "crash": round(r_crash, 4),
        "oob": round(r_oob, 4),
        "incident": round(r_inc, 4),
        "custom": round(r_custom, 4),
    }
    legacy_obj = r_progress + r_goal + r_obs + r_stab + r_survival + r_energy + r_jerk + r_inc
    return float(total), breakdown, {preset: round(float(legacy_obj), 4)}


def compute_reward(
    reward_cfg: RewardConfig,
    prev_dist_goal: float,
    state_dict: Dict[str, Any],
    events: list[Dict[str, Any]] | None = None,
    bounds_m: list[float] | None = None,
    robot_category: str = "quadrotor_x",
) -> Tuple[float, Dict[str, float]]:
    """Compute weighted structured reward + optional AST-safe custom term."""
    total, breakdown, _ = compute_reward_with_objectives(
        reward_cfg,
        prev_dist_goal=prev_dist_goal,
        state_dict=state_dict,
        events=events,
        bounds_m=bounds_m,
        robot_category=robot_category,
    )
    return total, breakdown
