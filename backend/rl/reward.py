"""Structured RL reward calculator with AST-safe custom math expression evaluator."""

from __future__ import annotations

import ast
import math
from typing import Any, Callable, Dict, Tuple

import numpy as np

from backend.schemas.models import RewardConfig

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


def compute_reward(
    reward_cfg: RewardConfig,
    prev_dist_goal: float,
    state_dict: Dict[str, Any],
    events: list[Dict[str, Any]] | None = None,
    bounds_m: list[float] | None = None,
    robot_category: str = "quadrotor_x",
) -> Tuple[float, Dict[str, float]]:
    """Compute weighted structured reward + optional AST-safe custom term."""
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
    in_water = 1.0 if state_dict.get("in_water", False) else 0.0
    incident_dist = float(state_dict.get("min_incident_dist_m", 999.0))

    ev_list = events if events is not None else state_dict.get("events", [])
    goal_reached = any(e.get("kind") == "waypoint_reached" for e in ev_list if isinstance(e, dict))
    task_done = any(e.get("kind") == "task_completed" for e in ev_list if isinstance(e, dict))
    survived_inc = any(e.get("kind") == "incident_cleared" for e in ev_list if isinstance(e, dict))

    # Progress reward
    r_progress = reward_cfg.goal_progress_weight * progress
    r_goal = (reward_cfg.goal_reached_bonus if goal_reached else 0.0) + (
        0.5 * reward_cfg.goal_reached_bonus if task_done else 0.0
    )

    preset = str(getattr(reward_cfg, "preset_name", "balanced_flight") or "balanced_flight").lower().strip()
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
        r_survival = 0.08 if crashed < 0.5 else 0.0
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
            if crashed < 0.5
            else 0.0
        )
        r_stab = -reward_cfg.stability_weight * (
            tilt_rad * tilt_rad + 0.12 * ang_speed * ang_speed
        ) + (0.10 * math.exp(-4.0 * tilt_rad * tilt_rad) if crashed < 0.5 else 0.0)
        r_survival = (0.08 if crashed < 0.5 else 0.0) + r_hover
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
        if crashed < 0.5:
            r_survival = 0.40 if has_active_disturbance else 0.12
            r_recovery = 0.22 * math.exp(-3.5 * tilt_rad * tilt_rad)
        r_stab = -reward_cfg.stability_weight * (tilt_rad * tilt_rad) + r_recovery
    else:
        # Default / balanced_flight / waypoint_nav
        clearance_margin = 4.0
        if min_lidar < clearance_margin:
            r_obs = -reward_cfg.obstacle_clearance_weight * ((clearance_margin - min_lidar) / clearance_margin)
        else:
            r_obs = 0.05 * reward_cfg.obstacle_clearance_weight
        r_stab = -reward_cfg.stability_weight * (tilt_rad * tilt_rad)

    # Energy efficiency (scaled down so typical 100-500W doesn't swamp reward)
    r_energy = -reward_cfg.energy_weight * (power_w / 250.0)
    # Control smoothness (1st-order jerk + optional 2nd-order action acceleration)
    r_jerk = -reward_cfg.jerk_weight * (jerk + 0.25 * action_accel)

    # Terminal/safety penalties
    r_crash = reward_cfg.crash_penalty if crashed > 0.5 else 0.0
    if in_water > 0.5 and robot_category not in ("auv_underwater", "custom"):
        r_crash += 0.5 * reward_cfg.out_of_bounds_penalty

    r_oob = 0.0
    if bounds_m and len(bounds_m) >= 3:
        pos = state_dict.get("position", [0.0, 0.0, 0.0])
        hx = float(bounds_m[0]) * 0.5 - 3.0
        hy = float(bounds_m[1]) * 0.5 - 3.0
        if abs(float(pos[0])) >= hx or abs(float(pos[1])) >= hy:
            r_oob = reward_cfg.out_of_bounds_penalty * 0.05

    r_inc = reward_cfg.incident_survival_bonus if survived_inc else 0.0

    r_custom = 0.0
    if reward_cfg.custom_expression and reward_cfg.custom_expression.strip():
        try:
            r_custom = safe_eval_reward(
                reward_cfg.custom_expression,
                {
                    "dist_goal": dist_goal,
                    "progress": progress,
                    "min_lidar": min_lidar,
                    "speed": speed,
                    "tilt_rad": tilt_rad,
                    "power_w": power_w,
                    "jerk": jerk,
                    "crashed": crashed,
                    "in_water": in_water,
                    "incident_dist": incident_dist,
                },
            )
        except Exception:
            r_custom = 0.0

    total = r_progress + r_goal + r_obs + r_stab + r_survival + r_energy + r_jerk + r_crash + r_oob + r_inc + r_custom
    if not math.isfinite(total):
        total = 0.0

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
    return float(total), breakdown
