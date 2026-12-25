"""Deterministic System Identification (SysID) & Sim2Real Gap Audit."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.engine import PhysicsEngine
from backend.rl.domain_rand import DomainRandomizer
from backend.schemas.models import EnvironmentSpec, RobotSpec


def _to_vec(val: Any, dim: int, default: Sequence[float] | None = None) -> Optional[np.ndarray]:
    if val is None:
        return None
    try:
        arr = np.asarray(val, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    out = np.array(default if default is not None else [0.0] * dim, dtype=np.float64)
    n = min(dim, arr.size)
    out[:n] = arr[:n]
    return out


def _pick_vec(mapping: Dict[str, Any], keys: Sequence[str], dim: int) -> Optional[np.ndarray]:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            v = _to_vec(mapping[k], dim)
            if v is not None:
                return v
    return None


def _pick_scalar_vec(mapping: Dict[str, Any], key_groups: Sequence[Sequence[str]]) -> Optional[np.ndarray]:
    out: List[float] = []
    for candidates in key_groups:
        found: Optional[float] = None
        for k in candidates:
            if k in mapping and mapping[k] is not None:
                try:
                    fv = float(mapping[k])
                    if math.isfinite(fv):
                        found = fv
                        break
                except (TypeError, ValueError):
                    pass
        if found is None:
            return None
        out.append(found)
    return np.array(out, dtype=np.float64)


def _infer_action(row: Dict[str, Any], action_dim: int) -> Optional[np.ndarray]:
    vec = _pick_vec(row, ("action", "actions", "cmd", "u", "control"), action_dim)
    if vec is not None:
        return np.clip(vec, -1.0, 1.0)
    # Tabular DroneLab / BYOD named action columns
    named = _pick_scalar_vec(
        row,
        (
            ("throttle", "throttle_cmd", "thrust_cmd", "u0", "a0", "action_0", "motor_0"),
            ("roll", "roll_cmd", "roll_rate", "u1", "a1", "action_1", "motor_1"),
            ("pitch", "pitch_cmd", "pitch_rate", "u2", "a2", "action_2", "motor_2"),
            ("yaw", "yaw_cmd", "yaw_rate", "u3", "a3", "action_3", "motor_3"),
        )[: max(1, min(4, action_dim))],
    )
    if named is not None:
        out = np.zeros(action_dim, dtype=np.float64)
        n = min(action_dim, named.size)
        out[:n] = np.clip(named[:n], -1.0, 1.0)
        return out
    # Generic action_*/u_* numeric prefix fallback
    u_keys = sorted(k for k in row.keys() if k.startswith(("action_", "act_", "u_", "motor_cmd_")))
    if u_keys:
        vals: List[float] = []
        for k in u_keys[:action_dim]:
            try:
                vals.append(float(row[k]))
            except (TypeError, ValueError):
                return None
        if vals and all(math.isfinite(v) for v in vals):
            out = np.zeros(action_dim, dtype=np.float64)
            out[: len(vals)] = np.clip(vals, -1.0, 1.0)
            return out
    return None


def _extract_state_fields(row: Dict[str, Any], obs_fallback: Any = None) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray, Optional[np.ndarray], Optional[float]]:
    src = row.get("state") if isinstance(row.get("state"), dict) else row
    pos = _pick_vec(src, ("position", "pos", "p"), 3)
    if pos is None:
        pos = _pick_scalar_vec(
            src,
            (
                ("x", "x_m", "pos_x", "px"),
                ("y", "y_m", "pos_y", "py"),
                ("z", "z_m", "alt", "alt_m", "pos_z", "pz"),
            ),
        )
    vel = _pick_vec(src, ("velocity", "vel", "v"), 3)
    if vel is None:
        vel = _pick_scalar_vec(
            src,
            (
                ("vx", "vx_mps", "vel_x"),
                ("vy", "vy_mps", "vel_y"),
                ("vz", "vz_mps", "vel_z"),
            ),
        )
    if vel is None and obs_fallback is not None:
        obs_arr = _to_vec(obs_fallback, 18)
        if obs_arr is not None and obs_arr.size >= 6:
            vel = obs_arr[3:6] * 15.0

    quat = _pick_vec(src, ("quaternion", "quat", "q"), 4)
    if quat is None:
        quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        n = float(np.linalg.norm(quat))
        quat = (quat / n) if n > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    omega = _pick_vec(src, ("angular_velocity", "omega", "gyro", "gyro_rads"), 3)
    if omega is None:
        omega = _pick_scalar_vec(
            src,
            (
                ("wx", "wx_rads", "p", "gx"),
                ("wy", "wy_rads", "q", "gy"),
                ("wz", "wz_rads", "r", "gz"),
            ),
        )
    if omega is None:
        omega = np.zeros(3, dtype=np.float64)

    rpms = None
    if src.get("motor_rpms") is not None:
        try:
            r_arr = np.asarray(src["motor_rpms"], dtype=np.float64).ravel()
            if r_arr.size > 0 and np.all(np.isfinite(r_arr)):
                rpms = r_arr
        except (TypeError, ValueError):
            rpms = None

    t_val: Optional[float] = None
    for tk in ("t", "time", "time_s", "timestamp"):
        if tk in src and src[tk] is not None:
            try:
                fv = float(src[tk])
                if math.isfinite(fv):
                    t_val = fv
                    break
            except (TypeError, ValueError):
                pass
    return pos, vel, quat, omega, rpms, t_val


def _parse_transitions(
    rows: List[Dict[str, Any]],
    action_dim: int,
    default_spawn: Sequence[float],
) -> Tuple[List[Dict[str, Any]], float]:
    """Parse DroneLab or arbitrary BYOD rows into clean 1-step trajectory transitions."""
    if not rows:
        return [], FIXED_CONTROL_DT

    parsed_rows: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        obs = row.get("obs", row.get("observation", row.get("observation.state")))
        pos, vel, quat, omega, rpms, t_val = _extract_state_fields(row, obs_fallback=obs)
        act = _infer_action(row, action_dim)
        if act is None:
            continue
        dt_val: Optional[float] = None
        for dtk in ("dt", "dt_s", "step_dt"):
            if row.get(dtk) is not None:
                try:
                    fv = float(row[dtk])
                    if math.isfinite(fv) and 0.002 <= fv <= 0.25:
                        dt_val = fv
                        break
                except (TypeError, ValueError):
                    pass

        next_state_dict = row.get("next_state") if isinstance(row.get("next_state"), dict) else None
        next_obs = row.get("next_obs", row.get("next_observation"))
        next_vel: Optional[np.ndarray] = None
        next_pos: Optional[np.ndarray] = None
        if next_state_dict is not None:
            next_pos, next_vel, _, _, _, nt_val = _extract_state_fields(next_state_dict, obs_fallback=next_obs)
            if dt_val is None and t_val is not None and nt_val is not None and 0.002 <= (nt_val - t_val) <= 0.25:
                dt_val = nt_val - t_val
        else:
            next_vel = _pick_vec(row, ("next_vel", "next_velocity", "v_next"), 3)
            if next_vel is None:
                next_vel = _pick_scalar_vec(row, (("next_vx",), ("next_vy",), ("next_vz",)))
            if next_vel is None and next_obs is not None:
                no_arr = _to_vec(next_obs, 18)
                if no_arr is not None and no_arr.size >= 6:
                    next_vel = no_arr[3:6] * 15.0
            next_pos = _pick_vec(row, ("next_pos", "next_position", "p_next"), 3)

        ep_id = row.get("episode", row.get("episode_id", row.get("ep", 0)))
        done = bool(row.get("done", row.get("crashed", False)))
        wind = _pick_vec(row.get("state") if isinstance(row.get("state"), dict) else row, ("wind_mps", "wind"), 3)
        parsed_rows.append(
            {
                "idx": idx,
                "ep": ep_id,
                "done": done,
                "pos": pos,
                "vel": vel,
                "quat": quat,
                "omega": omega,
                "rpms": rpms,
                "t": t_val,
                "dt": dt_val,
                "act": act,
                "next_vel": next_vel,
                "next_pos": next_pos,
                "wind": wind,
            }
        )

    if len(parsed_rows) < 2:
        return [], FIXED_CONTROL_DT

    # Fill missing dt from timestamp differences
    dts: List[float] = [float(r["dt"]) for r in parsed_rows if r["dt"] is not None]
    if not dts:
        for i in range(len(parsed_rows) - 1):
            a, b = parsed_rows[i], parsed_rows[i + 1]
            if a["ep"] == b["ep"] and a["t"] is not None and b["t"] is not None:
                d = float(b["t"]) - float(a["t"])
                if 0.002 <= d <= 0.25:
                    a["dt"] = d
                    dts.append(d)
    mean_dt = float(np.median(dts)) if dts else FIXED_CONTROL_DT
    mean_dt = float(np.clip(mean_dt, 0.005, 0.2))

    # Fill missing velocity from finite differences of position
    for i in range(len(parsed_rows) - 1):
        a, b = parsed_rows[i], parsed_rows[i + 1]
        if a["vel"] is None and a["pos"] is not None and b["pos"] is not None and a["ep"] == b["ep"] and not a["done"]:
            dt_i = float(a["dt"]) if a["dt"] is not None else mean_dt
            a["vel"] = (b["pos"] - a["pos"]) / max(1e-3, dt_i)

    # Build contiguous action sequences per episode for exact integer delay lookback
    ep_starts: List[int] = [0] * len(parsed_rows)
    for i in range(1, len(parsed_rows)):
        if parsed_rows[i]["ep"] == parsed_rows[i - 1]["ep"] and not parsed_rows[i - 1]["done"]:
            ep_starts[i] = ep_starts[i - 1]
        else:
            ep_starts[i] = i

    all_actions = [r["act"] for r in parsed_rows]
    all_rpms = [r["rpms"] for r in parsed_rows]
    spawn_arr = np.array(
        [
            float(default_spawn[0]) if len(default_spawn) > 0 else 0.0,
            float(default_spawn[1]) if len(default_spawn) > 1 else 0.0,
            float(default_spawn[2]) if len(default_spawn) > 2 else 2.5,
        ],
        dtype=np.float64,
    )

    transitions: List[Dict[str, Any]] = []
    for i, r in enumerate(parsed_rows):
        nxt_v = r["next_vel"]
        dt_i = float(r["dt"]) if r["dt"] is not None else mean_dt
        if nxt_v is None and i + 1 < len(parsed_rows):
            b = parsed_rows[i + 1]
            if b["ep"] == r["ep"] and not r["done"] and b["vel"] is not None:
                nxt_v = b["vel"]
        if nxt_v is None and r["pos"] is not None and r["next_pos"] is not None:
            nxt_v = (r["next_pos"] - r["pos"]) / max(1e-3, dt_i)
        if r["vel"] is None or nxt_v is None or r["done"]:
            continue
        pos = r["pos"] if r["pos"] is not None else spawn_arr.copy()
        ep_start = ep_starts[i]
        # Store action history window up to 6 steps back for fast delay evaluation
        hist_actions = [all_actions[max(ep_start, i - k)] for k in range(7)]
        prev_rpm = all_rpms[i]
        transitions.append(
            {
                "pos": pos,
                "vel": r["vel"],
                "quat": r["quat"],
                "omega": r["omega"],
                "rpms": prev_rpm,
                "wind": r["wind"],
                "dt": dt_i,
                "hist_actions": hist_actions,
                "target_next_vel": nxt_v,
                "is_ep_start": (i == ep_start),
                "has_history_depth": i - ep_start,
            }
        )

    # Deterministically subsample if very large so SysID stays fast
    max_samples = 160
    if len(transitions) > max_samples:
        idxs = np.linspace(0, len(transitions) - 1, max_samples, dtype=int)
        transitions = [transitions[int(j)] for j in idxs]
    return transitions, mean_dt


def _patch_robot(
    robot: RobotSpec,
    drag_scale: float,
    thrust_scale: float,
    motor_tau_scale: float,
) -> RobotSpec:
    patched = robot.model_copy(deep=True)
    patched.drag_coeffs = [max(0.0, float(c) * drag_scale) for c in robot.drag_coeffs[:3]]
    for act in patched.actuators:
        if act.type in ("rotor", "thruster"):
            act.thrust_coeff_kt = max(1e-9, float(act.thrust_coeff_kt) * thrust_scale)
            act.torque_coeff_kq = max(1e-10, float(act.torque_coeff_kq) * thrust_scale)
        act.motor_time_constant_s = max(0.005, float(act.motor_time_constant_s) * motor_tau_scale)
        if act.motor_tau_down_s is not None:
            act.motor_tau_down_s = max(0.005, float(act.motor_tau_down_s) * motor_tau_scale)
    return patched


def _evaluate_params(
    base_robot: RobotSpec,
    base_env: EnvironmentSpec,
    transitions: List[Dict[str, Any]],
    drag_scale: float,
    thrust_scale: float,
    motor_tau_scale: float,
    delay_steps: int,
) -> float:
    cand_robot = _patch_robot(base_robot, drag_scale, thrust_scale, motor_tau_scale)
    cand_env = base_env.model_copy(deep=True)
    cand_env.physics.turbulence_intensity = 0.0
    cand_env.physics.action_delay_ms = 0.0
    cand_env.physics.obs_delay_ms = 0.0
    cand_env.physics.use_noisy_obs = False

    eng = PhysicsEngine(cand_robot, cand_env)
    hover_cmds = eng.mixer._hover_cmd_vector()
    base_wind = np.array(cand_env.physics.wind_mps[:3], dtype=np.float64)
    physics_hz = int(np.clip(cand_env.physics.physics_hz, 60, 480))
    sq_err_sum = 0.0
    count = 0

    for tr in transitions:
        dt_i = float(tr["dt"])
        eng.pos = tr["pos"].copy()
        eng.vel = tr["vel"].copy()
        eng.quat = tr["quat"].copy()
        eng.omega = tr["omega"].copy()
        eng.battery_soc = 1.0
        eng.battery_voltage_v = float(cand_robot.battery.max_voltage_v)
        eng.failed_motors = []
        eng.crashed = False
        eng.mixer.reset()
        th = eng.terrain_height(float(eng.pos[0]), float(eng.pos[1]))
        eng.grounded = (cand_robot.category in ("ugv_rover", "quadruped", "humanoid")) and (
            float(eng.pos[2]) <= th + eng.body_half_height + 0.1
        )

        # Initialize motor speeds from recorded RPMs when available, else hover equilibrium
        rpms = tr["rpms"]
        if rpms is not None and len(rpms) >= len(cand_robot.actuators):
            for idx, act in enumerate(cand_robot.actuators):
                eng.motor_omegas[idx] = float(rpms[idx]) * (2.0 * math.pi / 60.0)
                w_max = max(1e-3, act.max_rpm * (2.0 * math.pi / 60.0))
                eng.actuator_outputs[idx] = float(np.clip(eng.motor_omegas[idx] / w_max, act.min_cmd, act.max_cmd))
        else:
            for idx, act in enumerate(cand_robot.actuators):
                if act.type == "rotor":
                    w_max = act.max_rpm * (2.0 * math.pi / 60.0)
                    eng.motor_omegas[idx] = float(hover_cmds[idx]) * w_max
                    eng.actuator_outputs[idx] = float(hover_cmds[idx])
                else:
                    eng.motor_omegas[idx] = 0.0
                    eng.actuator_outputs[idx] = 0.0

        k_idx = min(delay_steps, len(tr["hist_actions"]) - 1)
        act_delayed = tr["hist_actions"][k_idx]
        wind_use = tr["wind"] if tr["wind"] is not None else base_wind

        substeps = max(2, int(round(dt_i * physics_hz)))
        sub_dt = dt_i / float(substeps)
        for _ in range(substeps):
            cmds = eng.mixer.mix(act_delayed, eng.quat, eng.omega, sub_dt)
            eng.actuator_outputs = cmds
            eng._rk4_substep(sub_dt, wind_use, cmds)

        diff = eng.vel - tr["target_next_vel"]
        sq_err_sum += float(np.dot(diff, diff))
        count += 1

    if count == 0:
        return 0.0
    return float(math.sqrt(sq_err_sum / float(count)))


def _score_from_gap(err: float, scale: float) -> float:
    return round(float(np.clip(100.0 * math.exp(-abs(err) / max(1e-6, scale)), 0.0, 100.0)), 1)


def fit_sysid_from_transitions(
    robot: RobotSpec,
    env: EnvironmentSpec,
    rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Fit (drag_scale, thrust_scale, motor_tau_scale, action_delay_ms) to logged transitions.

    Minimizes 1-step physics velocity prediction RMSE via deterministic coordinate search
    and returns a structured Sim2Real Gap Audit.
    """
    eng_ref = PhysicsEngine(robot, env)
    action_dim = eng_ref.action_dim
    transitions, mean_dt = _parse_transitions(rows, action_dim=action_dim, default_spawn=env.spawn_position)
    dt_ms = mean_dt * 1000.0

    if len(transitions) < 2:
        default_dr = DomainRandomizer.sim2real_preset("standard").model_dump()
        return {
            "sim2real_score": 50.0,
            "baseline_rmse_vel": 0.0,
            "fitted_rmse_vel": 0.0,
            "improvement_pct": 0.0,
            "estimated_delay_ms": round(float(env.physics.action_delay_ms), 2),
            "fitted_params": {
                "drag_scale": 1.0,
                "thrust_scale": 1.0,
                "motor_tau_scale": 1.0,
                "action_delay_ms": round(float(env.physics.action_delay_ms), 2),
            },
            "recommended_robot_patch": {
                "drag_coeffs": [round(float(c), 5) for c in robot.drag_coeffs[:3]],
                "thrust_coeff_kt_scale": 1.0,
                "motor_tau_scale": 1.0,
                "action_delay_ms": round(float(env.physics.action_delay_ms), 2),
                "actuators": [],
            },
            "recommended_dr_config": default_dr,
            "gap_breakdown": {
                "aerodynamics": 50.0,
                "actuator_lag": 50.0,
                "latency": 50.0,
                "sensor_noise": 50.0,
                "control_authority": 50.0,
            },
            "sample_count": len(transitions),
        }

    baseline_rmse = _evaluate_params(robot, env, transitions, 1.0, 1.0, 1.0, delay_steps=0)

    best_drag = 1.0
    best_thrust = 1.0
    best_tau = 1.0
    best_delay_steps = 0
    best_rmse = baseline_rmse

    # Only probe delays up to what exists in episode history
    max_avail_delay = min(5, max(int(tr["has_history_depth"]) for tr in transitions))

    # Stage 1: Discrete integer transport delay sweep
    for k in range(0, max_avail_delay + 1):
        rmse = _evaluate_params(robot, env, transitions, best_drag, best_thrust, best_tau, delay_steps=k)
        if rmse + 1e-6 < best_rmse:
            best_rmse = rmse
            best_delay_steps = k

    # Stage 2: Deterministic multi-resolution coordinate search
    for cand in (0.4, 0.7, 1.0, 1.4, 2.0, 2.8, 3.6):
        rmse = _evaluate_params(robot, env, transitions, cand, best_thrust, best_tau, best_delay_steps)
        if rmse + 1e-6 < best_rmse:
            best_rmse = rmse
            best_drag = cand

    for cand in (0.7, 0.85, 1.0, 1.15, 1.35):
        rmse = _evaluate_params(robot, env, transitions, best_drag, cand, best_tau, best_delay_steps)
        if rmse + 1e-6 < best_rmse:
            best_rmse = rmse
            best_thrust = cand

    for cand in (0.5, 0.75, 1.0, 1.4, 2.0, 2.6):
        rmse = _evaluate_params(robot, env, transitions, best_drag, best_thrust, cand, best_delay_steps)
        if rmse + 1e-6 < best_rmse:
            best_rmse = rmse
            best_tau = cand

    # Refinement rounds
    for d_step, t_step, tau_step in ((0.35, 0.12, 0.30), (0.12, 0.05, 0.12)):
        for delta in (-d_step, d_step):
            cand = float(np.clip(best_drag + delta, 0.2, 4.0))
            rmse = _evaluate_params(robot, env, transitions, cand, best_thrust, best_tau, best_delay_steps)
            if rmse + 1e-6 < best_rmse:
                best_rmse = rmse
                best_drag = cand

        for delta in (-t_step, t_step):
            cand = float(np.clip(best_thrust + delta, 0.5, 1.6))
            rmse = _evaluate_params(robot, env, transitions, best_drag, cand, best_tau, best_delay_steps)
            if rmse + 1e-6 < best_rmse:
                best_rmse = rmse
                best_thrust = cand

        for delta in (-tau_step, tau_step):
            cand = float(np.clip(best_tau + delta, 0.3, 3.0))
            rmse = _evaluate_params(robot, env, transitions, best_drag, best_thrust, cand, best_delay_steps)
            if rmse + 1e-6 < best_rmse:
                best_rmse = rmse
                best_tau = cand

    # Re-check delay once physics parameters are fitted
    for k in range(0, max_avail_delay + 1):
        rmse = _evaluate_params(robot, env, transitions, best_drag, best_thrust, best_tau, delay_steps=k)
        if rmse + 1e-6 < best_rmse:
            best_rmse = rmse
            best_delay_steps = k

    est_delay_ms = round(float(best_delay_steps) * dt_ms, 2)
    improvement_pct = (
        round(max(0.0, (baseline_rmse - best_rmse) / baseline_rmse * 100.0), 2)
        if baseline_rmse > 1e-8
        else 0.0
    )

    patched_robot = _patch_robot(robot, best_drag, best_thrust, best_tau)
    recommended_robot_patch = {
        "drag_coeffs": [round(float(c), 5) for c in patched_robot.drag_coeffs[:3]],
        "thrust_coeff_kt_scale": round(best_thrust, 4),
        "motor_tau_scale": round(best_tau, 4),
        "action_delay_ms": est_delay_ms,
        "actuators": [
            {
                "id": act.id,
                "thrust_coeff_kt": round(float(act.thrust_coeff_kt), 9),
                "torque_coeff_kq": round(float(act.torque_coeff_kq), 10),
                "motor_time_constant_s": round(float(act.motor_time_constant_s), 5),
                "motor_tau_down_s": (
                    round(float(act.motor_tau_down_s), 5) if act.motor_tau_down_s is not None else None
                ),
            }
            for act in patched_robot.actuators
        ],
    }

    # Build targeted Sim2Real DomainRandomizationConfig centered on fitted deviations
    drag_margin = max(0.20, 0.25 * abs(best_drag - 1.0))
    thrust_margin = max(0.08, 0.25 * abs(best_thrust - 1.0))
    tau_margin = max(0.20, 0.25 * abs(best_tau - 1.0))
    dr_cfg = DomainRandomizer.sim2real_preset("standard")
    dr_cfg.drag_scale_range = [
        round(max(0.2, best_drag - drag_margin), 3),
        round(min(4.0, best_drag + drag_margin), 3),
    ]
    dr_cfg.motor_kt_scale_range = [
        round(max(0.4, best_thrust - thrust_margin), 3),
        round(min(1.8, best_thrust + thrust_margin), 3),
    ]
    dr_cfg.motor_tau_scale_range = [
        round(max(0.3, best_tau - tau_margin), 3),
        round(min(3.0, best_tau + tau_margin), 3),
    ]
    dr_cfg.action_delay_ms_range = [
        round(max(0.0, est_delay_ms - 10.0), 2),
        round(min(150.0, est_delay_ms + 15.0), 2),
    ]

    # Sim2Real Gap Breakdown (0 = huge gap, 100 = tight alignment)
    aero_score = _score_from_gap(math.log(max(1e-3, best_drag)), scale=0.8)
    lag_score = _score_from_gap(math.log(max(1e-3, best_tau)), scale=0.75)
    latency_score = _score_from_gap(est_delay_ms, scale=55.0)
    sensor_score = _score_from_gap(best_rmse, scale=0.8)
    authority_score = _score_from_gap(math.log(max(1e-3, best_thrust)), scale=0.35)
    sim2real_score = round(
        float(
            np.clip(
                0.25 * aero_score
                + 0.20 * lag_score
                + 0.20 * latency_score
                + 0.15 * sensor_score
                + 0.20 * authority_score,
                0.0,
                100.0,
            )
        ),
        1,
    )

    return {
        "sim2real_score": sim2real_score,
        "baseline_rmse_vel": round(baseline_rmse, 5),
        "fitted_rmse_vel": round(best_rmse, 5),
        "improvement_pct": improvement_pct,
        "estimated_delay_ms": est_delay_ms,
        "fitted_params": {
            "drag_scale": round(best_drag, 4),
            "thrust_scale": round(best_thrust, 4),
            "motor_tau_scale": round(best_tau, 4),
            "action_delay_ms": est_delay_ms,
        },
        "recommended_robot_patch": recommended_robot_patch,
        "recommended_dr_config": dr_cfg.model_dump(),
        "gap_breakdown": {
            "aerodynamics": aero_score,
            "actuator_lag": lag_score,
            "latency": latency_score,
            "sensor_noise": sensor_score,
            "control_authority": authority_score,
        },
        "sample_count": len(transitions),
    }


__all__ = ["fit_sysid_from_transitions"]
