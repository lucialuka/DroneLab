"""Automatic control allocation matrix solver and multi-mode flight/drive mixer."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from backend.physics.constants import G0, MIN_ROBOT_MASS_KG, RHO_STD
from backend.schemas.models import DerivedMetrics, RobotSpec


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Scalar-first quaternion [w, x, y, z] -> 3x3 rotation matrix (body -> world)."""
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_to_euler(q: np.ndarray) -> Tuple[float, float, float]:
    """Return (roll, pitch, yaw) in radians from scalar-first quaternion [w, x, y, z]."""
    w, x, y, z = q
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def actuator_max_force(act) -> float:
    """Compute representative peak force (N) or torque scale for an actuator."""
    omega_max = act.max_rpm * (2.0 * math.pi / 60.0)
    if act.type in ("rotor", "thruster"):
        return max(0.0, float(act.thrust_coeff_kt) * omega_max * omega_max)
    if act.type == "wheel":
        # Treat thrust_coeff_kt as wheel drive force coeff fallback or scale via max_current_a
        kt_force = float(act.thrust_coeff_kt) * omega_max * omega_max
        if kt_force > 0.5:
            return min(kt_force, 250.0)
        return max(10.0, float(act.max_current_a) * 1.8)
    if act.type in ("steering", "control_surface", "joint"):
        return max(1.0, float(act.max_current_a) * 0.6)
    return 1.0


def actuator_max_drag_torque(act) -> float:
    omega_max = act.max_rpm * (2.0 * math.pi / 60.0)
    if act.type in ("rotor", "thruster"):
        return max(0.0, float(act.torque_coeff_kq) * omega_max * omega_max)
    return 0.0


def compute_allocation_matrix(robot: RobotSpec, *, rotor_density_scale: float = 1.0) -> Tuple[np.ndarray, int]:
    """Build 6xN wrench allocation matrix B mapping normalized actuator commands to [Fx,Fy,Fz,Tx,Ty,Tz]."""
    n = len(robot.actuators)
    if n == 0:
        return np.zeros((6, 0), dtype=np.float64), 0

    com = np.array(robot.com_offset_m[:3], dtype=np.float64)
    B = np.zeros((6, n), dtype=np.float64)

    for i, act in enumerate(robot.actuators):
        pos = np.array(act.position[:3], dtype=np.float64) - com
        axis = np.array(act.axis[:3], dtype=np.float64)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-9:
            axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            axis = axis / norm

        f_max = actuator_max_force(act)
        q_max = actuator_max_drag_torque(act)

        if act.type == "rotor":
            f_max *= rotor_density_scale
            q_max *= rotor_density_scale
        if act.type in ("rotor", "thruster"):
            force_vec = f_max * axis
            torque_vec = np.cross(pos, force_vec) + act.drag_torque_sign * q_max * axis
            B[0:3, i] = force_vec
            B[3:6, i] = torque_vec
        elif act.type == "wheel":
            force_vec = f_max * axis
            torque_vec = np.cross(pos, force_vec)
            B[0:3, i] = force_vec
            B[3:6, i] = torque_vec
        elif act.type == "steering":
            # Steering primarily generates yaw torque authority around +Z
            B[3:6, i] = np.array([0.0, 0.0, max(1.0, robot.mass_kg * 0.8)])
        elif act.type == "control_surface":
            # Control surface generates pitch/roll/yaw moment around axis
            B[3:6, i] = f_max * axis
        elif act.type == "joint":
            # Leg / articulated joint generates force along axis + moment arm
            force_vec = f_max * axis
            B[0:3, i] = force_vec
            B[3:6, i] = np.cross(pos, force_vec) + 0.5 * f_max * axis

    # Compute numerical rank on a row-scaled copy so force (N) and torque (N*m) balance fairly
    scale = np.max(np.abs(B), axis=1, keepdims=True)
    scale[scale < 1e-6] = 1.0
    B_scaled = B / scale
    rank = int(np.linalg.matrix_rank(B_scaled, tol=1e-3))
    return B, rank


def compute_derived_metrics(robot: RobotSpec) -> DerivedMetrics:
    """Compute derived propulsion, authority, rank, and endurance metrics for a RobotSpec."""
    B, rank = compute_allocation_matrix(robot)
    n = len(robot.actuators)
    total_mass = max(MIN_ROBOT_MASS_KG, float(robot.mass_kg) + float(robot.payload_kg))
    weight_n = total_mass * G0

    rotor_thrust_z = 0.0
    total_thrust_mag = 0.0
    for i, act in enumerate(robot.actuators):
        if act.type in ("rotor", "thruster"):
            f_vec = B[0:3, i]
            total_thrust_mag += float(np.linalg.norm(f_vec))
            if f_vec[2] > 0.0:
                rotor_thrust_z += float(f_vec[2])
        elif act.type in ("wheel", "joint"):
            total_thrust_mag += float(np.linalg.norm(B[0:3, i]))

    if robot.category in ("ugv_rover", "quadruped", "humanoid"):
        max_total_thrust = total_thrust_mag
        hover_twr = total_thrust_mag / weight_n if weight_n > 0 else 0.0
    elif robot.category == "fixed_wing":
        max_total_thrust = max(total_thrust_mag, rotor_thrust_z)
        hover_twr = max_total_thrust / weight_n if weight_n > 0 else 0.0
    elif robot.category in ("auv_underwater", "usv_surface"):
        max_total_thrust = total_thrust_mag
        hover_twr = max(rotor_thrust_z, total_thrust_mag * 0.5) / weight_n if weight_n > 0 else 0.0
    else:
        max_total_thrust = rotor_thrust_z if rotor_thrust_z > 0 else total_thrust_mag
        hover_twr = max_total_thrust / weight_n if weight_n > 0 else 0.0

    # Estimate battery energy (Wh) with 80% usable capacity
    batt = robot.battery
    usable_wh = max(0.5, batt.nominal_voltage_v * (batt.capacity_mah / 1000.0) * 0.80)
    base_power_w = max(1.0, batt.avionics_power_w + batt.compute_power_w)

    # Estimate propulsion hover/cruise power using momentum theory + motor efficiency
    if robot.category in ("quadrotor_x", "quadrotor_plus", "hexarotor", "octorotor", "coaxial", "vtol_tiltrotor"):
        rotors = [a for a in robot.actuators if a.type == "rotor" and a.axis[2] > 0.3]
        if rotors:
            disk_area = sum(math.pi * (max(0.03, a.prop_diameter_m) * 0.5) ** 2 for a in rotors)
            rho = RHO_STD
            induced_p = (weight_n ** 1.5) / math.sqrt(max(1e-4, 2.0 * rho * disk_area))
            hover_power_w = induced_p / 0.58  # combined FM + motor + ESC efficiency
        else:
            hover_power_w = weight_n * 12.0
    elif robot.category == "fixed_wing":
        hover_power_w = weight_n * 4.5  # L/D cruise advantage
    elif robot.category in ("auv_underwater", "usv_surface"):
        hover_power_w = weight_n * 1.4
    elif robot.category in ("ugv_rover", "quadruped", "humanoid"):
        hover_power_w = weight_n * 0.9
    else:
        hover_power_w = weight_n * 8.0

    est_endurance_min = (usable_wh / max(1.0, base_power_w + hover_power_w)) * 60.0
    est_endurance_min = float(max(1.0, min(600.0, est_endurance_min)))

    return DerivedMetrics(
        num_control_inputs=n,
        max_total_thrust_n=round(max_total_thrust, 3),
        hover_twr=round(hover_twr, 3),
        est_endurance_min=round(est_endurance_min, 2),
        allocation_matrix=[[round(float(v), 5) for v in row] for row in B.tolist()],
        allocation_rank=rank,
    )


def _parse_profile_vec3(raw: object, default: Tuple[float, float, float], min_val: float = 0.0) -> np.ndarray:
    """Parse scalar or 2/3-element control_profile gain entries safely."""
    if raw is None:
        return np.array(default, dtype=np.float64)
    if isinstance(raw, (list, tuple, np.ndarray)):
        vals = [float(x) for x in raw]
        if len(vals) >= 3:
            arr = np.array(vals[:3], dtype=np.float64)
        elif len(vals) == 2:
            arr = np.array([vals[0], vals[0], vals[1]], dtype=np.float64)
        elif len(vals) == 1:
            arr = np.array([vals[0], vals[0], vals[0]], dtype=np.float64)
        else:
            return np.array(default, dtype=np.float64)
    else:
        try:
            scalar = float(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return np.array(default, dtype=np.float64)
        arr = np.array([scalar, scalar, scalar], dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return np.array(default, dtype=np.float64)
    return np.maximum(arr, min_val)


class ControlMixer:
    """Maps high-level actions or manual controls into per-actuator normalized commands."""

    def __init__(self, robot: RobotSpec) -> None:
        self.robot = robot
        self.n_actuators = len(robot.actuators)
        self._rotor_density_scale = 1.0
        self._weight_n = max(MIN_ROBOT_MASS_KG, robot.mass_kg + robot.payload_kg) * G0
        self._inertia_diagonal_kgm2: Optional[np.ndarray] = None
        self._rebuild_allocation()
        # Platform-specific control engineering profile with safe defaults
        cp = robot.control_profile if isinstance(robot.control_profile, dict) else {}
        self.rate_kp = _parse_profile_vec3(cp.get("rate_kp"), (10.0, 10.0, 6.0), min_val=0.1)
        self.rate_ki = _parse_profile_vec3(cp.get("rate_ki"), (1.2, 1.2, 0.6), min_val=0.0)
        self.rate_kd = _parse_profile_vec3(cp.get("rate_kd"), (0.35, 0.35, 0.15), min_val=0.0)
        self.max_rate_rads = _parse_profile_vec3(cp.get("max_rate_rads"), (3.5, 3.5, 2.5), min_val=0.3)
        try:
            raw_tilt = float(cp.get("max_tilt_rad", 0.55))
        except (TypeError, ValueError):
            raw_tilt = 0.55
        self.max_tilt_rad = float(np.clip(raw_tilt if math.isfinite(raw_tilt) else 0.55, 0.15, 1.2))
        try:
            raw_lpf = float(cp.get("d_lpf_hz", 1.0 / (2.0 * math.pi * 0.012)))
        except (TypeError, ValueError):
            raw_lpf = 1.0 / (2.0 * math.pi * 0.012)
        self.d_lpf_hz = float(np.clip(raw_lpf if math.isfinite(raw_lpf) else 13.26, 1.0, 200.0))
        self._d_lpf_tau_s = 1.0 / (2.0 * math.pi * self.d_lpf_hz)
        self.airmode_desat = bool(cp.get("airmode_desat", True))

        # Inner-loop PID state for CTBR/attitude mode
        self._rate_integral = np.zeros(3, dtype=np.float64)
        self._prev_rate_err = np.zeros(3, dtype=np.float64)
        self._d_err_filt = np.zeros(3, dtype=np.float64)
        self._saturated_axes = np.zeros(3, dtype=bool)

        self._hover_norm = self._estimate_hover_throttle()

    def _rebuild_allocation(self) -> None:
        self.B, self.rank = compute_allocation_matrix(self.robot, rotor_density_scale=self._rotor_density_scale)
        if self.n_actuators > 0:
            self._B_pinv = np.linalg.pinv(self.B, rcond=1e-3)
            # Prioritize lift and body torques in the rotor allocator.
            W = np.diag([0.2, 0.2, 1.0, 2.5, 2.5, 1.8])
            BW = W @ self.B
            self._B_att_pinv = np.linalg.pinv(BW, rcond=1e-3) @ W
        else:
            self._B_att_pinv = np.zeros((0, 6), dtype=np.float64)
            self._B_pinv = np.zeros((0, 6), dtype=np.float64)

    def set_flight_environment(
        self, weight_n: float, rotor_density_scale: float, *, inertia_diagonal_kgm2: Optional[np.ndarray] = None,
    ) -> None:
        """Match thrust and torque requests to the local plant in wrench-based flight modes."""
        if self.robot.control_mode not in ("ctbr", "attitude"):
            return
        self._weight_n = weight_n
        if inertia_diagonal_kgm2 is not None:
            self._inertia_diagonal_kgm2 = inertia_diagonal_kgm2
        if rotor_density_scale != self._rotor_density_scale:
            self._rotor_density_scale = rotor_density_scale
            self._rebuild_allocation()

    def _estimate_hover_throttle(self) -> float:
        max_z = float(np.sum(np.maximum(0.0, self.B[2, :]))) if self.n_actuators > 0 else 0.0
        if max_z <= 1e-3:
            return 0.5
        # Since thrust ~ cmd^2 in omega space, hover_cmd ~ sqrt(weight / max_z)
        ratio = max(0.05, min(0.92, self._weight_n / max_z))
        return math.sqrt(ratio)

    def reset(self) -> None:
        self._rate_integral[:] = 0.0
        self._prev_rate_err[:] = 0.0
        self._d_err_filt[:] = 0.0
        self._saturated_axes[:] = False

    def action_dim(self) -> int:
        if self.robot.control_mode == "direct_motor":
            return max(1, self.n_actuators)
        if self.robot.control_mode == "auv_wrench":
            return 6
        if self.robot.control_mode == "rover_ackermann":
            return 2
        if self.robot.control_mode == "quadruped_vel":
            return 3
        return 4  # ctbr, attitude

    def _clamp_actuator_cmds(self, cmds: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n_actuators, dtype=np.float64)
        for i, act in enumerate(self.robot.actuators):
            out[i] = float(np.clip(cmds[i], act.min_cmd, act.max_cmd))
        return out

    def _hover_cmd_vector(self) -> np.ndarray:
        cmds = np.zeros(self.n_actuators, dtype=np.float64)
        if self.n_actuators == 0:
            return cmds
        desired_wrench = np.array([0.0, 0.0, self._weight_n, 0.0, 0.0, 0.0], dtype=np.float64)
        f_norm = self._B_att_pinv @ desired_wrench
        for i, act in enumerate(self.robot.actuators):
            if act.type in ("rotor", "thruster"):
                val = max(0.0, f_norm[i])
                cmds[i] = math.sqrt(val) if act.min_cmd >= 0.0 else math.copysign(math.sqrt(abs(f_norm[i])), f_norm[i])
        return self._clamp_actuator_cmds(cmds)

    def _body_rate_pid(
        self,
        desired_rates: np.ndarray,
        omega: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        inertia = self._inertia_diagonal_kgm2
        if inertia is None:
            inertia = np.maximum(np.diag(np.array(self.robot.inertia_matrix, dtype=np.float64)), 1e-4)
        err = desired_rates - omega
        # Anti-windup: freeze integrator accumulation on saturated axes (still allow unwinding)
        for ax in range(3):
            if (not bool(self._saturated_axes[ax])) or (float(err[ax]) * float(self._rate_integral[ax]) < 0.0):
                self._rate_integral[ax] = float(
                    np.clip(self._rate_integral[ax] + err[ax] * dt, -1.5, 1.5)
                )
        raw_d_err = (err - self._prev_rate_err) / max(dt, 1e-4)
        self._prev_rate_err = err.copy()
        alpha_d = dt / (self._d_lpf_tau_s + max(dt, 1e-6))
        self._d_err_filt = self._d_err_filt + alpha_d * (raw_d_err - self._d_err_filt)

        tau_des = inertia * (
            self.rate_kp * err
            + self.rate_ki * self._rate_integral
            + self.rate_kd * self._d_err_filt
        )
        return tau_des

    def _allocate_wrench_to_cmds(self, wrench: np.ndarray) -> np.ndarray:
        if self.n_actuators == 0:
            self._saturated_axes[:] = False
            return np.zeros(0, dtype=np.float64)
        u_lin = (self._B_att_pinv @ wrench).astype(np.float64, copy=True)
        u_lin_pre_clip = u_lin.copy()
        self._saturated_axes[:] = False

        # PX4-style airmode desaturation for unipolar lifting rotors before clipping differential moments
        if self.airmode_desat:
            lift_idx = [
                i
                for i, act in enumerate(self.robot.actuators)
                if act.type == "rotor" and act.min_cmd >= 0.0 and act.axis[2] > 0.5
            ]
            if len(lift_idx) >= 2:
                u_sub = u_lin[lift_idx]
                u_min = float(np.min(u_sub))
                u_max = float(np.max(u_sub))
                if u_max > 1.0 or u_min < 0.0:
                    span = u_max - u_min
                    if span <= 1.0:
                        shift = (1.0 - u_max) if u_max > 1.0 else -u_min
                    else:
                        # Shift midpoint into [0, 1] center so clipping preserves symmetric roll/pitch authority
                        shift = 0.5 - 0.5 * (u_min + u_max)
                    u_lin[lift_idx] = u_sub + shift
                    u_lin_pre_clip = u_lin.copy()

        cmds = np.zeros(self.n_actuators, dtype=np.float64)
        u_clipped = u_lin.copy()
        for i, act in enumerate(self.robot.actuators):
            if act.type in ("rotor", "thruster"):
                if act.min_cmd < 0.0:
                    val = float(np.clip(u_lin[i], -1.0, 1.0))
                    u_clipped[i] = val
                    cmds[i] = math.copysign(math.sqrt(abs(val)), val)
                else:
                    val = float(np.clip(u_lin[i], 0.0, 1.0))
                    u_clipped[i] = val
                    cmds[i] = math.sqrt(val)
            else:
                val = float(np.clip(u_lin[i], act.min_cmd, act.max_cmd))
                u_clipped[i] = val
                cmds[i] = val

        clip_err = u_clipped - u_lin_pre_clip
        if np.any(np.abs(clip_err) > 1e-5):
            for ax in range(3):
                if abs(float(np.dot(self.B[3 + ax, :], clip_err))) > 1e-5:
                    self._saturated_axes[ax] = True
        return self._clamp_actuator_cmds(cmds)

    def mix(
        self,
        action: np.ndarray,
        quat: np.ndarray,
        omega: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Convert normalized action vector into per-actuator normalized commands."""
        if self.n_actuators == 0:
            return np.zeros(0, dtype=np.float64)

        a = np.asarray(action, dtype=np.float64).ravel()
        mode = self.robot.control_mode

        if mode == "direct_motor":
            cmds = np.zeros(self.n_actuators, dtype=np.float64)
            m = min(len(a), self.n_actuators)
            hover_n = float(np.clip(self._hover_norm, 0.1, 0.92))
            for i in range(m):
                act = self.robot.actuators[i]
                if act.min_cmd < 0.0:
                    cmds[i] = float(np.clip(a[i], -1.0, 1.0))
                elif act.type in ("rotor", "thruster"):
                    # Center action=0 at hover_norm so neutral input sustains hover instead of 25% thrust
                    u_i = float(np.clip(a[i], -1.0, 1.0))
                    if u_i >= 0.0:
                        cmds[i] = hover_n + u_i * (1.0 - hover_n)
                    else:
                        cmds[i] = hover_n * (1.0 + u_i)
                else:
                    # Map [-1, 1] policy output to [0, 1] smoothly
                    cmds[i] = float(np.clip(0.5 * (a[i] + 1.0), 0.0, 1.0))
            return self._clamp_actuator_cmds(cmds)

        # Ensure at least 4 elements for flight modes
        a4 = np.zeros(4, dtype=np.float64)
        a4[: min(4, len(a))] = a[: min(4, len(a))]

        if mode == "ctbr":
            # a4 = [collective_throttle (-1..1), roll_rate (-1..1), pitch_rate (-1..1), yaw_rate (-1..1)]
            weight_n = self._weight_n
            max_z = max(weight_n * 1.2, float(np.sum(np.maximum(0.0, self.B[2, :]))))
            # Tilt-compensated hover baseline so banking/pitching does not drop altitude; level hover equals weight_n
            roll, pitch, _ = _quat_to_euler(quat)
            tilt_comp = max(0.55, math.cos(roll) * math.cos(pitch))
            base_thrust = weight_n / tilt_comp
            thrust_cmd = float(np.clip(base_thrust + a4[0] * (max_z - weight_n * 0.5) * 0.7, 0.0, max_z))
            desired_rates = np.array(
                [a4[1] * self.max_rate_rads[0], a4[2] * self.max_rate_rads[1], a4[3] * self.max_rate_rads[2]],
                dtype=np.float64,
            )
            tau_des = self._body_rate_pid(desired_rates, omega, dt)
            wrench = np.array([0.0, 0.0, thrust_cmd, tau_des[0], tau_des[1], tau_des[2]], dtype=np.float64)
            return self._allocate_wrench_to_cmds(wrench)

        if mode == "attitude":
            # a4 = [throttle (-1..1), roll_angle (-1..1), pitch_angle (-1..1), yaw_rate (-1..1)]
            weight_n = self._weight_n
            max_z = max(weight_n * 1.2, float(np.sum(np.maximum(0.0, self.B[2, :]))))
            roll, pitch, _ = _quat_to_euler(quat)
            des_roll = float(np.clip(a4[1], -1.0, 1.0)) * self.max_tilt_rad
            des_pitch = float(np.clip(a4[2], -1.0, 1.0)) * self.max_tilt_rad
            yaw_scale = min(float(self.max_rate_rads[2]), 2.5) if "max_rate_rads" not in (self.robot.control_profile or {}) else float(self.max_rate_rads[2])
            des_rates = np.array(
                [
                    4.2 * _wrap_angle(des_roll - roll),
                    4.2 * _wrap_angle(des_pitch - pitch),
                    float(np.clip(a4[3], -1.0, 1.0)) * min(yaw_scale, 2.2 if "max_rate_rads" not in (self.robot.control_profile or {}) else yaw_scale),
                ],
                dtype=np.float64,
            )
            rate_lim = np.maximum(self.max_rate_rads, 4.0) if "max_rate_rads" not in (self.robot.control_profile or {}) else self.max_rate_rads
            des_rates = np.clip(des_rates, -rate_lim, rate_lim)
            tilt_comp = max(0.55, math.cos(roll) * math.cos(pitch))
            thrust_cmd = float(np.clip((weight_n / tilt_comp) + a4[0] * weight_n * 0.65, 0.0, max_z))
            tau_des = self._body_rate_pid(des_rates, omega, dt)
            wrench = np.array([0.0, 0.0, thrust_cmd, tau_des[0], tau_des[1], tau_des[2]], dtype=np.float64)
            return self._allocate_wrench_to_cmds(wrench)

        if mode == "rover_ackermann":
            # a = [throttle (-1..1), steering (-1..1)]
            throttle = float(np.clip(a[0] if len(a) > 0 else 0.0, -1.0, 1.0))
            steer = float(np.clip(a[1] if len(a) > 1 else (a[3] if len(a) > 3 else 0.0), -1.0, 1.0))
            cmds = np.zeros(self.n_actuators, dtype=np.float64)
            for i, act in enumerate(self.robot.actuators):
                if act.type == "steering":
                    cmds[i] = steer
                elif act.type == "wheel":
                    side_sign = -1.0 if act.position[1] >= 0.0 else 1.0
                    # Differential mix fallback when no dedicated steering servo exists
                    has_steer = any(x.type == "steering" for x in self.robot.actuators)
                    val = throttle if has_steer else throttle + side_sign * steer * 0.6
                    cmds[i] = float(np.clip(val, act.min_cmd, act.max_cmd))
            return self._clamp_actuator_cmds(cmds)

        if mode == "quadruped_vel":
            # a = [vx (-1..1), vy (-1..1), yaw_rate (-1..1)]
            cmds = np.zeros(self.n_actuators, dtype=np.float64)
            vx = float(np.clip(a[0] if len(a) > 0 else 0.0, -1.0, 1.0))
            vy = float(np.clip(a[1] if len(a) > 1 else 0.0, -1.0, 1.0))
            wz = float(np.clip(a[2] if len(a) > 2 else 0.0, -1.0, 1.0))
            for i in range(self.n_actuators):
                cmds[i] = float(np.clip(0.5 * vx + 0.3 * vy * ((-1) ** i) + 0.2 * wz, -1.0, 1.0))
            return self._clamp_actuator_cmds(cmds)

        if mode == "auv_wrench":
            a6 = np.zeros(6, dtype=np.float64)
            a6[: min(6, len(a))] = np.clip(a[: min(6, len(a))], -1.0, 1.0)
            # Axes outside a craft's control authority must not leak into
            # thrust through a least-squares projection onto unrelated axes.
            kind = self.robot.structure_profile.get("hull_type")
            if self.robot.category == "usv_surface":
                differential = np.array([a6[0] - a6[5], a6[0] + a6[5]])
                if len(self.robot.actuators) == 2:
                    return differential / max(1.0, np.max(np.abs(differential)))
                a6[1:5] = 0
            elif kind in ("torpedo", "glider") and self.n_actuators == 3:
                # Positive pitch is nose down in this FLU frame.
                return np.array([a6[2] if kind == "glider" else a6[0],
                                 np.clip(a6[4] - a6[2], -1, 1), a6[5]])
            force_scale = max(10.0, self.robot.mass_kg * 3.0)
            torque_scale = max(2.0, self.robot.mass_kg * 0.8)
            wrench = np.array(
                [
                    a6[0] * force_scale,
                    a6[1] * force_scale,
                    a6[2] * force_scale,
                    a6[3] * torque_scale,
                    a6[4] * torque_scale,
                    a6[5] * torque_scale,
                ],
                dtype=np.float64,
            )
            return self._allocate_wrench_to_cmds(wrench)

        return self._hover_cmd_vector()

    def manual_to_action(
        self,
        throttle: float,
        pitch: float,
        roll: float,
        yaw: float,
    ) -> np.ndarray:
        """Convert normalized manual keyboard inputs into the active control_mode action vector."""
        throttle = float(np.clip(throttle, -1.0, 1.0))
        pitch = float(np.clip(pitch, -1.0, 1.0))
        roll = float(np.clip(roll, -1.0, 1.0))
        yaw = float(np.clip(yaw, -1.0, 1.0))
        mode = self.robot.control_mode

        if mode == "rover_ackermann":
            return np.array([pitch, -roll if abs(roll) > abs(yaw) else yaw], dtype=np.float32)
        if mode == "quadruped_vel":
            return np.array([pitch, -roll, yaw], dtype=np.float32)
        if mode == "auv_wrench":
            if self.robot.category == "usv_surface" or self.robot.structure_profile.get("hull_type") in ("torpedo", "glider"):
                yaw = float(np.clip(yaw - roll, -1, 1))
            return np.array([pitch, -roll, throttle, 0.0, 0.0, yaw], dtype=np.float32)
        if mode == "direct_motor":
            base = np.full(max(1, self.n_actuators), throttle, dtype=np.float32)
            for i, act in enumerate(self.robot.actuators[: len(base)]):
                py_sign = 1.0 if act.position[0] < 0 else -1.0
                rl_sign = 1.0 if act.position[1] < 0 else -1.0
                yw_sign = act.drag_torque_sign
                base[i] = float(np.clip(throttle + 0.25 * py_sign * pitch + 0.25 * rl_sign * roll + 0.2 * yw_sign * yaw, -1.0, 1.0))
            return base
        # ctbr / attitude: W (+pitch) pitches nose forward, D (+roll) banks right
        return np.array([throttle, roll, pitch, yaw], dtype=np.float32)


__all__ = [
    "ControlMixer",
    "compute_allocation_matrix",
    "compute_derived_metrics",
    "_quat_to_euler",
    "_quat_to_rotmat",
    "_wrap_angle",
]
