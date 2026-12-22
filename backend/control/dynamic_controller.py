"""Embedded dynamic-system control engineering module for DroneLab.

Provides:
- ControlEngineeringConfig: Tunable cascaded/CBF/prior gains with JSON serialization.
- StructuredDroneState & StructuredControlCommand: Explicit dynamic-system I/O
  (position, goal, velocity, acceleration, attitude, angular velocity, wind, AGL,
  8-sector LiDAR, last control input, mode, velocity/acceleration setpoints).
- CascadedDynamicController: Analytical ENU SE(3)-style cascaded position ->
  velocity -> acceleration -> tilt-compensated thrust & attitude -> body-rate (CTBR)
  or attitude controller with hard AGL floor protection and LiDAR CBF repulsion.
- DifferentiableControlPrior: Pure PyTorch differentiable control law whose gains
  live as learnable nn.Parameter tensors inside model weights (TorchScript/ONNX safe).
- ControlAugmentedActorCritic: Wraps any BaseActorCritic backbone with a zero-init
  final actor head + embedded DifferentiableControlPrior so drones hold stable flight
  with zero ground-drop crashes at step 0 while keeping finite gradients through both
  neural weights and learnable control gains.
- StructuredLLMControlBridge: Formats structured dynamic-system prompts and parses
  structured LLM control commands into stabilized 30 Hz controller actions.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.physics.constants import FIXED_CONTROL_DT, G0
from backend.physics.control_mixer import _quat_to_euler, _quat_to_rotmat, _wrap_angle
from backend.rl.policies import BaseActorCritic
from backend.schemas.models import RobotSpec

CommandMode = Literal["hover", "track_velocity", "track_accel", "avoid_obstacle", "goto_waypoint"]
_VALID_MODES = ("hover", "track_velocity", "track_accel", "avoid_obstacle", "goto_waypoint")
_LEGACY_KEYS = ("throttle", "roll", "pitch", "yaw")
_STRUCTURED_KEYS = ("vx", "vy", "vz")

AERIAL_CONTROL_CATEGORIES = (
    "quadrotor_x",
    "quadrotor_plus",
    "hexarotor",
    "octorotor",
    "coaxial",
    "vtol_tiltrotor",
)


def is_aerial_control_robot(robot: Optional[RobotSpec]) -> bool:
    """Return True for multirotor/VTOL platforms using CTBR or attitude control."""
    if robot is None:
        return False
    return (
        str(robot.category) in AERIAL_CONTROL_CATEGORIES
        and str(robot.control_mode) in ("ctbr", "attitude")
    )


def build_lidar_dirs_body(n_rays: int = 32, fov_deg: float = 360.0) -> np.ndarray:
    """Build body-frame LiDAR unit ray directions matching PhysicsEngine._build_lidar_directions."""
    n = max(0, int(n_rays))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64)
    fov_rad = math.radians(float(np.clip(fov_deg, 30.0, 360.0)))
    dirs: List[List[float]] = []
    if n <= 24:
        for i in range(n):
            ang = -0.5 * fov_rad + (fov_rad * i) / max(1, n if fov_rad >= 6.2 else n - 1)
            dirs.append([math.cos(ang), math.sin(ang), 0.0])
    else:
        n_h = n // 2
        n_u = (n - n_h) // 2
        n_d = n - n_h - n_u
        for ring_n, elev_deg in ((n_h, 0.0), (n_u, 22.0), (n_d, -22.0)):
            el = math.radians(elev_deg)
            ce, se = math.cos(el), math.sin(el)
            for i in range(ring_n):
                ang = -0.5 * fov_rad + (fov_rad * i) / max(1, ring_n if fov_rad >= 6.2 else ring_n - 1)
                dirs.append([ce * math.cos(ang), ce * math.sin(ang), se])
    return np.asarray(dirs, dtype=np.float64)


def _compute_8_sector_lidar(lidar_ranges: Sequence[float], max_range_m: float = 25.0) -> List[float]:
    arr = np.asarray(lidar_ranges, dtype=np.float32)
    if arr.size == 0:
        return [round(float(max_range_m), 2)] * 8
    chunks = np.array_split(arr, 8)
    return [round(float(np.min(c)) if c.size > 0 else float(max_range_m), 2) for c in chunks]


def _inv_softplus(value: float) -> float:
    v = max(1e-4, float(value))
    if v > 20.0:
        return v
    return math.log(math.expm1(v))


@dataclass
class ControlEngineeringConfig:
    """Gains and safety limits for cascaded dynamic control and embedded priors."""

    kp_pos: float = 0.65
    kp_vel: float = 1.6
    kd_acc: float = 0.08
    kp_z: float = 1.1
    kd_z: float = 1.6
    kp_att: float = 4.5
    kd_att: float = 0.45
    kp_yaw: float = 1.4
    max_tilt_rad: float = 0.42
    max_speed_mps: float = 5.5
    max_vz_mps: float = 2.5
    max_accel_mps2: float = 5.5
    min_agl_m: float = 1.6
    agl_floor_gain: float = 2.2
    cbf_safety_dist_m: float = 4.0
    cbf_gain: float = 2.4
    max_yaw_rate_radps: float = 1.5
    residual_scale: float = 0.65
    prior_kp_pos: float = 0.20
    prior_max_speed_mps: float = 2.5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ControlEngineeringConfig":
        if not data:
            return cls()
        allowed = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in allowed}
        return cls(**filtered)


@dataclass
class StructuredDroneState:
    """Explicit dynamic-system state vector and sensor context for control & LLM I/O."""

    position_m: np.ndarray
    goal_position_m: np.ndarray
    rel_goal_m: np.ndarray
    velocity_mps: np.ndarray
    acceleration_mps2: np.ndarray
    attitude_euler_rad: np.ndarray
    quaternion: np.ndarray
    angular_velocity_radps: np.ndarray
    wind_mps: np.ndarray
    agl_m: float
    battery_soc: float
    lidar_ranges_m: np.ndarray
    lidar_8sector_m: List[float]
    min_lidar_m: float
    last_action: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    control_mode: str = "ctbr"
    lidar_fov_deg: float = 360.0
    max_lidar_range_m: float = 25.0

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Dict[str, Any],
        *,
        agl_m: Optional[float] = None,
        last_action: Optional[Sequence[float]] = None,
        control_mode: str = "ctbr",
        max_lidar_range_m: float = 25.0,
        lidar_fov_deg: float = 360.0,
        prev_vel: Optional[Sequence[float]] = None,
        dt: float = FIXED_CONTROL_DT,
    ) -> "StructuredDroneState":
        pos = np.asarray(state_dict.get("position", [0.0, 0.0, 2.5])[:3], dtype=np.float64)
        goal = np.asarray(state_dict.get("goal_position", [0.0, 0.0, 5.0])[:3], dtype=np.float64)
        rel_goal = goal - pos
        vel = np.asarray(state_dict.get("velocity", [0.0, 0.0, 0.0])[:3], dtype=np.float64)

        quat = np.asarray(state_dict.get("quaternion", [1.0, 0.0, 0.0, 0.0])[:4], dtype=np.float64)
        qnorm = float(np.linalg.norm(quat))
        quat = quat / qnorm if qnorm > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        roll, pitch, yaw = _quat_to_euler(quat)
        euler = np.array([roll, pitch, yaw], dtype=np.float64)

        # World ENU acceleration priority: explicit acceleration -> linear_accel -> IMU specific force -> finite diff
        if state_dict.get("acceleration") is not None:
            acc = np.asarray(state_dict["acceleration"][:3], dtype=np.float64)
        elif state_dict.get("linear_accel") is not None:
            acc = np.asarray(state_dict["linear_accel"][:3], dtype=np.float64)
        elif prev_vel is not None and dt > 1e-5:
            pv = np.asarray(list(prev_vel)[:3], dtype=np.float64)
            acc = (vel - pv) / float(dt)
        else:
            sensors = state_dict.get("sensors") or {}
            imu_acc = sensors.get("accel_mps2") if isinstance(sensors, dict) else None
            if imu_acc is not None and len(imu_acc) >= 3:
                R = _quat_to_rotmat(quat)
                acc = R @ np.asarray(imu_acc[:3], dtype=np.float64) + np.array([0.0, 0.0, -G0], dtype=np.float64)
            else:
                acc = np.zeros(3, dtype=np.float64)
        acc = np.clip(np.nan_to_num(acc, nan=0.0, posinf=25.0, neginf=-25.0), -25.0, 25.0)

        omega = np.asarray(state_dict.get("angular_velocity", [0.0, 0.0, 0.0])[:3], dtype=np.float64)
        wind = np.asarray(state_dict.get("wind_mps", [0.0, 0.0, 0.0])[:3], dtype=np.float64)
        agl = float(agl_m) if agl_m is not None else float(max(0.0, pos[2]))
        soc = float(np.clip(state_dict.get("battery_soc", 1.0), 0.0, 1.0))

        raw_lidar = state_dict.get("lidar_ranges", [])
        lidar_arr = np.asarray(raw_lidar, dtype=np.float64) if len(raw_lidar) > 0 else np.zeros(0, dtype=np.float64)
        sectors = _compute_8_sector_lidar(lidar_arr.tolist(), max_range_m=max_lidar_range_m)
        min_lidar = float(
            state_dict.get("min_lidar_m", float(np.min(lidar_arr)) if lidar_arr.size > 0 else max_lidar_range_m)
        )

        la = np.zeros(4, dtype=np.float32)
        if last_action is not None:
            la_in = np.asarray(list(last_action), dtype=np.float32).ravel()
            m = min(4, la_in.size)
            la[:m] = np.clip(np.nan_to_num(la_in[:m], nan=0.0), -1.0, 1.0)

        return cls(
            position_m=pos,
            goal_position_m=goal,
            rel_goal_m=rel_goal,
            velocity_mps=vel,
            acceleration_mps2=acc,
            attitude_euler_rad=euler,
            quaternion=quat,
            angular_velocity_radps=omega,
            wind_mps=wind,
            agl_m=agl,
            battery_soc=soc,
            lidar_ranges_m=lidar_arr,
            lidar_8sector_m=sectors,
            min_lidar_m=min_lidar,
            last_action=la,
            control_mode=str(control_mode or "ctbr"),
            lidar_fov_deg=float(lidar_fov_deg),
            max_lidar_range_m=float(max_lidar_range_m),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "position_m": [round(float(x), 3) for x in self.position_m],
            "goal_position_m": [round(float(x), 3) for x in self.goal_position_m],
            "rel_goal_m": [round(float(x), 3) for x in self.rel_goal_m],
            "dist_goal_m": round(float(np.linalg.norm(self.rel_goal_m)), 3),
            "velocity_mps": [round(float(x), 3) for x in self.velocity_mps],
            "acceleration_mps2": [round(float(x), 3) for x in self.acceleration_mps2],
            "attitude_deg": [round(math.degrees(float(x)), 2) for x in self.attitude_euler_rad],
            "angular_velocity_radps": [round(float(x), 3) for x in self.angular_velocity_radps],
            "wind_mps": [round(float(x), 3) for x in self.wind_mps],
            "agl_m": round(float(self.agl_m), 3),
            "battery_soc": round(float(self.battery_soc), 4),
            "lidar_8sector_m": [round(float(x), 2) for x in self.lidar_8sector_m],
            "min_lidar_m": round(float(self.min_lidar_m), 3),
            "last_action": [round(float(x), 4) for x in self.last_action],
            "control_mode": self.control_mode,
        }


@dataclass
class StructuredControlCommand:
    """Structured velocity + feedforward acceleration command for dynamic flight control."""

    mode: CommandMode = "hover"
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    ax_ff: float = 0.0
    ay_ff: float = 0.0
    az_ff: float = 0.0
    yaw_rate: float = 0.0

    def clamp(self, cfg: Optional[ControlEngineeringConfig] = None) -> "StructuredControlCommand":
        c = cfg or ControlEngineeringConfig()
        v_xy = math.hypot(self.vx, self.vy)
        vx, vy = float(self.vx), float(self.vy)
        if v_xy > c.max_speed_mps and v_xy > 1e-6:
            scale = c.max_speed_mps / v_xy
            vx *= scale
            vy *= scale
        vz = float(np.clip(self.vz, -c.max_vz_mps, c.max_vz_mps))
        ax = float(np.clip(self.ax_ff, -c.max_accel_mps2, c.max_accel_mps2))
        ay = float(np.clip(self.ay_ff, -c.max_accel_mps2, c.max_accel_mps2))
        az = float(np.clip(self.az_ff, -c.max_accel_mps2, c.max_accel_mps2))
        yr = float(np.clip(self.yaw_rate, -c.max_yaw_rate_radps, c.max_yaw_rate_radps))
        mode_val: CommandMode = self.mode if self.mode in _VALID_MODES else "hover"  # type: ignore[assignment]
        return StructuredControlCommand(
            mode=mode_val,
            vx=vx,
            vy=vy,
            vz=vz,
            ax_ff=ax,
            ay_ff=ay,
            az_ff=az,
            yaw_rate=yr,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "vx": round(float(self.vx), 3),
            "vy": round(float(self.vy), 3),
            "vz": round(float(self.vz), 3),
            "ax_ff": round(float(self.ax_ff), 3),
            "ay_ff": round(float(self.ay_ff), 3),
            "az_ff": round(float(self.az_ff), 3),
            "yaw_rate": round(float(self.yaw_rate), 3),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(", ", ": "))


class CascadedDynamicController:
    """Analytical ENU cascaded position -> velocity -> acceleration -> attitude/rate controller.

    Matches DroneLab ControlMixer ENU conventions:
    - +X forward, +Y left, +Z up
    - +pitch tilts nose down and accelerates along +X
    - +roll banks right wing down and accelerates along -Y
    - +yaw turns CCW (+Y)
    """

    def __init__(
        self,
        config: Optional[ControlEngineeringConfig] = None,
        control_mode: str = "ctbr",
    ) -> None:
        self.config = config or ControlEngineeringConfig()
        self.control_mode = str(control_mode or "ctbr")
        self._dir_cache: Dict[Tuple[int, int], np.ndarray] = {}

    def _lidar_dirs(self, n_rays: int, fov_deg: float) -> np.ndarray:
        key = (int(n_rays), int(round(fov_deg)))
        if key not in self._dir_cache:
            self._dir_cache[key] = build_lidar_dirs_body(n_rays=n_rays, fov_deg=fov_deg)
        return self._dir_cache[key]

    def compute_obstacle_repulsion(self, state: StructuredDroneState) -> np.ndarray:
        """Compute smooth CBF / potential-field repulsive ENU velocity vector from LiDAR hits."""
        n = state.lidar_ranges_m.size
        if n == 0:
            return np.zeros(3, dtype=np.float64)
        dirs_b = self._lidar_dirs(n, state.lidar_fov_deg)
        R = _quat_to_rotmat(state.quaternion)
        dirs_w = (R @ dirs_b.T).T
        ranges = state.lidar_ranges_m

        safety_d = float(self.config.cbf_safety_dist_m)
        rep = np.zeros(3, dtype=np.float64)
        for i in range(n):
            d = float(ranges[i])
            if d >= safety_d or not math.isfinite(d):
                continue
            dw = dirs_w[i]
            # Ignore downward rays hitting flat ground when safely above AGL floor
            if dw[2] < -0.25 and state.agl_m >= self.config.min_agl_m:
                ground_t = state.agl_m / max(0.1, -float(dw[2]))
                if abs(d - ground_t) < 0.8:
                    continue
            weight = (safety_d - d) / max(0.6, d)
            rep -= dw * weight

        rep_norm = float(np.linalg.norm(rep))
        if rep_norm > 1e-6:
            rep = rep / rep_norm * min(self.config.max_speed_mps * 0.75, rep_norm * self.config.cbf_gain)
            # Keep vertical avoidance gently upward rather than diving toward terrain
            if rep[2] < -0.5:
                rep[2] = -0.5
        return rep

    def compute_reference_command(self, state: StructuredDroneState) -> StructuredControlCommand:
        """Generate expert dynamic-system velocity + feedforward acceleration command."""
        cfg = self.config
        rel = state.rel_goal_m
        dist_xy = math.hypot(float(rel[0]), float(rel[1]))
        dist_3d = float(np.linalg.norm(rel))

        # Horizontal goal attraction
        v_xy_des = np.array([cfg.kp_pos * float(rel[0]), cfg.kp_pos * float(rel[1])], dtype=np.float64)
        v_xy_mag = float(np.linalg.norm(v_xy_des))
        if v_xy_mag > cfg.max_speed_mps and v_xy_mag > 1e-6:
            v_xy_des *= cfg.max_speed_mps / v_xy_mag

        # Vertical tracking with smooth ceiling and ground-floor protection
        vz_des = float(np.clip(cfg.kp_z * float(rel[2]), -cfg.max_vz_mps, cfg.max_vz_mps))

        # LiDAR CBF obstacle repulsion
        rep = self.compute_obstacle_repulsion(state)
        rep_mag = float(np.linalg.norm(rep))
        avoiding = rep_mag > 0.25 or state.min_lidar_m < cfg.cbf_safety_dist_m * 0.85

        vx_des = float(v_xy_des[0] + rep[0])
        vy_des = float(v_xy_des[1] + rep[1])
        vz_des += float(np.clip(rep[2], -0.4, 1.5))

        # Gentle lateral tangent bypass if repulsion nearly cancels goal direction
        if avoiding and dist_xy > 1.5:
            g_dir = np.array([float(rel[0]) / dist_xy, float(rel[1]) / dist_xy], dtype=np.float64)
            v_comb = np.array([vx_des, vy_des], dtype=np.float64)
            if float(np.dot(v_comb, g_dir)) < 0.8:
                tangent = np.array([-g_dir[1], g_dir[0]], dtype=np.float64)
                if float(np.dot(rep[:2], tangent)) < 0.0:
                    tangent = -tangent
                vx_des += float(tangent[0]) * 1.4
                vy_des += float(tangent[1]) * 1.4

        # Hard AGL ground-protection floor
        if state.agl_m < cfg.min_agl_m:
            min_climb = cfg.agl_floor_gain * (cfg.min_agl_m - state.agl_m)
            vz_des = max(vz_des, min_climb, 0.5)

        # Feedforward acceleration proportional to velocity error + slight wind damping
        v_des_vec = np.array([vx_des, vy_des, vz_des], dtype=np.float64)
        v_err = v_des_vec - state.velocity_mps
        a_ff = np.clip(0.35 * v_err, -cfg.max_accel_mps2 * 0.5, cfg.max_accel_mps2 * 0.5)

        # Smooth yaw alignment toward horizontal travel/goal vector
        yaw = float(state.attitude_euler_rad[2])
        yaw_rate = 0.0
        if dist_xy > 2.0 and math.hypot(vx_des, vy_des) > 0.5:
            des_yaw = math.atan2(vy_des, vx_des)
            yaw_err = _wrap_angle(des_yaw - yaw)
            yaw_rate = float(np.clip(cfg.kp_yaw * yaw_err, -cfg.max_yaw_rate_radps, cfg.max_yaw_rate_radps))

        if state.agl_m < cfg.min_agl_m * 0.8:
            mode: CommandMode = "avoid_obstacle"
        elif avoiding:
            mode = "avoid_obstacle"
        elif dist_3d < 1.2:
            mode = "hover"
            vx_des, vy_des = 0.0, 0.0
            a_ff[:] = 0.0
        else:
            mode = "goto_waypoint"

        return StructuredControlCommand(
            mode=mode,
            vx=vx_des,
            vy=vy_des,
            vz=vz_des,
            ax_ff=float(a_ff[0]),
            ay_ff=float(a_ff[1]),
            az_ff=float(a_ff[2]),
            yaw_rate=yaw_rate,
        ).clamp(cfg)

    def compute_action(
        self,
        state: StructuredDroneState,
        command: Optional[StructuredControlCommand] = None,
        dt: float = FIXED_CONTROL_DT,
    ) -> np.ndarray:
        """Compute stabilized normalized action vector matching ControlMixer sign conventions."""
        del dt  # rate loop runs inside PhysicsEngine/ControlMixer at substep rate
        cfg = self.config
        cmd = (command or self.compute_reference_command(state)).clamp(cfg)

        v_des = np.array([cmd.vx, cmd.vy, cmd.vz], dtype=np.float64)
        a_ff = np.array([cmd.ax_ff, cmd.ay_ff, cmd.az_ff], dtype=np.float64)

        # Safety layer: always enforce AGL floor and reactive near-obstacle pushback
        if state.agl_m < cfg.min_agl_m:
            floor_vz = max(0.35, cfg.agl_floor_gain * (cfg.min_agl_m - state.agl_m))
            v_des[2] = max(v_des[2], floor_vz)
            a_ff[2] = max(a_ff[2], 0.0)

        rep = self.compute_obstacle_repulsion(state)
        if state.min_lidar_m < cfg.cbf_safety_dist_m * 0.7:
            v_des = v_des + 0.65 * rep

        # Cascaded velocity + acceleration damping loop in ENU world frame
        v_err = v_des - state.velocity_mps
        ax_w = float(cfg.kp_vel * v_err[0] + a_ff[0] - cfg.kd_acc * state.acceleration_mps2[0])
        ay_w = float(cfg.kp_vel * v_err[1] + a_ff[1] - cfg.kd_acc * state.acceleration_mps2[1])
        az_w = float(cfg.kd_z * v_err[2] + a_ff[2] - cfg.kd_acc * state.acceleration_mps2[2])

        ax_w = float(np.clip(ax_w, -cfg.max_accel_mps2, cfg.max_accel_mps2))
        ay_w = float(np.clip(ay_w, -cfg.max_accel_mps2, cfg.max_accel_mps2))
        az_w = float(np.clip(az_w, -cfg.max_accel_mps2, cfg.max_accel_mps2))

        roll, pitch, yaw = (
            float(state.attitude_euler_rad[0]),
            float(state.attitude_euler_rad[1]),
            float(state.attitude_euler_rad[2]),
        )
        cy, sy = math.cos(yaw), math.sin(yaw)
        ax_b = cy * ax_w + sy * ay_w
        ay_b = -sy * ax_w + cy * ay_w
        az_tot = max(2.0, G0 + az_w)

        # Verified ENU signs: +pitch accelerates +X, +roll accelerates -Y
        des_pitch = float(np.clip(math.atan2(ax_b, az_tot), -cfg.max_tilt_rad, cfg.max_tilt_rad))
        des_roll = float(np.clip(math.atan2(-ay_b, az_tot), -cfg.max_tilt_rad, cfg.max_tilt_rad))

        mode = str(state.control_mode or self.control_mode).lower()
        if mode == "attitude":
            throttle = float(np.clip(az_w / (G0 * 0.65), -1.0, 1.0))
            roll_cmd = float(np.clip(des_roll / 0.55, -1.0, 1.0))
            pitch_cmd = float(np.clip(des_pitch / 0.55, -1.0, 1.0))
            yaw_cmd = float(np.clip(cmd.yaw_rate / 2.2, -1.0, 1.0))
            act = np.array([throttle, roll_cmd, pitch_cmd, yaw_cmd], dtype=np.float32)
        else:
            # Default CTBR: collective thrust + body rates with attitude PD feedback
            omega_x = float(state.angular_velocity_radps[0])
            omega_y = float(state.angular_velocity_radps[1])
            roll_rate = cfg.kp_att * _wrap_angle(des_roll - roll) - cfg.kd_att * omega_x
            pitch_rate = cfg.kp_att * _wrap_angle(des_pitch - pitch) - cfg.kd_att * omega_y
            throttle = float(np.clip(az_w / (G0 * 0.85), -1.0, 1.0))
            roll_cmd = float(np.clip(roll_rate / 3.5, -1.0, 1.0))
            pitch_cmd = float(np.clip(pitch_rate / 3.5, -1.0, 1.0))
            yaw_cmd = float(np.clip(cmd.yaw_rate / 2.5, -1.0, 1.0))
            act = np.array([throttle, roll_cmd, pitch_cmd, yaw_cmd], dtype=np.float32)

        return np.clip(np.nan_to_num(act, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)


class DifferentiableControlPrior(nn.Module):
    """Differentiable dynamic-system control law embedded directly in PyTorch weights.

    Pure tensor ops only so exports remain TorchScript/ONNX traceable with learnable
    positive gains stored directly inside state_dict().
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 4,
        control_mode: str = "ctbr",
        config: Optional[ControlEngineeringConfig] = None,
        lidar_max_range_m: float = 25.0,
        lidar_fov_deg: float = 360.0,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.control_mode = str(control_mode or "ctbr").lower()
        self.is_attitude_mode = self.control_mode == "attitude"
        self.cfg = config or ControlEngineeringConfig()
        self.lidar_dim = max(0, self.obs_dim - 18)
        self.lidar_max_range_m = float(max(1.0, lidar_max_range_m))

        # Buffers to un-normalize RunningMeanStd-scaled observations cleanly
        self.register_buffer("obs_mean", torch.zeros(self.obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(self.obs_dim, dtype=torch.float32))

        lidar_dirs = build_lidar_dirs_body(self.lidar_dim, fov_deg=lidar_fov_deg)
        self.register_buffer("lidar_dirs_body", torch.as_tensor(lidar_dirs, dtype=torch.float32))

        # Learnable control-engineering gains (constrained positive via softplus in forward)
        self.raw_kp_pos = nn.Parameter(torch.tensor(_inv_softplus(self.cfg.prior_kp_pos), dtype=torch.float32))
        self.raw_kp_vel = nn.Parameter(torch.tensor(_inv_softplus(1.15), dtype=torch.float32))
        self.raw_kp_z = nn.Parameter(torch.tensor(_inv_softplus(0.75), dtype=torch.float32))
        self.raw_kd_z = nn.Parameter(torch.tensor(_inv_softplus(1.35), dtype=torch.float32))
        self.raw_kp_att = nn.Parameter(torch.tensor(_inv_softplus(self.cfg.kp_att), dtype=torch.float32))
        self.raw_kd_att = nn.Parameter(torch.tensor(_inv_softplus(self.cfg.kd_att), dtype=torch.float32))
        self.raw_k_obs = nn.Parameter(torch.tensor(_inv_softplus(1.25), dtype=torch.float32))

    def set_obs_normalization(
        self,
        mean: Optional[Any],
        std: Optional[Any],
    ) -> None:
        if mean is None or std is None:
            return
        m = torch.as_tensor(np.asarray(mean, dtype=np.float32).reshape(-1), dtype=torch.float32, device=self.obs_mean.device)
        s = torch.as_tensor(np.asarray(std, dtype=np.float32).reshape(-1), dtype=torch.float32, device=self.obs_std.device)
        if m.numel() == self.obs_dim and s.numel() == self.obs_dim:
            with torch.no_grad():
                self.obs_mean.copy_(m)
                self.obs_std.copy_(torch.clamp(s, min=1e-6))

    def effective_gains(self) -> Dict[str, float]:
        return {
            "kp_pos": float(torch.clamp(F.softplus(self.raw_kp_pos), 0.02, 2.0).item()),
            "kp_vel": float(torch.clamp(F.softplus(self.raw_kp_vel), 0.1, 4.0).item()),
            "kp_z": float(torch.clamp(F.softplus(self.raw_kp_z), 0.1, 3.0).item()),
            "kd_z": float(torch.clamp(F.softplus(self.raw_kd_z), 0.2, 4.0).item()),
            "kp_att": float(torch.clamp(F.softplus(self.raw_kp_att), 1.0, 10.0).item()),
            "kd_att": float(torch.clamp(F.softplus(self.raw_kd_att), 0.05, 2.5).item()),
            "k_obs": float(torch.clamp(F.softplus(self.raw_k_obs), 0.0, 5.0).item()),
        }

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # Handle 2D (B, obs_dim) cleanly; reshape if 3D sequence passed for GRU
        if obs.dim() == 3:
            cur_obs = obs[:, -1, :]
        else:
            cur_obs = obs

        # Un-normalize into DroneLab canonical get_obs() scale
        raw = cur_obs * self.obs_std.unsqueeze(0) + self.obs_mean.unsqueeze(0)

        rel_goal = raw[:, 0:3] * 25.0
        vel = raw[:, 3:6] * 15.0
        roll = raw[:, 6] * math.pi
        pitch = raw[:, 7] * math.pi
        yaw = raw[:, 8] * math.pi
        omega_x = raw[:, 9] * 6.0
        omega_y = raw[:, 10] * 6.0
        agl = raw[:, 16] * 20.0

        kp_pos = torch.clamp(F.softplus(self.raw_kp_pos), 0.02, 2.0)
        kp_vel = torch.clamp(F.softplus(self.raw_kp_vel), 0.1, 4.0)
        kp_z = torch.clamp(F.softplus(self.raw_kp_z), 0.1, 3.0)
        kd_z = torch.clamp(F.softplus(self.raw_kd_z), 0.2, 4.0)
        kp_att = torch.clamp(F.softplus(self.raw_kp_att), 1.0, 10.0)
        kd_att = torch.clamp(F.softplus(self.raw_kd_att), 0.05, 2.5)
        k_obs = torch.clamp(F.softplus(self.raw_k_obs), 0.0, 5.0)

        # Gentle goal velocity setpoint
        v_xy_des = torch.clamp(kp_pos * rel_goal[:, 0:2], -self.cfg.prior_max_speed_mps, self.cfg.prior_max_speed_mps)
        vz_goal = torch.clamp(kp_z * rel_goal[:, 2], -1.8, 1.8)
        # Differentiable AGL ground-protection floor
        floor_vz = self.cfg.agl_floor_gain * F.relu(self.cfg.min_agl_m - agl)
        vz_des = torch.maximum(vz_goal, floor_vz)

        # Differentiable LiDAR obstacle repulsion in ENU world frame
        rep_x = torch.zeros_like(roll)
        rep_y = torch.zeros_like(roll)
        rep_z = torch.zeros_like(roll)
        if self.lidar_dim > 0 and raw.shape[1] >= 18 + self.lidar_dim:
            lidar_m = torch.clamp(raw[:, 18 : 18 + self.lidar_dim], 0.02, 1.0) * self.lidar_max_range_m
            safety_d = self.cfg.cbf_safety_dist_m
            # Soft proximity weight: 0 when >= safety_d, grows smoothly as obstacle closes in
            prox = F.relu(safety_d - lidar_m) / torch.clamp(lidar_m, min=0.8)
            # Suppress downward rays hitting flat ground when safely above AGL floor
            elev_mask = (self.lidar_dirs_body[:, 2] >= -0.20).to(obs.dtype).unsqueeze(0)
            low_alt_mask = (agl < self.cfg.min_agl_m).to(obs.dtype).unsqueeze(1)
            ray_mask = torch.maximum(elev_mask, low_alt_mask)
            w = prox * ray_mask

            # Rotate horizontal repulsion from body frame into world ENU using yaw
            rep_bx = -torch.sum(w * self.lidar_dirs_body[:, 0].unsqueeze(0), dim=1)
            rep_by = -torch.sum(w * self.lidar_dirs_body[:, 1].unsqueeze(0), dim=1)
            rep_bz = -torch.sum(w * self.lidar_dirs_body[:, 2].unsqueeze(0), dim=1)
            cy_l = torch.cos(yaw)
            sy_l = torch.sin(yaw)
            rep_x = torch.clamp(k_obs * (cy_l * rep_bx - sy_l * rep_by), -3.0, 3.0)
            rep_y = torch.clamp(k_obs * (sy_l * rep_bx + cy_l * rep_by), -3.0, 3.0)
            rep_z = torch.clamp(0.4 * k_obs * F.relu(rep_bz), 0.0, 1.5)

        vx_des = v_xy_des[:, 0] + rep_x
        vy_des = v_xy_des[:, 1] + rep_y
        vz_des = vz_des + rep_z

        # World ENU desired acceleration
        ax_w = torch.clamp(kp_vel * (vx_des - vel[:, 0]), -4.0, 4.0)
        ay_w = torch.clamp(kp_vel * (vy_des - vel[:, 1]), -4.0, 4.0)
        az_w = torch.clamp(kd_z * (vz_des - vel[:, 2]), -5.0, 6.0)

        cy = torch.cos(yaw)
        sy = torch.sin(yaw)
        ax_b = cy * ax_w + sy * ay_w
        ay_b = -sy * ax_w + cy * ay_w
        az_tot = torch.clamp(G0 + az_w, min=2.5)

        max_tilt = self.cfg.max_tilt_rad
        des_pitch = torch.clamp(torch.atan2(ax_b, az_tot), -max_tilt, max_tilt)
        des_roll = torch.clamp(torch.atan2(-ay_b, az_tot), -max_tilt, max_tilt)

        # Gentle heading alignment toward goal XY when far enough away
        dist_xy = torch.sqrt(rel_goal[:, 0] * rel_goal[:, 0] + rel_goal[:, 1] * rel_goal[:, 1] + 1e-4)
        des_yaw = torch.atan2(rel_goal[:, 1], rel_goal[:, 0])
        yaw_err = torch.atan2(torch.sin(des_yaw - yaw), torch.cos(des_yaw - yaw))
        yaw_gate = torch.clamp((dist_xy - 1.5) / 2.5, 0.0, 1.0)
        yaw_rate = torch.clamp(0.8 * yaw_err * yaw_gate, -1.2, 1.2)

        if self.is_attitude_mode:
            throttle = torch.clamp(az_w / (G0 * 0.65), -1.0, 1.0)
            roll_cmd = torch.clamp(des_roll / 0.55, -1.0, 1.0)
            pitch_cmd = torch.clamp(des_pitch / 0.55, -1.0, 1.0)
            yaw_cmd = torch.clamp(yaw_rate / 2.2, -1.0, 1.0)
        else:
            roll_err = torch.atan2(torch.sin(des_roll - roll), torch.cos(des_roll - roll))
            pitch_err = torch.atan2(torch.sin(des_pitch - pitch), torch.cos(des_pitch - pitch))
            roll_rate = kp_att * roll_err - kd_att * omega_x
            pitch_rate = kp_att * pitch_err - kd_att * omega_y
            throttle = torch.clamp(az_w / (G0 * 0.85), -1.0, 1.0)
            roll_cmd = torch.clamp(roll_rate / 3.5, -1.0, 1.0)
            pitch_cmd = torch.clamp(pitch_rate / 3.5, -1.0, 1.0)
            yaw_cmd = torch.clamp(yaw_rate / 2.5, -1.0, 1.0)

        u4 = torch.stack([throttle, roll_cmd, pitch_cmd, yaw_cmd], dim=-1)
        if self.action_dim == 4:
            return u4
        if self.action_dim < 4:
            return u4[:, : self.action_dim]
        pad = torch.zeros((u4.shape[0], self.action_dim - 4), dtype=u4.dtype, device=u4.device)
        return torch.cat([u4, pad], dim=-1)


def _zero_init_backbone_actor_head(backbone: BaseActorCritic) -> None:
    """Zero-initialize ONLY the backbone's final actor Linear layer.

    Ensures u_neural == 0 identically at step 0 (pure control prior flight)
    while keeping non-zero gradients directly into backbone weights on step 0.
    """
    target_linear: Optional[nn.Linear] = None
    if hasattr(backbone, "actor_net") and isinstance(backbone.actor_net, nn.Sequential):
        for mod in reversed(list(backbone.actor_net.modules())):
            if isinstance(mod, nn.Linear):
                target_linear = mod
                break
    elif hasattr(backbone, "actor_head"):
        head = getattr(backbone, "actor_head")
        if isinstance(head, nn.Linear):
            target_linear = head
        elif isinstance(head, nn.Sequential):
            for mod in reversed(list(head.modules())):
                if isinstance(mod, nn.Linear):
                    target_linear = mod
                    break

    if target_linear is not None:
        with torch.no_grad():
            target_linear.weight.zero_()
            if target_linear.bias is not None:
                target_linear.bias.zero_()


class ControlAugmentedActorCritic(BaseActorCritic):
    """Wraps any BaseActorCritic backbone with an embedded DifferentiableControlPrior.

    action = clamp(control_prior(obs) + clamp(residual_scale, 0.05, 1.0) * backbone(obs), -1, 1)
    At step 0 before any RL updates, backbone outputs 0 so the drone flies stably on
    the embedded dynamic-system controller with 0 ground-drop crashes.
    """

    def __init__(
        self,
        backbone: BaseActorCritic,
        *,
        control_mode: str = "ctbr",
        backbone_type: str = "edge_mlp",
        residual_scale: float = 0.65,
        config: Optional[ControlEngineeringConfig] = None,
        lidar_max_range_m: float = 25.0,
        lidar_fov_deg: float = 360.0,
    ) -> None:
        hidden_dims = list(getattr(backbone, "hidden_dims", [128, 128]))
        super().__init__(backbone.obs_dim, backbone.action_dim, hidden_dims=hidden_dims)
        self.backbone = backbone
        self.backbone_type = str(backbone_type or "edge_mlp").lower()
        self.control_mode = str(control_mode or "ctbr").lower()
        self.control_prior = DifferentiableControlPrior(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            control_mode=self.control_mode,
            config=config,
            lidar_max_range_m=lidar_max_range_m,
            lidar_fov_deg=lidar_fov_deg,
        )
        self.residual_scale = nn.Parameter(torch.tensor(float(np.clip(residual_scale, 0.05, 1.0)), dtype=torch.float32))
        _zero_init_backbone_actor_head(self.backbone)
        with torch.no_grad():
            self.log_std.fill_(-1.6)
            if hasattr(self.backbone, "log_std"):
                self.backbone.log_std.fill_(-1.6)

    def set_obs_normalization(self, mean: Optional[Any], std: Optional[Any]) -> None:
        self.control_prior.set_obs_normalization(mean, std)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.backbone.encode(obs)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u_prior = self.control_prior(obs)
        u_neural, value = self.backbone(obs)
        scale = torch.clamp(self.residual_scale, 0.05, 1.0)
        mean = torch.clamp(u_prior + scale * u_neural, -1.0, 1.0)
        return mean, value

    def actor_only(self, obs: torch.Tensor) -> torch.Tensor:
        u_prior = self.control_prior(obs)
        u_neural = self.backbone.actor_only(obs)
        scale = torch.clamp(self.residual_scale, 0.05, 1.0)
        return torch.clamp(u_prior + scale * u_neural, -1.0, 1.0)


def _iter_json_candidates(text: str) -> List[str]:
    candidates: List[str] = []
    stripped = text.strip()
    if stripped:
        candidates.append(stripped)
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE):
        inner = m.group(1).strip()
        if inner:
            candidates.append(inner)
    starts = [i for i, ch in enumerate(text) if ch == "{"]
    for start in starts:
        depth = 0
        in_str = False
        esc = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : idx + 1])
                    break
    return candidates


def _safe_float(raw: Any) -> Tuple[float, bool]:
    if isinstance(raw, bool):
        return 0.0, False
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return 0.0, False
    if not math.isfinite(v):
        return 0.0, False
    return v, True


class StructuredLLMControlBridge:
    """Bridges structured dynamic-system LLM guidance JSON to a 30 Hz CascadedDynamicController."""

    def __init__(
        self,
        control_mode: str = "ctbr",
        config: Optional[ControlEngineeringConfig] = None,
    ) -> None:
        self.config = config or ControlEngineeringConfig()
        self.control_mode = str(control_mode or "ctbr")
        self.controller = CascadedDynamicController(config=self.config, control_mode=self.control_mode)

    def format_prompt(
        self,
        state: StructuredDroneState,
        env_name: str = "arena",
        step_idx: int = 0,
        hazards: Sequence[str] = (),
    ) -> str:
        dist_goal = float(np.linalg.norm(state.rel_goal_m))
        hz_list = list(hazards)
        if state.agl_m < self.config.min_agl_m:
            hz_list.append(f"low_agl_{state.agl_m:.2f}m")
        if state.min_lidar_m < self.config.cbf_safety_dist_m:
            hz_list.append(f"close_obstacle_{state.min_lidar_m:.2f}m")
        hazard_str = ", ".join(hz_list) if hz_list else "none"

        lines = [
            f"UAV guidance '{env_name}' step={step_idx} mode={state.control_mode}. ENU(+X fwd,+Y left,+Z up).",
            'Return JSON: {"mode":"hover|track_velocity|track_accel|avoid_obstacle|goto_waypoint","vx":f,"vy":f,"vz":f,"ax_ff":f,"ay_ff":f,"az_ff":f,"yaw_rate":f}',
            f"Limits: vxy<={self.config.max_speed_mps:.1f} vz:[{-self.config.max_vz_mps:.1f},{self.config.max_vz_mps:.1f}] agl>={self.config.min_agl_m:.1f}",
            f"position_m=[{state.position_m[0]:.2f},{state.position_m[1]:.2f},{state.position_m[2]:.2f}] goal_position_m=[{state.goal_position_m[0]:.2f},{state.goal_position_m[1]:.2f},{state.goal_position_m[2]:.2f}]",
            f"rel_goal_m=[{state.rel_goal_m[0]:.2f},{state.rel_goal_m[1]:.2f},{state.rel_goal_m[2]:.2f}] dist={dist_goal:.2f}",
            f"velocity_mps=[{state.velocity_mps[0]:.2f},{state.velocity_mps[1]:.2f},{state.velocity_mps[2]:.2f}] acceleration_mps2=[{state.acceleration_mps2[0]:.2f},{state.acceleration_mps2[1]:.2f},{state.acceleration_mps2[2]:.2f}]",
            f"attitude_deg=[{math.degrees(state.attitude_euler_rad[0]):.1f},{math.degrees(state.attitude_euler_rad[1]):.1f},{math.degrees(state.attitude_euler_rad[2]):.1f}] angular_velocity_radps=[{state.angular_velocity_radps[0]:.2f},{state.angular_velocity_radps[1]:.2f},{state.angular_velocity_radps[2]:.2f}]",
            f"wind=[{state.wind_mps[0]:.1f},{state.wind_mps[1]:.1f},{state.wind_mps[2]:.1f}] agl_m={state.agl_m:.2f} soc={state.battery_soc:.2f}",
            f"lidar_8sector_m={[round(float(v), 1) for v in state.lidar_8sector_m]} min_clr={state.min_lidar_m:.2f}",
            f"last_action={[round(float(x), 2) for x in state.last_action]} hazards={hazard_str}",
        ]
        return "\n".join(lines)

    def parse_command(self, text: str) -> Tuple[StructuredControlCommand, bool, str, str]:
        """Parse structured guidance JSON.

        Returns (command, valid_json, parse_kind, error_reason).
        parse_kind is one of: 'structured', 'legacy_direct', 'fallback_hover'.
        """
        hover = StructuredControlCommand(mode="hover")
        if not isinstance(text, str) or not text.strip():
            return hover, False, "fallback_hover", "empty_output"

        for cand in _iter_json_candidates(text):
            try:
                parsed = json.loads(cand)
            except Exception:
                continue
            if not isinstance(parsed, dict):
                continue

            # 1. Preferred structured dynamic-system guidance JSON
            if all(k in parsed for k in _STRUCTURED_KEYS):
                vx, ok_x = _safe_float(parsed.get("vx"))
                vy, ok_y = _safe_float(parsed.get("vy"))
                vz, ok_z = _safe_float(parsed.get("vz"))
                if not (ok_x and ok_y and ok_z):
                    continue
                ax_ff, ok_ax = _safe_float(parsed.get("ax_ff", 0.0))
                ay_ff, ok_ay = _safe_float(parsed.get("ay_ff", 0.0))
                az_ff, ok_az = _safe_float(parsed.get("az_ff", 0.0))
                yr, ok_yr = _safe_float(parsed.get("yaw_rate", 0.0))
                if not (ok_ax and ok_ay and ok_az and ok_yr):
                    continue
                raw_mode = str(parsed.get("mode", "track_velocity")).strip().lower()
                mode_val: CommandMode = raw_mode if raw_mode in _VALID_MODES else "track_velocity"  # type: ignore[assignment]
                cmd = StructuredControlCommand(
                    mode=mode_val,
                    vx=vx,
                    vy=vy,
                    vz=vz,
                    ax_ff=ax_ff,
                    ay_ff=ay_ff,
                    az_ff=az_ff,
                    yaw_rate=yr,
                ).clamp(self.config)
                return cmd, True, "structured", ""

            # 2. Legacy {throttle, roll, pitch, yaw} compatibility -> map smoothly to velocity setpoint
            if all(k in parsed for k in _LEGACY_KEYS):
                th, ok_th = _safe_float(parsed["throttle"])
                rl, ok_rl = _safe_float(parsed["roll"])
                pt, ok_pt = _safe_float(parsed["pitch"])
                yw, ok_yw = _safe_float(parsed["yaw"])
                if not (ok_th and ok_rl and ok_pt and ok_yw):
                    continue
                th = float(np.clip(th, -1.0, 1.0))
                rl = float(np.clip(rl, -1.0, 1.0))
                pt = float(np.clip(pt, -1.0, 1.0))
                yw = float(np.clip(yw, -1.0, 1.0))
                cmd = StructuredControlCommand(
                    mode="track_velocity",
                    vx=pt * self.config.max_speed_mps * 0.5,
                    vy=-rl * self.config.max_speed_mps * 0.5,
                    vz=th * self.config.max_vz_mps * 0.6,
                    yaw_rate=yw * self.config.max_yaw_rate_radps * 0.6,
                ).clamp(self.config)
                return cmd, True, "legacy_direct", ""

        return hover, False, "fallback_hover", "malformed_or_missing_json"

    def step_action(
        self,
        text: str,
        state: StructuredDroneState,
        dt: float = FIXED_CONTROL_DT,
    ) -> Tuple[np.ndarray, StructuredControlCommand, Dict[str, Any]]:
        cmd, valid, parse_kind, err = self.parse_command(text)
        action = self.controller.compute_action(state, cmd, dt=dt)
        meta = {
            "valid_json": valid,
            "is_structured": parse_kind == "structured",
            "parse_kind": parse_kind,
            "error": err,
        }
        return action, cmd, meta


__all__ = [
    "AERIAL_CONTROL_CATEGORIES",
    "CascadedDynamicController",
    "ControlAugmentedActorCritic",
    "ControlEngineeringConfig",
    "DifferentiableControlPrior",
    "StructuredControlCommand",
    "StructuredDroneState",
    "StructuredLLMControlBridge",
    "build_lidar_dirs_body",
    "is_aerial_control_robot",
]
