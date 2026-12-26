"""RL-adaptive control engineering settings, bounds, context derivation, and override nudging."""

from __future__ import annotations

import math
from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np

from backend.control.dynamic_controller import ControlEngineeringConfig
from backend.schemas.models import EnvironmentSpec, RobotSpec

# Strict safety intervals for every adaptable ControlEngineeringConfig field
CONTROL_SETTING_BOUNDS: Dict[str, Tuple[float, float]] = {
    "kp_pos": (0.15, 2.0),
    "kp_vel": (0.40, 4.0),
    "kd_acc": (0.01, 0.35),
    "kp_z": (0.30, 3.0),
    "kd_z": (0.40, 4.0),
    "kp_att": (1.50, 10.0),
    "kd_att": (0.10, 2.0),
    "kp_yaw": (0.30, 3.5),
    "max_tilt_rad": (0.18, 0.70),
    "max_speed_mps": (1.50, 12.0),
    "max_vz_mps": (0.80, 6.0),
    "max_accel_mps2": (2.00, 12.0),
    "min_agl_m": (0.80, 4.5),
    "agl_floor_gain": (1.00, 5.0),
    "cbf_safety_dist_m": (1.50, 8.0),
    "cbf_gain": (0.80, 5.5),
    "max_yaw_rate_radps": (0.50, 3.5),
    "residual_scale": (0.05, 1.0),
    "prior_kp_pos": (0.05, 1.5),
    "prior_max_speed_mps": (1.00, 8.0),
    "k_wind": (0.0, 1.5),
    "voltage_comp_gain": (0.0, 1.5),
    "rtl_soc_threshold": (0.05, 0.40),
    "forced_land_soc_threshold": (0.02, 0.20),
    "rtl_cruise_speed_mps": (1.0, 8.0),
}

# Only these fields are owned/updated by DifferentiableControlPrior during RL sync_from_policy
PRIOR_LEARNABLE_CONFIG_FIELDS: Tuple[str, ...] = (
    "prior_kp_pos",
    "kp_vel",
    "kp_z",
    "kd_z",
    "kp_att",
    "kd_att",
    "prior_max_speed_mps",
    "max_vz_mps",
    "max_tilt_rad",
    "cbf_safety_dist_m",
    "agl_floor_gain",
    "k_wind",
)

AdaptationSource = Literal["context_init", "rl_update", "user_override_nudge", "manual_reset"]

_MAX_NUDGE_STEP_DELTA = 0.08


def clamp_control_config(cfg: ControlEngineeringConfig) -> ControlEngineeringConfig:
    """Enforce finite values and strict [lo, hi] bounds on every ControlEngineeringConfig field."""
    defaults = ControlEngineeringConfig().to_dict()
    raw = cfg.to_dict()
    out: Dict[str, float] = {}
    for name, default_val in defaults.items():
        val = raw.get(name, default_val)
        try:
            fval = float(val)
        except (TypeError, ValueError):
            fval = float(default_val)
        if not math.isfinite(fval):
            fval = float(default_val)
        if name in CONTROL_SETTING_BOUNDS:
            lo, hi = CONTROL_SETTING_BOUNDS[name]
            fval = float(min(hi, max(lo, fval)))
        out[name] = fval
    return ControlEngineeringConfig.from_dict(out)


def derive_context_control_config(
    robot: Optional[RobotSpec] = None,
    env: Optional[EnvironmentSpec] = None,
    task: str = "obstacle_avoidance",
) -> Tuple[ControlEngineeringConfig, Dict[str, Any]]:
    """Derive a context-adapted ControlEngineeringConfig from (robot, env, task)."""
    cfg = ControlEngineeringConfig()
    adjustments: Dict[str, str] = {}

    # 1. Drone configuration (RobotSpec)
    total_mass = float(robot.mass_kg) + float(robot.payload_kg) if robot is not None else 2.15
    hover_twr = (
        float(robot.derived_metrics.hover_twr)
        if (robot is not None and robot.derived_metrics is not None)
        else 2.2
    )
    wheelbase_m = float(robot.wheelbase_m) if robot is not None else 0.50
    control_mode = str(robot.control_mode) if robot is not None else "ctbr"
    robot_id = str(robot.id) if robot is not None else "default_robot"

    if total_mass < 0.8 or hover_twr >= 3.0:
        drone_class = "lightweight_agile"
        cfg.kp_att = 6.2 if hover_twr >= 4.0 else 5.6
        cfg.kd_att = 0.28 if total_mass < 0.4 else 0.34
        cfg.kp_vel = 1.75
        cfg.kp_pos = 0.85
        cfg.prior_kp_pos = 0.42
        cfg.prior_max_speed_mps = 3.2
        cfg.max_tilt_rad = 0.54 if hover_twr >= 3.5 else 0.48
        cfg.max_accel_mps2 = 7.8 if hover_twr >= 3.5 else 6.8
        cfg.max_yaw_rate_radps = 2.1
        cfg.cbf_safety_dist_m = 3.1
        cfg.min_agl_m = 1.35
        cfg.k_wind = 0.42
        adjustments["drone"] = "lightweight_agile_high_bandwidth"
    elif total_mass >= 5.0 or wheelbase_m >= 0.85:
        drone_class = "heavy_lift"
        mass_factor = min(1.0, max(0.0, (total_mass - 5.0) / 20.0))
        cfg.max_tilt_rad = 0.33 - 0.05 * mass_factor
        cfg.kp_att = 3.6 - 0.4 * mass_factor
        cfg.kd_att = 0.72 + 0.25 * mass_factor
        cfg.kd_z = 1.95 + 0.35 * mass_factor
        cfg.kp_z = 0.95
        cfg.kp_vel = 1.20
        cfg.kp_pos = 0.52
        cfg.prior_kp_pos = 0.24
        cfg.prior_max_speed_mps = 2.5 - 0.3 * mass_factor
        cfg.max_speed_mps = 4.6 - 0.6 * mass_factor
        cfg.max_accel_mps2 = 4.0 - 0.5 * mass_factor
        cfg.cbf_safety_dist_m = 4.9 + 0.8 * mass_factor
        cfg.min_agl_m = 2.1 + 0.4 * mass_factor
        cfg.agl_floor_gain = 2.65
        cfg.k_wind = 0.30
        adjustments["drone"] = "heavy_lift_high_damping_wider_clearance"
    else:
        drone_class = "midweight_multirotor"
        # Smooth interpolation across midweight platforms (e.g., 0.9kg Mavic vs 2.3kg X500)
        agility = max(0.0, min(1.0, (hover_twr - 2.6) / 1.0))
        cfg.kp_att = 4.5 + 0.45 * agility
        cfg.kd_att = 0.45 - 0.05 * agility
        cfg.kp_vel = 1.25 + 0.15 * agility
        cfg.max_tilt_rad = 0.42 + 0.04 * agility
        cfg.prior_kp_pos = 0.25 + 0.04 * agility
        cfg.prior_max_speed_mps = 2.60 + 0.25 * agility
        adjustments["drone"] = "midweight_balanced"

    if control_mode == "attitude":
        cfg.kp_att = max(2.2, cfg.kp_att * 0.92)
        cfg.kd_att = max(0.20, cfg.kd_att * 0.92)

    # Incorporate robot.structure_profile and robot.control_profile when populated
    sp = robot.structure_profile if (robot is not None and isinstance(robot.structure_profile, dict)) else {}
    cp = robot.control_profile if (robot is not None and isinstance(robot.control_profile, dict)) else {}

    if sp.get("prop_guard"):
        cfg.cbf_safety_dist_m = max(1.5, cfg.cbf_safety_dist_m - 0.45)
        cfg.kp_att += 0.35
        adjustments["prop_guard"] = "ducted_compact_clearance"
    if sp.get("foldable"):
        cfg.max_accel_mps2 *= 0.90
        cfg.max_tilt_rad = min(cfg.max_tilt_rad, 0.44)
        adjustments["foldable"] = "hinge_load_limiting"
    wind_rating = sp.get("wind_rating_mps")
    if isinstance(wind_rating, (int, float)) and math.isfinite(float(wind_rating)) and float(wind_rating) > 0.0:
        wr = float(wind_rating)
        if wr >= 12.0:
            cfg.k_wind += 0.12
            adjustments["wind_rating"] = "high_wind_airframe"
        elif wr <= 6.0:
            cfg.max_speed_mps = min(cfg.max_speed_mps, 4.5)
            cfg.k_wind = max(0.15, cfg.k_wind - 0.05)
            adjustments["wind_rating"] = "low_wind_airframe"

    flight_stack = str(cp.get("flight_stack") or "").strip().lower()
    if flight_stack in ("betaflight", "kiss", "inav"):
        cfg.kp_att += 0.45
        cfg.max_yaw_rate_radps += 0.40
        adjustments["flight_stack"] = "acro_high_rate"
    elif flight_stack in ("px4", "ardupilot"):
        cfg.kd_att += 0.06
        cfg.kp_z += 0.12
        adjustments["flight_stack"] = "autopilot_damped"

    cp_tilt = cp.get("max_tilt_rad")
    if isinstance(cp_tilt, (int, float)) and math.isfinite(float(cp_tilt)) and float(cp_tilt) > 0.0:
        cfg.max_tilt_rad = 0.4 * cfg.max_tilt_rad + 0.6 * float(cp_tilt)
        adjustments["control_profile_tilt"] = f"blended_to_{round(float(cp_tilt), 3)}"

    # 2. Environment conditions (EnvironmentSpec)
    wind_vec = np.asarray(env.physics.wind_mps[:3], dtype=np.float64) if env is not None else np.zeros(3)
    wind_mag = float(np.linalg.norm(wind_vec))
    turbulence = float(env.physics.turbulence_intensity) if env is not None else 0.10
    air_density = float(env.physics.air_density_kgm3) if env is not None else 1.225
    obstacle_count = (len(env.buildings) + len(env.trees)) if env is not None else 0
    water_enabled = bool(env.physics.water_enabled) if env is not None else False
    env_id = str(env.id) if env is not None else "default_env"

    if wind_mag > 3.0 or turbulence > 0.25:
        wind_excess = max(0.0, wind_mag - 2.5)
        turb_excess = max(0.0, turbulence - 0.20)
        cfg.kp_vel += min(0.85, 0.12 * wind_excess + 0.9 * turb_excess)
        cfg.kd_z += min(0.70, 0.08 * wind_excess + 0.8 * turb_excess)
        cfg.max_tilt_rad += min(0.10, 0.018 * wind_excess + 0.12 * turb_excess)
        cfg.cbf_gain += min(0.75, 0.08 * wind_excess + 0.7 * turb_excess)
        cfg.k_wind += min(0.45, 0.06 * wind_mag + 0.35 * turb_excess)
        adjustments["wind"] = "strong_wind_turbulence_rejection"
    elif wind_mag > 1.0 or turbulence > 0.12:
        cfg.kp_vel += 0.08 * wind_mag
        cfg.k_wind += 0.03 * wind_mag
        adjustments["wind"] = "moderate_wind_compensation"
    else:
        cfg.k_wind = max(0.15, cfg.k_wind - 0.10)
        adjustments["wind"] = "calm"

    if obstacle_count >= 6:
        density_scale = min(1.0, (obstacle_count - 5) / 35.0)
        cfg.cbf_safety_dist_m += 0.20 + 0.35 * density_scale
        cfg.cbf_gain += 0.45 + 0.45 * density_scale
        cfg.prior_max_speed_mps = min(cfg.prior_max_speed_mps, 3.4 - 0.4 * density_scale)
        cfg.max_speed_mps = min(cfg.max_speed_mps, 5.2 - 0.7 * density_scale)
        adjustments["obstacles"] = "dense_obstacle_stopping_margin"
    else:
        adjustments["obstacles"] = "open_or_sparse"

    if air_density < 1.1:
        thin_air = min(1.0, (1.15 - air_density) / 0.35)
        cfg.kp_z += 0.28 + 0.35 * thin_air
        cfg.agl_floor_gain += 0.40 + 0.45 * thin_air
        adjustments["air_density"] = "thin_air_vertical_thrust_boost"

    if water_enabled:
        cfg.min_agl_m = max(cfg.min_agl_m, 1.85)
        cfg.agl_floor_gain = max(cfg.agl_floor_gain, 2.45)

    # Thermal & cold-battery context adaptation from ambient temp / Earth thermal metadata
    amb_temp_c = float(env.physics.temperature_c) if env is not None else 15.0
    if amb_temp_c < 5.0:
        cfg.voltage_comp_gain = min(1.35, cfg.voltage_comp_gain + 0.25)
        cfg.rtl_soc_threshold = min(0.28, cfg.rtl_soc_threshold + 0.06)
        adjustments["thermal"] = "cold_battery_voltage_comp_and_early_rtl"
    elif amb_temp_c > 32.0:
        cfg.max_accel_mps2 *= 0.92
        adjustments["thermal"] = "hot_ambient_thermal_headroom"
    else:
        adjustments["thermal"] = "nominal"

    # 3. Task profile
    task_key = str(task or "obstacle_avoidance").strip().lower()
    if task_key == "obstacle_avoidance":
        cfg.cbf_safety_dist_m += 0.25
        cfg.cbf_gain += 0.4
        cfg.max_speed_mps = min(cfg.max_speed_mps, 5.2)
    elif task_key == "flight_control":
        cfg.kp_att += 0.65
        cfg.kd_att += 0.14
        cfg.kd_z += 0.35
        cfg.prior_max_speed_mps = max(2.0, cfg.prior_max_speed_mps * 0.85)
    elif task_key == "incident_recovery":
        cfg.agl_floor_gain += 0.65
        cfg.min_agl_m += 0.35
        cfg.kd_z += 0.45
        cfg.kp_att += 0.50
        cfg.residual_scale = min(0.85, cfg.residual_scale + 0.10)
    elif task_key == "waypoint_nav":
        cfg.max_speed_mps += 1.2
        cfg.prior_max_speed_mps += 0.8
        cfg.kp_pos += 0.15
        cfg.prior_kp_pos += 0.08
    adjustments["task"] = task_key

    clamped = clamp_control_config(cfg)
    summary: Dict[str, Any] = {
        "robot_id": robot_id,
        "env_id": env_id,
        "task": task_key,
        "drone_class": drone_class,
        "total_mass_kg": round(total_mass, 4),
        "hover_twr": round(hover_twr, 3),
        "control_mode": control_mode,
        "wind_mag_mps": round(wind_mag, 3),
        "turbulence_intensity": round(turbulence, 3),
        "air_density_kgm3": round(air_density, 3),
        "obstacle_count": int(obstacle_count),
        "structure_profile_used": bool(sp),
        "control_profile_used": bool(cp),
        "adjustments": adjustments,
    }
    return clamped, summary


class AdaptiveControlSettingsManager:
    """Manages context initialization, selective RL sync, and bounded override nudging."""

    def __init__(
        self,
        robot: Optional[RobotSpec] = None,
        env: Optional[EnvironmentSpec] = None,
        task: str = "obstacle_avoidance",
        adaptive_enabled: bool = True,
    ) -> None:
        self.adaptive_enabled: bool = bool(adaptive_enabled)
        self.base_config: ControlEngineeringConfig = ControlEngineeringConfig()
        self.current_config: ControlEngineeringConfig = ControlEngineeringConfig()
        self.context_key: str = "default_robot|default_env|obstacle_avoidance"
        self.context_summary: Dict[str, Any] = {}
        self.rl_update_count: int = 0
        self.override_nudge_count: int = 0
        self.last_adaptation_source: AdaptationSource = "context_init"
        self.last_nudge_delta: Dict[str, float] = {}
        self.set_context(robot=robot, env=env, task=task)

    def set_context(
        self,
        robot: Optional[RobotSpec] = None,
        env: Optional[EnvironmentSpec] = None,
        task: str = "obstacle_avoidance",
        policy: Optional[Any] = None,
    ) -> Tuple[ControlEngineeringConfig, Dict[str, Any]]:
        derived, summary = derive_context_control_config(robot=robot, env=env, task=task)
        r_id = str(robot.id) if robot is not None else "default"
        e_id = str(env.id) if env is not None else "default"
        t_id = str(task or "obstacle_avoidance").strip().lower()
        self.context_key = f"{r_id}|{e_id}|{t_id}"
        self.context_summary = summary
        self.base_config = ControlEngineeringConfig(**derived.to_dict())
        self.current_config = ControlEngineeringConfig(**derived.to_dict())
        self.last_adaptation_source = "context_init"
        self.last_nudge_delta = {}
        if policy is not None:
            self._apply_to_policy(policy, self.current_config)
        return self.current_config, summary

    @staticmethod
    def _apply_to_policy(policy: Any, cfg: ControlEngineeringConfig) -> None:
        if policy is None:
            return
        if hasattr(policy, "apply_config_values"):
            policy.apply_config_values(cfg)
        elif hasattr(policy, "control_prior") and hasattr(policy.control_prior, "apply_config_values"):
            policy.control_prior.apply_config_values(cfg)
            if hasattr(policy, "residual_scale"):
                import torch

                with torch.no_grad():
                    policy.residual_scale.fill_(float(cfg.residual_scale))

    def sync_from_policy(self, policy: Any) -> ControlEngineeringConfig:
        """Field-selective merge of ONLY the learnable control_prior fields + residual_scale.

        Preserves all nudged non-prior fields (max_speed_mps, kp_yaw, max_yaw_rate_radps,
        cbf_gain, kp_pos) and context fields (min_agl_m, kd_acc, max_accel_mps2).
        """
        if policy is None or not hasattr(policy, "control_prior"):
            return self.current_config

        if hasattr(policy, "to_control_config"):
            pol_cfg = policy.to_control_config()
        else:
            pol_cfg = policy.control_prior.to_control_config()
        pol_dict = pol_cfg.to_dict()
        merged = self.current_config.to_dict()
        for field_name in PRIOR_LEARNABLE_CONFIG_FIELDS:
            if field_name in pol_dict:
                merged[field_name] = pol_dict[field_name]
        if hasattr(policy, "residual_scale"):
            try:
                res_val = float(policy.residual_scale.detach().cpu().item())
            except Exception:
                res_val = float(pol_dict.get("residual_scale", merged["residual_scale"]))
            merged["residual_scale"] = res_val

        self.current_config = clamp_control_config(ControlEngineeringConfig.from_dict(merged))
        self.rl_update_count += 1
        self.last_adaptation_source = "rl_update"
        return self.current_config

    def apply_user_override_nudge(
        self,
        throttle: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        yaw: float = 0.0,
        state_dict: Optional[Dict[str, Any]] = None,
        rate: float = 0.04,
        dt: Optional[float] = None,
        policy: Optional[Any] = None,
    ) -> Dict[str, float]:
        """Apply bounded directional control-setting nudges from user override inputs."""
        if not self.adaptive_enabled:
            return {}

        if dt is not None:
            eff_rate = min(_MAX_NUDGE_STEP_DELTA, max(1e-4, float(rate) * float(dt) * 2.0))
        else:
            eff_rate = min(_MAX_NUDGE_STEP_DELTA, max(0.0, float(rate)))

        if eff_rate <= 0.0:
            return {}

        th = float(max(-1.0, min(1.0, throttle)))
        pt = float(max(-1.0, min(1.0, pitch)))
        rl = float(max(-1.0, min(1.0, roll)))
        yw = float(max(-1.0, min(1.0, yaw)))

        old_dict = self.current_config.to_dict()
        deltas: Dict[str, float] = {}

        def _add_delta(key: str, d: float) -> None:
            deltas[key] = deltas.get(key, 0.0) + float(d)

        h_mag = math.hypot(pt, rl)
        if h_mag > 0.15:
            _add_delta("prior_max_speed_mps", eff_rate * h_mag * 0.5)
            _add_delta("max_speed_mps", eff_rate * h_mag * 0.6)
            _add_delta("max_tilt_rad", eff_rate * h_mag * 0.04)
            _add_delta("kp_pos", eff_rate * h_mag * 0.06)
            _add_delta("residual_scale", eff_rate * 0.05)
        elif abs(th) < 0.15:
            # Hover / stabilize override: increase damping and soften aggressive position pull
            _add_delta("kd_att", eff_rate * 0.05)
            _add_delta("kd_z", eff_rate * 0.08)
            _add_delta("prior_kp_pos", -eff_rate * 0.02)

        if abs(th) > 0.15:
            if th > 0.0:
                _add_delta("max_vz_mps", eff_rate * th * 0.4)
                _add_delta("kp_z", eff_rate * th * 0.08)
            else:
                agl_m = 999.0
                if isinstance(state_dict, dict):
                    if state_dict.get("agl_m") is not None:
                        agl_m = float(state_dict["agl_m"])
                    elif isinstance(state_dict.get("position"), (list, tuple)) and len(state_dict["position"]) >= 3:
                        agl_m = float(state_dict["position"][2])
                if agl_m < 3.0:
                    _add_delta("agl_floor_gain", eff_rate * 0.06)
                else:
                    _add_delta("max_vz_mps", -eff_rate * abs(th) * 0.25)

        if abs(yw) > 0.15:
            _add_delta("kp_yaw", eff_rate * abs(yw) * 0.25)
            _add_delta("max_yaw_rate_radps", eff_rate * abs(yw) * 0.25)

        if isinstance(state_dict, dict) and state_dict.get("min_lidar_m") is not None:
            try:
                min_lidar = float(state_dict["min_lidar_m"])
                if math.isfinite(min_lidar) and min_lidar < float(self.current_config.cbf_safety_dist_m):
                    _add_delta("cbf_safety_dist_m", eff_rate * 0.25)
                    _add_delta("cbf_gain", eff_rate * 0.20)
            except (TypeError, ValueError):
                pass

        new_dict = dict(old_dict)
        for key, raw_d in deltas.items():
            bounded_d = float(max(-_MAX_NUDGE_STEP_DELTA, min(_MAX_NUDGE_STEP_DELTA, raw_d)))
            new_dict[key] = float(old_dict[key]) + bounded_d

        new_cfg = clamp_control_config(ControlEngineeringConfig.from_dict(new_dict))
        final_dict = new_cfg.to_dict()
        delta_dict: Dict[str, float] = {}
        for key in deltas:
            diff = float(final_dict[key]) - float(old_dict[key])
            if abs(diff) > 1e-9:
                delta_dict[key] = round(diff, 6)

        self.current_config = new_cfg
        if delta_dict:
            self.override_nudge_count += 1
        self.last_adaptation_source = "user_override_nudge"
        self.last_nudge_delta = delta_dict

        if policy is not None:
            self._apply_to_policy(policy, self.current_config)

        return delta_dict

    def reset_to_context(self, policy: Optional[Any] = None) -> ControlEngineeringConfig:
        self.current_config = ControlEngineeringConfig(**self.base_config.to_dict())
        self.last_adaptation_source = "manual_reset"
        self.last_nudge_delta = {}
        if policy is not None:
            self._apply_to_policy(policy, self.current_config)
        return self.current_config

    def to_status_dict(self) -> Dict[str, Any]:
        return {
            "adaptive_control_enabled": self.adaptive_enabled,
            "base_control_config": self.base_config.to_dict(),
            "adapted_control_config": self.current_config.to_dict(),
            "control_bounds": {k: [float(lo), float(hi)] for k, (lo, hi) in CONTROL_SETTING_BOUNDS.items()},
            "adaptation_stats": {
                "context_key": self.context_key,
                "rl_update_count": int(self.rl_update_count),
                "override_nudge_count": int(self.override_nudge_count),
                "last_adaptation_source": self.last_adaptation_source,
                "last_nudge_delta": dict(self.last_nudge_delta),
                "context_summary": dict(self.context_summary),
            },
        }


__all__ = [
    "CONTROL_SETTING_BOUNDS",
    "PRIOR_LEARNABLE_CONFIG_FIELDS",
    "AdaptiveControlSettingsManager",
    "clamp_control_config",
    "derive_context_control_config",
]
