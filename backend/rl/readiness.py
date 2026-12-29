"""Pre-flight Training Readiness Guard (Fix #1).

Validates robot hardware, environment & domain compatibility, model fit
(accepting HuggingFace-style 'fit' and 'barely_fit', rejecting only 'not_fit'),
and RL training parameters before starting a training run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from backend.physics.control_mixer import compute_derived_metrics
from backend.rl.compute_budget import FitLevel, validate_hardware_model_realism
from backend.rl.reward import validate_reward_expression
from backend.rl.reward_profiles import get_reward_profile
from backend.schemas.models import EnvironmentSpec, RLConfig, RobotSpec, SSHConfig

_VALID_ALGORITHMS = frozenset({"ppo", "sac", "td3", "bc_dagger"})
_MULTIROTOR_CATEGORIES = frozenset({
    "quadrotor_x",
    "quadrotor_plus",
    "hexarotor",
    "octorotor",
    "coaxial",
    "vtol_tiltrotor",
})
_GROUND_CATEGORIES = frozenset({"ugv_rover", "quadruped", "humanoid"})


def _is_finite_pos(val: Any) -> bool:
    try:
        f = float(val)
        return math.isfinite(f) and f > 0.0
    except (TypeError, ValueError):
        return False


def _is_amphibious(robot: RobotSpec) -> bool:
    sp = robot.structure_profile if isinstance(robot.structure_profile, dict) else {}
    return bool(sp.get("amphibious")) or ("amphibious" in str(robot.name or "").lower())


def _extract_water_profile(
    env: EnvironmentSpec,
    real_world_scene: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, float]:
    """Return (has_water, ocean_fraction) across real-world bathymetry and synthetic presets."""
    meta = env.source_metadata if isinstance(env.source_metadata, dict) else {}
    bathy: Optional[Dict[str, Any]] = None
    if isinstance(real_world_scene, dict) and isinstance(real_world_scene.get("bathymetry"), dict):
        bathy = real_world_scene["bathymetry"]
    elif isinstance(meta.get("bathymetry"), dict):
        bathy = meta["bathymetry"]

    if bathy is not None:
        ocean_frac = float(bathy.get("ocean_fraction", 0.0) or 0.0)
        has_marine = bool(bathy.get("has_marine")) or ocean_frac > 0.0
        if has_marine:
            return True, max(0.0, min(1.0, ocean_frac))

    has_water = bool(env.physics.water_enabled) or len(env.water_zones) > 0
    if not has_water:
        return False, 0.0

    # Check if synthetic preset is pure ocean / submerged basin
    ocean_frac = 0.0
    heights = env.terrain.heights or []
    w_lvl = float(env.physics.water_level_m)
    if env.physics.water_enabled and heights:
        below = sum(1 for h in heights if float(h) < w_lvl - 0.05)
        ocean_frac = below / float(len(heights))
    elif env.water_zones:
        bx = max(1.0, float(env.bounds_m[0]) if len(env.bounds_m) >= 1 else 100.0)
        by = max(1.0, float(env.bounds_m[1]) if len(env.bounds_m) >= 2 else 100.0)
        total_area = bx * by
        ocean_area = 0.0
        for wz in env.water_zones:
            if str(wz.kind).lower() in ("ocean", "sea", "marine", "trench", "basin"):
                if len(wz.size) >= 2:
                    ocean_area += max(0.0, float(wz.size[0])) * max(0.0, float(wz.size[1]))
        ocean_frac = max(ocean_frac, min(1.0, ocean_area / total_area))

    if str(meta.get("domain", "")).lower() in ("marine", "ocean", "underwater") and ocean_frac < 0.95 and env.physics.water_enabled:
        if not env.buildings and (not heights or max(float(h) for h in heights) < w_lvl):
            ocean_frac = 1.0

    return True, max(0.0, min(1.0, ocean_frac))


@dataclass
class TrainingReadinessResult:
    """Structured pre-flight readiness check result across robot, environment, model, and parameters."""

    ready: bool
    checks: List[Dict[str, Any]] = field(default_factory=list)
    blocking_issues: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    fit_level: FitLevel = "fit"
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ready": bool(self.ready),
            "checks": list(self.checks),
            "blocking_issues": list(self.blocking_issues),
            "warnings": list(self.warnings),
            "fit_level": self.fit_level,
            "summary": self.summary,
        }


class TrainingReadinessError(ValueError):
    """Raised when starting training fails pre-flight readiness checks."""

    def __init__(self, result: TrainingReadinessResult) -> None:
        self.result = result
        super().__init__(result.summary)

    def to_response_dict(self) -> Dict[str, Any]:
        d = self.result.to_dict()
        d["valid"] = False
        d["ok"] = False
        d["rejected"] = True
        d["reason"] = self.result.summary
        d["detail"] = self.result.summary
        return d


def validate_training_readiness(
    *,
    robot: RobotSpec,
    env: EnvironmentSpec,
    rl_config: RLConfig,
    ssh_connected: bool = False,
    ssh_config: Optional[SSHConfig] = None,
    real_world_scene: Optional[Dict[str, Any]] = None,
    execution_mode: str = "local",
) -> TrainingReadinessResult:
    """Validate all 4 readiness groups: robot, environment, model, and parameters."""
    checks: List[Dict[str, Any]] = []
    blocking: List[Dict[str, Any]] = []
    warnings: List[str] = []

    def _add(group: str, code: str, status: str, message: str) -> None:
        checks.append({"group": group, "code": code, "status": status, "message": message})
        if status == "fail":
            blocking.append({"group": group, "code": code, "message": message})
        elif status == "warn":
            warnings.append(message)

    # ------------------------------------------------------------------
    # Group 1: Robot hardware integrity
    # ------------------------------------------------------------------
    if not str(robot.id or "").strip():
        _add("robot", "missing_robot_id", "fail", "Robot id is missing.")
    else:
        _add("robot", "robot_id", "pass", f"Robot '{robot.id}' selected.")

    if not _is_finite_pos(robot.mass_kg):
        _add("robot", "invalid_mass", "fail", f"Robot mass_kg must be > 0 (got {robot.mass_kg!r}).")
    else:
        _add("robot", "mass", "pass", f"Mass {float(robot.mass_kg):.3f} kg valid.")

    dims = list(robot.dimensions_m or [])
    if len(dims) < 3 or not all(_is_finite_pos(d) for d in dims[:3]):
        _add("robot", "invalid_dimensions", "fail", "Robot dimensions_m must contain 3 positive finite values.")
    else:
        _add("robot", "dimensions", "pass", "Robot dimensions valid.")

    if len(robot.actuators or []) < 1:
        _add("robot", "missing_actuators", "fail", "Robot must define at least one actuator.")
    else:
        _add("robot", "actuators", "pass", f"{len(robot.actuators)} actuator(s) configured.")

    batt = robot.battery
    batt_ok = (
        int(getattr(batt, "cells_s", 0) or 0) >= 1
        and _is_finite_pos(getattr(batt, "capacity_mah", 0.0))
        and _is_finite_pos(getattr(batt, "nominal_voltage_v", 0.0))
    )
    if not batt_ok:
        _add(
            "robot",
            "invalid_battery",
            "fail",
            "Battery requires cells_s >= 1, capacity_mah > 0, and nominal_voltage_v > 0.",
        )
    else:
        _add("robot", "battery", "pass", f"Battery {batt.cells_s}S {batt.capacity_mah:.0f}mAh valid.")

    et = robot.edge_target
    et_ok = (
        _is_finite_pos(getattr(et, "tops", 0.0))
        and _is_finite_pos(getattr(et, "vram_mb", 0.0))
        and int(getattr(et, "target_hz", 0) or 0) >= 1
    )
    if not et_ok:
        _add(
            "robot",
            "invalid_edge_target",
            "fail",
            "Onboard edge_target requires tops > 0, vram_mb > 0, and target_hz >= 1.",
        )
    else:
        _add("robot", "edge_target", "pass", f"Compute target '{et.device_name}' ({et.tops} TOPS) valid.")

    if robot.category in _MULTIROTOR_CATEGORIES:
        dm = robot.derived_metrics
        if dm is None:
            try:
                dm = compute_derived_metrics(robot)
            except Exception:
                dm = None
        hover_twr = float(dm.hover_twr) if dm is not None else 0.0
        if not math.isfinite(hover_twr) or hover_twr < 1.05:
            _add(
                "robot",
                "insufficient_hover_twr",
                "fail",
                f"Aerial multirotor '{robot.name}' has hover_twr={hover_twr:.2f} (< 1.05 required to lift off).",
            )
        else:
            _add("robot", "hover_twr", "pass", f"Hover TWR {hover_twr:.2f} >= 1.05.")

    # ------------------------------------------------------------------
    # Group 2: Environment & domain compatibility
    # ------------------------------------------------------------------
    if not str(env.id or "").strip():
        _add("environment", "missing_env_id", "fail", "Environment id is missing.")
    else:
        _add("environment", "env_id", "pass", f"Environment '{env.id}' selected.")

    bounds = list(env.bounds_m or [])
    if len(bounds) < 3 or not all(_is_finite_pos(b) for b in bounds[:3]):
        _add("environment", "invalid_bounds", "fail", "Environment bounds_m must contain 3 positive finite values.")
        hx = hy = 0.0
    else:
        hx = float(bounds[0]) * 0.5
        hy = float(bounds[1]) * 0.5
        _add("environment", "bounds", "pass", f"Bounds {bounds[0]:.0f}x{bounds[1]:.0f}x{bounds[2]:.0f} m valid.")

    has_scene = bool(str(env.real_world_scene_id or "").strip())
    has_terrain = (
        env.terrain is not None
        and int(env.terrain.grid_size) >= 2
        and _is_finite_pos(env.terrain.size_m)
        and len(env.terrain.heights or []) >= 4
    )
    if not (has_scene or has_terrain):
        _add(
            "environment",
            "missing_terrain",
            "fail",
            "Environment must provide terrain heightfield data or a real_world_scene_id.",
        )
    else:
        _add("environment", "terrain", "pass", "Terrain / real-world scene data present.")

    if rl_config.task != "flight_control" and len(env.waypoints or []) < 1:
        _add(
            "environment",
            "missing_waypoints",
            "fail",
            f"Task '{rl_config.task}' requires at least 1 waypoint.",
        )
    else:
        _add("environment", "waypoints", "pass", f"{len(env.waypoints or [])} waypoint(s) ready.")

    sp = list(env.spawn_position or [])
    if len(sp) < 3 or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in sp[:3]):
        _add("environment", "invalid_spawn", "fail", "Environment spawn_position must contain 3 finite numbers.")
    elif hx > 0.0 and hy > 0.0 and (abs(float(sp[0])) > hx + 1e-6 or abs(float(sp[1])) > hy + 1e-6):
        _add(
            "environment",
            "spawn_out_of_bounds",
            "fail",
            f"Spawn position ({sp[0]:.1f}, {sp[1]:.1f}) lies outside horizontal bounds +/-({hx:.1f}, {hy:.1f}) m.",
        )
    else:
        _add("environment", "spawn_position", "pass", "Spawn position inside environment bounds.")

    has_water, ocean_fraction = _extract_water_profile(env, real_world_scene=real_world_scene)
    if robot.category in ("auv_underwater", "usv_surface"):
        if not has_water:
            _add(
                "environment",
                "marine_requires_water",
                "fail",
                f"Underwater robot '{robot.name}' requires an ocean or water environment.",
            )
        else:
            _add("environment", "domain_compatibility", "pass", "Water environment compatible with AUV.")
    elif robot.category in _GROUND_CATEGORIES and not _is_amphibious(robot):
        if ocean_fraction >= 0.95:
            _add(
                "environment",
                "land_robot_in_open_ocean",
                "fail",
                f"Non-amphibious ground robot '{robot.name}' cannot train in pure open ocean "
                f"({ocean_fraction * 100:.0f}% ocean coverage).",
            )
        else:
            _add("environment", "domain_compatibility", "pass", "Environment compatible with ground robot.")
    else:
        _add("environment", "domain_compatibility", "pass", "Robot and environment domains compatible.")

    # ------------------------------------------------------------------
    # Group 3: Model selection & HuggingFace 3-level fit
    # ------------------------------------------------------------------
    if rl_config.model_selection_mode == "explicit" and rl_config.selected_model_id is not None and not str(rl_config.selected_model_id).strip():
        model_id = ""
    else:
        model_id = str(rl_config.selected_model_id or "").strip() or str(rl_config.policy_type or "").strip()

    fit_level: FitLevel = "not_fit"
    if not model_id:
        _add("model", "missing_model_id", "fail", "No AI model or policy selected.")
    else:
        eff_mode = "remote_ssh" if (execution_mode == "remote_ssh" or rl_config.execution_target == "remote_ssh") else "local"
        realism = validate_hardware_model_realism(
            robot=robot,
            rl_config=rl_config,
            model_id=model_id,
            execution_mode=eff_mode,
        )
        fit_level = realism.fit_level
        if fit_level == "not_fit":
            _add("model", "model_not_fit", "fail", realism.reason)
        elif fit_level == "barely_fit":
            warn_msg = realism.warnings[0] if realism.warnings else realism.reason
            _add("model", "model_barely_fit", "warn", warn_msg)
            for extra_w in realism.warnings[1:]:
                warnings.append(extra_w)
        else:
            _add("model", "model_fit", "pass", realism.reason)

    # ------------------------------------------------------------------
    # Group 4: RL parameters & execution target
    # ------------------------------------------------------------------
    algo = str(rl_config.algorithm or "").lower().strip()
    if algo not in _VALID_ALGORITHMS:
        _add("parameters", "invalid_algorithm", "fail", f"Unsupported RL algorithm '{rl_config.algorithm}'.")
    else:
        _add("parameters", "algorithm", "pass", f"Algorithm '{algo}' valid.")

    lr = float(rl_config.learning_rate)
    if not math.isfinite(lr) or lr <= 0.0 or lr > 0.1:
        _add("parameters", "invalid_learning_rate", "fail", f"learning_rate must satisfy 0 < lr <= 0.1 (got {lr}).")
    else:
        _add("parameters", "learning_rate", "pass", f"learning_rate={lr:g} valid.")

    gamma = float(rl_config.gamma)
    if not math.isfinite(gamma) or gamma < 0.5 or gamma >= 1.0:
        _add("parameters", "invalid_gamma", "fail", f"gamma must satisfy 0.5 <= gamma < 1.0 (got {gamma}).")
    else:
        _add("parameters", "gamma", "pass", f"gamma={gamma:.3f} valid.")

    if int(rl_config.batch_size) < 8:
        _add("parameters", "invalid_batch_size", "fail", f"batch_size must be >= 8 (got {rl_config.batch_size}).")
    else:
        _add("parameters", "batch_size", "pass", f"batch_size={rl_config.batch_size} valid.")

    if int(rl_config.rollout_steps) < 16:
        _add("parameters", "invalid_rollout_steps", "fail", f"rollout_steps must be >= 16 (got {rl_config.rollout_steps}).")
    else:
        _add("parameters", "rollout_steps", "pass", f"rollout_steps={rl_config.rollout_steps} valid.")

    if int(rl_config.max_episode_steps) < 32:
        _add(
            "parameters",
            "invalid_max_episode_steps",
            "fail",
            f"max_episode_steps must be >= 32 (got {rl_config.max_episode_steps}).",
        )
    else:
        _add("parameters", "max_episode_steps", "pass", f"max_episode_steps={rl_config.max_episode_steps} valid.")

    if int(rl_config.num_episodes) < 1:
        _add("parameters", "invalid_num_episodes", "fail", f"num_episodes must be >= 1 (got {rl_config.num_episodes}).")
    else:
        _add("parameters", "num_episodes", "pass", f"num_episodes={rl_config.num_episodes} valid.")

    if not (1 <= int(rl_config.num_envs) <= 64):
        _add("parameters", "invalid_num_envs", "fail", f"num_envs must be in [1, 64] (got {rl_config.num_envs}).")
    else:
        _add("parameters", "num_envs", "pass", f"num_envs={rl_config.num_envs} valid.")

    if not (1 <= int(rl_config.target_sim_hz) <= 240):
        _add(
            "parameters",
            "invalid_target_sim_hz",
            "fail",
            f"target_sim_hz must be in [1, 240] (got {rl_config.target_sim_hz}).",
        )
    else:
        _add("parameters", "target_sim_hz", "pass", f"target_sim_hz={rl_config.target_sim_hz} Hz valid.")

    # Reward configuration checks
    rc = rl_config.reward
    reward_ok = True
    expr = str(rc.custom_expression or "").strip()
    if expr:
        try:
            validate_reward_expression(expr)
        except (ValueError, SyntaxError) as exc:
            reward_ok = False
            _add("parameters", "invalid_reward_expression", "fail", f"Invalid custom reward expression: {exc}")

    if reward_ok:
        active_case_list = list(getattr(rc, "selected_cases", None) or [])
        if not active_case_list and rc.case_id:
            active_case_list = [rc.case_id]
        if active_case_list:
            unknown = [cid for cid in active_case_list if get_reward_profile(cid) is None]
            if unknown:
                _add("parameters", "unknown_reward_profile", "fail", f"Unknown reward profile '{unknown[0]}'.")
            else:
                any_active = False
                for cid in active_case_list:
                    profile = get_reward_profile(cid)
                    assert profile is not None
                    enabled_map = profile.default_enabled_map()
                    enabled_map.update({k: bool(v) for k, v in (rc.component_enabled or {}).items()})
                    weight_map = profile.default_weights_map()
                    weight_map.update({k: float(v) for k, v in (rc.component_weights or {}).items()})
                    if any(
                        enabled_map.get(c.id, True) and abs(float(weight_map.get(c.id, 0.0))) > 1e-9
                        for c in profile.components
                    ):
                        any_active = True
                        break
                if not any_active and not expr:
                    _add(
                        "parameters",
                        "empty_reward_config",
                        "fail",
                        f"Reward profile(s) {active_case_list} have no active non-zero components.",
                    )
                else:
                    label = ", ".join(active_case_list)
                    _add("parameters", "reward_config", "pass", f"Reward profile(s) '{label}' active.")
        else:
            has_legacy_weight = any(
                abs(float(val)) > 1e-9
                for val in (
                    rc.goal_progress_weight,
                    rc.goal_reached_bonus,
                    rc.obstacle_clearance_weight,
                    rc.stability_weight,
                    rc.incident_survival_bonus,
                    rc.human_bc_weight,
                )
            )
            has_custom_comp = any(
                (rc.component_enabled or {}).get(k, True) and abs(float(v)) > 1e-9
                for k, v in (rc.component_weights or {}).items()
            )
            if not (has_legacy_weight or has_custom_comp or expr):
                _add(
                    "parameters",
                    "empty_reward_config",
                    "fail",
                    "Reward configuration must have at least one active non-zero term or custom expression.",
                )
            else:
                _add("parameters", "reward_config", "pass", "Reward configuration valid.")

    if rl_config.execution_target == "remote_ssh":
        if not ssh_connected:
            _add(
                "parameters",
                "ssh_not_connected",
                "fail",
                "execution_target is 'remote_ssh', but no SSH training host is currently connected.",
            )
        else:
            host_label = f" ({ssh_config.host})" if (ssh_config is not None and ssh_config.host) else ""
            _add("parameters", "ssh_connection", "pass", f"Remote SSH host connected{host_label}.")

    ready = len(blocking) == 0
    if ready:
        if fit_level == "barely_fit":
            summary = f"Ready to train (Barely Fit): all checks passed with {len(warnings)} warning(s)."
        elif warnings:
            summary = f"Ready to train with {len(warnings)} warning(s)."
        else:
            summary = "Ready to train: robot, environment, model, and RL parameters all passed."
    else:
        summary = f"Not ready to train ({len(blocking)} blocking issue(s)): {blocking[0]['message']}"

    return TrainingReadinessResult(
        ready=ready,
        checks=checks,
        blocking_issues=blocking,
        warnings=warnings,
        fit_level=fit_level,
        summary=summary,
    )


__all__ = [
    "TrainingReadinessError",
    "TrainingReadinessResult",
    "validate_training_readiness",
]
