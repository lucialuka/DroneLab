"""Component-level physical customization engine for every DroneLab robot category.

Supports:
- multirotor (quadrotor_x, quadrotor_plus, hexarotor, octorotor, coaxial, custom)
- fixed_wing / vtol_tiltrotor
- auv_underwater (marine AUV/ROV)
- ugv_rover (ground/autonomous vehicles)
- quadruped / humanoid (legged robots)

Overrides are stored in both `structure_profile["component_overrides"]` and
(when the active `RobotSpec` schema defines them) the top-level
`base_robot_id` / `component_overrides` fields so this module works seamlessly
both standalone and after schema extensions merge.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from backend.catalog.robot_catalog import get_robot_by_id
from backend.physics.control_mixer import compute_derived_metrics
from backend.schemas.models import ActuatorSpec, RobotSpec

G0 = 9.80665
INCH_TO_M = 0.0254

CategoryGroup = Literal[
    "multirotor",
    "fixed_wing_vtol",
    "marine_auv",
    "ugv_rover",
    "legged",
]

_COMPONENT_ALIASES: Dict[str, str] = {
    "props": "propellers",
    "prop": "propellers",
    "propeller": "propellers",
    "payload": "payload_gimbal",
    "gimbal": "payload_gimbal",
    "camera_gimbal": "payload_gimbal",
    "skids": "landing_gear",
    "gear": "landing_gear",
    "skid": "landing_gear",
    "body": "frame",
    "arm": "arms",
    "wing": "wings",
    "wheel": "wheels",
    "leg": "legs",
    "motor": "motors",
    "thruster": "thrusters",
    "sensor": "sensors",
}

_BODY_COMPONENT_BY_GROUP: Dict[CategoryGroup, str] = {
    "multirotor": "frame",
    "fixed_wing_vtol": "fuselage",
    "marine_auv": "hull",
    "ugv_rover": "chassis",
    "legged": "torso",
}

_ALLOWED_COMPONENTS_BY_GROUP: Dict[CategoryGroup, Tuple[str, ...]] = {
    "multirotor": ("frame", "arms", "motors", "propellers", "battery", "payload_gimbal", "sensors", "landing_gear"),
    "fixed_wing_vtol": ("fuselage", "wings", "motors", "propellers", "battery", "payload_gimbal", "sensors"),
    "marine_auv": ("hull", "thrusters", "propellers", "battery", "payload_gimbal", "sensors"),
    "ugv_rover": ("chassis", "wheels", "motors", "battery", "payload_gimbal", "sensors"),
    "legged": ("torso", "legs", "motors", "battery", "payload_gimbal", "sensors"),
}

_COMPONENT_META: Dict[str, Dict[str, Any]] = {
    "frame": {"label": "Frame", "icon": "box", "supports_per_actuator": False},
    "fuselage": {"label": "Fuselage", "icon": "box", "supports_per_actuator": False},
    "hull": {"label": "Pressure Hull", "icon": "box", "supports_per_actuator": False},
    "chassis": {"label": "Chassis", "icon": "box", "supports_per_actuator": False},
    "torso": {"label": "Torso", "icon": "box", "supports_per_actuator": False},
    "arms": {"label": "Arms & Guards", "icon": "git-branch", "supports_per_actuator": False},
    "wings": {"label": "Wings & Spar", "icon": "wind", "supports_per_actuator": False},
    "wheels": {"label": "Wheels & Suspension", "icon": "circle", "supports_per_actuator": False},
    "legs": {"label": "Legs & Feet", "icon": "footprints", "supports_per_actuator": False},
    "motors": {"label": "Motors", "icon": "cpu", "supports_per_actuator": True},
    "thrusters": {"label": "Thrusters", "icon": "cpu", "supports_per_actuator": True},
    "propellers": {"label": "Propellers", "icon": "fan", "supports_per_actuator": True},
    "battery": {"label": "Battery Pack", "icon": "battery-charging", "supports_per_actuator": False},
    "payload_gimbal": {"label": "Payload & Gimbal", "icon": "camera", "supports_per_actuator": False},
    "sensors": {"label": "Sensors", "icon": "radar", "supports_per_actuator": False},
    "landing_gear": {"label": "Landing Gear", "icon": "anchor", "supports_per_actuator": False},
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_category_group(robot: RobotSpec) -> CategoryGroup:
    cat = robot.category
    if cat in ("fixed_wing", "vtol_tiltrotor"):
        return "fixed_wing_vtol"
    if cat in ("auv_underwater", "usv_surface"):
        return "marine_auv"
    if cat == "ugv_rover":
        return "ugv_rover"
    if cat in ("quadruped", "humanoid"):
        return "legged"
    return "multirotor"


def get_body_component_id(robot: RobotSpec) -> str:
    return _BODY_COMPONENT_BY_GROUP[get_category_group(robot)]


def get_base_robot_id(robot: RobotSpec) -> str:
    direct = getattr(robot, "base_robot_id", None)
    if direct:
        return str(direct)
    sp = robot.structure_profile if isinstance(robot.structure_profile, dict) else {}
    sp_base = sp.get("base_robot_id")
    if sp_base:
        return str(sp_base)
    return robot.id


def get_component_overrides(robot: RobotSpec) -> Dict[str, Dict[str, Any]]:
    sp = robot.structure_profile if isinstance(robot.structure_profile, dict) else {}
    merged: Dict[str, Dict[str, Any]] = {}
    sp_ov = sp.get("component_overrides")
    if isinstance(sp_ov, dict):
        for k, v in sp_ov.items():
            if isinstance(v, dict):
                merged[str(k)] = copy.deepcopy(v)
    direct = getattr(robot, "component_overrides", None)
    if isinstance(direct, dict):
        for k, v in direct.items():
            if isinstance(v, dict):
                cur = merged.setdefault(str(k), {})
                cur.update(copy.deepcopy(v))
    return merged


def is_robot_customized(robot: RobotSpec) -> bool:
    return bool(get_component_overrides(robot))


def _resolve_component_id(robot: RobotSpec, raw_component_id: str) -> str:
    group = get_category_group(robot)
    allowed = _ALLOWED_COMPONENTS_BY_GROUP[group]
    cid = (raw_component_id or "").strip().lower().replace("-", "_").replace(" ", "_")
    if cid in allowed:
        return cid
    alias = _COMPONENT_ALIASES.get(cid)
    if alias == "frame" and group != "multirotor":
        return _BODY_COMPONENT_BY_GROUP[group]
    if alias == "motors" and group == "marine_auv":
        return "thrusters"
    if alias and alias in allowed:
        return alias
    raise ValueError(
        f"Unknown or unsupported component '{raw_component_id}' for robot category '{robot.category}'. "
        f"Supported: {', '.join(allowed)}."
    )


def _num_param(
    key: str,
    label: str,
    value: float,
    min_v: float,
    max_v: float,
    step: float,
    unit: str,
) -> Dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "value": round(float(value), 5),
        "min": min_v,
        "max": max_v,
        "step": step,
        "unit": unit,
        "kind": "number",
    }


def _bool_param(key: str, label: str, value: bool) -> Dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "value": bool(value),
        "min": None,
        "max": None,
        "step": None,
        "unit": "",
        "kind": "boolean",
    }


def _choice_param(
    key: str,
    label: str,
    value: Any,
    choices: Sequence[Any],
    unit: str = "",
) -> Dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "value": value,
        "min": None,
        "max": None,
        "step": None,
        "unit": unit,
        "kind": "choice",
        "choices": list(choices),
    }


def _validate_num(raw: Any, key: str, lo: float, hi: float) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"Parameter '{key}' must be a number between {lo} and {hi}.")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{key}' must be a number.") from exc
    if not math.isfinite(val) or not (lo <= val <= hi):
        raise ValueError(f"Parameter '{key}' must be between {lo} and {hi} (got {val}).")
    return val


def _validate_bool(raw: Any, key: str) -> bool:
    if isinstance(raw, bool):
        return raw
    raise ValueError(f"Parameter '{key}' must be a boolean.")


def _validate_choice(raw: Any, key: str, choices: Sequence[Any]) -> Any:
    if isinstance(raw, bool):
        raise ValueError(f"Parameter '{key}' must be one of {list(choices)}.")
    try:
        val = int(round(float(raw)))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{key}' must be one of {list(choices)}.") from exc
    if val not in choices:
        raise ValueError(f"Parameter '{key}' must be one of {list(choices)} (got {raw}).")
    return val


def _scale_inertia_dims(
    inertia: List[List[float]],
    sx: float,
    sy: float,
    sz: float,
    mass_ratio: float = 1.0,
) -> List[List[float]]:
    out = [[float(v) for v in row] for row in inertia]
    diag_scales = (
        mass_ratio * 0.5 * (sy * sy + sz * sz),
        mass_ratio * 0.5 * (sx * sx + sz * sz),
        mass_ratio * 0.5 * (sx * sx + sy * sy),
    )
    pair_scales = (sx, sy, sz)
    for i in range(3):
        for j in range(3):
            if i == j:
                out[i][j] = round(max(1e-6, out[i][j] * diag_scales[i]), 7)
            else:
                out[i][j] = round(out[i][j] * mass_ratio * pair_scales[i] * pair_scales[j], 7)
    return out


def _scale_inertia_radial(inertia: List[List[float]], r_ratio: float) -> List[List[float]]:
    factor = r_ratio * r_ratio
    out: List[List[float]] = []
    for i, row in enumerate(inertia):
        new_row: List[float] = []
        for j, v in enumerate(row):
            scaled = float(v) * factor
            new_row.append(round(max(1e-6, scaled), 7) if i == j else round(scaled, 7))
        out.append(new_row)
    return out


def _scale_frontal_areas(areas: List[float], sx: float, sy: float, sz: float) -> List[float]:
    ax = float(areas[0]) if len(areas) > 0 else 0.05
    ay = float(areas[1]) if len(areas) > 1 else 0.05
    az = float(areas[2]) if len(areas) > 2 else 0.1
    return [
        round(max(1e-4, ax * sy * sz), 5),
        round(max(1e-4, ay * sx * sz), 5),
        round(max(1e-4, az * sx * sy), 5),
    ]


def _target_actuators_for(
    robot: RobotSpec,
    component_id: str,
    actuator_ids: Optional[List[str]] = None,
) -> List[ActuatorSpec]:
    if actuator_ids:
        wanted = [str(aid) for aid in actuator_ids]
        by_id = {a.id: a for a in robot.actuators}
        missing = [aid for aid in wanted if aid not in by_id]
        if missing:
            raise ValueError(f"Unknown actuator_ids for robot '{robot.id}': {', '.join(missing)}.")
        return [by_id[aid] for aid in wanted]

    group = get_category_group(robot)
    if component_id == "propellers":
        matches = [a for a in robot.actuators if a.type in ("rotor", "thruster")]
    elif component_id == "thrusters" or group == "marine_auv":
        matches = [a for a in robot.actuators if a.type == "thruster"]
    elif group == "ugv_rover":
        matches = [a for a in robot.actuators if a.type == "wheel"]
    elif group == "legged":
        matches = [a for a in robot.actuators if a.type == "joint"]
    else:
        matches = [a for a in robot.actuators if a.type in ("rotor", "thruster")]
    return matches or list(robot.actuators)


def _current_arm_length(robot: RobotSpec) -> float:
    rotors = [a for a in robot.actuators if a.type in ("rotor", "thruster")]
    radii = [math.hypot(float(a.position[0]), float(a.position[1])) for a in rotors]
    radii = [r for r in radii if r > 1e-4]
    if radii:
        return round(max(radii), 4)
    return round(max(0.03, float(robot.wheelbase_m) * 0.5), 4)


def _current_arm_z(robot: RobotSpec, overrides: Dict[str, Dict[str, Any]]) -> float:
    group = get_category_group(robot)
    cid = "wings" if group == "fixed_wing_vtol" else "arms"
    ov = overrides.get(cid, {})
    if isinstance(ov.get("arm_z_offset_m"), (int, float)):
        return float(ov["arm_z_offset_m"])
    rotors = [a for a in robot.actuators if a.type in ("rotor", "thruster")]
    if rotors:
        return round(sum(float(a.position[2]) for a in rotors) / len(rotors), 4)
    return 0.0


def _current_wingspan(robot: RobotSpec) -> float:
    sp = robot.structure_profile if isinstance(robot.structure_profile, dict) else {}
    raw = sp.get("wing_span_m")
    if isinstance(raw, (int, float)) and raw > 0:
        return float(raw)
    return max(0.3, float(robot.dimensions_m[1]))


def _current_wheel_radius(robot: RobotSpec) -> float:
    sp = robot.structure_profile if isinstance(robot.structure_profile, dict) else {}
    raw = sp.get("wheel_radius_m")
    if isinstance(raw, (int, float)) and raw > 0:
        return float(raw)
    wheels = [a for a in robot.actuators if a.type == "wheel"]
    if wheels:
        return max(0.03, float(wheels[0].prop_diameter_m) * 0.5)
    return 0.1


def _current_track_width(robot: RobotSpec) -> float:
    sp = robot.structure_profile if isinstance(robot.structure_profile, dict) else {}
    raw = sp.get("track_width_m")
    if isinstance(raw, (int, float)) and raw > 0:
        return float(raw)
    pts = [abs(float(a.position[1])) for a in robot.actuators if a.type in ("wheel", "joint")]
    if pts and max(pts) > 1e-4:
        return round(2.0 * max(pts), 4)
    return max(0.1, float(robot.dimensions_m[1]) * 0.85)


def _current_leg_height(robot: RobotSpec, overrides: Dict[str, Dict[str, Any]]) -> float:
    ov = overrides.get("legs", {})
    if isinstance(ov.get("leg_height_m"), (int, float)):
        return float(ov["leg_height_m"])
    factor = 0.55 if robot.category == "humanoid" else 0.72
    return round(max(0.15, float(robot.dimensions_m[2]) * factor), 3)


def _current_skid_dims(robot: RobotSpec, overrides: Dict[str, Dict[str, Any]]) -> Tuple[float, float, float]:
    ov = overrides.get("landing_gear", {})
    h = float(ov.get("skid_height_m", round(max(0.04, float(robot.dimensions_m[2]) * 0.55), 3)))
    w = float(ov.get("skid_width_m", round(max(0.08, float(robot.dimensions_m[1]) * 0.5), 3)))
    l = float(ov.get("skid_length_m", round(max(0.10, float(robot.dimensions_m[0]) * 0.6), 3)))
    return h, w, l


def _default_body_updates(
    dims: List[float],
    mass_kg: float,
    inertia: List[List[float]],
    areas: List[float],
    buoyancy: float,
) -> Dict[str, Any]:
    return {
        "dimensions_m": [round(float(v), 4) for v in dims],
        "mass_kg": round(float(mass_kg), 4),
        "inertia_matrix": inertia,
        "frontal_areas_m2": areas,
        "buoyancy_volume_m3": round(float(buoyancy), 6),
    }


def _record_change(changes: Dict[str, Dict[str, Any]], key: str, before: Any, after: Any) -> None:
    if isinstance(before, float) and isinstance(after, float):
        if abs(before - after) < 1e-9:
            return
        changes[key] = {"before": round(before, 6), "after": round(after, 6)}
        return
    if before != after:
        changes[key] = {"before": before, "after": after}


def _format_diff_summary(label: str, changes: Dict[str, Dict[str, Any]], applied: Dict[str, Any]) -> str:
    if changes:
        parts = [f"{k}: {v['before']} -> {v['after']}" for k, v in list(changes.items())[:5]]
        return f"Updated {label} ({', '.join(parts)})"
    if applied:
        parts = [f"{k}={v}" for k, v in list(applied.items())[:5]]
        return f"Updated {label} ({', '.join(parts)})"
    return f"Updated {label}"


def _write_metadata_updates(
    robot: RobotSpec,
    sp: Dict[str, Any],
    base_id: str,
    overrides: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    sp_out = copy.deepcopy(sp)
    sp_out["base_robot_id"] = base_id
    sp_out["component_overrides"] = copy.deepcopy(overrides)
    meta_updates: Dict[str, Any] = {"structure_profile": sp_out}
    if "base_robot_id" in RobotSpec.model_fields:
        meta_updates["base_robot_id"] = base_id
    if "component_overrides" in RobotSpec.model_fields:
        meta_updates["component_overrides"] = copy.deepcopy(overrides)
    return meta_updates


def _build_component_descriptor(robot: RobotSpec, cid: str, overrides: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    sp = robot.structure_profile if isinstance(robot.structure_profile, dict) else {}
    meta = _COMPONENT_META[cid]
    dims = robot.dimensions_m
    ov = overrides.get(cid, {})
    dm = robot.derived_metrics or compute_derived_metrics(robot)

    if cid in ("frame", "fuselage", "hull", "chassis", "torso"):
        params = [
            _num_param("length_m", "Length", dims[0], 0.05, 8.0, 0.001, "m"),
            _num_param("width_m", "Width", dims[1], 0.05, 8.0, 0.001, "m"),
            _num_param("height_m", "Height", dims[2], 0.02, 4.0, 0.001, "m"),
            _num_param("mass_kg", "Airframe / Body Mass", robot.mass_kg, 0.02, 500.0, 0.05, "kg"),
        ]
        if cid == "hull":
            params.append(
                _num_param("buoyancy_volume_m3", "Buoyancy Volume", robot.buoyancy_volume_m3, 0.0005, 2.0, 0.0005, "m³")
            )
            summary = f"{dims[0]:.2f}×{dims[1]:.2f}×{dims[2]:.2f} m, {robot.mass_kg:.2f} kg, {robot.buoyancy_volume_m3:.4f} m³"
        else:
            summary = f"{dims[0]:.2f}×{dims[1]:.2f}×{dims[2]:.2f} m, {robot.mass_kg:.2f} kg"

    elif cid == "arms":
        arm_len = _current_arm_length(robot)
        arm_thick = float(ov.get("arm_thickness_mm", round(max(4.0, min(60.0, arm_len * 64.0)), 1)))
        arm_z = _current_arm_z(robot, overrides)
        prop_guard = bool(sp.get("prop_guard", False))
        params = [
            _num_param("arm_length_m", "Arm Length", arm_len, 0.03, 3.0, 0.005, "m"),
            _num_param("arm_thickness_mm", "Arm Thickness", arm_thick, 2.0, 120.0, 0.5, "mm"),
            _num_param("arm_z_offset_m", "Arm Z Offset", arm_z, -0.5, 0.5, 0.005, "m"),
            _bool_param("prop_guard", "Propeller Guards", prop_guard),
        ]
        guard_txt = "guards on" if prop_guard else "no guards"
        summary = f"Arm {arm_len:.3f} m (WB {robot.wheelbase_m:.2f} m), {guard_txt}"

    elif cid == "wings":
        span = _current_wingspan(robot)
        thick = float(ov.get("arm_thickness_mm", round(max(8.0, min(120.0, span * 16.0)), 1)))
        z_off = _current_arm_z(robot, overrides)
        prop_guard = bool(sp.get("prop_guard", False))
        params = [
            _num_param("wingspan_m", "Wingspan", span, 0.3, 12.0, 0.05, "m"),
            _num_param("arm_thickness_mm", "Spar Thickness", thick, 4.0, 150.0, 1.0, "mm"),
            _num_param("arm_z_offset_m", "Wing Z Offset", z_off, -0.5, 0.5, 0.01, "m"),
            _bool_param("prop_guard", "Prop Guards / Shrouds", prop_guard),
        ]
        summary = f"Wingspan {span:.2f} m"

    elif cid in ("motors", "thrusters"):
        acts = _target_actuators_for(robot, cid)
        ref = acts[0] if acts else ActuatorSpec()
        bell = float(ov.get("bell_scale", 1.0))
        params = [
            _num_param("kv_rpm_per_v", "KV Rating", ref.kv_rpm_per_v, 20.0, 30000.0, 10.0, "KV"),
            _num_param("max_rpm", "Max RPM", ref.max_rpm, 100.0, 60000.0, 100.0, "RPM"),
            _num_param("max_current_a", "Max Current", ref.max_current_a, 0.1, 2000.0, 0.5, "A"),
            _num_param("motor_time_constant_s", "Time Constant", ref.motor_time_constant_s, 0.001, 2.0, 0.002, "s"),
            _num_param("winding_resistance_ohm", "Winding Resistance", ref.winding_resistance_ohm, 0.005, 10.0, 0.005, "Ω"),
            _num_param("bell_scale", "Bell / Housing Scale", bell, 0.5, 2.5, 0.05, "×"),
        ]
        summary = f"{len(acts)}× {ref.kv_rpm_per_v:.0f} KV, {ref.max_rpm:.0f} RPM"

    elif cid == "propellers":
        acts = _target_actuators_for(robot, cid)
        ref = acts[0] if acts else ActuatorSpec()
        diam_in = ref.prop_diameter_m / INCH_TO_M
        params = [
            _num_param("prop_diameter_m", "Diameter", ref.prop_diameter_m, 0.02, 3.0, 0.005, "m"),
            _num_param("prop_pitch_m", "Pitch", ref.prop_pitch_m, 0.005, 2.0, 0.005, "m"),
            _choice_param("blade_count", "Blade Count", int(ref.blade_count), [2, 3, 4], "blades"),
            _num_param("thrust_to_weight", "Thrust-to-Weight", dm.hover_twr, 1.05, 10.0, 0.05, ":1"),
        ]
        summary = f'{diam_in:.1f}" {ref.blade_count}-blade, TWR {dm.hover_twr:.2f}'

    elif cid == "battery":
        b = robot.battery
        mount_z = float(ov.get("mount_z_offset_m", 0.0))
        pack_scale = float(ov.get("pack_scale", 1.0))
        params = [
            _num_param("cells_s", "Series Cells", b.cells_s, 1, 24, 1, "S"),
            _num_param("capacity_mah", "Capacity", b.capacity_mah, 50.0, 500000.0, 100.0, "mAh"),
            _num_param("c_rating", "C-Rating", b.c_rating, 1.0, 300.0, 5.0, "C"),
            _num_param("mount_z_offset_m", "Mount Z Offset", mount_z, -0.5, 0.5, 0.005, "m"),
            _num_param("pack_scale", "Pack Scale", pack_scale, 0.5, 2.5, 0.05, "×"),
        ]
        summary = f"{b.cells_s}S {b.capacity_mah:.0f} mAh ({b.nominal_voltage_v:.1f} V)"

    elif cid == "payload_gimbal":
        mx = float(ov.get("mount_x_offset_m", 0.0))
        mz = float(ov.get("mount_z_offset_m", 0.0))
        gscale = float(ov.get("gimbal_scale", 1.0))
        params = [
            _num_param("payload_kg", "Payload Mass", robot.payload_kg, 0.0, 200.0, 0.05, "kg"),
            _num_param("mount_x_offset_m", "Mount X Offset", mx, -1.5, 1.5, 0.005, "m"),
            _num_param("mount_z_offset_m", "Mount Z Offset", mz, -1.0, 1.0, 0.005, "m"),
            _num_param("camera_fov_deg", "Camera FOV", robot.sensors.camera_fov_deg, 20.0, 180.0, 1.0, "°"),
            _num_param("gimbal_scale", "Gimbal Scale", gscale, 0.4, 2.5, 0.05, "×"),
        ]
        summary = f"{robot.payload_kg:.2f} kg, FOV {robot.sensors.camera_fov_deg:.0f}°"

    elif cid == "sensors":
        s = robot.sensors
        mast_h = float(ov.get("mast_height_m", 0.0))
        params = [
            _bool_param("lidar_enabled", "LiDAR Enabled", s.lidar_enabled),
            _num_param("lidar_rays", "LiDAR Rays", s.lidar_rays, 4, 360, 4, "rays"),
            _num_param("lidar_max_range_m", "LiDAR Range", s.lidar_max_range_m, 1.0, 500.0, 1.0, "m"),
            _num_param("lidar_fov_deg", "LiDAR FOV", s.lidar_fov_deg, 10.0, 360.0, 5.0, "°"),
            _num_param("mast_height_m", "Sensor Mast Height", mast_h, 0.0, 0.8, 0.01, "m"),
            _bool_param("camera_enabled", "Camera Enabled", s.camera_enabled),
        ]
        summary = f"LiDAR {'on' if s.lidar_enabled else 'off'} ({s.lidar_rays} rays), cam {'on' if s.camera_enabled else 'off'}"

    elif cid == "landing_gear":
        skid_h, skid_w, skid_l = _current_skid_dims(robot, overrides)
        params = [
            _num_param("skid_height_m", "Skid Height", skid_h, 0.02, 1.0, 0.01, "m"),
            _num_param("skid_width_m", "Skid Width", skid_w, 0.05, 2.0, 0.01, "m"),
            _num_param("skid_length_m", "Skid Length", skid_l, 0.05, 2.5, 0.01, "m"),
        ]
        summary = f"{skid_h:.2f} m tall, {skid_w:.2f}×{skid_l:.2f} m stance"

    elif cid == "wheels":
        wr = _current_wheel_radius(robot)
        ww = float(ov.get("wheel_width_m", round(wr * 0.65, 3)))
        wb = float(robot.wheelbase_m)
        tw = _current_track_width(robot)
        steer = float(ov.get("max_steer_rad", sp.get("max_steer_rad", 0.55)))
        params = [
            _num_param("wheel_radius_m", "Wheel Radius", wr, 0.03, 1.0, 0.005, "m"),
            _num_param("wheel_width_m", "Wheel Width", ww, 0.01, 0.6, 0.005, "m"),
            _num_param("wheelbase_m", "Wheelbase", wb, 0.1, 5.0, 0.01, "m"),
            _num_param("track_width_m", "Track Width", tw, 0.1, 4.0, 0.01, "m"),
            _num_param("ground_friction", "Ground Friction", robot.ground_friction, 0.1, 2.0, 0.05, ""),
            _num_param("max_steer_rad", "Max Steer Angle", steer, 0.1, 1.2, 0.02, "rad"),
        ]
        summary = f"r={wr:.3f} m, WB {wb:.2f} m, track {tw:.2f} m"

    elif cid == "legs":
        lh = _current_leg_height(robot, overrides)
        sw = _current_track_width(robot)
        max_spd = float(sp.get("max_speed_mps", 2.0))
        foot_l = float(ov.get("foot_length_m", sp.get("foot_length_m", 0.22 if robot.category == "humanoid" else 0.06)))
        params = [
            _num_param("leg_height_m", "Leg Height", lh, 0.15, 2.5, 0.01, "m"),
            _num_param("stance_width_m", "Stance Width", sw, 0.08, 1.5, 0.01, "m"),
            _num_param("max_speed_mps", "Max Walk Speed", max_spd, 0.2, 12.0, 0.1, "m/s"),
            _num_param("foot_length_m", "Foot Length", foot_l, 0.03, 0.6, 0.005, "m"),
        ]
        summary = f"{lh:.2f} m legs, stance {sw:.2f} m, {max_spd:.1f} m/s"

    else:
        raise ValueError(f"Unhandled component descriptor '{cid}'.")

    return {
        "id": cid,
        "label": meta["label"],
        "icon": meta["icon"],
        "summary": summary,
        "supports_per_actuator": bool(meta["supports_per_actuator"]),
        "params": params,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_robot_components(robot: RobotSpec) -> List[Dict[str, Any]]:
    """Return ordered list of clean, UI-ready component descriptors for `robot`."""
    group = get_category_group(robot)
    sp = robot.structure_profile if isinstance(robot.structure_profile, dict) else {}
    overrides = get_component_overrides(robot)
    allowed = list(_ALLOWED_COMPONENTS_BY_GROUP[group])
    if group == "multirotor" and sp.get("landing_gear") == "none":
        allowed = [cid for cid in allowed if cid != "landing_gear"]
    return [_build_component_descriptor(robot, cid, overrides) for cid in allowed]


def apply_component_customization(
    robot: RobotSpec,
    component_id: str,
    params: Dict[str, Any],
    actuator_ids: Optional[List[str]] = None,
    variant_name: Optional[str] = None,
) -> Tuple[RobotSpec, Dict[str, Any]]:
    """Apply physical customization overrides to a robot component and recompute metrics."""
    if not isinstance(params, dict) or not params:
        raise ValueError("params must be a non-empty dictionary.")

    cid = _resolve_component_id(robot, component_id)
    base_id = get_base_robot_id(robot)
    overrides = get_component_overrides(robot)
    comp_ov = dict(overrides.get(cid, {}))
    sp = copy.deepcopy(robot.structure_profile if isinstance(robot.structure_profile, dict) else {})
    updates: Dict[str, Any] = {}
    clean_params: Dict[str, Any] = {}
    changes: Dict[str, Dict[str, Any]] = {}

    if variant_name is not None:
        cleaned_name = str(variant_name).strip()[:80]
        if cleaned_name:
            _record_change(changes, "name", robot.name, cleaned_name)
            updates["name"] = cleaned_name

    old_dims = [float(robot.dimensions_m[i]) for i in range(3)]
    old_mass = float(robot.mass_kg)
    old_areas = [float(v) for v in robot.frontal_areas_m2]
    old_inertia = [[float(v) for v in row] for row in robot.inertia_matrix]
    old_buoy = float(robot.buoyancy_volume_m3)

    if cid in ("frame", "fuselage", "hull", "chassis", "torso"):
        new_dims = list(old_dims)
        new_mass = old_mass
        new_buoy = old_buoy
        bounds = {
            "length_m": (0.05, 8.0),
            "width_m": (0.05, 8.0),
            "height_m": (0.02, 4.0),
            "mass_kg": (0.02, 500.0),
        }
        if cid == "hull":
            bounds["buoyancy_volume_m3"] = (0.0005, 2.0)

        for key, raw in params.items():
            if key not in bounds:
                raise ValueError(f"Unsupported parameter '{key}' for component '{cid}'.")
            val = _validate_num(raw, key, *bounds[key])
            clean_params[key] = round(val, 6)
            if key == "length_m":
                new_dims[0] = val
            elif key == "width_m":
                new_dims[1] = val
            elif key == "height_m":
                new_dims[2] = val
            elif key == "mass_kg":
                new_mass = val
            elif key == "buoyancy_volume_m3":
                new_buoy = val

        sx = new_dims[0] / max(1e-4, old_dims[0])
        sy = new_dims[1] / max(1e-4, old_dims[1])
        sz = new_dims[2] / max(1e-4, old_dims[2])
        mass_ratio = new_mass / max(1e-4, old_mass)
        if cid == "hull" and "buoyancy_volume_m3" not in clean_params and (sx != 1.0 or sy != 1.0 or sz != 1.0):
            new_buoy = max(0.0005, min(2.0, old_buoy * sx * sy * sz))
        if cid == "fuselage" and "length_m" in clean_params:
            sp["fuselage_length_m"] = round(new_dims[0], 4)

        new_inertia = _scale_inertia_dims(old_inertia, sx, sy, sz, mass_ratio=mass_ratio)
        new_areas = _scale_frontal_areas(old_areas, sx, sy, sz)
        updates.update(_default_body_updates(new_dims, new_mass, new_inertia, new_areas, new_buoy))
        _record_change(changes, "dimensions_m", [round(v, 4) for v in old_dims], [round(v, 4) for v in new_dims])
        _record_change(changes, "mass_kg", old_mass, round(new_mass, 4))
        _record_change(changes, "buoyancy_volume_m3", old_buoy, round(new_buoy, 6))
        _record_change(changes, "inertia_diag", [round(old_inertia[i][i], 6) for i in range(3)], [round(new_inertia[i][i], 6) for i in range(3)])
        comp_ov.update(clean_params)

    elif cid == "arms":
        old_arm = _current_arm_length(robot)
        old_z = _current_arm_z(robot, overrides)
        new_arm = old_arm
        new_z = old_z
        new_acts = list(robot.actuators)
        new_dims = list(old_dims)
        new_inertia = old_inertia
        new_areas = old_areas

        allowed_keys = {"arm_length_m", "arm_thickness_mm", "arm_z_offset_m", "prop_guard"}
        for key, raw in params.items():
            if key not in allowed_keys:
                raise ValueError(f"Unsupported parameter '{key}' for component 'arms'.")
            if key == "arm_length_m":
                new_arm = _validate_num(raw, key, 0.03, 3.0)
                clean_params[key] = round(new_arm, 5)
            elif key == "arm_thickness_mm":
                clean_params[key] = round(_validate_num(raw, key, 2.0, 120.0), 2)
            elif key == "arm_z_offset_m":
                new_z = _validate_num(raw, key, -0.5, 0.5)
                clean_params[key] = round(new_z, 5)
            elif key == "prop_guard":
                clean_params[key] = _validate_bool(raw, key)

        if "arm_length_m" in clean_params:
            ratio = new_arm / max(1e-4, old_arm)
            new_wb = round(2.0 * new_arm, 4)
            _record_change(changes, "arm_length_m", old_arm, round(new_arm, 4))
            _record_change(changes, "wheelbase_m", float(robot.wheelbase_m), new_wb)
            updates["wheelbase_m"] = new_wb
            sp["wheelbase_m"] = new_wb

            updated_acts: List[ActuatorSpec] = []
            for a in new_acts:
                if a.type in ("rotor", "thruster"):
                    ax, ay, az = float(a.position[0]), float(a.position[1]), float(a.position[2])
                    r_xy = math.hypot(ax, ay)
                    if r_xy > 1e-4:
                        ang = math.atan2(ay, ax)
                        nr = r_xy * ratio
                        ax, ay = nr * math.cos(ang), nr * math.sin(ang)
                    updated_acts.append(a.model_copy(update={"position": [round(ax, 5), round(ay, 5), round(az, 5)]}))
                else:
                    updated_acts.append(a)
            new_acts = updated_acts
            new_dims[0] = round(max(0.05, old_dims[0] * ratio), 4)
            new_dims[1] = round(max(0.05, old_dims[1] * ratio), 4)
            new_inertia = _scale_inertia_radial(old_inertia, ratio)
            new_areas = _scale_frontal_areas(old_areas, ratio, ratio, 1.0)
            updates["dimensions_m"] = new_dims
            updates["inertia_matrix"] = new_inertia
            updates["frontal_areas_m2"] = new_areas
            _record_change(changes, "inertia_diag", [round(old_inertia[i][i], 6) for i in range(3)], [round(new_inertia[i][i], 6) for i in range(3)])

        if "arm_z_offset_m" in clean_params:
            dz = new_z - old_z
            new_acts = [
                a.model_copy(
                    update={"position": [a.position[0], a.position[1], round(float(a.position[2]) + dz, 5)]}
                )
                if a.type in ("rotor", "thruster")
                else a
                for a in new_acts
            ]
            _record_change(changes, "arm_z_offset_m", round(old_z, 4), round(new_z, 4))

        if "prop_guard" in clean_params:
            old_guard = bool(sp.get("prop_guard", False))
            sp["prop_guard"] = clean_params["prop_guard"]
            _record_change(changes, "prop_guard", old_guard, clean_params["prop_guard"])

        updates["actuators"] = new_acts
        comp_ov.update(clean_params)

    elif cid == "wings":
        old_span = _current_wingspan(robot)
        old_z = _current_arm_z(robot, overrides)
        new_span = old_span
        new_z = old_z
        new_acts = list(robot.actuators)

        allowed_keys = {"wingspan_m", "arm_thickness_mm", "arm_z_offset_m", "prop_guard"}
        for key, raw in params.items():
            if key not in allowed_keys:
                raise ValueError(f"Unsupported parameter '{key}' for component 'wings'.")
            if key == "wingspan_m":
                new_span = _validate_num(raw, key, 0.3, 12.0)
                clean_params[key] = round(new_span, 4)
            elif key == "arm_thickness_mm":
                clean_params[key] = round(_validate_num(raw, key, 4.0, 150.0), 2)
            elif key == "arm_z_offset_m":
                new_z = _validate_num(raw, key, -0.5, 0.5)
                clean_params[key] = round(new_z, 4)
            elif key == "prop_guard":
                clean_params[key] = _validate_bool(raw, key)

        if "wingspan_m" in clean_params:
            ratio = new_span / max(1e-4, old_span)
            new_dims = [old_dims[0], round(new_span, 4), old_dims[2]]
            updates["dimensions_m"] = new_dims
            updates["wheelbase_m"] = round(new_span, 4)
            sp["wing_span_m"] = round(new_span, 4)
            new_acts = [
                a.model_copy(
                    update={"position": [a.position[0], round(float(a.position[1]) * ratio, 5), a.position[2]]}
                )
                if a.type in ("rotor", "control_surface")
                else a
                for a in new_acts
            ]
            new_inertia = _scale_inertia_dims(old_inertia, 1.0, ratio, 1.0)
            updates["inertia_matrix"] = new_inertia
            updates["frontal_areas_m2"] = _scale_frontal_areas(old_areas, 1.0, ratio, 1.0)
            _record_change(changes, "wingspan_m", round(old_span, 4), round(new_span, 4))

        if "arm_z_offset_m" in clean_params:
            dz = new_z - old_z
            new_acts = [
                a.model_copy(
                    update={"position": [a.position[0], a.position[1], round(float(a.position[2]) + dz, 5)]}
                )
                if a.type in ("rotor", "control_surface")
                else a
                for a in new_acts
            ]
            _record_change(changes, "arm_z_offset_m", round(old_z, 4), round(new_z, 4))

        if "prop_guard" in clean_params:
            _record_change(changes, "prop_guard", bool(sp.get("prop_guard", False)), clean_params["prop_guard"])
            sp["prop_guard"] = clean_params["prop_guard"]

        updates["actuators"] = new_acts
        comp_ov.update(clean_params)

    elif cid in ("motors", "thrusters"):
        bounds = {
            "kv_rpm_per_v": (20.0, 30000.0),
            "max_rpm": (100.0, 60000.0),
            "max_current_a": (0.1, 2000.0),
            "motor_time_constant_s": (0.001, 2.0),
            "winding_resistance_ohm": (0.005, 10.0),
            "bell_scale": (0.5, 2.5),
        }
        act_updates: Dict[str, Any] = {}
        for key, raw in params.items():
            if key not in bounds:
                raise ValueError(f"Unsupported parameter '{key}' for component '{cid}'.")
            val = _validate_num(raw, key, *bounds[key])
            clean_params[key] = round(val, 6)
            if key != "bell_scale":
                act_updates[key] = val

        targets = _target_actuators_for(robot, cid, actuator_ids)
        target_ids = {a.id for a in targets}
        ref = targets[0] if targets else ActuatorSpec()
        for k, v in act_updates.items():
            _record_change(changes, k, getattr(ref, k), round(v, 6))
        if "bell_scale" in clean_params:
            _record_change(changes, "bell_scale", float(comp_ov.get("bell_scale", 1.0)), clean_params["bell_scale"])

        if act_updates:
            updates["actuators"] = [
                a.model_copy(update=act_updates) if a.id in target_ids else a
                for a in robot.actuators
            ]
        if actuator_ids:
            per_act = dict(comp_ov.get("per_actuator", {}))
            for aid in sorted(target_ids):
                merged_a = dict(per_act.get(aid, {}))
                merged_a.update(clean_params)
                per_act[aid] = merged_a
            comp_ov["per_actuator"] = per_act
        else:
            comp_ov.update(clean_params)

    elif cid == "propellers":
        targets = _target_actuators_for(robot, cid, actuator_ids)
        target_ids = {a.id for a in targets}
        if not target_ids:
            raise ValueError(f"No rotor or thruster actuators found on robot '{robot.id}'.")

        allowed_keys = {"prop_diameter_m", "prop_diameter_in", "prop_pitch_m", "blade_count", "thrust_to_weight"}
        target_diam: Optional[float] = None
        target_pitch: Optional[float] = None
        target_blades: Optional[int] = None
        target_twr: Optional[float] = None

        for key, raw in params.items():
            if key not in allowed_keys:
                raise ValueError(f"Unsupported parameter '{key}' for component 'propellers'.")
            if key == "prop_diameter_m":
                target_diam = _validate_num(raw, key, 0.02, 3.0)
                clean_params["prop_diameter_m"] = round(target_diam, 5)
            elif key == "prop_diameter_in":
                diam_in = _validate_num(raw, key, 0.8, 120.0)
                target_diam = diam_in * INCH_TO_M
                clean_params["prop_diameter_in"] = round(diam_in, 3)
                clean_params["prop_diameter_m"] = round(target_diam, 5)
            elif key == "prop_pitch_m":
                target_pitch = _validate_num(raw, key, 0.005, 2.0)
                clean_params["prop_pitch_m"] = round(target_pitch, 5)
            elif key == "blade_count":
                target_blades = int(_validate_choice(raw, key, [2, 3, 4]))
                clean_params["blade_count"] = target_blades
            elif key == "thrust_to_weight":
                target_twr = _validate_num(raw, key, 1.05, 10.0)
                clean_params["thrust_to_weight"] = round(target_twr, 4)

        if target_diam is not None:
            sp["prop_diameter_in"] = round(target_diam / INCH_TO_M, 3)

        new_acts: List[ActuatorSpec] = []
        ref_before = targets[0]
        ref_after: Optional[ActuatorSpec] = None
        total_mass = max(0.01, float(robot.mass_kg) + float(robot.payload_kg))

        for a in robot.actuators:
            if a.id not in target_ids:
                new_acts.append(a)
                continue
            old_d = max(0.02, float(a.prop_diameter_m))
            old_p = max(0.005, float(a.prop_pitch_m))
            old_b = max(2, int(a.blade_count))
            nd = target_diam if target_diam is not None else old_d
            npitch = target_pitch if target_pitch is not None else old_p
            nb = target_blades if target_blades is not None else old_b

            d_ratio = nd / old_d
            old_pd = old_p / old_d
            new_pd = npitch / nd
            pd_ratio = max(0.25, min(4.0, new_pd / max(0.05, old_pd)))
            b_ratio = nb / float(old_b)

            new_kt = float(a.thrust_coeff_kt) * (d_ratio ** 4) * (pd_ratio ** 0.35) * (b_ratio ** 0.55)
            new_kq = float(a.torque_coeff_kq) * (d_ratio ** 5) * (pd_ratio ** 0.65) * (b_ratio ** 0.60)
            new_j = float(a.rotor_inertia_kgm2) * b_ratio * (d_ratio ** 3)

            if target_twr is not None:
                omega_max = max(1.0, float(a.max_rpm) * 2.0 * math.pi / 60.0)
                new_kt = total_mass * G0 * target_twr / max(1, len(target_ids)) / (omega_max * omega_max)
                new_kq = new_kt * nd * 0.08 * (pd_ratio ** 0.35) * (b_ratio ** 0.15)

            new_kt = max(1e-10, min(1.0, new_kt))
            new_kq = max(1e-12, min(1.0, new_kq))
            new_j = max(1e-8, min(1.0, new_j))

            item = a.model_copy(
                update={
                    "prop_diameter_m": round(nd, 5),
                    "prop_pitch_m": round(npitch, 5),
                    "blade_count": nb,
                    "thrust_coeff_kt": new_kt,
                    "torque_coeff_kq": new_kq,
                    "rotor_inertia_kgm2": new_j,
                }
            )
            if ref_after is None:
                ref_after = item
            new_acts.append(item)

        if ref_after is not None:
            _record_change(changes, "prop_diameter_m", ref_before.prop_diameter_m, ref_after.prop_diameter_m)
            _record_change(changes, "prop_pitch_m", ref_before.prop_pitch_m, ref_after.prop_pitch_m)
            _record_change(changes, "blade_count", ref_before.blade_count, ref_after.blade_count)
            _record_change(changes, "thrust_coeff_kt", ref_before.thrust_coeff_kt, ref_after.thrust_coeff_kt)
            _record_change(changes, "torque_coeff_kq", ref_before.torque_coeff_kq, ref_after.torque_coeff_kq)
            _record_change(changes, "rotor_inertia_kgm2", ref_before.rotor_inertia_kgm2, ref_after.rotor_inertia_kgm2)

        updates["actuators"] = new_acts
        if actuator_ids:
            per_act = dict(comp_ov.get("per_actuator", {}))
            for aid in sorted(target_ids):
                merged_a = dict(per_act.get(aid, {}))
                merged_a.update(clean_params)
                per_act[aid] = merged_a
            comp_ov["per_actuator"] = per_act
        else:
            comp_ov.update(clean_params)

    elif cid == "battery":
        b = robot.battery
        batt_updates: Dict[str, Any] = {}
        old_mount_z = float(comp_ov.get("mount_z_offset_m", 0.0))
        allowed_keys = {"cells_s", "capacity_mah", "c_rating", "mount_z_offset_m", "pack_scale"}
        for key, raw in params.items():
            if key not in allowed_keys:
                raise ValueError(f"Unsupported parameter '{key}' for component 'battery'.")
            if key == "cells_s":
                cells = int(round(_validate_num(raw, key, 1, 24)))
                clean_params["cells_s"] = cells
                batt_updates.update(
                    cells_s=cells,
                    nominal_voltage_v=round(cells * 3.7, 2),
                    max_voltage_v=round(cells * 4.2, 2),
                    cutoff_voltage_v=round(cells * 3.3, 2),
                )
            elif key == "capacity_mah":
                val = _validate_num(raw, key, 50.0, 500000.0)
                clean_params["capacity_mah"] = round(val, 2)
                batt_updates["capacity_mah"] = val
            elif key == "c_rating":
                val = _validate_num(raw, key, 1.0, 300.0)
                clean_params["c_rating"] = round(val, 2)
                batt_updates["c_rating"] = val
            elif key == "mount_z_offset_m":
                val = _validate_num(raw, key, -0.5, 0.5)
                clean_params["mount_z_offset_m"] = round(val, 5)
            elif key == "pack_scale":
                clean_params["pack_scale"] = round(_validate_num(raw, key, 0.5, 2.5), 3)

        if batt_updates:
            updates["battery"] = b.model_copy(update=batt_updates)
            _record_change(changes, "cells_s", b.cells_s, batt_updates.get("cells_s", b.cells_s))
            _record_change(changes, "capacity_mah", b.capacity_mah, batt_updates.get("capacity_mah", b.capacity_mah))
            _record_change(changes, "c_rating", b.c_rating, batt_updates.get("c_rating", b.c_rating))
            _record_change(changes, "nominal_voltage_v", b.nominal_voltage_v, batt_updates.get("nominal_voltage_v", b.nominal_voltage_v))

        if "mount_z_offset_m" in clean_params:
            dz = clean_params["mount_z_offset_m"] - old_mount_z
            batt_mass = float(b.battery_mass_kg) if b.battery_mass_kg else old_mass * 0.28
            frac = min(0.6, max(0.05, batt_mass / max(0.01, old_mass + float(robot.payload_kg))))
            new_com = list(robot.com_offset_m)
            new_com[2] = round(float(new_com[2]) + dz * frac, 5)
            updates["com_offset_m"] = new_com
            _record_change(changes, "com_offset_m", list(robot.com_offset_m), new_com)

        comp_ov.update(clean_params)

    elif cid == "payload_gimbal":
        old_payload = float(robot.payload_kg)
        old_mx = float(comp_ov.get("mount_x_offset_m", 0.0))
        old_mz = float(comp_ov.get("mount_z_offset_m", 0.0))
        new_payload = old_payload
        new_mx = old_mx
        new_mz = old_mz

        allowed_keys = {"payload_kg", "mount_x_offset_m", "mount_z_offset_m", "camera_fov_deg", "gimbal_scale"}
        for key, raw in params.items():
            if key not in allowed_keys:
                raise ValueError(f"Unsupported parameter '{key}' for component 'payload_gimbal'.")
            if key == "payload_kg":
                new_payload = _validate_num(raw, key, 0.0, 200.0)
                clean_params["payload_kg"] = round(new_payload, 4)
            elif key == "mount_x_offset_m":
                new_mx = _validate_num(raw, key, -1.5, 1.5)
                clean_params["mount_x_offset_m"] = round(new_mx, 5)
            elif key == "mount_z_offset_m":
                new_mz = _validate_num(raw, key, -1.0, 1.0)
                clean_params["mount_z_offset_m"] = round(new_mz, 5)
            elif key == "camera_fov_deg":
                fov = _validate_num(raw, key, 20.0, 180.0)
                clean_params["camera_fov_deg"] = round(fov, 2)
                updates["sensors"] = robot.sensors.model_copy(update={"camera_fov_deg": fov})
                _record_change(changes, "camera_fov_deg", robot.sensors.camera_fov_deg, round(fov, 2))
            elif key == "gimbal_scale":
                clean_params["gimbal_scale"] = round(_validate_num(raw, key, 0.4, 2.5), 3)

        if any(k in clean_params for k in ("payload_kg", "mount_x_offset_m", "mount_z_offset_m")):
            old_total = max(0.01, old_mass + old_payload)
            new_total = max(0.01, old_mass + new_payload)
            old_com = [float(v) for v in robot.com_offset_m]
            body_cx = (old_com[0] * old_total - old_payload * old_mx) / max(0.01, old_mass)
            body_cz = (old_com[2] * old_total - old_payload * old_mz) / max(0.01, old_mass)
            new_com = [
                round((body_cx * old_mass + new_payload * new_mx) / new_total, 5),
                round(old_com[1], 5),
                round((body_cz * old_mass + new_payload * new_mz) / new_total, 5),
            ]
            updates["payload_kg"] = round(new_payload, 4)
            updates["com_offset_m"] = new_com
            _record_change(changes, "payload_kg", old_payload, round(new_payload, 4))
            _record_change(changes, "com_offset_m", [round(v, 5) for v in old_com], new_com)

        comp_ov.update(clean_params)

    elif cid == "sensors":
        s = robot.sensors
        sensor_updates: Dict[str, Any] = {}
        allowed_keys = {
            "lidar_enabled",
            "lidar_rays",
            "lidar_max_range_m",
            "lidar_fov_deg",
            "mast_height_m",
            "camera_enabled",
        }
        for key, raw in params.items():
            if key not in allowed_keys:
                raise ValueError(f"Unsupported parameter '{key}' for component 'sensors'.")
            if key in ("lidar_enabled", "camera_enabled"):
                val = _validate_bool(raw, key)
                clean_params[key] = val
                sensor_updates[key] = val
            elif key == "lidar_rays":
                val = int(round(_validate_num(raw, key, 4, 360)))
                clean_params[key] = val
                sensor_updates[key] = val
            elif key == "lidar_max_range_m":
                val = _validate_num(raw, key, 1.0, 500.0)
                clean_params[key] = round(val, 2)
                sensor_updates[key] = val
            elif key == "lidar_fov_deg":
                val = _validate_num(raw, key, 10.0, 360.0)
                clean_params[key] = round(val, 2)
                sensor_updates[key] = val
            elif key == "mast_height_m":
                clean_params[key] = round(_validate_num(raw, key, 0.0, 0.8), 4)
                _record_change(changes, "mast_height_m", float(comp_ov.get("mast_height_m", 0.0)), clean_params[key])

        if sensor_updates:
            updates["sensors"] = s.model_copy(update=sensor_updates)
            for k, v in sensor_updates.items():
                _record_change(changes, k, getattr(s, k), v)
        comp_ov.update(clean_params)

    elif cid == "landing_gear":
        old_h, old_w, old_l = _current_skid_dims(robot, overrides)
        new_h, new_w, new_l = old_h, old_w, old_l
        bounds = {
            "skid_height_m": (0.02, 1.0),
            "skid_width_m": (0.05, 2.0),
            "skid_length_m": (0.05, 2.5),
        }
        for key, raw in params.items():
            if key not in bounds:
                raise ValueError(f"Unsupported parameter '{key}' for component 'landing_gear'.")
            val = _validate_num(raw, key, *bounds[key])
            clean_params[key] = round(val, 4)
            if key == "skid_height_m":
                new_h = val
            elif key == "skid_width_m":
                new_w = val
            elif key == "skid_length_m":
                new_l = val

        if "skid_height_m" in clean_params:
            dh = new_h - old_h
            new_dims = [old_dims[0], old_dims[1], round(max(0.04, old_dims[2] + dh), 4)]
            sz = new_dims[2] / max(1e-4, old_dims[2])
            updates["dimensions_m"] = new_dims
            updates["frontal_areas_m2"] = _scale_frontal_areas(old_areas, 1.0, 1.0, sz)
            updates["inertia_matrix"] = _scale_inertia_dims(old_inertia, 1.0, 1.0, sz)
            _record_change(changes, "skid_height_m", round(old_h, 4), round(new_h, 4))
            _record_change(changes, "dimensions_m", [round(v, 4) for v in old_dims], new_dims)
        if "skid_width_m" in clean_params:
            _record_change(changes, "skid_width_m", round(old_w, 4), round(new_w, 4))
        if "skid_length_m" in clean_params:
            _record_change(changes, "skid_length_m", round(old_l, 4), round(new_l, 4))
        comp_ov.update(clean_params)

    elif cid == "wheels":
        old_wr = _current_wheel_radius(robot)
        old_wb = float(robot.wheelbase_m)
        old_tw = _current_track_width(robot)
        new_wr, new_wb, new_tw = old_wr, old_wb, old_tw
        new_dims = list(old_dims)
        new_acts = list(robot.actuators)

        bounds = {
            "wheel_radius_m": (0.03, 1.0),
            "wheel_width_m": (0.01, 0.6),
            "wheelbase_m": (0.1, 5.0),
            "track_width_m": (0.1, 4.0),
            "ground_friction": (0.1, 2.0),
            "max_steer_rad": (0.1, 1.2),
        }
        for key, raw in params.items():
            if key not in bounds:
                raise ValueError(f"Unsupported parameter '{key}' for component 'wheels'.")
            val = _validate_num(raw, key, *bounds[key])
            clean_params[key] = round(val, 5)
            if key == "wheel_radius_m":
                new_wr = val
            elif key == "wheelbase_m":
                new_wb = val
            elif key == "track_width_m":
                new_tw = val
            elif key == "ground_friction":
                updates["ground_friction"] = round(val, 4)
                _record_change(changes, "ground_friction", float(robot.ground_friction), round(val, 4))
            elif key == "max_steer_rad":
                sp["max_steer_rad"] = round(val, 4)
                _record_change(changes, "max_steer_rad", float(comp_ov.get("max_steer_rad", sp.get("max_steer_rad", 0.55))), round(val, 4))

        if "wheel_radius_m" in clean_params:
            dr = new_wr - old_wr
            sp["wheel_radius_m"] = round(new_wr, 4)
            new_dims[2] = round(max(0.05, old_dims[2] + dr), 4)
            new_acts = [
                a.model_copy(
                    update={
                        "prop_diameter_m": round(2.0 * new_wr, 4),
                        "position": [a.position[0], a.position[1], round(float(a.position[2]) - dr * 0.5, 5)],
                    }
                )
                if a.type == "wheel"
                else a
                for a in new_acts
            ]
            _record_change(changes, "wheel_radius_m", round(old_wr, 4), round(new_wr, 4))

        if "wheelbase_m" in clean_params:
            ratio_x = new_wb / max(1e-4, old_wb)
            updates["wheelbase_m"] = round(new_wb, 4)
            new_dims[0] = round(max(new_wb, old_dims[0] + (new_wb - old_wb)), 4)
            new_acts = [
                a.model_copy(
                    update={"position": [round(float(a.position[0]) * ratio_x, 5), a.position[1], a.position[2]]}
                )
                if a.type == "wheel"
                else a
                for a in new_acts
            ]
            _record_change(changes, "wheelbase_m", round(old_wb, 4), round(new_wb, 4))

        if "track_width_m" in clean_params:
            ratio_y = new_tw / max(1e-4, old_tw)
            sp["track_width_m"] = round(new_tw, 4)
            new_dims[1] = round(max(new_tw, old_dims[1] + (new_tw - old_tw)), 4)
            new_acts = [
                a.model_copy(
                    update={"position": [a.position[0], round(float(a.position[1]) * ratio_y, 5), a.position[2]]}
                )
                if a.type == "wheel"
                else a
                for a in new_acts
            ]
            _record_change(changes, "track_width_m", round(old_tw, 4), round(new_tw, 4))

        if new_dims != old_dims:
            sx = new_dims[0] / max(1e-4, old_dims[0])
            sy = new_dims[1] / max(1e-4, old_dims[1])
            sz = new_dims[2] / max(1e-4, old_dims[2])
            updates["dimensions_m"] = new_dims
            updates["frontal_areas_m2"] = _scale_frontal_areas(old_areas, sx, sy, sz)
            updates["inertia_matrix"] = _scale_inertia_dims(old_inertia, sx, sy, sz)
            _record_change(changes, "dimensions_m", [round(v, 4) for v in old_dims], new_dims)

        updates["actuators"] = new_acts
        comp_ov.update(clean_params)

    elif cid == "legs":
        old_lh = _current_leg_height(robot, overrides)
        old_sw = _current_track_width(robot)
        new_lh, new_sw = old_lh, old_sw
        new_dims = list(old_dims)
        new_acts = list(robot.actuators)

        bounds = {
            "leg_height_m": (0.15, 2.5),
            "stance_width_m": (0.08, 1.5),
            "max_speed_mps": (0.2, 12.0),
            "foot_length_m": (0.03, 0.6),
        }
        for key, raw in params.items():
            if key not in bounds:
                raise ValueError(f"Unsupported parameter '{key}' for component 'legs'.")
            val = _validate_num(raw, key, *bounds[key])
            clean_params[key] = round(val, 4)
            if key == "leg_height_m":
                new_lh = val
            elif key == "stance_width_m":
                new_sw = val
            elif key == "max_speed_mps":
                old_spd = float(sp.get("max_speed_mps", 2.0))
                sp["max_speed_mps"] = round(val, 3)
                _record_change(changes, "max_speed_mps", old_spd, round(val, 3))
            elif key == "foot_length_m":
                old_fl = float(comp_ov.get("foot_length_m", sp.get("foot_length_m", 0.22 if robot.category == "humanoid" else 0.06)))
                sp["foot_length_m"] = round(val, 4)
                _record_change(changes, "foot_length_m", old_fl, round(val, 4))

        if "leg_height_m" in clean_params:
            ratio_z = new_lh / max(1e-4, old_lh)
            dh = new_lh - old_lh
            new_dims[2] = round(max(0.2, old_dims[2] + dh), 4)
            new_acts = [
                a.model_copy(
                    update={"position": [a.position[0], a.position[1], round(float(a.position[2]) * ratio_z, 5)]}
                )
                if a.type == "joint"
                else a
                for a in new_acts
            ]
            _record_change(changes, "leg_height_m", round(old_lh, 4), round(new_lh, 4))

        if "stance_width_m" in clean_params:
            ratio_y = new_sw / max(1e-4, old_sw)
            sp["track_width_m"] = round(new_sw, 4)
            new_dims[1] = round(max(new_sw, old_dims[1] + (new_sw - old_sw)), 4)
            new_acts = [
                a.model_copy(
                    update={"position": [a.position[0], round(float(a.position[1]) * ratio_y, 5), a.position[2]]}
                )
                if a.type == "joint"
                else a
                for a in new_acts
            ]
            _record_change(changes, "stance_width_m", round(old_sw, 4), round(new_sw, 4))

        if new_dims != old_dims:
            sx = new_dims[0] / max(1e-4, old_dims[0])
            sy = new_dims[1] / max(1e-4, old_dims[1])
            sz = new_dims[2] / max(1e-4, old_dims[2])
            updates["dimensions_m"] = new_dims
            updates["frontal_areas_m2"] = _scale_frontal_areas(old_areas, sx, sy, sz)
            updates["inertia_matrix"] = _scale_inertia_dims(old_inertia, sx, sy, sz)
            _record_change(changes, "dimensions_m", [round(v, 4) for v in old_dims], new_dims)

        updates["actuators"] = new_acts
        comp_ov.update(clean_params)

    overrides[cid] = comp_ov
    updates.update(_write_metadata_updates(robot, sp, base_id, overrides))
    updated = robot.model_copy(update=updates)
    updated = updated.model_copy(update={"derived_metrics": compute_derived_metrics(updated)})

    diff_summary = {
        "component_id": cid,
        "label": _COMPONENT_META[cid]["label"],
        "actuator_ids": sorted(set(actuator_ids)) if actuator_ids else None,
        "variant_name": updates.get("name"),
        "applied_params": clean_params,
        "changes": changes,
        "summary": _format_diff_summary(_COMPONENT_META[cid]["label"], changes, clean_params),
    }
    return updated, diff_summary


def reset_robot_customization(robot: RobotSpec) -> RobotSpec:
    """Restore the stock catalog robot matching `base_robot_id` (or `robot.id`)."""
    base_id = get_base_robot_id(robot)
    stock = get_robot_by_id(base_id)
    if stock is None:
        raise ValueError(f"No stock catalog robot found for base_robot_id '{base_id}'.")
    restored = stock.model_copy(deep=True)
    return restored.model_copy(update={"derived_metrics": compute_derived_metrics(restored)})


__all__ = [
    "apply_component_customization",
    "get_base_robot_id",
    "get_body_component_id",
    "get_category_group",
    "get_component_overrides",
    "get_robot_components",
    "is_robot_customized",
    "reset_robot_customization",
]
