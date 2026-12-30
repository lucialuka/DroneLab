"""Everything Lucia can read or change, each tagged with a risk level.

risk "read"   never changes state.
risk "write"  reversible edits (undo restores them). Auto mode runs these.
risk "danger" destroys data or starts long compute. Auto mode asks first.
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional

from pydantic import ValidationError

from backend.ai.lucia.attachments import MESH_EXTS, Attachment, get_attachment, mesh_stats
from backend.ai.providers import build_fallback_patch
from backend.catalog import export_urdf, get_robot_by_id, import_robot_file, parse_manual_bytes, search_robots
from backend.catalog.customizer import (
    apply_component_customization,
    get_base_robot_id,
    get_component_overrides,
    is_robot_customized,
    reset_robot_customization as restore_stock_robot,
)
from backend.config import DRONELAB_HOME, is_public_mode
from backend.gis import fetch_real_world_environment, get_preset_by_id, list_presets
from backend.schemas.models import (
    ActuatorSpec,
    BuildingSpec,
    CourseBuildRequest,
    DomainRandomizationConfig,
    EnvironmentSpec,
    ExportConfig,
    IncidentSpec,
    RewardConfig,
    RLConfig,
    RobotSpec,
    TreeSpec,
)
from backend.sim_state import apply_environment, apply_manual_patch, apply_robot, apply_world_asset

G = 9.80665


class ToolError(Exception):
    pass


@dataclass
class ToolContext:
    app: Any
    changed: set = field(default_factory=set)

    @property
    def robot(self) -> RobotSpec:
        return self.app.state.active_robot

    @property
    def env(self) -> EnvironmentSpec:
        return self.app.state.active_env

    @property
    def rl(self) -> Any:
        mgr = self.app.state.rl_manager
        if mgr is None:
            raise ToolError("The training engine is not available.")
        return mgr

    def set_robot(self, robot: RobotSpec) -> RobotSpec:
        out = apply_robot(self.app, robot)
        self.changed.add("robot")
        return out

    def set_env(self, env: EnvironmentSpec) -> EnvironmentSpec:
        try:
            out = apply_environment(self.app, env)
        except (ValueError, FileNotFoundError) as exc:
            raise ToolError(str(exc)) from exc
        self.changed.add("environment")
        return out


Handler = Callable[[ToolContext, Dict[str, Any]], Awaitable[Dict[str, Any]]]


@dataclass
class Tool:
    name: str
    label: str
    signature: str
    description: str
    risk: str
    handler: Handler


TOOLS: Dict[str, Tool] = {}


def tool(name: str, label: str, signature: str, description: str, risk: str) -> Callable[[Handler], Handler]:
    def wrap(fn: Handler) -> Handler:
        TOOLS[name] = Tool(name, label, signature, description, risk, fn)
        return fn

    return wrap


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------

def _num(args: Dict[str, Any], key: str, lo: float, hi: float) -> Optional[float]:
    if args.get(key) is None:
        return None
    try:
        value = float(args[key])
    except (TypeError, ValueError) as exc:
        raise ToolError(f"{key} must be a number.") from exc
    if not math.isfinite(value) or not lo <= value <= hi:
        raise ToolError(f"{key} must be between {lo} and {hi}.")
    return value


def _int(args: Dict[str, Any], key: str, lo: int, hi: int) -> Optional[int]:
    value = _num(args, key, lo, hi)
    return None if value is None else int(round(value))


def _vec(args: Dict[str, Any], key: str, lo: float, hi: float, length: int = 3) -> Optional[List[float]]:
    raw = args.get(key)
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != length:
        raise ToolError(f"{key} must be a list of {length} numbers.")
    return [_num({key: v}, key, lo, hi) or 0.0 for v in raw]


def _require_attachment(args: Dict[str, Any]) -> Attachment:
    att = get_attachment(str(args.get("attachment_id", "")))
    if att is None:
        raise ToolError("Unknown attachment_id. Ask the user to attach the file again.")
    return att


def _validated(model: Any, data: Dict[str, Any]) -> Any:
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        raise ToolError(f"{'.'.join(str(p) for p in first['loc'])}: {first['msg']}") from exc


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def robot_summary(r: RobotSpec, max_actuators: int = 12) -> Dict[str, Any]:
    d = r.derived_metrics
    return {
        "id": r.id,
        "base_robot_id": get_base_robot_id(r),
        "customized": is_robot_customized(r),
        "component_overrides": get_component_overrides(r),
        "name": r.name,
        "category": r.category,
        "control_mode": r.control_mode,
        "mass_kg": r.mass_kg,
        "payload_kg": r.payload_kg,
        "dimensions_m": r.dimensions_m,
        "wheelbase_m": r.wheelbase_m,
        "com_offset_m": r.com_offset_m,
        "inertia_diag": [r.inertia_matrix[i][i] for i in range(3)],
        "battery": {"cells_s": r.battery.cells_s, "capacity_mah": r.battery.capacity_mah},
        "actuator_count": len(r.actuators),
        "actuators": [
            {
                "id": a.id,
                "type": a.type,
                "position": a.position,
                "kv": a.kv_rpm_per_v,
                "prop_m": a.prop_diameter_m,
                "max_rpm": a.max_rpm,
                "kt": a.thrust_coeff_kt,
            }
            for a in r.actuators[:max_actuators]
        ],
        "derived": None
        if d is None
        else {
            "thrust_to_weight": round(d.hover_twr, 2),
            "max_thrust_n": round(d.max_total_thrust_n, 2),
            "endurance_min": round(d.est_endurance_min, 1),
        },
        "model_format": r.model_format,
    }


def environment_summary(e: EnvironmentSpec) -> Dict[str, Any]:
    p = e.physics
    return {
        "id": e.id,
        "name": e.name,
        "source": e.source,
        "weather": e.weather,
        "bounds_m": e.bounds_m,
        "physics": {
            "wind_mps": p.wind_mps,
            "turbulence_intensity": p.turbulence_intensity,
            "gravity_mps2": p.gravity_mps2,
            "air_density_kgm3": p.air_density_kgm3,
            "temperature_c": p.temperature_c,
            "water_enabled": p.water_enabled,
            "water_level_m": p.water_level_m,
            "water_visibility_m": p.water_visibility_m,
            "acoustic_clutter": p.acoustic_clutter,
            "marine_snow": p.marine_snow,
            "ground_material": p.ground_material,
        },
        "buildings": len(e.buildings),
        "trees": len(e.trees),
        "water_zones": len(e.water_zones),
        "waypoints": e.waypoints[:12],
        "spawn_position": e.spawn_position,
        "spawn_user_defined": e.spawn_user_defined,
        "incidents": [
            {"id": i.id, "name": i.name, "type": i.type, "enabled": i.enabled, "trigger": i.trigger_mode}
            for i in e.incidents[:12]
        ],
        "imported_world": e.world_asset_url,
    }


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------

@tool("get_robot", "Inspect robot", "()", "Active robot: mass, inertia, actuators, battery, derived metrics.", "read")
async def get_robot(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    return {"summary": f"{ctx.robot.name}: {ctx.robot.mass_kg} kg, {len(ctx.robot.actuators)} actuators", "data": robot_summary(ctx.robot)}


@tool("get_environment", "Inspect world", "()", "Active 3D environment, physics parameters, obstacles, waypoints, incidents.", "read")
async def get_environment_tool(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    e = ctx.env
    return {"summary": f"{e.name}: {len(e.buildings)} buildings, {len(e.trees)} trees, {e.weather}", "data": environment_summary(e)}


@tool("get_control_settings", "Inspect control settings", "()", "Training configuration, reward weights and adaptive control gains.", "read")
async def get_control_settings(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    cfg = ctx.rl.config.model_dump()
    return {
        "summary": f"{cfg['algorithm']} / {cfg['policy_type']}, lr {cfg['learning_rate']}",
        "data": {"rl_config": cfg, "control": ctx.rl.get_control_status_snapshot(), "status": ctx.rl.get_status()["mode"]},
    }


@tool("get_dataset", "Inspect dataset", "()", "Dataset counts, quality and integrity report.", "read")
async def get_dataset(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    summary = ctx.rl.dataset.summary()
    integrity = ctx.rl.dataset.check_integrity()
    trimmed = {k: v for k, v in integrity.items() if not isinstance(v, list) or len(v) <= 10}
    return {
        "summary": f"{summary['total_transitions']} transitions in {summary['episodes']} episodes",
        "data": {"summary": summary, "integrity": trimmed},
    }


@tool("search_robot_catalog", "Search catalog", "(query: str)", "Built-in robot catalog.", "read")
async def search_robot_catalog(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    items = search_robots(str(args.get("query", "")))[:12]
    return {
        "summary": f"{len(items)} catalog robots",
        "data": [{"robot_id": r.id, "name": r.name, "category": r.category, "mass_kg": r.mass_kg} for r in items],
    }


@tool("list_environment_presets", "List world presets", "()", "Built-in environment presets.", "read")
async def list_environment_presets(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    presets = list_presets()
    return {"summary": f"{len(presets)} presets", "data": [{"preset_id": p.id, "name": p.name} for p in presets]}


@tool("inspect_file", "Inspect attached file", "(attachment_id: str)", "Geometry or header details of an attached file before importing.", "read")
async def inspect_file(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    att = _require_attachment(args)
    data: Dict[str, Any] = att.public()
    ext = att.path.suffix.lower()
    if ext in MESH_EXTS:
        data["mesh"] = await asyncio.to_thread(mesh_stats, att)
    else:
        data["head"] = att.path.read_bytes()[:1500].decode("utf-8", errors="replace")
    return {"summary": f"{att.name} ({att.size // 1024} KB, {att.kind})", "data": data}


# ---------------------------------------------------------------------------
# Robot, CAD and motors
# ---------------------------------------------------------------------------

_UNIT_SCALE = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254}


def _scaled_mesh(att: Attachment, scale: float) -> bytes:
    import trimesh

    scene = trimesh.load(str(att.path), force="scene")
    scene = scene.scaled(scale)
    return scene.export(file_type="glb")


@tool(
    "import_cad",
    "Import CAD model",
    "(attachment_id: str, units?: 'auto'|'m'|'cm'|'mm'|'in', mass_kg?: float, name?: str)",
    "Import a CAD/robot file (STL, OBJ, GLB, DAE, PLY, 3MF, STEP, IGES, URDF, SDF, MJCF, USD, PX4/ArduPilot params) as the active robot.",
    "write",
)
async def import_cad(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    att = _require_attachment(args)
    units = str(args.get("units") or "auto").lower()
    mass = _num(args, "mass_kg", 0.01, 2000.0)
    name, content = att.name, att.path.read_bytes()
    notes: List[str] = []
    if units != "auto":
        if units not in _UNIT_SCALE:
            raise ToolError("units must be auto, m, cm, mm or in.")
        if att.path.suffix.lower() not in MESH_EXTS:
            raise ToolError("Explicit units apply to mesh files only; URDF, STEP and the like carry their own units.")
        content = await asyncio.to_thread(_scaled_mesh, att, _UNIT_SCALE[units])
        name = re.sub(r"\.[^.]+$", "", att.name) + ".glb"
        notes.append(f"Scaled from {units} to metres.")
    try:
        result = await asyncio.to_thread(import_robot_file, name, content)
    except Exception as exc:
        raise ToolError(f"Could not import {att.name}: {exc}") from exc
    robot = RobotSpec(**result["robot"])
    updates: Dict[str, Any] = {}
    if args.get("name"):
        updates["name"] = str(args["name"])[:80]
    if mass is not None:
        ratio = mass / max(1e-6, robot.mass_kg)
        updates["mass_kg"] = mass
        updates["inertia_matrix"] = [[v * ratio for v in row] for row in robot.inertia_matrix]
    if updates:
        robot = robot.model_copy(update=updates)
    robot = ctx.set_robot(robot)
    notes = list(result.get("notes") or []) + notes
    return {"summary": f"Imported {robot.name}: {robot.mass_kg} kg, {robot.dimensions_m} m", "data": {"notes": notes, "robot": robot_summary(robot)}}


@tool("load_catalog_robot", "Load catalog robot", "(robot_id: str)", "Make a catalog robot active.", "write")
async def load_catalog_robot(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    found = get_robot_by_id(str(args.get("robot_id", "")))
    if not found:
        raise ToolError("Unknown robot_id. Use search_robot_catalog first.")
    robot = ctx.set_robot(found)
    return {"summary": f"Loaded {robot.name}", "data": robot_summary(robot)}


@tool(
    "design_robot",
    "Size a new robot",
    "(description: str)",
    "Create a physically sized robot (multirotor, rover, quadruped, AUV, fixed wing) from a short description, e.g. 'hexarotor 3 kg'.",
    "write",
)
async def design_robot(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    _, patch, message = build_fallback_patch("design_robot", str(args.get("description", "")))
    robot = ctx.set_robot(RobotSpec.model_validate(patch))
    return {"summary": message.replace("**", ""), "data": robot_summary(robot)}


@tool(
    "update_robot",
    "Edit robot body",
    "(name?, control_mode?, category?, mass_kg?, payload_kg?, wheelbase_m?, dimensions_m?: [x,y,z], com_offset_m?: [x,y,z], inertia_diag?: [ixx,iyy,izz], drag_coeffs?: [x,y,z])",
    "Edit the active robot's body parameters.",
    "write",
)
async def update_robot(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    updates: Dict[str, Any] = {}
    for key, lo, hi in (("mass_kg", 0.01, 2000.0), ("payload_kg", 0.0, 1000.0), ("wheelbase_m", 0.02, 30.0)):
        value = _num(args, key, lo, hi)
        if value is not None:
            updates[key] = value
    for key, lo, hi in (("dimensions_m", 0.005, 50.0), ("com_offset_m", -10.0, 10.0), ("drag_coeffs", 0.0, 10.0)):
        vec = _vec(args, key, lo, hi)
        if vec is not None:
            updates[key] = vec
    inertia = _vec(args, "inertia_diag", 1e-6, 1e5)
    if inertia is not None:
        updates["inertia_matrix"] = [[inertia[0], 0.0, 0.0], [0.0, inertia[1], 0.0], [0.0, 0.0, inertia[2]]]
    for key in ("name", "control_mode", "category"):
        if args.get(key):
            updates[key] = str(args[key])[:80]
    if not updates:
        raise ToolError("Nothing to change.")
    robot = _validated(RobotSpec, {**ctx.robot.model_dump(), **updates, "derived_metrics": None})
    robot = ctx.set_robot(robot)
    return {"summary": f"Updated {', '.join(updates)}", "data": robot_summary(robot)}


def _kt_for(mass: float, twr: float, rotors: int, max_rpm: float) -> float:
    w_max = max_rpm * 2.0 * math.pi / 60.0
    return mass * G * twr / max(1, rotors) / max(1.0, w_max * w_max)


@tool(
    "layout_rotors",
    "Place motors",
    "(count: int, arm_radius_m?: float, height_m?: float, kv_rpm_per_v?: float, prop_diameter_m?: float, max_rpm?: float, thrust_to_weight?: float)",
    "Replace rotors with an evenly spaced ring (use after importing a CAD mesh so motors sit on its arms).",
    "write",
)
async def layout_rotors(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    count = _int(args, "count", 3, 16)
    if count is None:
        raise ToolError("count is required.")
    r = ctx.robot
    arm = _num(args, "arm_radius_m", 0.02, 15.0) or max(0.05, r.wheelbase_m * 0.5)
    z = _num(args, "height_m", -5.0, 5.0)
    kv = _num(args, "kv_rpm_per_v", 20.0, 30000.0) or 920.0
    prop = _num(args, "prop_diameter_m", 0.02, 3.0) or round(min(3.0, arm * 0.95), 3)
    max_rpm = _num(args, "max_rpm", 500.0, 60000.0) or (22000.0 if arm < 0.15 else 11000.0 if arm < 0.35 else 6800.0)
    twr = _num(args, "thrust_to_weight", 1.1, 10.0) or 2.2
    kt = _kt_for(r.mass_kg + r.payload_kg, twr, count, max_rpm)
    offset = math.pi / 4.0 if count == 4 else 0.0
    rotors = [
        ActuatorSpec(
            id=f"m{i + 1}",
            name=f"Rotor {i + 1}",
            type="rotor",
            position=[
                round(arm * math.cos(offset + 2 * math.pi * i / count), 4),
                round(arm * math.sin(offset + 2 * math.pi * i / count), 4),
                round(z if z is not None else 0.03, 4),
            ],
            spin_direction=1 if i % 2 == 0 else -1,
            kv_rpm_per_v=kv,
            prop_diameter_m=prop,
            max_rpm=max_rpm,
            thrust_coeff_kt=kt,
            torque_coeff_kq=kt * prop * 0.08,
        )
        for i in range(count)
    ]
    others = [a for a in r.actuators if a.type not in ("rotor", "thruster")]
    category = {4: "quadrotor_x", 6: "hexarotor", 8: "octorotor"}.get(count, "custom")
    robot = ctx.set_robot(
        r.model_copy(
            update={"actuators": rotors + others, "category": category, "control_mode": "ctbr", "wheelbase_m": round(2 * arm, 4)}
        )
    )
    return {"summary": f"Placed {count} rotors at {arm:.3f} m, thrust-to-weight {twr}", "data": robot_summary(robot)}


@tool(
    "configure_motors",
    "Tune motors",
    "(ids?: [str], kv_rpm_per_v?, prop_diameter_m?, max_rpm?, thrust_coeff_kt?, torque_coeff_kq?, max_current_a?, motor_time_constant_s?, thrust_to_weight?)",
    "Set motor, ESC and propeller parameters on all rotors (or the listed ids).",
    "write",
)
async def configure_motors(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    bounds = {
        "kv_rpm_per_v": (20.0, 30000.0),
        "prop_diameter_m": (0.02, 3.0),
        "max_rpm": (100.0, 60000.0),
        "thrust_coeff_kt": (1e-10, 1.0),
        "torque_coeff_kq": (1e-12, 1.0),
        "max_current_a": (0.1, 2000.0),
        "motor_time_constant_s": (0.001, 2.0),
    }
    updates = {k: _num(args, k, *b) for k, b in bounds.items() if args.get(k) is not None}
    twr = _num(args, "thrust_to_weight", 1.05, 10.0)
    if not updates and twr is None:
        raise ToolError("Nothing to change.")
    r = ctx.robot
    ids = {str(i) for i in args.get("ids") or []}
    targets = [a for a in r.actuators if (a.id in ids if ids else a.type in ("rotor", "thruster"))]
    if not targets:
        raise ToolError("No matching motors on this robot.")
    target_ids = {a.id for a in targets}
    new_actuators = []
    for a in r.actuators:
        if a.id not in target_ids:
            new_actuators.append(a)
            continue
        item = a.model_copy(update=updates)
        if twr is not None:
            kt = _kt_for(r.mass_kg + r.payload_kg, twr, len(targets), item.max_rpm)
            item = item.model_copy(update={"thrust_coeff_kt": kt, "torque_coeff_kq": kt * item.prop_diameter_m * 0.08})
        new_actuators.append(item)
    robot = ctx.set_robot(r.model_copy(update={"actuators": new_actuators}))
    changed = list(updates) + (["thrust_to_weight"] if twr is not None else [])
    return {"summary": f"Set {', '.join(changed)} on {len(targets)} motors", "data": robot_summary(robot)}


@tool("configure_battery", "Configure battery", "(cells_s?: int, capacity_mah?, c_rating?, internal_resistance_ohm?)", "Battery pack.", "write")
async def configure_battery(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    updates: Dict[str, Any] = {}
    cells = _int(args, "cells_s", 1, 24)
    if cells is not None:
        updates.update(
            cells_s=cells,
            nominal_voltage_v=round(cells * 3.7, 2),
            max_voltage_v=round(cells * 4.2, 2),
            cutoff_voltage_v=round(cells * 3.3, 2),
        )
    for key, lo, hi in (("capacity_mah", 50.0, 500000.0), ("c_rating", 1.0, 300.0), ("internal_resistance_ohm", 0.0005, 2.0)):
        value = _num(args, key, lo, hi)
        if value is not None:
            updates[key] = value
    if not updates:
        raise ToolError("Nothing to change.")
    r = ctx.robot
    robot = ctx.set_robot(r.model_copy(update={"battery": r.battery.model_copy(update=updates)}))
    return {"summary": f"Battery {robot.battery.cells_s}S {robot.battery.capacity_mah:.0f} mAh", "data": robot_summary(robot)}


@tool(
    "configure_sensors",
    "Configure sensors",
    "(lidar_enabled?: bool, lidar_rays?: int, lidar_fov_deg?, lidar_max_range_m?, camera_enabled?: bool, camera_fov_deg?, gps_noise_m?, imu_gyro_noise?, imu_accel_noise?)",
    "Onboard sensor suite.",
    "write",
)
async def configure_sensors(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    updates: Dict[str, Any] = {}
    for key in ("lidar_enabled", "camera_enabled"):
        if isinstance(args.get(key), bool):
            updates[key] = args[key]
    for key, lo, hi in (
        ("lidar_fov_deg", 10.0, 360.0),
        ("lidar_max_range_m", 1.0, 500.0),
        ("camera_fov_deg", 20.0, 180.0),
        ("gps_noise_m", 0.0, 50.0),
        ("imu_gyro_noise", 0.0, 1.0),
        ("imu_accel_noise", 0.0, 5.0),
    ):
        value = _num(args, key, lo, hi)
        if value is not None:
            updates[key] = value
    rays = _int(args, "lidar_rays", 4, 360)
    if rays is not None:
        updates["lidar_rays"] = rays
    if not updates:
        raise ToolError("Nothing to change.")
    r = ctx.robot
    robot = ctx.set_robot(r.model_copy(update={"sensors": r.sensors.model_copy(update=updates)}))
    return {"summary": f"Updated {', '.join(updates)}", "data": robot.sensors.model_dump()}


@tool("read_manual", "Apply datasheet", "(attachment_id: str, apply?: bool)", "Extract specs from an attached manual/datasheet (PDF or text) and apply them.", "write")
async def read_manual(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    att = _require_attachment(args)
    try:
        parsed = parse_manual_bytes(att.name, att.path.read_bytes())
    except Exception as exc:
        raise ToolError(f"Could not read {att.name}: {exc}") from exc
    patch = parsed.get("extracted_patch") or {}
    applied: List[str] = []
    if args.get("apply", True) and patch:
        applied = apply_manual_patch(ctx.app, patch)
        if applied:
            ctx.changed.add("robot")
    return {
        "summary": f"Found {len(patch)} values, applied {len(applied)}",
        "data": {"extracted": patch, "applied": applied, "text_preview": str(parsed.get("text_preview", ""))[:1200]},
    }


@tool(
    "customize_robot_component",
    "Customize component",
    "(component: 'frame'|'arms'|'motors'|'propellers'|'battery'|'payload_gimbal'|'sensors'|'landing_gear'|'fuselage'|'wings'|'hull'|'thrusters'|'chassis'|'wheels'|'torso'|'legs', params: dict, actuator_ids?: [str], variant_name?: str)",
    (
        "Customize a physical component on the active robot and recompute geometry, inertia, CoM, thrust/torque coefficients, and derived metrics. "
        "Components by category — multirotor: frame, arms, motors, propellers, battery, payload_gimbal, sensors, landing_gear; "
        "fixed_wing/vtol: fuselage, wings, motors, propellers, battery, payload_gimbal, sensors; "
        "auv_underwater: hull, thrusters, propellers, battery, payload_gimbal, sensors; "
        "ugv_rover: chassis, wheels, motors, battery, payload_gimbal, sensors; "
        "quadruped/humanoid: torso, legs, motors, battery, payload_gimbal, sensors. "
        "Exact params keys (units, valid range): "
        "frame/fuselage/chassis/torso: {length_m (0.05..8 m), width_m (0.05..8 m), height_m (0.02..4 m), mass_kg (0.02..500 kg)}; "
        "hull: same + buoyancy_volume_m3 (0.0005..2 m3); "
        "arms: {arm_length_m (0.03..3 m), arm_thickness_mm (2..120 mm), arm_z_offset_m (-0.5..0.5 m), prop_guard (bool)}; "
        "wings: {wingspan_m (0.3..12 m), arm_thickness_mm (4..150 mm), arm_z_offset_m (-0.5..0.5 m), prop_guard (bool)}; "
        "motors/thrusters: {kv_rpm_per_v (20..30000 KV), max_rpm (100..60000 RPM), max_current_a (0.1..2000 A), motor_time_constant_s (0.001..2 s), winding_resistance_ohm (0.005..10 ohm), bell_scale (0.5..2.5 x)}; "
        "propellers: {prop_diameter_m (0.02..3 m), prop_diameter_in (0.8..120 in), prop_pitch_m (0.005..2 m), blade_count (2|3|4), thrust_to_weight (1.05..10)}; "
        "battery: {cells_s (1..24 S), capacity_mah (50..500000 mAh), c_rating (1..300 C), mount_z_offset_m (-0.5..0.5 m), pack_scale (0.5..2.5 x)}; "
        "payload_gimbal: {payload_kg (0..200 kg), mount_x_offset_m (-1.5..1.5 m), mount_z_offset_m (-1..1 m), camera_fov_deg (20..180 deg), gimbal_scale (0.4..2.5 x)}; "
        "sensors: {lidar_enabled (bool), lidar_rays (4..360), lidar_max_range_m (1..500 m), lidar_fov_deg (10..360 deg), mast_height_m (0..0.8 m), camera_enabled (bool)}; "
        "landing_gear: {skid_height_m (0.02..1 m), skid_width_m (0.05..2 m), skid_length_m (0.05..2.5 m)}; "
        "wheels: {wheel_radius_m (0.03..1 m), wheel_width_m (0.01..0.6 m), wheelbase_m (0.1..5 m), track_width_m (0.1..4 m), ground_friction (0.1..2), max_steer_rad (0.1..1.2 rad)}; "
        "legs: {leg_height_m (0.15..2.5 m), stance_width_m (0.08..1.5 m), max_speed_mps (0.2..12 m/s), foot_length_m (0.03..0.6 m)}. "
        "Call directly with these exact keys; do not guess param names or loop get_robot."
    ),
    "write",
)
async def customize_robot_component(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    component = str(args.get("component") or args.get("component_id") or "").strip()
    params = args.get("params")
    if not component:
        raise ToolError("component is required.")
    if not isinstance(params, dict) or not params:
        raise ToolError("params must be a non-empty object.")
    raw_ids = args.get("actuator_ids")
    actuator_ids = [str(i) for i in raw_ids] if isinstance(raw_ids, list) and raw_ids else None
    variant_name = str(args["variant_name"]).strip() if args.get("variant_name") else None
    try:
        updated, diff = apply_component_customization(
            ctx.robot,
            component,
            params,
            actuator_ids=actuator_ids,
            variant_name=variant_name,
        )
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    robot = ctx.set_robot(updated)
    return {
        "summary": diff["summary"],
        "data": {"diff": diff, "robot": robot_summary(robot)},
    }


@tool(
    "reset_robot_customization",
    "Reset robot to stock",
    "()",
    "Restore the active robot to its stock catalog specification and clear all component overrides.",
    "write",
)
async def reset_robot_customization(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    del args
    try:
        stock = restore_stock_robot(ctx.robot)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    robot = ctx.set_robot(stock)
    return {"summary": f"Reset {robot.name} to stock configuration", "data": robot_summary(robot)}


@tool("export_urdf", "Export URDF", "()", "Write the active robot as URDF into the workspace.", "write")
async def export_urdf_tool(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    out_dir = DRONELAB_HOME / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{re.sub(r'[^a-zA-Z0-9_-]', '_', ctx.robot.id)}.urdf"
    path.write_text(export_urdf(ctx.robot), encoding="utf-8")
    return {"summary": f"Saved {path.name}", "data": {"path": str(path), "download": "/api/robots/export-urdf"}}


# ---------------------------------------------------------------------------
# 3D environment
# ---------------------------------------------------------------------------

@tool("load_environment_preset", "Load world preset", "(preset_id: str)", "Make a preset world active.", "write")
async def load_environment_preset(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    found = get_preset_by_id(str(args.get("preset_id", "")))
    if not found:
        raise ToolError("Unknown preset_id. Use list_environment_presets first.")
    env = ctx.set_env(found)
    return {"summary": f"Loaded {env.name}", "data": environment_summary(env)}


@tool(
    "build_course",
    "Build obstacle course",
    "(course_type: 'slalom'|'pillars'|'corridor'|'urban_canyon'|'custom', num_obstacles?, area_size_m?, min_height_m?, max_height_m?, seed?, include_trees?: bool, preset_id?)",
    "Procedural obstacle course with waypoints.",
    "write",
)
async def build_course(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    from backend.main import _build_procedural_course

    req = _validated(CourseBuildRequest, {k: v for k, v in args.items() if v is not None})
    env = ctx.set_env(_build_procedural_course(req, ctx.env))
    return {"summary": f"Built {env.name} with {len(env.buildings)} obstacles", "data": environment_summary(env)}


@tool(
    "design_environment",
    "Generate world",
    "(description: str)",
    "Generate a new 3D world from a description (urban, forest, water, wind, rain, fog, night).",
    "write",
)
async def design_environment(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    _, patch, message = build_fallback_patch("design_environment", str(args.get("description", "")))
    env = ctx.set_env(EnvironmentSpec.model_validate(patch))
    return {"summary": message.replace("**", ""), "data": environment_summary(env)}


@tool(
    "set_physics",
    "Set environment physics",
    "(wind_mps?: [x,y,z], turbulence_intensity?, gravity_mps2?, air_density_kgm3?, temperature_c?, humidity_pct?, water_enabled?, water_level_m?, water_current_mps?: [x,y,z], water_visibility_m?, acoustic_clutter?, marine_snow?, ground_material?, ground_effect_enabled?, vortex_ring_enabled?)",
    "Weather physics, gravity, water and ground.",
    "write",
)
async def set_physics(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    updates: Dict[str, Any] = {}
    for key, lo, hi in (
        ("turbulence_intensity", 0.0, 1.0),
        ("gravity_mps2", 0.0, 30.0),
        ("air_density_kgm3", 0.01, 1100.0),
        ("temperature_c", -80.0, 60.0),
        ("humidity_pct", 0.0, 100.0),
        ("water_level_m", -100_000.0, 100_000.0),
        ("water_visibility_m", 0.2, 100.0),
        ("acoustic_clutter", 0.0, 1.0),
        ("marine_snow", 0.0, 1.0),
    ):
        value = _num(args, key, lo, hi)
        if value is not None:
            updates[key] = value
    for key in ("wind_mps", "water_current_mps"):
        vec = _vec(args, key, -60.0, 60.0)
        if vec is not None:
            updates[key] = vec
    for key in ("water_enabled", "ground_effect_enabled", "vortex_ring_enabled"):
        if isinstance(args.get(key), bool):
            updates[key] = args[key]
    if args.get("ground_material"):
        updates["ground_material"] = str(args["ground_material"])[:40]
    if not updates:
        raise ToolError("Nothing to change.")
    env = ctx.env
    env = ctx.set_env(env.model_copy(update={"physics": env.physics.model_copy(update=updates)}))
    return {"summary": f"Set {', '.join(updates)}", "data": environment_summary(env)["physics"]}


@tool("set_weather", "Set weather", "(weather: 'clear'|'overcast'|'fog'|'rain'|'night')", "Sky and visibility.", "write")
async def set_weather(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    env = _validated(EnvironmentSpec, {**ctx.env.model_dump(), "weather": str(args.get("weather", ""))})
    env = ctx.set_env(env)
    return {"summary": f"Weather set to {env.weather}", "data": {"weather": env.weather}}


@tool("set_mission", "Set mission", "(waypoints?: [[east,north,up]], spawn_position?: [east,north,up], finish_position?: [east,north,up], automatic_start?: bool)",
      "Set ordered destinations in local scene metres. The last point is the finish. An empty array clears the mission.", "write")
async def set_mission(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    updates: Dict[str, Any] = {}
    raw = args.get("waypoints")
    if raw is not None:
        if not isinstance(raw, list) or len(raw) > 128:
            raise ToolError("waypoints must be an ordered list of up to 128 points.")
        updates["waypoints"] = [_vec({"waypoint": p}, "waypoint", -100_000.0, 100_000.0) for p in raw]
    spawn = _vec(args, "spawn_position", -100_000.0, 100_000.0)
    if spawn is not None:
        updates["spawn_position"] = spawn
        updates["spawn_user_defined"] = True
    if args.get("automatic_start") is True:
        updates["spawn_user_defined"] = False
    finish = _vec(args, "finish_position", -100_000.0, 100_000.0)
    if finish is not None:
        via = updates.get("waypoints", ctx.env.waypoints[:-1])
        updates["waypoints"] = [*via, finish]
    if not updates:
        raise ToolError("Provide waypoints, a start, a finish, or automatic_start.")
    env = ctx.set_env(_validated(EnvironmentSpec, {**ctx.env.model_dump(), **updates}))
    plan = ctx.app.state.physics_engine.mission_plan()
    return {"summary": plan["error"] or f"Mission has {len(env.waypoints)} waypoints",
            "data": {"waypoints": env.waypoints, "spawn": plan["spawn_position"], "route_error": plan["error"]}}


@tool(
    "edit_objects",
    "Edit 3D objects",
    "(add_buildings?: [{position:[x,y,z], size:[x,y,z], rotation_y?, kind?}], add_trees?: [{position:[x,y,z], height_m?, radius_m?}], remove?: ['buildings'|'trees'|'water'|'incidents'|<object id>])",
    "Add or remove buildings, obstacles, trees and water.",
    "write",
)
async def edit_objects(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    env = ctx.env
    buildings, trees = list(env.buildings), list(env.trees)
    water, incidents = list(env.water_zones), list(env.incidents)
    remove = {str(x) for x in args.get("remove") or []}
    buildings = [] if "buildings" in remove else [b for b in buildings if b.id not in remove]
    trees = [] if "trees" in remove else [t for t in trees if t.id not in remove]
    water = [] if "water" in remove else [w for w in water if w.id not in remove]
    incidents = [] if "incidents" in remove else [i for i in incidents if i.id not in remove]
    stamp = int(time.time() * 1000) % 1_000_000
    for i, item in enumerate((args.get("add_buildings") or [])[:200]):
        buildings.append(_validated(BuildingSpec, {"id": f"lucia_b{stamp}_{i}", **item}))
    for i, item in enumerate((args.get("add_trees") or [])[:300]):
        trees.append(_validated(TreeSpec, {"id": f"lucia_t{stamp}_{i}", **item}))
    env = ctx.set_env(
        env.model_copy(update={"buildings": buildings, "trees": trees, "water_zones": water, "incidents": incidents})
    )
    return {"summary": f"World now has {len(env.buildings)} buildings, {len(env.trees)} trees", "data": environment_summary(env)}


@tool(
    "add_incidents",
    "Add incidents",
    "(incidents: [{type: 'bird_strike'|'dropped_object'|'projectile_bullet'|'wind_gust'|'moving_obstacle'|'motor_failure'|'gps_jamming', name?, trigger_mode?: 'manual'|'time_s'|'proximity_m'|'random_interval', trigger_value?, gust_mps?, motor_index?, duration_s?}])",
    "Failure and disturbance scenarios.",
    "write",
)
async def add_incidents(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    raw = args.get("incidents")
    if not isinstance(raw, list) or not raw:
        raise ToolError("incidents must be a non-empty list.")
    stamp = int(time.time() * 1000) % 1_000_000
    added = []
    for i, item in enumerate(raw[:20]):
        if not isinstance(item, dict) or not item.get("type"):
            raise ToolError("Every incident needs a type.")
        defaults = {"id": f"lucia_inc{stamp}_{i}", "name": str(item["type"]).replace("_", " ").title()}
        added.append(_validated(IncidentSpec, {**defaults, **item}))
    env = ctx.set_env(ctx.env.model_copy(update={"incidents": list(ctx.env.incidents) + added}))
    return {"summary": f"Added {len(added)} incident(s)", "data": environment_summary(env)["incidents"]}


@tool("import_world", "Import 3D world", "(attachment_id: str)", "Use an attached GLB/glTF/OBJ/STL scene as the world geometry.", "write")
async def import_world(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    att = _require_attachment(args)
    if att.path.suffix.lower() not in MESH_EXTS:
        raise ToolError("World import needs a mesh file (GLB, glTF, OBJ, STL, DAE, PLY, 3MF).")
    try:
        env = apply_world_asset(ctx.app, att.name, att.path.read_bytes())
    except (ValueError, FileNotFoundError) as exc:
        raise ToolError(str(exc)) from exc
    ctx.changed.add("environment")
    return {"summary": f"Imported {att.name} into the world", "data": environment_summary(env)}


@tool(
    "fetch_real_world",
    "Fetch real-world terrain",
    "(south: lat, west: lon, north: lat, east: lon, location_name?: str)",
    "Build the world from real map data for a small bounding box (a few hundred metres).",
    "write",
)
async def fetch_real_world(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    s, w = _num(args, "south", -85.0, 85.0), _num(args, "west", -180.0, 180.0)
    n, e = _num(args, "north", -85.0, 85.0), _num(args, "east", -180.0, 180.0)
    if None in (s, w, n, e) or n <= s or e <= w:
        raise ToolError("Need south < north and west < east.")
    if n - s > 0.05 or e - w > 0.05:
        raise ToolError("Bounding box is too large; keep it under about 5 km per side.")
    try:
        env = await fetch_real_world_environment(
            south=s, west=w, north=n, east=e, location_name=str(args.get("location_name") or "Selected Region")[:80]
        )
    except Exception as exc:
        raise ToolError(f"Map data fetch failed: {exc}") from exc
    env = ctx.set_env(env)
    return {"summary": f"Loaded terrain for {env.name}", "data": environment_summary(env)}


# ---------------------------------------------------------------------------
# Control, training and data
# ---------------------------------------------------------------------------

def _apply_rl_config(ctx: ToolContext, updates: Dict[str, Any]) -> RLConfig:
    merged = {**ctx.rl.config.model_dump(), **updates}
    cfg = _validated(RLConfig, merged)
    ctx.rl.update_config(cfg)
    ctx.changed.add("rl_config")
    return ctx.rl.config


@tool(
    "configure_training",
    "Configure control and training",
    "(algorithm?: 'ppo'|'sac'|'td3'|'bc_dagger', policy_type?, learning_rate?, gamma?, batch_size?, rollout_steps?, num_envs?, max_episode_steps?, target_sim_hz?, task?: 'waypoint_nav'|'obstacle_avoidance'|'flight_control'|'incident_recovery', adaptive_control_enabled?: bool, use_control_prior?: bool, domain_randomization?: {enabled, wind_range_mps, mass_scale_range, ...})",
    "Control system and RL settings.",
    "write",
)
async def configure_training(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    allowed = {
        "algorithm", "policy_type", "learning_rate", "gamma", "batch_size", "rollout_steps", "num_envs",
        "max_episode_steps", "target_sim_hz", "task", "adaptive_control_enabled", "use_control_prior",
    }
    updates = {k: v for k, v in args.items() if k in allowed and v is not None}
    for key, lo, hi in (("learning_rate", 1e-6, 1.0), ("gamma", 0.5, 0.9999), ("batch_size", 8, 4096),
                        ("rollout_steps", 16, 8192), ("num_envs", 1, 64), ("max_episode_steps", 32, 20000),
                        ("target_sim_hz", 5, 240)):
        _num(updates, key, lo, hi)
    if isinstance(args.get("domain_randomization"), dict):
        merged = {**ctx.rl.config.domain_randomization.model_dump(), **args["domain_randomization"]}
        updates["domain_randomization"] = _validated(DomainRandomizationConfig, merged).model_dump()
    if not updates:
        raise ToolError("Nothing to change.")
    cfg = _apply_rl_config(ctx, updates)
    return {"summary": f"Set {', '.join(updates)}", "data": {k: cfg.model_dump()[k] for k in updates}}


@tool(
    "set_reward",
    "Tune reward",
    "(goal_progress_weight?, goal_reached_bonus?, obstacle_clearance_weight?, stability_weight?, energy_weight?, jerk_weight?, crash_penalty?, out_of_bounds_penalty?, incident_survival_bonus?, human_bc_weight?, preset_name?)",
    "Reward function weights.",
    "write",
)
async def set_reward(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    fields = set(RewardConfig.model_fields) - {"custom_expression"}
    updates = {k: v for k, v in args.items() if k in fields and v is not None}
    if not updates:
        raise ToolError("Nothing to change.")
    reward = _validated(RewardConfig, {**ctx.rl.config.reward.model_dump(), **updates})
    _apply_rl_config(ctx, {"reward": reward.model_dump()})
    return {"summary": f"Reward updated: {', '.join(updates)}", "data": reward.model_dump()}


@tool("tune_control", "Nudge adaptive control", "(throttle?: -1..1, pitch?: -1..1, roll?: -1..1, yaw?: -1..1, reset?: bool)", "Adjust adaptive controller gains like a pilot override.", "write")
async def tune_control(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    values = {k: _num(args, k, -1.0, 1.0) or 0.0 for k in ("throttle", "pitch", "roll", "yaw")}
    result = ctx.rl.apply_control_override_nudge(**values, reset_to_context=bool(args.get("reset")))
    ctx.changed.add("control")
    return {"summary": "Reset control gains" if args.get("reset") else "Adjusted control gains", "data": result}


@tool("simulation_control", "Control simulation", "(action: 'preview'|'pause'|'stop'|'reset_episode')", "Preview, pause, stop or reset the running simulation.", "write")
async def simulation_control(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    action = str(args.get("action", ""))
    mgr = ctx.rl
    fn = {"preview": mgr.start_preview, "pause": mgr.pause, "stop": mgr.stop, "reset_episode": mgr.reset_episode}.get(action)
    if fn is None:
        raise ToolError("action must be preview, pause, stop or reset_episode.")
    fn()
    ctx.changed.add("simulation")
    return {"summary": f"Simulation {action.replace('_', ' ')}", "data": {"status": mgr.get_status()["mode"]}}


@tool("export_dataset", "Export dataset", "(format?: 'jsonl'|'csv'|'parquet'|'npz'|'lerobot_zip', include_human_only?: bool)", "Write the recorded dataset to a file.", "write")
async def export_dataset(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    cfg = _validated(ExportConfig, {k: v for k, v in args.items() if k in ("format", "include_human_only") and v is not None})
    result = await asyncio.to_thread(ctx.rl.dataset.export, cfg)
    return {"summary": f"Exported dataset as {cfg.format}", "data": result}


@tool("start_training", "Start training", "(headless?: bool, total_steps?: int)", "Start online RL, or a headless training job.", "danger")
async def start_training(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    if args.get("headless"):
        from backend.rl.router import train_headless_rl
        from backend.schemas.models import HeadlessTrainRequest

        steps = _int(args, "total_steps", 256, 2_000_000) or 8192
        job = await train_headless_rl(HeadlessTrainRequest(total_steps=steps))
        ctx.changed.add("simulation")
        return {"summary": f"Headless training started ({steps} steps)", "data": job}
    ctx.rl.start()
    ctx.changed.add("simulation")
    return {"summary": "Online training started", "data": {"status": ctx.rl.get_status()["mode"]}}


@tool("collect_data", "Collect training data", "(num_envs?: int, steps_per_env?: int, clear_existing?: bool)", "Run parallel rollouts into the dataset.", "danger")
async def collect_data(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    from backend.rl.router import collect_parallel_rl
    from backend.schemas.models import ParallelCollectRequest

    clear = bool(args.get("clear_existing"))
    if clear and is_public_mode():
        raise ToolError("Clearing data is disabled on the hosted server.")
    req = ParallelCollectRequest(
        num_envs=_int(args, "num_envs", 1, 32) or 4,
        steps_per_env=_int(args, "steps_per_env", 10, 20000) or 250,
        clear_existing=clear,
    )
    job = await collect_parallel_rl(req)
    ctx.changed.add("dataset")
    return {"summary": f"Collecting {req.num_envs} x {req.steps_per_env} steps", "data": job}


@tool("clear_dataset", "Clear dataset", "()", "Delete all recorded transitions (a JSONL backup is exported first).", "danger")
async def clear_dataset(ctx: ToolContext, args: Dict[str, Any]) -> Dict[str, Any]:
    if is_public_mode():
        raise ToolError("Clearing data is disabled on the hosted server.")
    dataset = ctx.rl.dataset
    total = dataset.summary()["total_transitions"]
    backup = None
    if total:
        backup = await asyncio.to_thread(dataset.export, ExportConfig(format="jsonl", filename_prefix="lucia_backup"))
    dataset.clear()
    ctx.changed.add("dataset")
    return {"summary": f"Cleared {total} transitions", "data": {"backup": backup}}


async def run_tool(ctx: ToolContext, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one tool and report failures as data so the model can recover."""
    spec = TOOLS.get(name)
    if spec is None:
        return {"ok": False, "summary": f"Unknown tool: {name}"}
    try:
        result = await spec.handler(ctx, args if isinstance(args, dict) else {})
        return {"ok": True, **result}
    except ToolError as exc:
        return {"ok": False, "summary": str(exc)}
    except Exception as exc:
        return {"ok": False, "summary": f"{type(exc).__name__}: {str(exc)[:240]}"}


def tool_catalog(*, public: bool) -> str:
    lines = []
    for t in TOOLS.values():
        if public and t.name == "clear_dataset":
            continue
        lines.append(f"- {t.name}{t.signature}: {t.description} [{t.risk}]")
    return "\n".join(lines)
