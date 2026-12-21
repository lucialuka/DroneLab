"""Real multi-format CAD / robotics descriptor importer and URDF exporter.

Supports:
- .urdf / .xacro (XML joints, links, inertial mass/CoM/inertia tensor)
- .sdf (Gazebo SDF models)
- .xml (MuJoCo MJCF bodies/actuators/geoms)
- .stl / .obj / .dae / .gltf / .glb / .ply / .3mf (trimesh geometry volume/CoM/inertia)
- .step / .stp / .igs / .iges (ISO-10303 header/unit/bounds extraction + proxy metadata)
- .usd / .usda (ASCII prim & mass/extent extraction)
- .json (AirSim settings.json or DroneLab RobotSpec JSON)
- .param (PX4 / ArduPilot parameter files)
"""

from __future__ import annotations

import json
import math
import re
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.config import ROBOT_ASSETS_DIR
from backend.physics.control_mixer import compute_derived_metrics
from backend.schemas.models import ActuatorSpec, BatterySpec, RobotSpec


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _parse_vec(text: Optional[str], length: int = 3, default: Optional[List[float]] = None) -> List[float]:
    if not text:
        return list(default) if default is not None else [0.0] * length
    parts = [p for p in re.split(r"[\s,;]+", text.strip()) if p]
    vals = [_safe_float(p, 0.0) for p in parts[:length]]
    while len(vals) < length:
        vals.append(default[len(vals)] if default and len(vals) < len(default) else 0.0)
    return vals


def _default_quad_actuators(arm: float = 0.25) -> List[ActuatorSpec]:
    return [
        ActuatorSpec(id=f"m{i+1}", name=f"Rotor {i+1}", position=[round(px, 3), round(py, 3), 0.03], spin_direction=sp)  # type: ignore[arg-type]
        for i, (px, py, sp) in enumerate([(arm, arm, -1), (-arm, arm, 1), (-arm, -arm, -1), (arm, -arm, 1)])
    ]


def _parse_urdf(raw_text: str, stem: str) -> Tuple[RobotSpec, List[str]]:
    notes: List[str] = []
    # Strip namespaces/xacro tags gracefully
    cleaned = re.sub(r"xmlns(:\w+)?=\"[^\"]+\"", "", raw_text)
    cleaned = re.sub(r"</?xacro:[^>]+>", "", cleaned)
    root = ET.fromstring(cleaned)
    name = root.attrib.get("name", stem)

    total_mass = 0.0
    weighted_com = np.zeros(3, dtype=np.float64)
    total_I = np.zeros((3, 3), dtype=np.float64)
    links_parsed = 0
    for link in root.findall(".//link"):
        inertial = link.find("inertial")
        if inertial is None:
            continue
        mass_el = inertial.find("mass")
        m = _safe_float(mass_el.attrib.get("value") if mass_el is not None else 0.0, 0.0)
        if m <= 0:
            continue
        origin_el = inertial.find("origin")
        xyz = np.array(_parse_vec(origin_el.attrib.get("xyz") if origin_el is not None else None, 3), dtype=np.float64)
        inert_el = inertial.find("inertia")
        if inert_el is not None:
            ixx = _safe_float(inert_el.attrib.get("ixx"), 0.01)
            iyy = _safe_float(inert_el.attrib.get("iyy"), 0.01)
            izz = _safe_float(inert_el.attrib.get("izz"), 0.02)
            ixy = _safe_float(inert_el.attrib.get("ixy"), 0.0)
            ixz = _safe_float(inert_el.attrib.get("ixz"), 0.0)
            iyz = _safe_float(inert_el.attrib.get("iyz"), 0.0)
            I_link = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=np.float64)
        else:
            I_link = np.diag([0.01, 0.01, 0.02])
        total_mass += m
        weighted_com += m * xyz
        total_I += I_link + m * (float(np.dot(xyz, xyz)) * np.eye(3) - np.outer(xyz, xyz))
        links_parsed += 1

    if total_mass <= 0.0:
        total_mass = 1.65
        total_I = np.diag([0.03, 0.03, 0.055])
        notes.append("No positive <mass> tags found; applied default 1.65 kg inertia.")
    else:
        weighted_com /= total_mass
        notes.append(f"Aggregated {links_parsed} URDF links (mass={total_mass:.3f} kg).")

    actuators: List[ActuatorSpec] = []
    for idx, joint in enumerate(root.findall(".//joint")):
        jname = joint.attrib.get("name", f"joint_{idx+1}")
        jtype = joint.attrib.get("type", "fixed").lower()
        if jtype == "fixed":
            continue
        origin = joint.find("origin")
        axis_el = joint.find("axis")
        xyz = _parse_vec(origin.attrib.get("xyz") if origin is not None else None, 3)
        axis = _parse_vec(axis_el.attrib.get("xyz") if axis_el is not None else "0 0 1", 3)
        is_rotor = any(k in jname.lower() for k in ("rotor", "prop", "motor", "thruster"))
        is_wheel = "wheel" in jname.lower()
        actuators.append(
            ActuatorSpec(
                id=jname,
                name=jname.replace("_", " ").title(),
                type="rotor" if is_rotor else ("wheel" if is_wheel else "joint"),
                position=xyz,
                axis=axis,
                spin_direction=(-1 if idx % 2 == 0 else 1) if is_rotor else 0,  # type: ignore[arg-type]
                min_cmd=0.0 if is_rotor else -1.0,
                max_cmd=1.0,
            )
        )

    if not actuators:
        actuators = _default_quad_actuators()
        notes.append("No actuated joints found; initialized 4 default quad rotors.")

    n_rotors = sum(1 for a in actuators if a.type == "rotor")
    category = "quadrotor_x"
    ctrl_mode = "ctbr"
    if n_rotors == 6:
        category = "hexarotor"
    elif n_rotors >= 8:
        category = "octorotor"
    elif n_rotors == 0 and any(a.type == "wheel" for a in actuators):
        category = "ugv_rover"
        ctrl_mode = "rover_ackermann"
    elif n_rotors == 0:
        category = "quadruped"
        ctrl_mode = "quadruped_vel"

    span = max(0.2, 2.0 * max((math.hypot(a.position[0], a.position[1]) for a in actuators), default=0.25))
    spec = RobotSpec(
        id=f"import_{stem}_{uuid.uuid4().hex[:6]}",
        name=name,
        manufacturer="Imported URDF",
        category=category,  # type: ignore[arg-type]
        description=f"Imported from URDF/Xacro ({len(actuators)} actuators, {links_parsed} inertial links).",
        mass_kg=round(max(0.05, total_mass), 4),
        payload_kg=0.0,
        dimensions_m=[round(span, 3), round(span, 3), round(max(0.12, span * 0.35), 3)],
        wheelbase_m=round(span, 3),
        com_offset_m=[round(float(x), 4) for x in weighted_com],
        inertia_matrix=[[round(float(v), 6) for v in row] for row in total_I],
        control_mode=ctrl_mode,  # type: ignore[arg-type]
        actuators=actuators,
        procedural_style="quad_custom_modular" if n_rotors > 0 else "ugv_husky",
    )
    return spec, notes


def _parse_sdf(raw_text: str, stem: str) -> Tuple[RobotSpec, List[str]]:
    root = ET.fromstring(raw_text)
    model = root.find(".//model")
    name = model.attrib.get("name", stem) if model is not None else stem
    total_mass = 0.0
    ixx = iyy = izz = 0.0
    for inert in root.findall(".//inertial"):
        m_el = inert.find("mass")
        m = _safe_float(m_el.text if m_el is not None else 0.0, 0.0)
        total_mass += m
        ie = inert.find("inertia")
        if ie is not None:
            ixx += _safe_float(ie.findtext("ixx"), 0.01)
            iyy += _safe_float(ie.findtext("iyy"), 0.01)
            izz += _safe_float(ie.findtext("izz"), 0.02)
    if total_mass <= 0:
        total_mass, ixx, iyy, izz = 1.8, 0.03, 0.03, 0.06
    actuators: List[ActuatorSpec] = []
    for idx, j in enumerate(root.findall(".//joint")):
        jname = j.attrib.get("name", f"j{idx+1}")
        pose_txt = j.findtext("pose") or ""
        xyz = _parse_vec(pose_txt, 3)
        axis_txt = j.findtext("./axis/xyz") or "0 0 1"
        axis = _parse_vec(axis_txt, 3)
        actuators.append(
            ActuatorSpec(
                id=jname,
                name=jname,
                type="rotor" if "rotor" in jname.lower() or "prop" in jname.lower() else "joint",
                position=xyz,
                axis=axis,
                spin_direction=-1 if idx % 2 == 0 else 1,  # type: ignore[arg-type]
            )
        )
    if not actuators:
        actuators = _default_quad_actuators()
    spec = RobotSpec(
        id=f"sdf_{stem}_{uuid.uuid4().hex[:6]}",
        name=name,
        manufacturer="Imported SDF",
        category="quadrotor_x",
        description=f"Imported Gazebo SDF model '{name}'.",
        mass_kg=round(total_mass, 4),
        inertia_matrix=[[round(ixx, 6), 0.0, 0.0], [0.0, round(iyy, 6), 0.0], [0.0, 0.0, round(izz, 6)]],
        actuators=actuators,
        procedural_style="quad_custom_modular",
    )
    return spec, [f"Parsed SDF model '{name}' (mass={total_mass:.3f} kg, joints={len(actuators)})."]


def _parse_mjcf(raw_text: str, stem: str) -> Tuple[RobotSpec, List[str]]:
    root = ET.fromstring(raw_text)
    name = root.attrib.get("model", stem)
    total_mass = 0.0
    diag_I = np.zeros(3, dtype=np.float64)
    for inert in root.findall(".//inertial"):
        total_mass += _safe_float(inert.attrib.get("mass"), 0.0)
        if inert.attrib.get("diaginertia"):
            diag_I += np.array(_parse_vec(inert.attrib.get("diaginertia"), 3), dtype=np.float64)
    for geom in root.findall(".//geom"):
        if geom.attrib.get("mass"):
            total_mass += _safe_float(geom.attrib.get("mass"), 0.0)
    if total_mass <= 0:
        total_mass = 2.0
    if float(np.sum(diag_I)) <= 0:
        diag_I = np.array([0.032, 0.032, 0.058])

    actuators: List[ActuatorSpec] = []
    for idx, act in enumerate(root.findall(".//actuator/*")):
        aname = act.attrib.get("name", f"act_{idx+1}")
        ang = math.radians(45 + idx * 90)
        actuators.append(
            ActuatorSpec(
                id=aname,
                name=aname,
                type="rotor" if act.tag in ("motor", "general") else "joint",
                position=[round(0.25 * math.cos(ang), 3), round(0.25 * math.sin(ang), 3), 0.03],
                axis=[0.0, 0.0, 1.0],
                spin_direction=-1 if idx % 2 == 0 else 1,  # type: ignore[arg-type]
            )
        )
    if not actuators:
        actuators = _default_quad_actuators()

    spec = RobotSpec(
        id=f"mjcf_{stem}_{uuid.uuid4().hex[:6]}",
        name=name,
        manufacturer="Imported MuJoCo MJCF",
        category="custom",
        description=f"Imported MuJoCo MJCF model '{name}'.",
        mass_kg=round(total_mass, 4),
        inertia_matrix=[[round(float(diag_I[0]), 6), 0.0, 0.0], [0.0, round(float(diag_I[1]), 6), 0.0], [0.0, 0.0, round(float(diag_I[2]), 6)]],
        actuators=actuators,
        procedural_style="quad_custom_modular",
    )
    return spec, [f"Parsed MuJoCo MJCF '{name}' (mass={total_mass:.3f} kg, actuators={len(actuators)})."]


def _parse_mesh_trimesh(file_path: Path, stem: str, ext: str) -> Tuple[RobotSpec, List[str]]:
    import trimesh

    loaded = trimesh.load(str(file_path), force="scene")
    notes: List[str] = []
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        mesh = trimesh.util.concatenate(meshes) if meshes else None
    else:
        mesh = loaded if isinstance(loaded, trimesh.Trimesh) else None

    if mesh is None or len(mesh.vertices) == 0:
        raise ValueError("Uploaded 3D mesh contains no valid vertices.")

    extents = np.maximum(np.array(mesh.extents, dtype=np.float64), 0.05)
    # Auto-detect millimeter CAD exports (e.g. > 10m drone mesh)
    scale_factor = 1.0
    if float(np.max(extents)) > 15.0:
        scale_factor = 0.001
        extents *= scale_factor
        notes.append("Detected millimeter units (>15 units); scaled geometry by 0.001 to meters.")

    # Estimate mass from watertight volume or bounding-box heuristic (carbon/polymer ~ 180 kg/m^3 effective bulk density)
    volume = abs(float(mesh.volume)) * (scale_factor ** 3) if mesh.is_watertight else float(np.prod(extents)) * 0.12
    est_mass = float(np.clip(volume * 180.0, 0.15, 35.0))
    if mesh.is_watertight:
        try:
            mesh_copy = mesh.copy()
            mesh_copy.apply_scale(scale_factor)
            mesh_copy.density = est_mass / max(1e-6, abs(float(mesh_copy.volume)))
            inertia = np.array(mesh_copy.moment_inertia, dtype=np.float64)
            com = np.array(mesh_copy.center_mass, dtype=np.float64)
            notes.append(f"Watertight volume={volume:.5f} m^3; computed exact mesh inertia tensor.")
        except Exception:
            inertia = np.diag([
                est_mass * (extents[1] ** 2 + extents[2] ** 2) / 12.0,
                est_mass * (extents[0] ** 2 + extents[2] ** 2) / 12.0,
                est_mass * (extents[0] ** 2 + extents[1] ** 2) / 12.0,
            ])
            com = np.zeros(3)
    else:
        inertia = np.diag([
            est_mass * (extents[1] ** 2 + extents[2] ** 2) / 12.0,
            est_mass * (extents[0] ** 2 + extents[2] ** 2) / 12.0,
            est_mass * (extents[0] ** 2 + extents[1] ** 2) / 12.0,
        ])
        com = np.array(mesh.bounding_box.centroid, dtype=np.float64) * scale_factor
        notes.append("Mesh is open/non-watertight; estimated inertia via bounding-box approximation.")

    wb = float(max(extents[0], extents[1]))
    asset_url = f"/api/assets/robots/{file_path.name}"
    spec = RobotSpec(
        id=f"mesh_{stem}_{uuid.uuid4().hex[:6]}",
        name=stem.replace("_", " ").replace("-", " ").title(),
        manufacturer=f"Imported {ext.upper().lstrip('.')}",
        category="custom",
        description=f"Imported 3D CAD mesh ({len(mesh.vertices)} verts, {len(mesh.faces)} faces).",
        mass_kg=round(est_mass, 3),
        dimensions_m=[round(float(extents[0]), 3), round(float(extents[1]), 3), round(float(extents[2]), 3)],
        wheelbase_m=round(wb, 3),
        com_offset_m=[round(float(x), 4) for x in com],
        inertia_matrix=[[round(float(v), 6) for v in row] for row in inertia],
        actuators=_default_quad_actuators(arm=max(0.12, wb * 0.42)),
        model_asset_url=asset_url,
        model_format=ext.lstrip("."),
        procedural_style="quad_custom_modular",
    )
    return spec, notes


def _parse_step_iges(raw_text: str, stem: str, ext: str) -> Tuple[RobotSpec, List[str]]:
    notes: List[str] = []
    upper = raw_text.upper()
    unit = (
        "mm"
        if ("MILLIMETRE" in upper or ".MILLI." in upper or "SI_UNIT(.MILLI.,.METRE.)" in upper or "MM" in upper[:2000])
        else "m"
    )
    scale = 0.001 if unit == "mm" else 1.0
    # Extract sample CARTESIAN_POINT coordinates for bounding box estimation
    pts = re.findall(r"CARTESIAN_POINT\([^,]*,\s*\(([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\)\)", raw_text)
    if pts:
        arr = np.array([[float(a), float(b), float(c)] for a, b, c in pts[:5000]], dtype=np.float64) * scale
        extents = np.maximum(np.max(arr, axis=0) - np.min(arr, axis=0), 0.1)
        notes.append(f"Extracted {len(pts)} CARTESIAN_POINT records ({unit}) -> dims {extents.round(3).tolist()} m.")
    else:
        extents = np.array([0.55, 0.55, 0.22])
        notes.append(f"No CARTESIAN_POINT entities parsed in {ext}; generated 0.55m proxy spec.")
    est_mass = float(np.clip(float(np.prod(extents)) * 28.0, 0.5, 25.0))
    spec = RobotSpec(
        id=f"cad_{stem}_{uuid.uuid4().hex[:6]}",
        name=stem.replace("_", " ").title(),
        manufacturer=f"Imported {ext.upper().lstrip('.')}",
        category="custom",
        description=f"Parametric {ext.upper().lstrip('.')} CAD assembly proxy (convert to GLB/STL for full triangle rendering).",
        mass_kg=round(est_mass, 3),
        dimensions_m=[round(float(x), 3) for x in extents],
        wheelbase_m=round(float(max(extents[0], extents[1])), 3),
        inertia_matrix=[
            [round(est_mass * 0.02, 5), 0.0, 0.0],
            [0.0, round(est_mass * 0.02, 5), 0.0],
            [0.0, 0.0, round(est_mass * 0.035, 5)],
        ],
        actuators=_default_quad_actuators(arm=float(max(0.15, max(extents[0], extents[1]) * 0.42))),
        model_format=ext.lstrip("."),
        procedural_style="quad_custom_modular",
    )
    return spec, notes


def _parse_usd(raw_text: str, stem: str) -> Tuple[RobotSpec, List[str]]:
    mass_m = re.search(r"physics:mass\s*=\s*([-\d.eE+]+)", raw_text)
    mass = _safe_float(mass_m.group(1), 1.8) if mass_m else 1.8
    prims = re.findall(r'def\s+\w+\s+"([^"]+)"', raw_text)
    notes = [f"Parsed ASCII USD prims ({len(prims)} found): {', '.join(prims[:6]) or 'none'}."]
    spec = RobotSpec(
        id=f"usd_{stem}_{uuid.uuid4().hex[:6]}",
        name=prims[0] if prims else stem.replace("_", " ").title(),
        manufacturer="Imported USD",
        category="custom",
        description=f"Imported OpenUSD descriptor with {len(prims)} prims.",
        mass_kg=round(max(0.05, mass), 3),
        actuators=_default_quad_actuators(),
        model_format="usda",
        procedural_style="quad_custom_modular",
    )
    return spec, notes


def _parse_param_file(raw_text: str, stem: str) -> Tuple[RobotSpec, List[str]]:
    params: Dict[str, float] = {}
    for line in raw_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = re.split(r"[\s,\t]+", line)
        # PX4: vehicle_id comp_id name value type | ArduPilot: NAME value
        if len(parts) >= 4 and parts[0].isdigit():
            params[parts[2].upper()] = _safe_float(parts[3], 0.0)
        elif len(parts) >= 2:
            params[parts[0].upper()] = _safe_float(parts[1], 0.0)

    cells = int(params.get("BAT1_N_CELLS", params.get("BATT_CELLS", 4))) or 4
    cap_mah = params.get("BAT1_CAPACITY", params.get("BATT_CAPACITY", 5000.0)) or 5000.0
    notes = [f"Parsed {len(params)} PX4/ArduPilot parameters (cells={cells}S, capacity={cap_mah:.0f} mAh)."]
    spec = RobotSpec(
        id=f"param_{stem}_{uuid.uuid4().hex[:6]}",
        name=f"PX4/ArduPilot {stem}",
        manufacturer="PX4 / ArduPilot Params",
        category="quadrotor_x",
        description=f"Imported parameter profile ({len(params)} params).",
        battery=BatterySpec(
            cells_s=max(1, min(24, cells)),
            nominal_voltage_v=round(cells * 3.7, 2),
            max_voltage_v=round(cells * 4.2, 2),
            cutoff_voltage_v=round(cells * 3.3, 2),
            capacity_mah=max(100.0, cap_mah),
        ),
        actuators=_default_quad_actuators(),
        procedural_style="quad_x_carbon",
    )
    return spec, notes


def import_robot_file(filename: str, content: bytes) -> Dict[str, Any]:
    """Save uploaded robot/CAD file and parse it into a RobotSpec + import notes."""
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(filename).name)
    ext = Path(safe_name).suffix.lower()
    stem = Path(safe_name).stem
    stored_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
    stored_path = ROBOT_ASSETS_DIR / stored_name
    stored_path.write_bytes(content)

    notes: List[str] = []
    if ext in (".urdf", ".xacro"):
        spec, notes = _parse_urdf(content.decode("utf-8", errors="ignore"), stem)
    elif ext == ".sdf":
        spec, notes = _parse_sdf(content.decode("utf-8", errors="ignore"), stem)
    elif ext == ".xml":
        txt = content.decode("utf-8", errors="ignore")
        if "<mujoco" in txt.lower():
            spec, notes = _parse_mjcf(txt, stem)
        elif "<sdf" in txt.lower():
            spec, notes = _parse_sdf(txt, stem)
        else:
            spec, notes = _parse_urdf(txt, stem)
    elif ext in (".stl", ".obj", ".dae", ".gltf", ".glb", ".ply", ".3mf"):
        spec, notes = _parse_mesh_trimesh(stored_path, stem, ext)
    elif ext in (".step", ".stp", ".igs", ".iges"):
        spec, notes = _parse_step_iges(content.decode("utf-8", errors="ignore"), stem, ext)
    elif ext in (".usd", ".usda"):
        spec, notes = _parse_usd(content.decode("utf-8", errors="ignore"), stem)
    elif ext == ".json":
        data = json.loads(content.decode("utf-8"))
        if "Vehicles" in data:
            vnames = list(data["Vehicles"].keys())
            spec = RobotSpec(
                id=f"airsim_{stem}_{uuid.uuid4().hex[:6]}",
                name=vnames[0] if vnames else f"AirSim {stem}",
                manufacturer="AirSim Settings",
                category="quadrotor_x",
                description=f"Imported AirSim vehicle profile ({', '.join(vnames)}).",
                actuators=_default_quad_actuators(),
                procedural_style="quad_x_carbon",
            )
            notes = [f"Extracted AirSim Vehicles: {', '.join(vnames)}."]
        else:
            spec = RobotSpec(**data)
            notes = ["Imported canonical DroneLab RobotSpec JSON."]
    elif ext == ".param":
        spec, notes = _parse_param_file(content.decode("utf-8", errors="ignore"), stem)
    else:
        raise ValueError(
            f"Unsupported robot file format '{ext}'. Supported: .urdf, .xacro, .sdf, .xml (MJCF), "
            ".stl, .obj, .dae, .gltf, .glb, .ply, .3mf, .step, .stp, .igs, .usd, .usda, .json, .param"
        )

    spec = spec.model_copy(update={"derived_metrics": compute_derived_metrics(spec)})
    return {
        "robot": spec.model_dump(),
        "format": ext.lstrip("."),
        "stored_filename": stored_name,
        "notes": notes,
    }


def export_urdf(robot: RobotSpec) -> str:
    """Serialize a RobotSpec into clean ROS/Gazebo-compatible URDF XML."""
    I = robot.inertia_matrix
    com = robot.com_offset_m
    dims = robot.dimensions_m
    lines = [
        '<?xml version="1.0"?>',
        f'<robot name="{re.sub(r"[^a-zA-Z0-9_]", "_", robot.id)}">',
        '  <link name="base_link">',
        '    <inertial>',
        f'      <origin xyz="{com[0]:.5f} {com[1]:.5f} {com[2]:.5f}" rpy="0 0 0"/>',
        f'      <mass value="{robot.mass_kg + robot.payload_kg:.5f}"/>',
        f'      <inertia ixx="{I[0][0]:.6f}" ixy="{I[0][1]:.6f}" ixz="{I[0][2]:.6f}" iyy="{I[1][1]:.6f}" iyz="{I[1][2]:.6f}" izz="{I[2][2]:.6f}"/>',
        '    </inertial>',
        '    <visual>',
        '      <geometry>',
        f'        <box size="{dims[0]:.4f} {dims[1]:.4f} {dims[2]:.4f}"/>',
        '      </geometry>',
        '    </visual>',
        '    <collision>',
        '      <geometry>',
        f'        <box size="{dims[0]:.4f} {dims[1]:.4f} {dims[2]:.4f}"/>',
        '      </geometry>',
        '    </collision>',
        '  </link>',
    ]
    for i, act in enumerate(robot.actuators):
        safe_id = re.sub(r"[^a-zA-Z0-9_]", "_", act.id) or f"act_{i}"
        lines += [
            f'  <link name="{safe_id}_link">',
            '    <inertial>',
            '      <mass value="0.025"/>',
            '      <inertia ixx="0.00001" ixy="0" ixz="0" iyy="0.00001" iyz="0" izz="0.00002"/>',
            '    </inertial>',
            '  </link>',
            f'  <joint name="{safe_id}_joint" type="continuous">',
            '    <parent link="base_link"/>',
            f'    <child link="{safe_id}_link"/>',
            f'    <origin xyz="{act.position[0]:.4f} {act.position[1]:.4f} {act.position[2]:.4f}" rpy="0 0 0"/>',
            f'    <axis xyz="{act.axis[0]:.4f} {act.axis[1]:.4f} {act.axis[2]:.4f}"/>',
            '  </joint>',
        ]
    lines.append("</robot>")
    return "\n".join(lines) + "\n"
