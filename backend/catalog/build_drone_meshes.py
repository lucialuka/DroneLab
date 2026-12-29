"""Fetch authentic open-source 3D drone meshes and convert to lightweight GLB assets.

Downloads verified open-source airframe meshes (PX4 Gazebo, ArduPilot SITL/Gazebo,
MuJoCo Menagerie, Cyberbotics Webots, ETH RotorS, CTU-MRS, Aerostack2, BebopS,
Hector Quadrotor, AMVLab), parses DAE/OBJ/STL/GLB with material colors, normalizes
into canonical DroneLab Three.js coordinates (+X forward, +Y up, +Z starboard),
decimates cleanly to compact binary GLB files under frontend/public/models/drones/,
and generates manifest.json with full license and upstream attribution.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
import trimesh
from lxml import etree

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = REPO_ROOT / "frontend" / "public" / "models" / "drones"
CACHE_DIR = Path("/tmp/dronelab_mesh_cache")


def _fetch_bytes(url: str) -> bytes:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16] + "_" + Path(url.split("?")[0]).name
    cached = CACHE_DIR / key
    if cached.exists() and cached.stat().st_size > 0:
        return cached.read_bytes()
    r = requests.get(url, timeout=30, headers={"User-Agent": "DroneLab-MeshImporter/1.0"})
    r.raise_for_status()
    cached.write_bytes(r.content)
    return r.content


def _euler_xyz_mat(r: float, p: float, y: float) -> np.ndarray:
    cx, sx = math.cos(r), math.sin(r)
    cy, sy = math.cos(p), math.sin(p)
    cz, sz = math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0, 0], [0, cx, -sx, 0], [0, sx, cx, 0], [0, 0, 0, 1]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy, 0], [0, 1, 0, 0], [-sy, 0, cy, 0], [0, 0, 0, 1]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0, 0], [sz, cz, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _pose_mat(
    xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = xyz
    R = _euler_xyz_mat(*rpy)
    S = np.diag([scale[0], scale[1], scale[2], 1.0])
    return T @ R @ S


def _axis_angle_mat(ax: float, ay: float, az: float, deg: float) -> np.ndarray:
    v = np.array([ax, ay, az], dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return np.eye(4, dtype=np.float64)
    v /= n
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    C = 1.0 - c
    x, y, z = v
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = np.array([
        [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
    ])
    return M


def _parse_dae_meshes(raw: bytes, default_rgba: Tuple[int, int, int, int]) -> List[Tuple[trimesh.Trimesh, Tuple[int, int, int, int]]]:
    """Pure-Python Collada 1.4.1 parser preserving geometry, scene transforms, unit scale, up_axis, and diffuse colors."""
    root = etree.fromstring(raw)

    def strip_ns(tag: str) -> str:
        return tag.split("}", 1)[-1] if "}" in tag else tag

    # Parse asset unit and up_axis
    unit_scale = 1.0
    up_axis = "Z_UP"
    for el in root.iter():
        t = strip_ns(el.tag)
        if t == "unit" and "meter" in el.attrib:
            try:
                unit_scale = float(el.attrib["meter"])
            except Exception:
                pass
        elif t == "up_axis" and el.text:
            up_axis = el.text.strip().upper()

    # Effects -> diffuse RGBA
    effect_colors: Dict[str, Tuple[int, int, int, int]] = {}
    for eff in root.iter():
        if strip_ns(eff.tag) != "effect":
            continue
        eid = eff.attrib.get("id", "")
        rgba = default_rgba
        for sub in eff.iter():
            if strip_ns(sub.tag) == "diffuse":
                for col in sub:
                    if strip_ns(col.tag) == "color" and col.text:
                        vals = [float(x) for x in col.text.split()[:4]]
                        if len(vals) >= 3:
                            a = vals[3] if len(vals) >= 4 else 1.0
                            rgba = (
                                int(max(0, min(255, round(vals[0] * 255)))),
                                int(max(0, min(255, round(vals[1] * 255)))),
                                int(max(0, min(255, round(vals[2] * 255)))),
                                int(max(40, min(255, round(a * 255)))),
                            )
        if eid:
            effect_colors[eid] = rgba

    # Materials -> effect color
    mat_colors: Dict[str, Tuple[int, int, int, int]] = {}
    for mat in root.iter():
        if strip_ns(mat.tag) != "material":
            continue
        mid = mat.attrib.get("id", "")
        mname = mat.attrib.get("name", "")
        col = default_rgba
        for sub in mat:
            if strip_ns(sub.tag) == "instance_effect":
                ref = sub.attrib.get("url", "").lstrip("#")
                col = effect_colors.get(ref, default_rgba)
        if mid:
            mat_colors[mid] = col
        if mname and mname not in mat_colors:
            mat_colors[mname] = col

    # Geometries -> list of (verts, faces, mat_symbol)
    geoms: Dict[str, List[Tuple[np.ndarray, np.ndarray, str]]] = {}
    for geom in root.iter():
        if strip_ns(geom.tag) != "geometry":
            continue
        gid = geom.attrib.get("id", "")
        mesh_el = None
        for ch in geom:
            if strip_ns(ch.tag) == "mesh":
                mesh_el = ch
                break
        if mesh_el is None:
            continue

        sources: Dict[str, np.ndarray] = {}
        vertices_map: Dict[str, str] = {}
        for ch in mesh_el:
            tag = strip_ns(ch.tag)
            if tag == "source":
                sid = ch.attrib.get("id", "")
                for sub in ch:
                    if strip_ns(sub.tag) == "float_array" and sub.text:
                        arr = np.fromstring(sub.text, sep=" ", dtype=np.float64)
                        sources[sid] = arr
            elif tag == "vertices":
                vid = ch.attrib.get("id", "")
                for sub in ch:
                    if strip_ns(sub.tag) == "input" and sub.attrib.get("semantic") == "POSITION":
                        vertices_map[vid] = sub.attrib.get("source", "").lstrip("#")

        parts: List[Tuple[np.ndarray, np.ndarray, str]] = []
        for ch in mesh_el:
            tag = strip_ns(ch.tag)
            if tag not in ("triangles", "polylist", "polygons"):
                continue
            mat_sym = ch.attrib.get("material", "")
            inputs = [s for s in ch if strip_ns(s.tag) == "input"]
            if not inputs:
                continue
            max_off = max(int(s.attrib.get("offset", "0")) for s in inputs)
            stride = max_off + 1
            v_off = 0
            pos_src_id = ""
            for inp in inputs:
                sem = inp.attrib.get("semantic", "")
                if sem == "VERTEX":
                    v_off = int(inp.attrib.get("offset", "0"))
                    vref = inp.attrib.get("source", "").lstrip("#")
                    pos_src_id = vertices_map.get(vref, vref)
                elif sem == "POSITION" and not pos_src_id:
                    v_off = int(inp.attrib.get("offset", "0"))
                    pos_src_id = inp.attrib.get("source", "").lstrip("#")
            pos_flat = sources.get(pos_src_id)
            if pos_flat is None or pos_flat.size < 9:
                continue
            verts = pos_flat.reshape((-1, 3))

            if tag == "triangles":
                p_el = next((s for s in ch if strip_ns(s.tag) == "p"), None)
                if p_el is None or not p_el.text:
                    continue
                idx = np.fromstring(p_el.text, sep=" ", dtype=np.int64)
                v_idx = idx[v_off::stride]
                n_tri = v_idx.size // 3
                if n_tri == 0:
                    continue
                faces = v_idx[: n_tri * 3].reshape((-1, 3))
                parts.append((verts, faces, mat_sym))
            elif tag == "polylist":
                vcount_el = next((s for s in ch if strip_ns(s.tag) == "vcount"), None)
                p_el = next((s for s in ch if strip_ns(s.tag) == "p"), None)
                if vcount_el is None or p_el is None or not vcount_el.text or not p_el.text:
                    continue
                vcounts = np.fromstring(vcount_el.text, sep=" ", dtype=np.int64)
                idx = np.fromstring(p_el.text, sep=" ", dtype=np.int64)
                v_idx = idx[v_off::stride]
                tri_list: List[Tuple[int, int, int]] = []
                cursor = 0
                for vc in vcounts:
                    vc_i = int(vc)
                    if cursor + vc_i > v_idx.size:
                        break
                    if vc_i == 3:
                        tri_list.append((int(v_idx[cursor]), int(v_idx[cursor + 1]), int(v_idx[cursor + 2])))
                    elif vc_i > 3:
                        v0 = int(v_idx[cursor])
                        for k in range(1, vc_i - 1):
                            tri_list.append((v0, int(v_idx[cursor + k]), int(v_idx[cursor + k + 1])))
                    cursor += vc_i
                if tri_list:
                    parts.append((verts, np.asarray(tri_list, dtype=np.int64), mat_sym))
            elif tag == "polygons":
                tri_list = []
                for p_el in ch:
                    if strip_ns(p_el.tag) != "p" or not p_el.text:
                        continue
                    idx = np.fromstring(p_el.text, sep=" ", dtype=np.int64)
                    v_idx = idx[v_off::stride]
                    if v_idx.size >= 3:
                        v0 = int(v_idx[0])
                        for k in range(1, v_idx.size - 1):
                            tri_list.append((v0, int(v_idx[k]), int(v_idx[k + 1])))
                if tri_list:
                    parts.append((verts, np.asarray(tri_list, dtype=np.int64), mat_sym))

        if parts and gid:
            geoms[gid] = parts

    # Library nodes (for instance_node)
    lib_nodes: Dict[str, Any] = {}
    for ln in root.iter():
        if strip_ns(ln.tag) == "library_nodes":
            for ch in ln:
                if strip_ns(ch.tag) == "node" and ch.attrib.get("id"):
                    lib_nodes[ch.attrib["id"]] = ch

    # Traverse visual_scene
    out: List[Tuple[trimesh.Trimesh, Tuple[int, int, int, int]]] = []

    def walk_node(node: Any, parent_mat: np.ndarray) -> None:
        M = np.eye(4, dtype=np.float64)
        for ch in node:
            t = strip_ns(ch.tag)
            if t == "matrix" and ch.text:
                vals = np.fromstring(ch.text, sep=" ", dtype=np.float64)
                if vals.size == 16:
                    M = M @ vals.reshape((4, 4))
            elif t == "translate" and ch.text:
                vals = np.fromstring(ch.text, sep=" ", dtype=np.float64)
                if vals.size >= 3:
                    T = np.eye(4, dtype=np.float64)
                    T[:3, 3] = vals[:3]
                    M = M @ T
            elif t == "rotate" and ch.text:
                vals = np.fromstring(ch.text, sep=" ", dtype=np.float64)
                if vals.size >= 4:
                    M = M @ _axis_angle_mat(vals[0], vals[1], vals[2], vals[3])
            elif t == "scale" and ch.text:
                vals = np.fromstring(ch.text, sep=" ", dtype=np.float64)
                if vals.size >= 3:
                    M = M @ np.diag([vals[0], vals[1], vals[2], 1.0])
        world = parent_mat @ M

        for ch in node:
            t = strip_ns(ch.tag)
            if t == "node":
                walk_node(ch, world)
            elif t == "instance_node":
                ref = ch.attrib.get("url", "").lstrip("#")
                if ref in lib_nodes:
                    walk_node(lib_nodes[ref], world)
            elif t == "instance_geometry":
                gref = ch.attrib.get("url", "").lstrip("#")
                # Resolve symbol -> material target bindings
                sym_map: Dict[str, str] = {}
                for bm in ch.iter():
                    if strip_ns(bm.tag) == "instance_material":
                        sym = bm.attrib.get("symbol", "")
                        tgt = bm.attrib.get("target", "").lstrip("#")
                        if sym and tgt:
                            sym_map[sym] = tgt
                for verts, faces, mat_sym in geoms.get(gref, []):
                    target_mid = sym_map.get(mat_sym, mat_sym)
                    rgba = mat_colors.get(target_mid, mat_colors.get(mat_sym, default_rgba))
                    valid_mask = (faces[:, 0] < len(verts)) & (faces[:, 1] < len(verts)) & (faces[:, 2] < len(verts))
                    f_clean = faces[valid_mask]
                    if len(f_clean) == 0:
                        continue
                    tm = trimesh.Trimesh(vertices=verts.copy(), faces=f_clean, process=False)
                    tm.apply_transform(world)
                    out.append((tm, rgba))

    found_scene = False
    for vs in root.iter():
        if strip_ns(vs.tag) == "visual_scene":
            found_scene = True
            for ch in vs:
                if strip_ns(ch.tag) == "node":
                    walk_node(ch, np.eye(4, dtype=np.float64))

    if not found_scene or not out:
        for parts in geoms.values():
            for verts, faces, mat_sym in parts:
                rgba = mat_colors.get(mat_sym, default_rgba)
                tm = trimesh.Trimesh(vertices=verts.copy(), faces=faces, process=False)
                out.append((tm, rgba))

    # Apply Collada unit_scale and normalize Collada Y_UP -> Gazebo Z_UP so all DAE behave consistently like Gazebo Z-up
    post = np.diag([unit_scale, unit_scale, unit_scale, 1.0])
    if up_axis == "Y_UP":
        # Rotate +90 deg around X: (x, y, z)_YUP -> (x, -z, y)_ZUP
        R_y2z = _euler_xyz_mat(math.pi / 2.0, 0.0, 0.0)
        post = R_y2z @ post
    elif up_axis == "X_UP":
        R_x2z = _euler_xyz_mat(0.0, -math.pi / 2.0, 0.0)
        post = R_x2z @ post

    for tm, _ in out:
        tm.apply_transform(post)
    return out


def _load_source_part(
    url: str,
    default_rgba: Tuple[int, int, int, int],
    override_rgba: Optional[Tuple[int, int, int, int]] = None,
) -> List[Tuple[trimesh.Trimesh, Tuple[int, int, int, int]]]:
    raw = _fetch_bytes(url)
    ext = Path(url.split("?")[0]).suffix.lower()
    if ext == ".dae":
        parts = _parse_dae_meshes(raw, override_rgba or default_rgba)
        if override_rgba is not None:
            return [(tm, override_rgba) for tm, _ in parts]
        return parts

    import io
    loaded = trimesh.load(io.BytesIO(raw), file_type=ext.lstrip("."), force="scene")
    out: List[Tuple[trimesh.Trimesh, Tuple[int, int, int, int]]] = []
    if isinstance(loaded, trimesh.Scene):
        for node_name in loaded.graph.nodes_geometry:
            tf, geom_name = loaded.graph[node_name]
            g = loaded.geometry.get(geom_name)
            if not isinstance(g, trimesh.Trimesh) or len(g.vertices) == 0 or len(g.faces) == 0:
                continue
            tm = g.copy()
            tm.apply_transform(tf)
            rgba = override_rgba or default_rgba
            if override_rgba is None and hasattr(tm.visual, "material") and tm.visual.material is not None:
                mat = tm.visual.material
                mc = getattr(mat, "main_color", None)
                if mc is not None and len(mc) >= 3:
                    rgba = (int(mc[0]), int(mc[1]), int(mc[2]), int(mc[3]) if len(mc) >= 4 else 255)
            out.append((tm, rgba))
    elif isinstance(loaded, trimesh.Trimesh) and len(loaded.vertices) > 0:
        out.append((loaded, override_rgba or default_rgba))
    return out


def _decimate_vertex_cluster(tm: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    """Fast, robust voxel vertex-clustering decimation that preserves silhouette without external C libs."""
    if len(tm.faces) <= target_faces or len(tm.vertices) < 12:
        return tm
    verts = np.asarray(tm.vertices, dtype=np.float64)
    faces = np.asarray(tm.faces, dtype=np.int64)
    bmin = verts.min(axis=0)
    span = float(np.max(verts.max(axis=0) - bmin))
    if span <= 1e-9:
        return tm

    # Binary search voxel grid resolution to land cleanly near target_faces
    lo, hi = 18.0, 260.0
    best_v, best_f = verts, faces
    for _ in range(9):
        res = 0.5 * (lo + hi)
        cell = span / res
        q = np.floor((verts - bmin) / cell).astype(np.int64)
        # Map unique quantized coordinates
        _, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
        # Average vertex positions per cluster
        n_clust = len(counts)
        new_v = np.zeros((n_clust, 3), dtype=np.float64)
        np.add.at(new_v, inv, verts)
        new_v /= counts[:, None]
        new_f = inv[faces]
        # Drop degenerate triangles (repeated vertices)
        keep = (new_f[:, 0] != new_f[:, 1]) & (new_f[:, 1] != new_f[:, 2]) & (new_f[:, 0] != new_f[:, 2])
        new_f = new_f[keep]
        if len(new_f) > 0:
            # Remove exact duplicate triangles
            sorted_f = np.sort(new_f, axis=1)
            _, uniq_idx = np.unique(sorted_f, axis=0, return_index=True)
            new_f = new_f[np.sort(uniq_idx)]
        if len(new_f) > target_faces:
            hi = res
            best_v, best_f = new_v, new_f
        else:
            lo = res
            if len(new_f) >= max(40, target_faces // 3):
                best_v, best_f = new_v, new_f

    if len(best_f) < 12:
        return tm
    out = trimesh.Trimesh(vertices=best_v, faces=best_f, process=False)
    out.remove_unreferenced_vertices()
    return out


def _enu_to_three_mat() -> np.ndarray:
    """Convert Gazebo/ROS ENU (+X fwd, +Y left, +Z up) -> Three.js Y-up (+X fwd, +Y up, +Z right)."""
    # Matches Shaders.ts enuToThree: (x, y, z)_ENU -> (x, z, -y)_THREE
    return np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def build_asset(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble, transform, orient, decimate, verify, and export one drone GLB asset."""
    asset_id = spec["id"]
    default_rgba = tuple(spec.get("default_rgba", (52, 60, 74, 255)))
    # Group geometries by RGBA color to minimize GLB draw calls and nodes
    buckets: Dict[Tuple[int, int, int, int], List[trimesh.Trimesh]] = {}

    for part in spec["parts"]:
        url = part["url"]
        override_rgba = tuple(part["rgba"]) if part.get("rgba") else None
        p_xyz = tuple(part.get("xyz", (0.0, 0.0, 0.0)))
        p_rpy = tuple(part.get("rpy", (0.0, 0.0, 0.0)))
        p_scale = tuple(part.get("scale", (1.0, 1.0, 1.0)))
        T_part = _pose_mat(p_xyz, p_rpy, p_scale)

        loaded_parts = _load_source_part(url, default_rgba, override_rgba)
        for tm, rgba in loaded_parts:
            if len(tm.vertices) == 0 or len(tm.faces) == 0:
                continue
            tm = tm.copy()
            if asset_id == "skydio_x2":
                # The OBJ contains four thin propeller sweep discs. Keep the
                # motor pods, but replace the discs with the animated blades.
                tm.merge_vertices(merge_tex=True, merge_norm=True)
                parts = tm.split(only_watertight=False)
                keep = [m for m in parts if not (m.extents[0] > 25 and m.extents[2] > 25 and m.extents[1] < 0.2)]
                if len(parts) - len(keep) != 4:
                    raise ValueError("Unexpected X2 propeller geometry")
                tm = trimesh.util.concatenate(keep)
            tm.apply_transform(T_part)
            # Filter NaN/Inf vertices
            if not np.all(np.isfinite(tm.vertices)):
                continue
            # Snap near-white/black colors slightly so PBR shading stays crisp under studio lighting
            buckets.setdefault(rgba, []).append(tm)

    if not buckets:
        raise RuntimeError(f"Asset '{asset_id}' produced 0 geometry triangles!")

    # Merge each color bucket
    merged_groups: List[Tuple[Tuple[int, int, int, int], trimesh.Trimesh]] = []
    total_faces_raw = 0
    for rgba, tms in buckets.items():
        m = trimesh.util.concatenate(tms) if len(tms) > 1 else tms[0]
        merged_groups.append((rgba, m))
        total_faces_raw += len(m.faces)

    # Apply pre-ENU rotation (e.g. yaw fix in Z-up) then ENU -> Three.js Y-up
    coord_mode = spec.get("coord_mode", "enu")  # "enu" (Z-up) or "three" (already Y-up)
    pre_rpy = tuple(spec.get("pre_rpy_deg", (0.0, 0.0, 0.0)))
    T_pre = _euler_xyz_mat(*[math.radians(a) for a in pre_rpy])
    T_conv = (_enu_to_three_mat() @ T_pre) if coord_mode == "enu" else T_pre

    all_min = np.array([np.inf, np.inf, np.inf])
    all_max = np.array([-np.inf, -np.inf, -np.inf])
    for _, m in merged_groups:
        m.apply_transform(T_conv)
        all_min = np.minimum(all_min, m.bounds[0])
        all_max = np.maximum(all_max, m.bounds[1])

    extents = all_max - all_min
    center = 0.5 * (all_min + all_max)
    max_ext = float(np.max(extents))
    target_max = float(spec.get("target_max_m", 0.5))
    uniform_scale = target_max / max(1e-6, max_ext)

    # Keep the authored body origin when mounting to an SDF/MJCF actuator
    # layout. Antennas, batteries and landing gear bias the AABB centre.
    if "meters_per_unit" in spec:
        uniform_scale = spec["meters_per_unit"]
        center = np.zeros(3)
    T_norm = np.eye(4, dtype=np.float64)
    T_norm[:3, :3] *= uniform_scale
    T_norm[:3, 3] = -center * uniform_scale

    max_faces_total = int(spec.get("max_faces", 4500))
    scene = trimesh.Scene()
    final_verts = 0
    final_faces = 0
    for idx, (rgba, m) in enumerate(merged_groups):
        m.apply_transform(T_norm)
        m.remove_unreferenced_vertices()
        if total_faces_raw > max_faces_total:
            share = max(120, int(round(max_faces_total * (len(m.faces) / max(1, total_faces_raw)))))
            if "meters_per_unit" in spec:
                # Offline rebuild dependency: fast-simplification. Preserve the
                # narrow motor supports lost by coarse vertex clustering.
                m.merge_vertices(merge_tex=True, merge_norm=True)
                m = m.simplify_quadric_decimation(face_count=share)
            else:
                m = _decimate_vertex_cluster(m, share)
        # Convert vertices to float32 cleanly & attach PBR material
        m = trimesh.Trimesh(
            vertices=np.asarray(m.vertices, dtype=np.float32),
            faces=np.asarray(m.faces, dtype=np.int32),
            process=False,
        )
        r, g, b, a = rgba
        lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        metallic = 0.42 if lum < 0.35 else 0.18
        roughness = 0.38 if lum < 0.35 else 0.46
        mat = trimesh.visual.material.PBRMaterial(
            name=f"{asset_id}_mat_{idx}",
            baseColorFactor=[r / 255.0, g / 255.0, b / 255.0, a / 255.0],
            metallicFactor=metallic,
            roughnessFactor=roughness,
            doubleSided=True,
        )
        m.visual = trimesh.visual.TextureVisuals(material=mat)
        scene.add_geometry(m, node_name=f"{asset_id}_part_{idx}", geom_name=f"{asset_id}_geom_{idx}")
        final_verts += len(m.vertices)
        final_faces += len(m.faces)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{asset_id}.glb"
    glb_bytes = scene.export(file_type="glb")
    out_path.write_bytes(glb_bytes)

    # Verify round-trip load + GLB magic header
    assert glb_bytes[:4] == b"glTF", f"{asset_id}: invalid GLB magic"
    check = trimesh.load(out_path, force="scene")
    chk_ext = [round(float(x), 4) for x in check.extents]

    return {
        "id": asset_id,
        "filename": out_path.name,
        "url": f"/models/drones/{out_path.name}",
        "name": spec["name"],
        "source_repo": spec["source_repo"],
        "source_url": spec["source_url"],
        "license": spec["license"],
        "has_baked_rotors": bool(spec.get("has_baked_rotors", False)),
        "vertices": final_verts,
        "faces": final_faces,
        "size_bytes": len(glb_bytes),
        "extents_m": chk_ext,
    }


def main() -> int:
    from backend.catalog.mesh_sources import MESH_ASSET_SPECS

    only = set(sys.argv[1:])
    manifest_entries: List[Dict[str, Any]] = []
    manifest_path = OUT_DIR / "manifest.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if only and manifest_path.exists():
        for entry in json.loads(manifest_path.read_text()).get("models", []):
            existing[entry["id"]] = entry

    failed: List[Tuple[str, str]] = []
    for spec in MESH_ASSET_SPECS:
        aid = spec["id"]
        if only and aid not in only:
            if aid in existing:
                manifest_entries.append(existing[aid])
            continue
        try:
            info = build_asset(spec)
            manifest_entries.append(info)
            print(
                f"[OK] {aid:24s} {info['size_bytes']/1024:6.1f}KB  "
                f"v={info['vertices']:5d} f={info['faces']:5d}  ext={info['extents_m']}"
            )
        except Exception as exc:
            if aid in existing:
                manifest_entries.append(existing[aid])
            failed.append((aid, str(exc)))
            print(f"[FAIL] {aid:24s}: {exc}")

    manifest_entries.sort(key=lambda x: x["id"])
    total_kb = sum(e["size_bytes"] for e in manifest_entries) / 1024.0
    manifest = {
        "version": 1,
        "coordinate_system": "Three.js right-handed Y-up (+X forward, +Y up, +Z starboard)",
        "model_count": len(manifest_entries),
        "total_size_bytes": sum(e["size_bytes"] for e in manifest_entries),
        "models": manifest_entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nDone: {len(manifest_entries)} models built ({total_kb:.1f} KB total), {len(failed)} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
