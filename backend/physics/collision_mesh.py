"""Custom 3D environment mesh collider (.glb, .gltf, .obj, .stl) with Three.js -> ENU transform and BVH."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

from backend.physics.collision_bounds import CONTACT_EPS_M, SweepHit, sweep_sphere
import trimesh

from backend.config import ENV_ASSETS_DIR

logger = logging.getLogger("dronelab.physics.collision_mesh")

SUPPORTED_MESH_EXTENSIONS = {".glb", ".gltf", ".obj", ".stl"}
_ENV_ASSET_URL_PREFIX = "/api/assets/environments/"


def three_to_enu(pts: np.ndarray) -> np.ndarray:
    """Convert Three.js Y-up coordinates [x_t, y_t, z_t] to canonical ENU [x_t, -z_t, y_t]."""
    arr = np.asarray(pts, dtype=np.float64)
    out = np.empty_like(arr)
    out[..., 0] = arr[..., 0]
    out[..., 1] = -arr[..., 2]
    out[..., 2] = arr[..., 1]
    return out


def resolve_env_asset_path(
    url_or_name: str,
    assets_dir: Optional[Path] = None,
) -> Path:
    """Safely resolve `/api/assets/environments/<filename>` inside ENV_ASSETS_DIR.

    Rejects path traversal, subdirectories, missing files, and unsupported extensions.
    """
    raw = (url_or_name or "").strip()
    if not raw:
        raise ValueError("Empty environment asset URL")
    if raw.startswith(_ENV_ASSET_URL_PREFIX):
        raw = raw[len(_ENV_ASSET_URL_PREFIX):]
    raw = raw.split("?", 1)[0].split("#", 1)[0]

    # Disallow any path separators or traversal components
    if "/" in raw or "\\" in raw or ".." in raw:
        raise ValueError(f"Invalid environment asset filename (traversal rejected): {url_or_name!r}")

    cleaned = Path(raw).name
    if not cleaned or cleaned in (".", "..") or cleaned != raw:
        raise ValueError(f"Invalid environment asset filename: {url_or_name!r}")

    ext = Path(cleaned).suffix.lower()
    if ext not in SUPPORTED_MESH_EXTENSIONS:
        raise ValueError(
            f"Unsupported 3D environment mesh extension {ext!r}; "
            f"supported: {sorted(SUPPORTED_MESH_EXTENSIONS)}"
        )

    base_dir = (assets_dir or ENV_ASSETS_DIR).resolve()
    target = (base_dir / cleaned).resolve()
    if not target.is_relative_to(base_dir):
        raise ValueError(f"Resolved asset path escapes ENV_ASSETS_DIR: {target}")
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"Environment 3D asset not found: {target}")
    return target


def _closest_points_on_triangles(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Vectorized Ericson closest-point-on-triangle from point p (3,) to M triangles (M, 3)."""
    ab = b - a
    ac = c - a
    ap = p[None, :] - a

    d1 = np.sum(ab * ap, axis=1)
    d2 = np.sum(ac * ap, axis=1)

    bp = p[None, :] - b
    d3 = np.sum(ab * bp, axis=1)
    d4 = np.sum(ac * bp, axis=1)

    cp = p[None, :] - c
    d5 = np.sum(ab * cp, axis=1)
    d6 = np.sum(ac * cp, axis=1)

    # Default interior barycentric region
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-12, denom, 1.0)
    v_int = vb / safe_denom
    w_int = vc / safe_denom
    out = a + ab * v_int[:, None] + ac * w_int[:, None]

    # Edge region AC (vb <= 0, d2 >= 0, d6 <= 0)
    mask_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(mask_ac):
        w = np.clip(d2[mask_ac] / np.maximum(1e-12, d2[mask_ac] - d6[mask_ac]), 0.0, 1.0)
        out[mask_ac] = a[mask_ac] + w[:, None] * ac[mask_ac]

    # Edge region AB (vc <= 0, d1 >= 0, d3 <= 0)
    mask_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(mask_ab):
        v = np.clip(d1[mask_ab] / np.maximum(1e-12, d1[mask_ab] - d3[mask_ab]), 0.0, 1.0)
        out[mask_ab] = a[mask_ab] + v[:, None] * ab[mask_ab]

    # Edge region BC (va <= 0, (d4 - d3) >= 0, (d5 - d6) >= 0)
    mask_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(mask_bc):
        num = d4[mask_bc] - d3[mask_bc]
        den = num + (d5[mask_bc] - d6[mask_bc])
        w = np.clip(num / np.maximum(1e-12, den), 0.0, 1.0)
        out[mask_bc] = b[mask_bc] + w[:, None] * (c[mask_bc] - b[mask_bc])

    # Vertex C (d6 >= 0, d5 <= d6)
    mask_c = (d6 >= 0.0) & (d5 <= d6)
    if np.any(mask_c):
        out[mask_c] = c[mask_c]

    # Vertex B (d3 >= 0, d4 <= d3)
    mask_b = (d3 >= 0.0) & (d4 <= d3)
    if np.any(mask_b):
        out[mask_b] = b[mask_b]

    # Vertex A (d1 <= 0, d2 <= 0)
    mask_a = (d1 <= 0.0) & (d2 <= 0.0)
    if np.any(mask_a):
        out[mask_a] = a[mask_a]

    return out


class _BVHNode:
    __slots__ = ("bmin", "bmax", "left", "right", "start", "count")

    def __init__(
        self,
        bmin: np.ndarray,
        bmax: np.ndarray,
        left: Optional["_BVHNode"] = None,
        right: Optional["_BVHNode"] = None,
        start: int = 0,
        count: int = 0,
    ) -> None:
        self.bmin = bmin
        self.bmax = bmax
        self.left = left
        self.right = right
        self.start = start
        self.count = count


class MeshCollider:
    """BVH-accelerated triangle mesh collider in canonical ENU coordinates."""

    _LEAF_SIZE = 16

    def __init__(
        self,
        mesh_or_path: Union[str, Path, trimesh.Trimesh, trimesh.Scene],
        name: str = "custom_world",
        convert_three_to_enu: bool = True,
    ) -> None:
        self.name = name
        mesh = self._load_and_flatten(mesh_or_path)
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if verts.size == 0 or faces.size == 0:
            raise ValueError(f"Loaded 3D mesh {name!r} contains no triangles")

        if convert_three_to_enu:
            verts = three_to_enu(verts)

        tris = verts[faces]  # (M, 3, 3)
        # Filter degenerate triangles
        e1 = tris[:, 1] - tris[:, 0]
        e2 = tris[:, 2] - tris[:, 0]
        cross = np.cross(e1, e2)
        norms = np.linalg.norm(cross, axis=1)
        valid = norms > 1e-10
        tris = tris[valid]
        if tris.shape[0] == 0:
            raise ValueError(f"Loaded 3D mesh {name!r} has only degenerate triangles")

        cross = cross[valid]
        norms = norms[valid]
        tri_normals = cross / norms[:, None]
        tri_min = np.min(tris, axis=1)
        tri_max = np.max(tris, axis=1)
        centroids = np.mean(tris, axis=1)

        order = np.arange(tris.shape[0], dtype=np.int64)
        self._root = self._build_bvh(order, tri_min, tri_max, centroids, 0, len(order), depth=0)

        self.tris = np.ascontiguousarray(tris[order], dtype=np.float64)
        self.v0 = np.ascontiguousarray(self.tris[:, 0], dtype=np.float64)
        self.v1 = np.ascontiguousarray(self.tris[:, 1], dtype=np.float64)
        self.v2 = np.ascontiguousarray(self.tris[:, 2], dtype=np.float64)
        self.e1 = np.ascontiguousarray(self.v1 - self.v0, dtype=np.float64)
        self.e2 = np.ascontiguousarray(self.v2 - self.v0, dtype=np.float64)
        self.tri_normals = np.ascontiguousarray(tri_normals[order], dtype=np.float64)
        self.bounds_min = self._root.bmin.copy()
        self.bounds_max = self._root.bmax.copy()
        self.triangle_count = int(self.tris.shape[0])

    @staticmethod
    def _load_and_flatten(
        mesh_or_path: Union[str, Path, trimesh.Trimesh, trimesh.Scene],
    ) -> trimesh.Trimesh:
        if isinstance(mesh_or_path, trimesh.Trimesh):
            return mesh_or_path
        if isinstance(mesh_or_path, trimesh.Scene):
            loaded = mesh_or_path
        else:
            p = Path(mesh_or_path)
            ext = p.suffix.lower()
            if ext not in SUPPORTED_MESH_EXTENSIONS:
                raise ValueError(f"Unsupported mesh format {ext!r}")
            loaded = trimesh.load(str(p), force=None)

        if isinstance(loaded, trimesh.Scene):
            try:
                mesh = loaded.to_mesh()
            except Exception:
                mesh = loaded.dump(concatenate=True)
            if isinstance(mesh, list):
                mesh = trimesh.util.concatenate(mesh)
            return mesh
        if isinstance(loaded, list):
            return trimesh.util.concatenate(loaded)
        if not isinstance(loaded, trimesh.Trimesh):
            raise ValueError(f"Unexpected trimesh object type: {type(loaded)!r}")
        return loaded

    @classmethod
    def from_asset_url(
        cls,
        world_asset_url: str,
        assets_dir: Optional[Path] = None,
    ) -> "MeshCollider":
        path = resolve_env_asset_path(world_asset_url, assets_dir=assets_dir)
        return cls(path, name=path.name, convert_three_to_enu=True)

    @classmethod
    def from_file(
        cls,
        path: Union[str, Path],
        convert_three_to_enu: bool = True,
    ) -> "MeshCollider":
        p = Path(path)
        return cls(p, name=p.name, convert_three_to_enu=convert_three_to_enu)

    def _build_bvh(
        self,
        order: np.ndarray,
        tri_min: np.ndarray,
        tri_max: np.ndarray,
        centroids: np.ndarray,
        start: int,
        end: int,
        depth: int,
    ) -> _BVHNode:
        sub = order[start:end]
        bmin = np.min(tri_min[sub], axis=0)
        bmax = np.max(tri_max[sub], axis=0)
        count = end - start
        if count <= self._LEAF_SIZE or depth >= 28:
            return _BVHNode(bmin=bmin, bmax=bmax, start=start, count=count)

        extents = bmax - bmin
        axis = int(np.argmax(extents))
        if extents[axis] < 1e-8:
            return _BVHNode(bmin=bmin, bmax=bmax, start=start, count=count)

        c_vals = centroids[sub, axis]
        mid_val = float(np.median(c_vals))
        left_mask = c_vals <= mid_val
        n_left = int(np.count_nonzero(left_mask))
        if n_left == 0 or n_left == count:
            # Fallback midpoint split by sorted order
            sort_idx = np.argsort(c_vals, kind="mergesort")
            order[start:end] = sub[sort_idx]
            mid = start + count // 2
        else:
            order[start:end] = np.concatenate([sub[left_mask], sub[~left_mask]])
            mid = start + n_left

        left = self._build_bvh(order, tri_min, tri_max, centroids, start, mid, depth + 1)
        right = self._build_bvh(order, tri_min, tri_max, centroids, mid, end, depth + 1)
        return _BVHNode(bmin=bmin, bmax=bmax, left=left, right=right)

    @staticmethod
    def _sphere_aabb_overlap(pos: np.ndarray, rad_sq: float, bmin: np.ndarray, bmax: np.ndarray) -> bool:
        clamped = np.clip(pos, bmin, bmax)
        diff = pos - clamped
        return float(np.dot(diff, diff)) <= rad_sq

    def _collect_sphere_candidates(self, pos: np.ndarray, rad: float) -> List[Tuple[int, int]]:
        rad_sq = rad * rad
        if not self._sphere_aabb_overlap(pos, rad_sq, self._root.bmin, self._root.bmax):
            return []
        leaves: List[Tuple[int, int]] = []
        stack = [self._root]
        while stack:
            node = stack.pop()
            if node.left is None:
                leaves.append((node.start, node.start + node.count))
            else:
                if self._sphere_aabb_overlap(pos, rad_sq, node.left.bmin, node.left.bmax):
                    stack.append(node.left)
                if node.right is not None and self._sphere_aabb_overlap(pos, rad_sq, node.right.bmin, node.right.bmax):
                    stack.append(node.right)
        return leaves

    def sweep_sphere_contact(self, start: np.ndarray, end: np.ndarray, rad: float) -> Optional[SweepHit]:
        """Find a first contact along a segment, including with open, thin meshes."""
        delta = end - start
        ranges = self._collect_sphere_candidates(0.5 * (start + end), rad + 0.5 * float(np.linalg.norm(delta)))
        if not ranges:
            return None
        idx = np.concatenate([np.arange(lo, hi, dtype=np.int64) for lo, hi in ranges])
        closest = _closest_points_on_triangles(start, self.v0[idx], self.v1[idx], self.v2[idx])
        offset = start - closest
        distance = np.linalg.norm(offset, axis=1)
        # Each triangle is convex. A triangle we are already touching and moving
        # away from cannot block the sweep, but another triangle farther along can.
        leaving = (distance <= rad + CONTACT_EPS_M) & ((offset @ delta) >= 0.0) & (distance > CONTACT_EPS_M)
        idx = idx[~leaving]
        if not idx.size:
            return None
        v0, v1, v2 = self.v0[idx], self.v1[idx], self.v2[idx]

        def closest_triangle(point: np.ndarray) -> Tuple[float, np.ndarray]:
            offsets = point - _closest_points_on_triangles(point, v0, v1, v2)
            distances_sq = np.einsum("ij,ij->i", offsets, offsets)
            nearest = int(np.argmin(distances_sq))
            distance = float(np.sqrt(distances_sq[nearest]))
            if distance > CONTACT_EPS_M:
                return distance, offsets[nearest] / distance
            normal = self.tri_normals[idx[nearest]]
            return distance, -normal if float(normal @ delta) > 0.0 else normal

        return sweep_sphere(start, end, rad, closest_triangle)

    def resolve_sphere_contact(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        rad: float,
        restitution: float = 0.25,
        is_aerial: bool = True,
        already_crashed: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[str]]:
        """Resolve sphere vs triangle-mesh contact using BVH closest-point query."""
        pos = np.array(pos, dtype=np.float64, copy=True)
        vel = np.array(vel, dtype=np.float64, copy=True)
        crash_reason: Optional[str] = None
        rest = 0.0 if already_crashed else float(np.clip(restitution, 0.0, 0.6))
        vn_thresh = -1.0 if is_aerial else -2.2
        crashed_here = bool(already_crashed)

        for _ in range(2):
            ranges_list = self._collect_sphere_candidates(pos, rad)
            if not ranges_list:
                break

            idx_chunks = [np.arange(s, e, dtype=np.int64) for s, e in ranges_list]
            cand_idx = np.concatenate(idx_chunks)
            cpts = _closest_points_on_triangles(
                pos,
                self.v0[cand_idx],
                self.v1[cand_idx],
                self.v2[cand_idx],
            )
            diffs = pos[None, :] - cpts
            dists_sq = np.sum(diffs * diffs, axis=1)
            best_local = int(np.argmin(dists_sq))
            min_d_sq = float(dists_sq[best_local])

            if min_d_sq >= rad * rad:
                break

            min_d = float(np.sqrt(min_d_sq))
            c_pt = cpts[best_local]
            if min_d > 1e-7:
                n = diffs[best_local] / min_d
            else:
                n = self.tri_normals[cand_idx[best_local]].copy()
                if float(np.dot(vel, n)) > 0.0:
                    n = -n

            pos = c_pt + n * rad
            vn = float(np.dot(vel, n))
            speed = float(np.linalg.norm(vel))
            if (vn < vn_thresh or (is_aerial and speed >= 1.5)) and crash_reason is None:
                crash_reason = f"mesh_collision ({self.name})"
                crashed_here = True
            if vn < 0.0:
                if abs(vn) < 0.08 or crashed_here:
                    vel = vel - vn * n
                    if already_crashed:
                        vel = vel * 0.2
                else:
                    dv_n = -(1.0 + rest) * vn * n
                    dv_norm = float(np.linalg.norm(dv_n))
                    if dv_norm > 35.0:
                        dv_n = dv_n * (35.0 / dv_norm)
                    vel = vel + dv_n

        return pos, vel, crash_reason

    @staticmethod
    def _rays_aabb_mask(
        origin: np.ndarray,
        inv_dirs: np.ndarray,
        ranges: np.ndarray,
        bmin: np.ndarray,
        bmax: np.ndarray,
        active_idx: np.ndarray,
    ) -> np.ndarray:
        sub_inv = inv_dirs[active_idx]
        t1 = (bmin[None, :] - origin[None, :]) * sub_inv
        t2 = (bmax[None, :] - origin[None, :]) * sub_inv
        tmin = np.maximum(0.05, np.max(np.minimum(t1, t2), axis=1))
        tmax = np.minimum(ranges[active_idx], np.min(np.maximum(t1, t2), axis=1))
        return active_idx[tmin <= tmax]

    def cast_rays(
        self,
        origin: np.ndarray,
        dirs: np.ndarray,
        max_r: float,
    ) -> np.ndarray:
        """Vectorized BVH Möller-Trumbore ray-triangle intersection against the mesh."""
        origin_arr = np.asarray(origin, dtype=np.float64).ravel()[:3]
        dirs_arr = np.asarray(dirs, dtype=np.float64)
        if dirs_arr.ndim == 1:
            dirs_arr = dirs_arr[None, :]
        n_rays = dirs_arr.shape[0]
        max_range = float(max(0.1, max_r))
        ranges = np.full(n_rays, max_range, dtype=np.float64)
        if n_rays == 0:
            return ranges

        d_norms = np.linalg.norm(dirs_arr, axis=1, keepdims=True)
        dirs_u = dirs_arr / np.maximum(1e-12, d_norms)

        # Safe inverse directions for slab intersection
        inv_dirs = np.where(
            np.abs(dirs_u) > 1e-8,
            1.0 / np.where(np.abs(dirs_u) > 1e-8, dirs_u, 1.0),
            1e9,
        )

        root_hits = self._rays_aabb_mask(
            origin_arr,
            inv_dirs,
            ranges,
            self._root.bmin,
            self._root.bmax,
            np.arange(n_rays, dtype=np.int64),
        )
        if root_hits.size == 0:
            return ranges

        stack: List[Tuple[_BVHNode, np.ndarray]] = [(self._root, root_hits)]
        while stack:
            node, ray_idx = stack.pop()
            if node.left is None:
                # Vectorized Möller-Trumbore for (R, K) = (len(ray_idx), node.count)
                s_i, e_i = node.start, node.start + node.count
                d_sub = dirs_u[ray_idx]  # (R, 3)
                e1_sub = self.e1[s_i:e_i]  # (K, 3)
                e2_sub = self.e2[s_i:e_i]  # (K, 3)
                v0_sub = self.v0[s_i:e_i]  # (K, 3)

                # pvec = d x e2 -> (R, K, 3)
                pvec = np.cross(d_sub[:, None, :], e2_sub[None, :, :])
                det = np.sum(e1_sub[None, :, :] * pvec, axis=2)  # (R, K)
                valid_det = np.abs(det) > 1e-9
                inv_det = np.where(valid_det, 1.0 / np.where(valid_det, det, 1.0), 0.0)

                tvec = origin_arr[None, :] - v0_sub  # (K, 3)
                u = np.sum(tvec[None, :, :] * pvec, axis=2) * inv_det  # (R, K)
                qvec = np.cross(tvec[None, :, :], e1_sub[None, :, :])  # (R, K, 3)
                v = np.sum(d_sub[:, None, :] * qvec, axis=2) * inv_det  # (R, K)
                t = np.sum(e2_sub[None, :, :] * qvec, axis=2) * inv_det  # (R, K)

                hit = valid_det & (u >= -1e-7) & (u <= 1.0 + 1e-7) & (v >= -1e-7) & ((u + v) <= 1.0 + 1e-7) & (t > 0.05)
                if np.any(hit):
                    t_masked = np.where(hit, t, max_range)
                    t_min_per_ray = np.min(t_masked, axis=1)
                    ranges[ray_idx] = np.minimum(ranges[ray_idx], t_min_per_ray)
            else:
                left_hits = self._rays_aabb_mask(origin_arr, inv_dirs, ranges, node.left.bmin, node.left.bmax, ray_idx)
                if left_hits.size > 0:
                    stack.append((node.left, left_hits))
                if node.right is not None:
                    right_hits = self._rays_aabb_mask(origin_arr, inv_dirs, ranges, node.right.bmin, node.right.bmax, ray_idx)
                    if right_hits.size > 0:
                        stack.append((node.right, right_hits))

        return np.clip(ranges, 0.05, max_range)


__all__ = [
    "MeshCollider",
    "SUPPORTED_MESH_EXTENSIONS",
    "resolve_env_asset_path",
    "three_to_enu",
]
