"""Spatial-grid-indexed real-world collision & vectorized LiDAR raycasting for PhysicsEngine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.gis.realworld.terrain import TerrainSampler
from backend.gis.realworld.vector import point_in_ring
from backend.physics.collision_bounds import SweepHit, sweep_sphere


@dataclass
class BuildingPrism:
    bid: str
    outer: np.ndarray  # (N, 2) float64
    holes: List[np.ndarray]
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    cx: float
    cy: float
    max_r: float
    z_min: float
    z_eave: float
    z_top: float
    is_pitched: bool


@dataclass
class WaterPoly:
    wid: str
    outer: np.ndarray  # (N, 2)
    holes: List[np.ndarray]
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    level_z: float


@dataclass(frozen=True)
class WaterLine:
    start: Tuple[float, float, float]
    end: Tuple[float, float, float]
    half_width: float


@dataclass
class RoadSegment:
    x0: float
    y0: float
    z0: float
    x1: float
    y1: float
    z1: float
    half_width: float
    road_class: str
    road_name: Optional[str]
    is_sidewalk: bool
    is_bridge: bool
    speed_kph: int
    heading_rad: float
    deck_thickness_m: float


def _point_to_segment_2d(
    x: float,
    y: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> Tuple[float, float]:
    """Return (param_t_in_0_1, perpendicular_distance_m) from (x, y) to segment (x0,y0)-(x1,y1)."""
    dx = x1 - x0
    dy = y1 - y0
    len2 = dx * dx + dy * dy
    if len2 <= 1e-12:
        return 0.0, math.hypot(x - x0, y - y0)
    t = ((x - x0) * dx + (y - y0) * dy) / len2
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    px = x0 + t * dx
    py = y0 + t * dy
    return t, math.hypot(x - px, y - py)


def _point_in_ring_np_single(x: float, y: float, ring: np.ndarray) -> bool:
    n = ring.shape[0]
    if n < 3:
        return False
    x1 = ring[:, 0]
    y1 = ring[:, 1]
    x2 = np.roll(x1, -1)
    y2 = np.roll(y1, -1)
    cond = (y1 > y) != (y2 > y)
    if not np.any(cond):
        return False
    x_int = (x2[cond] - x1[cond]) * (y - y1[cond]) / (y2[cond] - y1[cond] + 1e-18) + x1[cond]
    return bool(np.count_nonzero(x < x_int) & 1)


def _closest_point_on_ring(x: float, y: float, ring: np.ndarray) -> Tuple[float, float, float, np.ndarray]:
    """Return the nearest point, squared distance and direction of the polygon edge."""
    p0 = ring
    p1 = np.roll(ring, -1, axis=0)
    d = p1 - p0
    len2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
    px = x - p0[:, 0]
    py = y - p0[:, 1]
    t = np.where(len2 > 1e-12, (px * d[:, 0] + py * d[:, 1]) / np.maximum(1e-12, len2), 0.0)
    t = np.clip(t, 0.0, 1.0)
    cx = p0[:, 0] + t * d[:, 0]
    cy = p0[:, 1] + t * d[:, 1]
    dx = x - cx
    dy = y - cy
    dist2 = dx * dx + dy * dy
    idx = int(np.argmin(np.where(len2 > 1e-12, dist2, np.inf)))
    return float(cx[idx]), float(cy[idx]), float(dist2[idx]), d[idx]


def _prism_distance(point: np.ndarray, prism: BuildingPrism, roof_z: float) -> Tuple[float, np.ndarray]:
    x, y, z = map(float, point)
    rings = [prism.outer, *prism.holes]
    cx, cy, distance_sq, edge = min((_closest_point_on_ring(x, y, ring) for ring in rings), key=lambda hit: hit[2])

    def inside_footprint(px: float, py: float) -> bool:
        return _point_in_ring_np_single(px, py, prism.outer) and not any(
            _point_in_ring_np_single(px, py, hole) for hole in prism.holes
        )

    distance = math.sqrt(distance_sq)
    side = -distance if inside_footprint(x, y) else distance
    cap = max(prism.z_min - z, z - roof_z)
    nz = -1.0 if prism.z_min - z > z - roof_z else 1.0
    if distance > 1e-10:
        normal = np.array([(x - cx) / side, (y - cy) / side, 0.0])
    else:
        # At an exact wall point, find which side of the nearest edge is free.
        length = float(np.linalg.norm(edge))
        nx, ny = (-edge[1] / length, edge[0] / length) if length > 1e-10 else (1.0, 0.0)
        if inside_footprint(x + nx * 1e-5, y + ny * 1e-5):
            nx, ny = -nx, -ny
        normal = np.array([nx, ny, 0.0])
    if side > 0.0 and cap > 0.0:
        separation = math.hypot(side, cap)
        return separation, (side * normal + np.array([0.0, 0.0, nz * cap])) / separation
    if cap >= side:
        return cap, np.array([0.0, 0.0, nz])
    return side, normal


class RealWorldCollisionWorld:
    """Uniform 2D spatial grid index for fast collision and LiDAR raycasting on a RealWorldScene."""

    def __init__(
        self,
        scene: Dict[str, Any],
        sampler: TerrainSampler,
        cell_size_m: Optional[float] = None,
    ) -> None:
        self.scene_id: str = str(scene.get("id") or "")
        self.sampler = sampler
        self.width_m = sampler.width_m
        self.height_m = sampler.height_m
        self.half_w = sampler.half_w
        self.half_h = sampler.half_h
        self.bathymetry: Dict[str, Any] = dict(
            scene.get("bathymetry") or (scene.get("terrain") or {}).get("bathymetry") or {}
        )

        buildings = scene.get("buildings") or []
        if cell_size_m is None:
            n_b = len(buildings)
            if n_b > 1500:
                chosen = 15.0
            elif n_b > 500:
                chosen = 20.0
            else:
                chosen = 25.0
        else:
            chosen = float(cell_size_m)
        self.cell_size = max(12.0, chosen)

        self.prisms: List[BuildingPrism] = []
        self._bldg_grid: Dict[Tuple[int, int], List[int]] = {}

        self.waters: List[WaterPoly] = []
        self._water_grid: Dict[Tuple[int, int], List[int]] = {}
        self.water_lines: List[WaterLine] = []
        self._water_line_grid: Dict[Tuple[int, int], List[int]] = {}

        self.road_segments: List[RoadSegment] = []
        self._road_grid: Dict[Tuple[int, int], List[int]] = {}
        self._bridge_grid: Dict[Tuple[int, int], List[int]] = {}

        self._tree_grid: Dict[Tuple[int, int], List[int]] = {}
        self._furn_grid: Dict[Tuple[int, int], List[int]] = {}

        self._build_buildings(buildings)
        self._build_water(scene.get("water") or [])
        self._build_roads(scene.get("roads") or [])
        self._build_trees(scene.get("trees") or [])
        self._build_furniture(scene.get("furniture") or [])

    def _cell_range(self, min_x: float, min_y: float, max_x: float, max_y: float) -> Tuple[int, int, int, int]:
        inv = 1.0 / self.cell_size
        return (
            int(math.floor(min_x * inv)),
            int(math.floor(min_y * inv)),
            int(math.floor(max_x * inv)),
            int(math.floor(max_y * inv)),
        )

    def _add_prism(self, bid: str, item: Dict[str, Any]) -> None:
        fp = item.get("footprint") or []
        if len(fp) < 3:
            return
        outer = np.asarray(fp, dtype=np.float64)
        if outer.ndim != 2 or outer.shape[1] != 2:
            return
        holes = [
            np.asarray(h, dtype=np.float64)
            for h in (item.get("holes") or [])
            if len(h) >= 3
        ]
        min_x, min_y = float(np.min(outer[:, 0])), float(np.min(outer[:, 1]))
        max_x, max_y = float(np.max(outer[:, 0])), float(np.max(outer[:, 1]))
        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)
        max_r = max(1.0, float(np.max(np.hypot(outer[:, 0] - cx, outer[:, 1] - cy))))

        base_z = float(item.get("base_z") or 0.0)
        min_h = float(item.get("min_height") or 0.0)
        height = max(1.0, float(item.get("height") or 10.0))
        roof = item.get("roof") or {}
        roof_shape = str(roof.get("shape") or "flat")
        roof_h = float(roof.get("height") or 0.0)
        is_pitched = roof_shape != "flat" and roof_h > 0.2
        z_top = base_z + height
        z_eave = base_z + max(min_h + 0.5, height - roof_h) if is_pitched else z_top

        idx = len(self.prisms)
        self.prisms.append(
            BuildingPrism(
                bid=bid,
                outer=outer,
                holes=holes,
                min_x=min_x,
                min_y=min_y,
                max_x=max_x,
                max_y=max_y,
                cx=cx,
                cy=cy,
                max_r=max_r,
                z_min=base_z + min_h,
                z_eave=z_eave,
                z_top=z_top,
                is_pitched=is_pitched,
            )
        )
        cx0, cy0, cx1, cy1 = self._cell_range(min_x, min_y, max_x, max_y)
        for gx in range(cx0, cx1 + 1):
            for gy in range(cy0, cy1 + 1):
                self._bldg_grid.setdefault((gx, gy), []).append(idx)

    def _build_buildings(self, buildings: List[Dict[str, Any]]) -> None:
        for b in buildings:
            bid = str(b.get("id") or "b")
            parts = b.get("parts") or []
            if parts:
                for p_idx, part in enumerate(parts):
                    self._add_prism(f"{bid}_p{p_idx}", part)
            else:
                self._add_prism(bid, b)

    def _build_water(self, water_list: List[Dict[str, Any]]) -> None:
        for w in water_list:
            wid = str(w.get("id") or "w")
            if wid == "global_ocean_surface":
                continue  # The persisted rectangle is a render extent, not a wet mask.
            is_sea = w.get("kind") == "sea"
            if is_sea and self.bathymetry.get("has_marine"):
                continue  # The bathymetric shoreline and sea datum define open water.
            lvl = float(w.get("level_z") or 0.0)
            line = w.get("line") or []
            width = max(0.1, float(w.get("width_m") or 2.0) * 0.5)
            for a, b in zip(line, line[1:]):
                idx = len(self.water_lines)
                self.water_lines.append(WaterLine(tuple(a[:3]), tuple(b[:3]), width))
                x0, y0, x1, y1 = self._cell_range(
                    min(a[0], b[0]) - width, min(a[1], b[1]) - width,
                    max(a[0], b[0]) + width, max(a[1], b[1]) + width,
                )
                for gx in range(x0, x1 + 1):
                    for gy in range(y0, y1 + 1):
                        self._water_line_grid.setdefault((gx, gy), []).append(idx)
            holes = [
                np.asarray(h, dtype=np.float64)
                for h in (w.get("holes") or [])
                if len(h) >= 3
            ]
            for r in w.get("rings") or []:
                if len(r) < 3:
                    continue
                outer = np.asarray(r, dtype=np.float64)
                min_x, min_y = float(np.min(outer[:, 0])), float(np.min(outer[:, 1]))
                max_x, max_y = float(np.max(outer[:, 0])), float(np.max(outer[:, 1]))
                idx = len(self.waters)
                self.waters.append(
                    WaterPoly(wid=wid, outer=outer, holes=holes, min_x=min_x, min_y=min_y, max_x=max_x, max_y=max_y, level_z=lvl)
                )
                cx0, cy0, cx1, cy1 = self._cell_range(min_x, min_y, max_x, max_y)
                for gx in range(cx0, cx1 + 1):
                    for gy in range(cy0, cy1 + 1):
                        self._water_grid.setdefault((gx, gy), []).append(idx)

    def _build_roads(self, roads: List[Dict[str, Any]]) -> None:
        for r in roads:
            pts = r.get("points") or []
            if len(pts) < 2:
                continue
            rclass = str(r.get("class") or "residential")
            rname = r.get("name")
            half_w = max(0.5, float(r.get("width_m") or 6.0) * 0.5)
            is_bridge = bool(r.get("bridge"))
            is_sidewalk = bool(r.get("is_sidewalk")) or rclass in ("footway", "pedestrian")
            speed_kph = int(r.get("speed_kph") or 30)
            deck_thick = float(r.get("deck_thickness_m") or (1.2 if is_bridge else 0.0))

            for i in range(len(pts) - 1):
                p0 = pts[i]
                p1 = pts[i + 1]
                x0, y0, z0 = float(p0[0]), float(p0[1]), float(p0[2])
                x1, y1, z1 = float(p1[0]), float(p1[1]), float(p1[2])
                heading = math.atan2(y1 - y0, x1 - x0)
                idx = len(self.road_segments)
                self.road_segments.append(
                    RoadSegment(
                        x0=x0,
                        y0=y0,
                        z0=z0,
                        x1=x1,
                        y1=y1,
                        z1=z1,
                        half_width=half_w,
                        road_class=rclass,
                        road_name=str(rname) if rname is not None else None,
                        is_sidewalk=is_sidewalk,
                        is_bridge=is_bridge,
                        speed_kph=speed_kph,
                        heading_rad=heading,
                        deck_thickness_m=deck_thick,
                    )
                )
                min_x = min(x0, x1) - half_w
                max_x = max(x0, x1) + half_w
                min_y = min(y0, y1) - half_w
                max_y = max(y0, y1) + half_w
                cx0, cy0, cx1, cy1 = self._cell_range(min_x, min_y, max_x, max_y)
                for gx in range(cx0, cx1 + 1):
                    for gy in range(cy0, cy1 + 1):
                        self._road_grid.setdefault((gx, gy), []).append(idx)
                        if is_bridge:
                            self._bridge_grid.setdefault((gx, gy), []).append(idx)

    def _build_trees(self, trees: List[Dict[str, Any]]) -> None:
        n = len(trees)
        self.tree_x = np.zeros(n, dtype=np.float64)
        self.tree_y = np.zeros(n, dtype=np.float64)
        self.tree_z = np.zeros(n, dtype=np.float64)
        self.tree_h = np.zeros(n, dtype=np.float64)
        self.tree_crown_r = np.zeros(n, dtype=np.float64)
        self.tree_trunk_r = np.zeros(n, dtype=np.float64)
        for i, tr in enumerate(trees):
            x = float(tr.get("x") or 0.0)
            y = float(tr.get("y") or 0.0)
            z = float(tr.get("z") or 0.0)
            h = max(1.5, float(tr.get("height") or 9.0))
            cr = max(0.8, float(tr.get("crown_r") or 2.4))
            self.tree_x[i] = x
            self.tree_y[i] = y
            self.tree_z[i] = z
            self.tree_h[i] = h
            self.tree_crown_r[i] = cr
            self.tree_trunk_r[i] = max(0.15, min(0.6, cr * 0.14))
            cx0, cy0, cx1, cy1 = self._cell_range(x - cr, y - cr, x + cr, y + cr)
            for gx in range(cx0, cx1 + 1):
                for gy in range(cy0, cy1 + 1):
                    self._tree_grid.setdefault((gx, gy), []).append(i)

    def _build_furniture(self, furniture: List[Dict[str, Any]]) -> None:
        n = len(furniture)
        self.furn_x = np.zeros(n, dtype=np.float64)
        self.furn_y = np.zeros(n, dtype=np.float64)
        self.furn_z = np.zeros(n, dtype=np.float64)
        self.furn_h = np.zeros(n, dtype=np.float64)
        self.furn_r = np.zeros(n, dtype=np.float64)
        self.furn_kind: List[str] = []
        radius_map = {
            "street_lamp": 0.22,
            "traffic_signal": 0.25,
            "bench": 0.55,
            "power_pole": 0.35,
            "tower": 2.2,
            "mast": 0.6,
            "chimney": 1.4,
            "wind_turbine": 2.5,
        }
        for i, f in enumerate(furniture):
            x = float(f.get("x") or 0.0)
            y = float(f.get("y") or 0.0)
            z = float(f.get("z") or 0.0)
            h = max(0.5, float(f.get("height") or 6.0))
            kind = str(f.get("kind") or "pole")
            r = radius_map.get(kind, 0.35)
            self.furn_x[i] = x
            self.furn_y[i] = y
            self.furn_z[i] = z
            self.furn_h[i] = h
            self.furn_r[i] = r
            self.furn_kind.append(kind)
            cx0, cy0, cx1, cy1 = self._cell_range(x - r, y - r, x + r, y + r)
            for gx in range(cx0, cx1 + 1):
                for gy in range(cy0, cy1 + 1):
                    self._furn_grid.setdefault((gx, gy), []).append(i)

    def _query_grid(
        self,
        grid: Dict[Tuple[int, int], List[int]],
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
    ) -> List[int]:
        if not grid:
            return []
        cx0, cy0, cx1, cy1 = self._cell_range(min_x, min_y, max_x, max_y)
        seen: set[int] = set()
        out: List[int] = []
        for gx in range(cx0, cx1 + 1):
            for gy in range(cy0, cy1 + 1):
                bucket = grid.get((gx, gy))
                if not bucket:
                    continue
                for idx in bucket:
                    if idx not in seen:
                        seen.add(idx)
                        out.append(idx)
        return out

    def prism_roof_z(self, p: BuildingPrism, x: float, y: float) -> float:
        """Approximate pitched roof height profile smoothly from z_top at centre to z_eave at edges."""
        if not p.is_pitched:
            return p.z_top
        frac = min(1.0, math.hypot(x - p.cx, y - p.cy) / p.max_r)
        return p.z_top * (1.0 - frac) + p.z_eave * frac

    def water_level_at(self, x: float, y: float) -> Tuple[bool, float]:
        """Test whether (x, y) lies inside any real-world water polygon or bathymetric marine basin."""
        if abs(x) > self.sampler.half_w or abs(y) > self.sampler.half_h:
            return False, -1e6
        cand = self._query_grid(self._water_grid, x, y, x, y)
        for idx in cand:
            w = self.waters[idx]
            if not (w.min_x <= x <= w.max_x and w.min_y <= y <= w.max_y):
                continue
            if _point_in_ring_np_single(x, y, w.outer):
                in_hole = any(_point_in_ring_np_single(x, y, h) for h in w.holes)
                if not in_hole:
                    return True, w.level_z
        for idx in self._query_grid(self._water_line_grid, x, y, x, y):
            segment = self.water_lines[idx]
            x0, y0, z0 = segment.start
            x1, y1, z1 = segment.end
            t, distance = _point_to_segment_2d(x, y, x0, y0, x1, y1)
            if distance <= segment.half_width:
                return True, z0 + t * (z1 - z0)
        if self.bathymetry.get("has_marine"):
            sea_lvl = float(self.bathymetry.get("sea_level_z", 0.0))
            if self.sampler.height_at(x, y) < sea_lvl - 0.05:
                return True, sea_lvl
        return False, -1e6

    def surface_height_at(self, x: float, y: float, current_z: Optional[float] = None) -> float:
        """Return drivable/walkable surface height considering elevated bridge/overpass decks."""
        terrain_z = self.sampler.height_at(x, y)
        deck = self.bridge_deck_at(x, y, current_z)
        return max(terrain_z, deck) if deck is not None else terrain_z

    def bridge_deck_at(self, x: float, y: float, current_z: Optional[float] = None) -> Optional[float]:
        best_z = None
        cand = self._query_grid(self._bridge_grid, x, y, x, y)
        for idx in cand:
            seg = self.road_segments[idx]
            t, dist = _point_to_segment_2d(x, y, seg.x0, seg.y0, seg.x1, seg.y1)
            if dist <= seg.half_width + 0.2:
                deck_z = seg.z0 + t * (seg.z1 - seg.z0)
                if current_z is None or current_z >= deck_z - 1.5:
                    if best_z is None or deck_z > best_z:
                        best_z = deck_z
        return best_z

    def road_context_at(self, x: float, y: float) -> Dict[str, Any]:
        """Return road, sidewalk, and bridge context at local ENU (x, y)."""
        cand = self._query_grid(self._road_grid, x - 4.0, y - 4.0, x + 4.0, y + 4.0)
        on_road = False
        on_sidewalk = False
        on_bridge = False
        best_seg: Optional[RoadSegment] = None
        best_dist = 999.0
        best_inside = False

        for idx in cand:
            seg = self.road_segments[idx]
            _, dist = _point_to_segment_2d(x, y, seg.x0, seg.y0, seg.x1, seg.y1)
            inside = dist <= seg.half_width
            if inside:
                if seg.is_sidewalk:
                    on_sidewalk = True
                elif seg.road_class not in ("rail", "tram"):
                    on_road = True
                if seg.is_bridge:
                    on_bridge = True
            if (inside and not best_inside) or (inside == best_inside and dist < best_dist):
                best_inside = inside
                best_dist = dist
                best_seg = seg

        matched = on_road or on_sidewalk or on_bridge
        return {
            "on_road": on_road,
            "on_sidewalk": on_sidewalk,
            "on_bridge": on_bridge,
            "road_class": best_seg.road_class if (best_seg is not None and matched) else None,
            "road_name": best_seg.road_name if (best_seg is not None and matched) else None,
            "road_offset_m": round(float(best_dist), 3) if best_seg is not None else 999.0,
            "speed_kph": int(best_seg.speed_kph) if (best_seg is not None and matched) else 0,
            "heading_rad": round(float(best_seg.heading_rad), 4) if best_seg is not None else 0.0,
        }

    def marine_context_at(self, x: float, y: float, z: float) -> Dict[str, Any]:
        """Return underwater depth, seabed altitude, pressure, temperature, and current at ENU (x, y, z)."""
        in_water_xy, water_lvl = self.water_level_at(x, y)
        bathy = self.bathymetry
        has_marine = bool(bathy.get("has_marine"))
        sea_level_z = float(water_lvl) if in_water_xy else float(bathy.get("sea_level_z", 0.0))
        seabed_z = self.sampler.height_at(x, y)

        in_water = bool(in_water_xy and z <= water_lvl)
        depth_m = max(0.0, water_lvl - z) if in_water else 0.0
        altitude_above_seabed_m = max(0.0, z - seabed_z)

        salinity = float(bathy.get("salinity_psu", 35.0 if has_marine else 0.0))
        rho_w = 1025.0 if (has_marine or salinity >= 20.0) else 1000.0
        hydrostatic_pressure_bar = 1.01325 + (rho_w * 9.80665 * depth_m) / 1e5

        base_temp = float(bathy.get("water_temp_c", 15.0))
        if in_water and has_marine and depth_m > 0.0:
            water_temp_c = min(base_temp, 2.5 + (max(base_temp, 2.5) - 2.5) * math.exp(-depth_m / 600.0))
        else:
            water_temp_c = base_temp

        raw_cur = bathy.get("current_mps") or [0.0, 0.0, 0.0]
        if in_water:
            current_mps = [
                round(float(raw_cur[0]), 3),
                round(float(raw_cur[1]), 3),
                round(float(raw_cur[2]) if len(raw_cur) > 2 else 0.0, 3),
            ]
        else:
            current_mps = [0.0, 0.0, 0.0]

        return {
            "in_water": in_water,
            "sea_level_z": round(sea_level_z, 3),
            "depth_m": round(depth_m, 3),
            "altitude_above_seabed_m": round(altitude_above_seabed_m, 3),
            "hydrostatic_pressure_bar": round(hydrostatic_pressure_bar, 4),
            "water_temp_c": round(water_temp_c, 2),
            "current_mps": current_mps,
        }

    def sweep_flat_buildings(self, start: np.ndarray, end: np.ndarray, rad: float) -> Optional[Tuple[SweepHit, str]]:
        """Sweep against flat-roofed prisms, including their courtyard walls and underside."""
        lo = np.minimum(start, end) - rad
        hi = np.maximum(start, end) + rad
        best = None
        for idx in self._query_grid(self._bldg_grid, lo[0], lo[1], hi[0], hi[1]):
            p = self.prisms[idx]
            if (p.is_pitched or hi[0] < p.min_x or lo[0] > p.max_x or hi[1] < p.min_y or lo[1] > p.max_y
                    or hi[2] < p.z_min or lo[2] > p.z_top):
                continue
            hit = sweep_sphere(start, end, rad, lambda point: _prism_distance(point, p, p.z_top))
            if hit is not None and (best is None or hit.fraction < best[0].fraction):
                best = hit, p.bid
        return best

    def resolve_sphere_contacts(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        rad: float,
        is_aerial: bool = True,
        already_crashed: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[str]]:
        """Resolve sphere-vs-buildings, trees (trunk cylinder + crown sphere), and furniture cylinders.

        Returns (new_pos, new_vel, crash_reason_or_None).
        """
        pos = np.array(pos, dtype=np.float64, copy=True)
        vel = np.array(vel, dtype=np.float64, copy=True)
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        crash_reason: Optional[str] = None
        bldg_vn_thresh = -1.0 if is_aerial else -2.2
        obs_vn_thresh = -1.0 if is_aerial else -2.5
        bounce_scale = 1.0 if already_crashed else 1.25
        crown_bounce_scale = 1.0 if already_crashed else 1.2
        crashed_state = bool(already_crashed)

        # 1. Buildings (extruded prisms with point-in-polygon + roof profile)
        b_cands = self._query_grid(self._bldg_grid, px - rad, py - rad, px + rad, py + rad)
        for idx in b_cands:
            p = self.prisms[idx]
            if px + rad < p.min_x or px - rad > p.max_x or py + rad < p.min_y or py - rad > p.max_y:
                continue
            if pz + rad < p.z_min or pz - rad > p.z_top:
                continue

            distance, n = _prism_distance(pos, p, self.prism_roof_z(p, px, py))
            if distance >= rad:
                continue
            pos += (rad - distance) * n
            vn = float(vel @ n)
            if (vn < bldg_vn_thresh or (is_aerial and np.linalg.norm(vel) >= 1.5)) and crash_reason is None:
                crash_reason = f"building_collision ({p.bid})"
                crashed_state = True
            if vn < 0.0:
                vel -= (1.0 if crashed_state else bounce_scale) * vn * n
                if already_crashed:
                    vel *= 0.2
            px, py, pz = map(float, pos)

        # 2. Trees (trunk cylinder + crown sphere)
        t_cands = self._query_grid(self._tree_grid, px - rad, py - rad, px + rad, py + rad)
        for idx in t_cands:
            tx = float(self.tree_x[idx])
            ty = float(self.tree_y[idx])
            tz = float(self.tree_z[idx])
            th = float(self.tree_h[idx])
            cr = float(self.tree_crown_r[idx])
            tr_r = float(self.tree_trunk_r[idx])

            if pz + rad < tz or pz - rad > tz + th:
                continue

            # Trunk cylinder: [tz, tz + 0.55 * th]
            trunk_top = tz + 0.55 * th
            if tz <= pz <= trunk_top:
                dx, dy = px - tx, py - ty
                hd = math.hypot(dx, dy)
                if hd < tr_r + rad:
                    nx, ny = dx / max(1e-6, hd), dy / max(1e-6, hd)
                    pos[0] = tx + nx * (tr_r + rad)
                    pos[1] = ty + ny * (tr_r + rad)
                    vn = float(vel[0] * nx + vel[1] * ny)
                    speed = float(np.linalg.norm(vel))
                    if (vn < obs_vn_thresh or (is_aerial and speed >= 1.5)) and crash_reason is None:
                        crash_reason = f"tree_trunk_collision (tree_{idx})"
                        crashed_state = True
                    if vn < 0.0:
                        scale = 1.0 if crashed_state else bounce_scale
                        vel[0] -= scale * vn * nx
                        vel[1] -= scale * vn * ny
                        if already_crashed:
                            vel = vel * 0.2
                    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
                    continue

            # Crown sphere centered at (tx, ty, tz + th - cr)
            crown_cz = tz + max(0.45 * th, th - cr)
            diff = np.array([px - tx, py - ty, pz - crown_cz], dtype=np.float64)
            d = float(np.linalg.norm(diff))
            if d < cr + rad:
                n = diff / max(1e-6, d)
                pos = np.array([tx, ty, crown_cz], dtype=np.float64) + n * (cr + rad)
                vn = float(np.dot(vel, n))
                speed = float(np.linalg.norm(vel))
                if (vn < obs_vn_thresh or (is_aerial and speed >= 1.5)) and crash_reason is None:
                    crash_reason = f"tree_crown_collision (tree_{idx})"
                    crashed_state = True
                if vn < 0.0:
                    scale = 1.0 if crashed_state else crown_bounce_scale
                    vel = vel - scale * vn * n
                    if already_crashed:
                        vel = vel * 0.2
                px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])

        # 3. Furniture (thin cylinders)
        f_cands = self._query_grid(self._furn_grid, px - rad, py - rad, px + rad, py + rad)
        for idx in f_cands:
            fx = float(self.furn_x[idx])
            fy = float(self.furn_y[idx])
            fz = float(self.furn_z[idx])
            fh = float(self.furn_h[idx])
            fr = float(self.furn_r[idx])
            if fz - rad <= pz <= fz + fh + rad:
                dx, dy = px - fx, py - fy
                hd = math.hypot(dx, dy)
                if hd < fr + rad:
                    nx, ny = dx / max(1e-6, hd), dy / max(1e-6, hd)
                    pos[0] = fx + nx * (fr + rad)
                    pos[1] = fy + ny * (fr + rad)
                    vn = float(vel[0] * nx + vel[1] * ny)
                    speed = float(np.linalg.norm(vel))
                    if (vn < obs_vn_thresh or (is_aerial and speed >= 1.5)) and crash_reason is None:
                        crash_reason = f"furniture_collision ({self.furn_kind[idx]})"
                        crashed_state = True
                    if vn < 0.0:
                        scale = 1.0 if crashed_state else bounce_scale
                        vel[0] -= scale * vn * nx
                        vel[1] -= scale * vn * ny
                        if already_crashed:
                            vel = vel * 0.2
                    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])

        return pos, vel, crash_reason

    def cast_lidar_rays(
        self,
        origin: np.ndarray,
        dirs_w: np.ndarray,
        max_r: float,
    ) -> np.ndarray:
        """Vectorized + spatial-grid raycast against terrain, buildings, trees, and furniture."""
        n_rays = dirs_w.shape[0]
        ranges = np.full(n_rays, max_r, dtype=np.float64)
        ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])

        # 1. Vectorized terrain ray march (single numpy call for all rays x steps)
        n_steps = 20
        dists = np.linspace(max(1.0, max_r / n_steps), max_r, n_steps, dtype=np.float64)
        # shape (n_rays, n_steps)
        px = ox + dirs_w[:, 0:1] * dists[None, :]
        py = oy + dirs_w[:, 1:2] * dists[None, :]
        pz = oz + dirs_w[:, 2:3] * dists[None, :]
        th = self.sampler.heights_at(px.ravel(), py.ravel()).reshape(n_rays, n_steps)
        hits = pz <= th
        any_hit = np.any(hits, axis=1)
        if np.any(any_hit):
            first_idx = np.argmax(hits[any_hit], axis=1)
            ranges[any_hit] = np.minimum(ranges[any_hit], dists[first_idx])

        # 2. Candidate buildings in range
        b_cands = self._query_grid(self._bldg_grid, ox - max_r, oy - max_r, ox + max_r, oy + max_r)
        if b_cands:
            inv_dx = np.where(np.abs(dirs_w[:, 0]) > 1e-6, 1.0 / np.where(np.abs(dirs_w[:, 0]) > 1e-6, dirs_w[:, 0], 1.0), 1e9)
            inv_dy = np.where(np.abs(dirs_w[:, 1]) > 1e-6, 1.0 / np.where(np.abs(dirs_w[:, 1]) > 1e-6, dirs_w[:, 1], 1.0), 1e9)
            inv_dz = np.where(np.abs(dirs_w[:, 2]) > 1e-6, 1.0 / np.where(np.abs(dirs_w[:, 2]) > 1e-6, dirs_w[:, 2], 1.0), 1e9)

            for idx in b_cands:
                p = self.prisms[idx]
                # Vectorized 3D AABB slab test across all rays
                tx1 = (p.min_x - ox) * inv_dx
                tx2 = (p.max_x - ox) * inv_dx
                tmin = np.maximum(0.05, np.minimum(tx1, tx2))
                tmax = np.minimum(ranges, np.maximum(tx1, tx2))

                ty1 = (p.min_y - oy) * inv_dy
                ty2 = (p.max_y - oy) * inv_dy
                tmin = np.maximum(tmin, np.minimum(ty1, ty2))
                tmax = np.minimum(tmax, np.maximum(ty1, ty2))

                tz1 = (p.z_min - oz) * inv_dz
                tz2 = (p.z_top - oz) * inv_dz
                tmin = np.maximum(tmin, np.minimum(tz1, tz2))
                tmax = np.minimum(tmax, np.maximum(tz1, tz2))

                hit_rays = np.nonzero(tmin <= tmax)[0]
                if hit_rays.size == 0:
                    continue

                # Exact 2D edge intersection + top cap for rays that passed AABB
                p0 = p.outer
                p1 = np.roll(p0, -1, axis=0)
                ex = p1[:, 0] - p0[:, 0]
                ey = p1[:, 1] - p0[:, 1]
                qpx = p0[:, 0] - ox
                qpy = p0[:, 1] - oy

                for r_i in hit_rays:
                    dx, dy, dz = float(dirs_w[r_i, 0]), float(dirs_w[r_i, 1]), float(dirs_w[r_i, 2])
                    best = float(ranges[r_i])
                    # Ray-vs-vertical-wall segments in 2D: (ox,oy) + t*(dx,dy) = p0 + u*e
                    denom = dx * ey - dy * ex
                    valid = np.abs(denom) > 1e-9
                    if np.any(valid):
                        t_vals = (qpx[valid] * ey[valid] - qpy[valid] * ex[valid]) / denom[valid]
                        u_vals = (qpx[valid] * dy - qpy[valid] * dx) / denom[valid]
                        mask = (t_vals > 0.05) & (t_vals < best) & (u_vals >= 0.0) & (u_vals <= 1.0)
                        if np.any(mask):
                            t_ok = t_vals[mask]
                            z_ok = oz + dz * t_ok
                            z_mask = (z_ok >= p.z_min) & (z_ok <= p.z_top)
                            if np.any(z_mask):
                                best = min(best, float(np.min(t_ok[z_mask])))
                    # Top cap intersection if ray descends
                    if dz < -1e-6 and oz >= p.z_eave:
                        t_top = (p.z_top - oz) / dz
                        if 0.05 < t_top < best:
                            hx = ox + dx * t_top
                            hy = oy + dy * t_top
                            if _point_in_ring_np_single(hx, hy, p.outer) and not any(
                                _point_in_ring_np_single(hx, hy, h) for h in p.holes
                            ):
                                best = t_top
                    ranges[r_i] = best

        # 3. Candidate trees (vectorized crown sphere + trunk cylinder)
        t_cands = self._query_grid(self._tree_grid, ox - max_r, oy - max_r, ox + max_r, oy + max_r)
        if t_cands:
            c_idx = np.asarray(t_cands, dtype=np.int64)
            tx = self.tree_x[c_idx]
            ty = self.tree_y[c_idx]
            tz = self.tree_z[c_idx]
            th_a = self.tree_h[c_idx]
            cr = self.tree_crown_r[c_idx]
            cz = tz + np.maximum(0.45 * th_a, th_a - cr)

            # Crown sphere intersection for all (n_rays, n_cand)
            ocx = ox - tx[None, :]
            ocy = oy - ty[None, :]
            ocz = oz - cz[None, :]
            b_coef = 2.0 * (ocx * dirs_w[:, 0:1] + ocy * dirs_w[:, 1:2] + ocz * dirs_w[:, 2:3])
            c_coef = (ocx * ocx + ocy * ocy + ocz * ocz) - (cr * cr)[None, :]
            disc = b_coef * b_coef - 4.0 * c_coef
            hit = disc >= 0.0
            if np.any(hit):
                t_hit = np.where(hit, (-b_coef - np.sqrt(np.maximum(0.0, disc))) * 0.5, max_r)
                t_hit = np.where((t_hit > 0.05) & (t_hit < ranges[:, None]), t_hit, max_r)
                ranges = np.minimum(ranges, np.min(t_hit, axis=1))

            # Trunk cylinder intersection
            tr_r = self.tree_trunk_r[c_idx]
            a_cyl = dirs_w[:, 0:1] ** 2 + dirs_w[:, 1:2] ** 2
            b_cyl = 2.0 * (ocx * dirs_w[:, 0:1] + ocy * dirs_w[:, 1:2])
            c_cyl = (ocx * ocx + ocy * ocy) - (tr_r * tr_r)[None, :]
            disc_c = b_cyl * b_cyl - 4.0 * a_cyl * c_cyl
            valid_c = (a_cyl > 1e-6) & (disc_c >= 0.0)
            if np.any(valid_c):
                t_c = np.where(valid_c, (-b_cyl - np.sqrt(np.maximum(0.0, disc_c))) / np.maximum(1e-6, 2.0 * a_cyl), max_r)
                hz = oz + dirs_w[:, 2:3] * t_c
                ok_c = valid_c & (t_c > 0.05) & (t_c < ranges[:, None]) & (hz >= tz[None, :]) & (hz <= (tz + 0.55 * th_a)[None, :])
                if np.any(ok_c):
                    ranges = np.minimum(ranges, np.min(np.where(ok_c, t_c, max_r), axis=1))

        # 4. Candidate furniture (vectorized thin cylinders)
        f_cands = self._query_grid(self._furn_grid, ox - max_r, oy - max_r, ox + max_r, oy + max_r)
        if f_cands:
            f_idx = np.asarray(f_cands, dtype=np.int64)
            fx = self.furn_x[f_idx]
            fy = self.furn_y[f_idx]
            fz = self.furn_z[f_idx]
            fh = self.furn_h[f_idx]
            fr = self.furn_r[f_idx]

            ocx = ox - fx[None, :]
            ocy = oy - fy[None, :]
            a_cyl = dirs_w[:, 0:1] ** 2 + dirs_w[:, 1:2] ** 2
            b_cyl = 2.0 * (ocx * dirs_w[:, 0:1] + ocy * dirs_w[:, 1:2])
            c_cyl = (ocx * ocx + ocy * ocy) - (fr * fr)[None, :]
            disc_c = b_cyl * b_cyl - 4.0 * a_cyl * c_cyl
            valid_c = (a_cyl > 1e-6) & (disc_c >= 0.0)
            if np.any(valid_c):
                t_c = np.where(valid_c, (-b_cyl - np.sqrt(np.maximum(0.0, disc_c))) / np.maximum(1e-6, 2.0 * a_cyl), max_r)
                hz = oz + dirs_w[:, 2:3] * t_c
                ok_c = valid_c & (t_c > 0.05) & (t_c < ranges[:, None]) & (hz >= fz[None, :]) & (hz <= (fz + fh)[None, :])
                if np.any(ok_c):
                    ranges = np.minimum(ranges, np.min(np.where(ok_c, t_c, max_r), axis=1))

        return ranges
