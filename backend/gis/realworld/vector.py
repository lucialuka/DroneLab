"""Overpass API client (mirror rotation, retries, disk cache) and OSM -> RealWorldScene vector converter."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import httpx
import numpy as np

from backend import config as _cfg
from backend.gis.realworld.geo import LocalENU, bbox_size_m
from backend.gis.realworld.terrain import TerrainSampler

logger = logging.getLogger("dronelab.realworld.vector")

USER_AGENT = "DroneLab/1.0 (contact: local)"
OVERPASS_MIRRORS: Tuple[str, ...] = (
    "https://overpass.openstreetmap.fr/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)
OSM_MAP_API_URL = "https://api.openstreetmap.org/api/0.6/map.json"
OSM_MAP_MAX_AREA_KM2 = 2.0
OVERPASS_TIMEOUT_S = 60
HTTP_TIMEOUT_S = 68.0
MAX_TREES_TOTAL = 60_000

# --- Named CSS/OSM colour normalization ---
_NAMED_COLOURS: Dict[str, str] = {
    "white": "#f2f2f2",
    "black": "#222222",
    "grey": "#8c8c8c",
    "gray": "#8c8c8c",
    "lightgrey": "#c8c8c8",
    "lightgray": "#c8c8c8",
    "darkgrey": "#555555",
    "darkgray": "#555555",
    "red": "#b5483a",
    "darkred": "#7a2c24",
    "brown": "#8b5a3c",
    "tan": "#c9b392",
    "beige": "#d8cab2",
    "cream": "#e8dec8",
    "yellow": "#d8be6b",
    "orange": "#cc7a3d",
    "blue": "#4c6d8c",
    "lightblue": "#7fa3c4",
    "darkblue": "#2c4257",
    "green": "#5a7d58",
    "darkgreen": "#355034",
    "pink": "#d19aa5",
    "purple": "#7c658c",
    "silver": "#b8bfc4",
    "gold": "#c9a648",
    "terracotta": "#b86448",
    "sand": "#d2c09d",
    "ochre": "#c29248",
    "maroon": "#6e2c2c",
    "olive": "#6e7342",
}

_BUILDING_KIND_DEFAULTS: Dict[str, Tuple[float, int]] = {
    "house": (7.0, 2),
    "detached": (7.0, 2),
    "semidetached_house": (7.0, 2),
    "terrace": (8.0, 2),
    "bungalow": (4.5, 1),
    "residential": (9.5, 3),
    "apartments": (21.0, 6),
    "dormitory": (16.0, 5),
    "hotel": (20.0, 6),
    "commercial": (12.0, 3),
    "office": (18.0, 5),
    "retail": (8.0, 2),
    "supermarket": (7.5, 1),
    "industrial": (9.0, 2),
    "warehouse": (9.0, 1),
    "factory": (10.0, 2),
    "church": (14.0, 2),
    "chapel": (10.0, 1),
    "cathedral": (24.0, 4),
    "mosque": (14.0, 2),
    "temple": (12.0, 2),
    "hospital": (16.0, 4),
    "school": (10.0, 3),
    "university": (14.0, 4),
    "public": (12.0, 3),
    "civic": (12.0, 3),
    "train_station": (11.0, 2),
    "garage": (3.5, 1),
    "garages": (3.5, 1),
    "shed": (3.0, 1),
    "hut": (3.5, 1),
    "kiosk": (3.5, 1),
    "carport": (3.0, 1),
    "roof": (4.5, 1),
    "greenhouse": (4.0, 1),
    "barn": (7.0, 2),
    "stadium": (18.0, 3),
}

_ROOF_SHAPE_MAP: Dict[str, str] = {
    "flat": "flat",
    "gabled": "gabled",
    "gable": "gabled",
    "saltbox": "gabled",
    "hipped": "hipped",
    "half-hipped": "hipped",
    "hip": "hipped",
    "pyramidal": "pyramidal",
    "pyramid": "pyramidal",
    "skillion": "skillion",
    "lean_to": "skillion",
    "dome": "dome",
    "onion": "dome",
    "gambrel": "gambrel",
    "mansard": "mansard",
    "round": "round",
    "arched": "round",
    "barrel": "round",
}

_HIGHWAY_CLASS_MAP: Dict[str, Tuple[str, float, int, int]] = {
    # osm_highway: (contract_class, default_width_m, default_lanes, default_speed_kph)
    "motorway": ("motorway", 14.0, 4, 100),
    "motorway_link": ("motorway", 8.0, 2, 60),
    "trunk": ("trunk", 12.0, 4, 80),
    "trunk_link": ("trunk", 7.5, 2, 50),
    "primary": ("primary", 10.0, 3, 60),
    "primary_link": ("primary", 7.0, 2, 40),
    "secondary": ("secondary", 8.5, 2, 50),
    "secondary_link": ("secondary", 6.5, 2, 40),
    "tertiary": ("tertiary", 7.5, 2, 40),
    "tertiary_link": ("tertiary", 6.0, 1, 30),
    "unclassified": ("residential", 6.0, 2, 40),
    "residential": ("residential", 6.0, 2, 30),
    "living_street": ("residential", 5.0, 1, 20),
    "service": ("service", 4.0, 1, 20),
    "pedestrian": ("pedestrian", 4.0, 1, 10),
    "footway": ("footway", 2.0, 1, 5),
    "steps": ("footway", 2.0, 1, 5),
    "cycleway": ("cycleway", 2.2, 1, 20),
    "path": ("path", 1.5, 1, 10),
    "bridleway": ("path", 2.0, 1, 10),
    "track": ("track", 3.0, 1, 25),
}

_LANDCOVER_MAP: Dict[str, str] = {
    "forest": "forest",
    "wood": "forest",
    "scrub": "forest",
    "grass": "grass",
    "grassland": "grass",
    "meadow": "grass",
    "village_green": "grass",
    "recreation_ground": "park",
    "park": "park",
    "garden": "park",
    "pitch": "park",
    "farmland": "farmland",
    "orchard": "farmland",
    "vineyard": "farmland",
    "allotments": "farmland",
    "sand": "sand",
    "bare_rock": "rock",
    "scree": "rock",
    "quarry": "rock",
    "wetland": "wetland",
    "marsh": "wetland",
    "residential": "residential",
    "industrial": "industrial",
    "commercial": "commercial",
    "retail": "commercial",
    "cemetery": "cemetery",
    "beach": "beach",
    "square": "square",
    "parking": "parking",
}

_WALKABLE_ROAD_CLASSES = frozenset(
    {"pedestrian", "footway", "cycleway", "path", "residential", "service", "track"}
)
_DRIVABLE_ROAD_CLASSES = frozenset(
    {"motorway", "trunk", "primary", "secondary", "tertiary", "residential", "service", "track"}
)
_SIDEWALK_PRESENT_VALUES = frozenset({"both", "left", "right", "yes", "separate"})


# --- Pure-Python + NumPy 2D Polygon Geometry Helpers ---


def ring_signed_area(ring: Sequence[Tuple[float, float]]) -> float:
    """Shoelace signed area: > 0 for CCW, < 0 for CW."""
    n = len(ring)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def clean_ring(pts: Sequence[Tuple[float, float]], eps: float = 1e-4) -> List[Tuple[float, float]]:
    """Deduplicate consecutive vertices and strip closing duplicate so first != last."""
    out: List[Tuple[float, float]] = []
    for x, y in pts:
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        if out and abs(x - out[-1][0]) < eps and abs(y - out[-1][1]) < eps:
            continue
        out.append((float(x), float(y)))
    while len(out) >= 2 and abs(out[0][0] - out[-1][0]) < eps and abs(out[0][1] - out[-1][1]) < eps:
        out.pop()
    return out


def ensure_orientation(ring: List[Tuple[float, float]], ccw: bool = True) -> List[Tuple[float, float]]:
    """Return unclosed ring oriented CCW (ccw=True) or CW (ccw=False)."""
    r = clean_ring(ring)
    if len(r) < 3:
        return []
    area = ring_signed_area(r)
    if (ccw and area < 0.0) or (not ccw and area > 0.0):
        r.reverse()
    return r


def _dp_simplify_polyline(pts: Sequence[Tuple[float, float]], tol: float) -> List[Tuple[float, float]]:
    """Iterative Douglas-Peucker simplification for an open 2D polyline."""
    n = len(pts)
    if n <= 2:
        return list(pts)
    tol_sq = tol * tol
    keep = [False] * n
    keep[0] = True
    keep[-1] = True
    stack: List[Tuple[int, int]] = [(0, n - 1)]

    while stack:
        i0, i1 = stack.pop()
        if i1 <= i0 + 1:
            continue
        x0, y0 = pts[i0]
        x1, y1 = pts[i1]
        dx = x1 - x0
        dy = y1 - y0
        len_sq = dx * dx + dy * dy
        max_d2 = -1.0
        max_idx = i0
        for i in range(i0 + 1, i1):
            px, py = pts[i]
            if len_sq > 1e-12:
                t = ((px - x0) * dx + (py - y0) * dy) / len_sq
                t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                cx = x0 + t * dx
                cy = y0 + t * dy
                d2 = (px - cx) ** 2 + (py - cy) ** 2
            else:
                d2 = (px - x0) ** 2 + (py - y0) ** 2
            if d2 > max_d2:
                max_d2 = d2
                max_idx = i
        if max_d2 > tol_sq:
            keep[max_idx] = True
            stack.append((i0, max_idx))
            stack.append((max_idx, i1))

    return [pts[i] for i in range(n) if keep[i]]


def simplify_ring(ring: Sequence[Tuple[float, float]], tol: float = 0.25) -> List[Tuple[float, float]]:
    """Douglas-Peucker 2D simplification for unclosed polygon rings, applied only when len(ring) > 28."""
    pts = [(float(p[0]), float(p[1])) for p in ring]
    if len(pts) <= 28 or tol <= 0.0:
        return pts

    # Split closed cycle at vertex farthest from index 0 so endpoints are preserved symmetrically
    x0, y0 = pts[0]
    split_idx = max(
        range(1, len(pts)),
        key=lambda i: (pts[i][0] - x0) ** 2 + (pts[i][1] - y0) ** 2,
    )
    part1 = _dp_simplify_polyline(pts[: split_idx + 1], tol)
    part2 = _dp_simplify_polyline(pts[split_idx:] + [pts[0]], tol)
    simplified = clean_ring(part1[:-1] + part2[:-1])
    if len(simplified) < 3 or abs(ring_signed_area(simplified)) < 0.5:
        return pts
    return simplified


def point_in_ring(x: float, y: float, ring: Sequence[Tuple[float, float]]) -> bool:
    """Ray-casting 2D point-in-polygon test."""
    n = len(ring)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-18) + xi):
            inside = not inside
        j = i
    return inside


def points_in_ring_np(xs: np.ndarray, ys: np.ndarray, ring: Sequence[Tuple[float, float]]) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon for NumPy arrays xs, ys."""
    pts = np.asarray(ring, dtype=np.float64)
    if pts.shape[0] < 3:
        return np.zeros(xs.shape, dtype=bool)
    x1 = pts[:, 0]
    y1 = pts[:, 1]
    x2 = np.roll(x1, -1)
    y2 = np.roll(y1, -1)

    inside = np.zeros(xs.shape, dtype=bool)
    for i in range(pts.shape[0]):
        yi, yj = y1[i], y2[i]
        xi, xj = x1[i], x2[i]
        cond = (yi > ys) != (yj > ys)
        if not np.any(cond):
            continue
        x_int = (xj - xi) * (ys - yi) / (yj - yi + 1e-18) + xi
        inside ^= cond & (xs < x_int)
    return inside


def point_in_polygon(
    x: float,
    y: float,
    outer: Sequence[Tuple[float, float]],
    holes: Sequence[Sequence[Tuple[float, float]]] = (),
) -> bool:
    if not point_in_ring(x, y, outer):
        return False
    for h in holes:
        if point_in_ring(x, y, h):
            return False
    return True


def clip_ring_to_bbox(
    ring: Sequence[Tuple[float, float]],
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
) -> List[Tuple[float, float]]:
    """Sutherland-Hodgman clip of a 2D polygon ring against an axis-aligned rectangle."""
    poly = list(ring)
    if len(poly) < 3:
        return []

    def _clip_edge(
        pts: List[Tuple[float, float]],
        inside_fn,
        intersect_fn,
    ) -> List[Tuple[float, float]]:
        if not pts:
            return []
        out: List[Tuple[float, float]] = []
        s = pts[-1]
        s_in = inside_fn(s)
        for e in pts:
            e_in = inside_fn(e)
            if e_in:
                if not s_in:
                    out.append(intersect_fn(s, e))
                out.append(e)
            elif s_in:
                out.append(intersect_fn(s, e))
            s, s_in = e, e_in
        return out

    def _ix(p1: Tuple[float, float], p2: Tuple[float, float], bx: float) -> Tuple[float, float]:
        dx = p2[0] - p1[0]
        t = (bx - p1[0]) / dx if abs(dx) > 1e-12 else 0.0
        return (bx, p1[1] + t * (p2[1] - p1[1]))

    def _iy(p1: Tuple[float, float], p2: Tuple[float, float], by: float) -> Tuple[float, float]:
        dy = p2[1] - p1[1]
        t = (by - p1[1]) / dy if abs(dy) > 1e-12 else 0.0
        return (p1[0] + t * (p2[0] - p1[0]), by)

    poly = _clip_edge(poly, lambda p: p[0] >= min_x, lambda a, b: _ix(a, b, min_x))
    poly = _clip_edge(poly, lambda p: p[0] <= max_x, lambda a, b: _ix(a, b, max_x))
    poly = _clip_edge(poly, lambda p: p[1] >= min_y, lambda a, b: _iy(a, b, min_y))
    poly = _clip_edge(poly, lambda p: p[1] <= max_y, lambda a, b: _iy(a, b, max_y))
    return clean_ring(poly)


def assemble_rings(segments: List[List[Tuple[float, float]]], tol: float = 0.08) -> List[List[Tuple[float, float]]]:
    """Stitch OSM multipolygon way segments into closed rings (returned unclosed)."""
    remaining = [list(seg) for seg in segments if len(seg) >= 2]
    rings: List[List[Tuple[float, float]]] = []

    def _close(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
        return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol

    while remaining:
        current = remaining.pop(0)
        changed = True
        while changed and not _close(current[0], current[-1]):
            changed = False
            for idx, seg in enumerate(remaining):
                if _close(current[-1], seg[0]):
                    current.extend(seg[1:])
                    remaining.pop(idx)
                    changed = True
                    break
                if _close(current[-1], seg[-1]):
                    current.extend(reversed(seg[:-1]))
                    remaining.pop(idx)
                    changed = True
                    break
                if _close(current[0], seg[-1]):
                    current = seg[:-1] + current
                    remaining.pop(idx)
                    changed = True
                    break
                if _close(current[0], seg[0]):
                    current = list(reversed(seg[1:])) + current
                    remaining.pop(idx)
                    changed = True
                    break
        cleaned = clean_ring(current)
        if len(cleaned) >= 3:
            rings.append(cleaned)
    return rings


def _round_ring(ring: Sequence[Tuple[float, float]]) -> List[List[float]]:
    return [[round(x, 3), round(y, 3)] for x, y in ring]


def _ring_centroid(ring: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    if not ring:
        return 0.0, 0.0
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    return sum(xs) / len(xs), sum(ys) / len(ys)


# --- Tag parsers ---


def parse_length_m(val: Any) -> Optional[float]:
    """Parse OSM height/width string (e.g. '24', '24.5 m', '80 ft', \"24'6\\\"\") into metres."""
    if val is None:
        return None
    s = str(val).strip().lower()
    if not s:
        return None
    # Feet + inches e.g. 24'6"
    m_fi = re.match(r"^(\d+(?:\.\d+)?)\s*'\s*(\d+(?:\.\d+)?)?\s*\"?$", s)
    if m_fi:
        ft = float(m_fi.group(1))
        inch = float(m_fi.group(2) or 0.0)
        return ft * 0.3048 + inch * 0.0254
    m_num = re.match(r"^([+-]?\d+(?:\.\d+)?)\s*([a-z]*)", s)
    if not m_num:
        return None
    num = float(m_num.group(1))
    unit = m_num.group(2)
    if unit in ("", "m", "meter", "meters", "metre", "metres"):
        return num
    if unit in ("ft", "feet", "foot"):
        return num * 0.3048
    if unit in ("cm",):
        return num * 0.01
    if unit in ("km",):
        return num * 1000.0
    return num


def parse_colour(val: Any, default: Optional[str] = None) -> Optional[str]:
    if not val:
        return default
    s = str(val).strip().lower()
    if re.match(r"^#[0-9a-f]{6}$", s):
        return s
    if re.match(r"^#[0-9a-f]{3}$", s):
        return f"#{s[1]*2}{s[2]*2}{s[3]*2}"
    if re.match(r"^[0-9a-f]{6}$", s):
        return f"#{s}"
    return _NAMED_COLOURS.get(s.replace(" ", "").replace("_", ""), default)


def parse_int_tag(val: Any) -> Optional[int]:
    if val is None:
        return None
    m = re.search(r"-?\d+", str(val))
    return int(m.group(0)) if m else None


def parse_float_tag(val: Any) -> Optional[float]:
    if val is None:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", str(val))
    return float(m.group(0)) if m else None


def parse_speed_kph(val: Any, default: int) -> int:
    if not val:
        return default
    s = str(val).strip().lower()
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if not m:
        return default
    num = float(m.group(1))
    if "mph" in s:
        return int(round(num * 1.60934))
    return int(round(num))


# --- Overpass HTTP Client with Mirror Rotation & Disk Cache ---


def _hydrate_osm_v06_elements(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Convert OSM API v0.6 map.json elements into Overpass `out body geom;` format."""
    elements = raw.get("elements") or []
    nodes: Dict[int, Dict[str, float]] = {}
    ways_geom: Dict[int, List[Dict[str, float]]] = {}
    out_elements: List[Dict[str, Any]] = []

    for el in elements:
        if el.get("type") == "node" and "id" in el and "lat" in el and "lon" in el:
            nodes[int(el["id"])] = {"lat": float(el["lat"]), "lon": float(el["lon"])}
            if el.get("tags"):
                out_elements.append(el)

    for el in elements:
        if el.get("type") == "way":
            geom = [nodes[nid] for nid in (el.get("nodes") or []) if nid in nodes]
            wid = int(el["id"])
            ways_geom[wid] = geom
            if geom and el.get("tags"):
                hydrated = dict(el)
                hydrated["geometry"] = geom
                out_elements.append(hydrated)

    for el in elements:
        if el.get("type") == "relation" and el.get("tags"):
            members_out = []
            for m in el.get("members") or []:
                mc = dict(m)
                if m.get("type") == "way":
                    g = ways_geom.get(int(m.get("ref", -1)))
                    if g:
                        mc["geometry"] = g
                elif m.get("type") == "node":
                    n = nodes.get(int(m.get("ref", -1)))
                    if n:
                        mc["lat"] = n["lat"]
                        mc["lon"] = n["lon"]
                members_out.append(mc)
            hydrated = dict(el)
            hydrated["members"] = members_out
            out_elements.append(hydrated)

    return {"elements": out_elements}


async def _try_fetch_osm_v06_map(
    client: httpx.AsyncClient,
    bbox: Tuple[float, float, float, float],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Fetch complete real OSM data for compact bboxes (<= 2 km^2) via official OSM API v0.6."""
    south, west, north, east = bbox
    lat_span_m = abs(north - south) * 111_320.0
    lon_span_m = abs(east - west) * 111_320.0 * math.cos(math.radians(0.5 * (south + north)))
    area_km2 = (lat_span_m * lon_span_m) / 1e6
    if area_km2 > OSM_MAP_MAX_AREA_KM2:
        return None, None
    try:
        resp = await client.get(
            OSM_MAP_API_URL,
            params={"bbox": f"{west:.6f},{south:.6f},{east:.6f},{north:.6f}"},
            timeout=25.0,
        )
        if resp.status_code == 200 and "json" in resp.headers.get("content-type", "").lower():
            raw = resp.json()
            if isinstance(raw, dict) and "elements" in raw:
                return _hydrate_osm_v06_elements(raw), "live:api.openstreetmap.org"
        return None, f"api.openstreetmap.org: HTTP {resp.status_code}"
    except (httpx.TimeoutException, httpx.HTTPError, ValueError) as exc:
        return None, f"api.openstreetmap.org: {type(exc).__name__}({exc})"


async def query_overpass(
    query: str,
    *,
    cache_dir: Optional[Path] = None,
    mirrors: Sequence[str] = OVERPASS_MIRRORS,
    retries_per_mirror: int = 2,
    bbox: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[Dict[str, Any], str]:
    """Execute an Overpass QL query (with fast OSM API v0.6 for compact bboxes), disk cache, mirror rotation, and jittered retries.

    Returns (json_payload, source_status) where source_status is 'cache' or 'live:<mirror_host>'.
    Raises RuntimeError if all sources fail (NO synthetic fallback).
    """
    root = cache_dir if cache_dir is not None else _cfg.OVERPASS_CACHE_DIR
    root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(query.encode("utf-8")).hexdigest()[:24]
    cache_path = root / f"ovp_{key}.json"
    if cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "elements" in data:
                return data, "cache"
        except Exception:
            pass

    errors: List[str] = []
    async with httpx.AsyncClient(
        timeout=HTTP_TIMEOUT_S,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    ) as client:
        if bbox is not None:
            osm_data, osm_status = await _try_fetch_osm_v06_map(client, bbox)
            if osm_data is not None and osm_status:
                try:
                    tmp = cache_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(osm_data), encoding="utf-8")
                    tmp.replace(cache_path)
                except Exception:
                    pass
                return osm_data, osm_status
            if osm_status:
                errors.append(osm_status)

        for mirror_url in mirrors:
            host = urlparse(mirror_url).netloc or mirror_url
            for attempt in range(max(1, retries_per_mirror)):
                try:
                    resp = await client.post(mirror_url, data={"data": query})
                    if resp.status_code == 200:
                        ctype = resp.headers.get("content-type", "").lower()
                        if "html" in ctype or resp.text.lstrip().startswith("<"):
                            errors.append(f"{host}: HTML error payload")
                            break
                        data = resp.json()
                        if isinstance(data, dict) and "elements" in data:
                            try:
                                tmp = cache_path.with_suffix(".tmp")
                                tmp.write_text(json.dumps(data), encoding="utf-8")
                                tmp.replace(cache_path)
                            except Exception:
                                pass
                            return data, f"live:{host}"
                        errors.append(f"{host}: malformed JSON payload")
                        break
                    errors.append(f"{host}: HTTP {resp.status_code}")
                    if resp.status_code in (429, 502, 503, 504):
                        await asyncio.sleep((0.8 * (2 ** attempt)) + random.uniform(0.1, 0.5))
                        continue
                    break
                except (httpx.TimeoutException, httpx.HTTPError, ValueError) as exc:
                    errors.append(f"{host}: {type(exc).__name__}({exc})")
                    if attempt < retries_per_mirror - 1:
                        await asyncio.sleep((0.8 * (2 ** attempt)) + random.uniform(0.1, 0.5))
                        continue

    raise RuntimeError(
        f"All Overpass mirrors failed after retries: {'; '.join(errors[-6:])}"
    )


def build_combined_query(
    south: float,
    west: float,
    north: float,
    east: float,
    *,
    buildings: bool = True,
    roads: bool = True,
    water: bool = True,
    landcover: bool = True,
    vegetation_furniture: bool = True,
) -> str:
    """Build ONE unified Overpass QL query covering all enabled feature groups to avoid rate limits."""
    bb = f"{south:.6f},{west:.6f},{north:.6f},{east:.6f}"
    parts: List[str] = []
    if buildings:
        parts.append(
            f'way["building"]({bb});relation["building"]({bb});'
            f'way["building:part"]({bb});relation["building:part"]({bb});'
        )
    if roads:
        parts.append(
            f'way["highway"]({bb});'
            f'way["area:highway"]({bb});'
            f'way["man_made"="bridge"]({bb});relation["man_made"="bridge"]({bb});'
            f'way["highway"="steps"]({bb});'
            f'way["footway"="sidewalk"]({bb});'
            f'way["railway"~"^(rail|tram|light_rail|subway|monorail)$"]({bb});'
        )
    if water:
        parts.append(
            f'way["natural"~"^(water|coastline|bay)$"]({bb});'
            f'relation["natural"~"^(water|coastline|bay)$"]({bb});'
            f'way["waterway"~"^(river|canal|stream|riverbank|dock)$"]({bb});'
            f'way["landuse"~"^(reservoir|basin)$"]({bb});'
            f'relation["landuse"~"^(reservoir|basin)$"]({bb});'
        )
    if landcover:
        parts.append(
            f'way["landuse"]({bb});relation["landuse"]({bb});'
            f'way["natural"~"^(wood|scrub|grassland|sand|bare_rock|wetland|beach)$"]({bb});'
            f'relation["natural"~"^(wood|scrub|grassland|sand|bare_rock|wetland|beach)$"]({bb});'
            f'way["leisure"~"^(park|garden|pitch|recreation_ground|square)$"]({bb});'
            f'relation["leisure"~"^(park|garden|pitch|recreation_ground|square)$"]({bb});'
            f'way["amenity"="parking"]({bb});relation["amenity"="parking"]({bb});'
        )
    if vegetation_furniture:
        parts.append(
            f'node["natural"="tree"]({bb});way["natural"="tree_row"]({bb});'
            f'node["highway"~"^(street_lamp|traffic_signals)$"]({bb});'
            f'node["power"~"^(tower|pole)$"]({bb});'
            f'node["man_made"~"^(tower|mast|chimney|wind_turbine)$"]({bb});'
            f'way["man_made"~"^(tower|mast|chimney|wind_turbine)$"]({bb});'
            f'node["amenity"="bench"]({bb});'
        )
    return f"[out:json][timeout:{OVERPASS_TIMEOUT_S}];({''.join(parts)});out body geom;"


def build_group_queries(south: float, west: float, north: float, east: float) -> Dict[str, str]:
    """Build ONE well-formed Overpass QL (`out geom;`) query per feature group."""
    bb = f"{south:.6f},{west:.6f},{north:.6f},{east:.6f}"
    hdr = f"[out:json][timeout:{OVERPASS_TIMEOUT_S}];"
    return {
        "buildings": (
            f"{hdr}("
            f'way["building"]({bb});'
            f'relation["building"]({bb});'
            f'way["building:part"]({bb});'
            f'relation["building:part"]({bb});'
            f");out body geom;"
        ),
        "roads": (
            f"{hdr}("
            f'way["highway"]({bb});'
            f'way["railway"~"^(rail|tram|light_rail|subway|monorail)$"]({bb});'
            f");out body geom;"
        ),
        "water": (
            f"{hdr}("
            f'way["natural"~"^(water|coastline|bay)$"]({bb});'
            f'relation["natural"~"^(water|coastline|bay)$"]({bb});'
            f'way["waterway"~"^(river|canal|stream|riverbank|dock)$"]({bb});'
            f'way["landuse"~"^(reservoir|basin)$"]({bb});'
            f'relation["landuse"~"^(reservoir|basin)$"]({bb});'
            f");out body geom;"
        ),
        "landcover": (
            f"{hdr}("
            f'way["landuse"]({bb});'
            f'relation["landuse"]({bb});'
            f'way["natural"~"^(wood|scrub|grassland|sand|bare_rock|wetland|beach)$"]({bb});'
            f'relation["natural"~"^(wood|scrub|grassland|sand|bare_rock|wetland|beach)$"]({bb});'
            f'way["leisure"~"^(park|garden|pitch|recreation_ground)$"]({bb});'
            f'relation["leisure"~"^(park|garden|pitch|recreation_ground)$"]({bb});'
            f");out body geom;"
        ),
        "vegetation_furniture": (
            f"{hdr}("
            f'node["natural"="tree"]({bb});'
            f'way["natural"="tree_row"]({bb});'
            f'node["highway"~"^(street_lamp|traffic_signals)$"]({bb});'
            f'node["power"~"^(tower|pole)$"]({bb});'
            f'node["man_made"~"^(tower|mast|chimney|wind_turbine)$"]({bb});'
            f'way["man_made"~"^(tower|mast|chimney|wind_turbine)$"]({bb});'
            f'node["amenity"="bench"]({bb});'
            f");out body geom;"
        ),
    }


# --- Feature Parsers (OSM JSON -> Contract JSON) ---


def _geom_to_xy(geom: Sequence[Dict[str, Any]], enu: LocalENU) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for p in geom:
        lat = p.get("lat")
        lon = p.get("lon")
        if lat is None or lon is None:
            continue
        pts.append(enu.latlon_to_xy(float(lat), float(lon)))
    return pts


def _extract_polygon_rings(
    el: Dict[str, Any],
    enu: LocalENU,
    half_w: float,
    half_h: float,
) -> Tuple[List[List[Tuple[float, float]]], List[List[Tuple[float, float]]]]:
    """Extract clipped, oriented (outer_rings CCW, hole_rings CW) from an OSM way or relation."""
    outers: List[List[Tuple[float, float]]] = []
    inners: List[List[Tuple[float, float]]] = []

    if el.get("type") == "way":
        geom = el.get("geometry") or []
        pts = clean_ring(_geom_to_xy(geom, enu))
        if len(pts) >= 3:
            clipped = clip_ring_to_bbox(pts, -half_w, -half_h, half_w, half_h)
            oriented = ensure_orientation(clipped, ccw=True)
            if len(oriented) >= 3 and abs(ring_signed_area(oriented)) >= 0.5:
                simplified = simplify_ring(oriented, tol=0.25)
                outers.append(ensure_orientation(simplified, ccw=True) or oriented)
    elif el.get("type") == "relation":
        outer_segs: List[List[Tuple[float, float]]] = []
        inner_segs: List[List[Tuple[float, float]]] = []
        for m in el.get("members") or []:
            if m.get("type") != "way" or not m.get("geometry"):
                continue
            seg = _geom_to_xy(m["geometry"], enu)
            if len(seg) < 2:
                continue
            role = (m.get("role") or "").strip().lower()
            if role == "inner":
                inner_segs.append(seg)
            else:
                outer_segs.append(seg)

        for r in assemble_rings(outer_segs):
            clipped = clip_ring_to_bbox(r, -half_w, -half_h, half_w, half_h)
            oriented = ensure_orientation(clipped, ccw=True)
            if len(oriented) >= 3 and abs(ring_signed_area(oriented)) >= 0.5:
                simplified = simplify_ring(oriented, tol=0.25)
                outers.append(ensure_orientation(simplified, ccw=True) or oriented)
        for r in assemble_rings(inner_segs):
            clipped = clip_ring_to_bbox(r, -half_w, -half_h, half_w, half_h)
            oriented = ensure_orientation(clipped, ccw=False)
            if len(oriented) >= 3 and abs(ring_signed_area(oriented)) >= 0.5:
                simplified = simplify_ring(oriented, tol=0.25)
                inners.append(ensure_orientation(simplified, ccw=False) or oriented)

    return outers, inners


def _parse_building_attrs(tags: Dict[str, Any]) -> Dict[str, Any]:
    raw_kind = str(tags.get("building") or tags.get("building:part") or "yes").strip().lower()
    kind = raw_kind if raw_kind != "yes" else "building"

    roof_shape_raw = str(tags.get("roof:shape") or "flat").strip().lower()
    roof_shape = _ROOF_SHAPE_MAP.get(roof_shape_raw, "flat")

    roof_height = parse_length_m(tags.get("roof:height"))
    roof_levels = parse_int_tag(tags.get("roof:levels"))
    if roof_height is None and roof_levels is not None and roof_levels > 0:
        roof_height = roof_levels * 2.8

    levels = parse_int_tag(tags.get("building:levels"))
    explicit_h = parse_length_m(tags.get("height"))

    if explicit_h is not None and explicit_h > 0.5:
        height = explicit_h
        if levels is None:
            levels = max(1, int(round(height / 3.2)))
    elif levels is not None and levels > 0:
        height = levels * 3.2 + (roof_height or 0.0)
    elif kind == "skyscraper":
        # Skyscraper heights from tags only; do not invent tall defaults without tags
        height = 12.0
        levels = 3
    else:
        default_h, default_lvl = _BUILDING_KIND_DEFAULTS.get(kind, (10.0, 3))
        height = default_h
        levels = default_lvl

    if roof_height is None:
        roof_height = 0.0 if roof_shape == "flat" else min(3.5, max(1.2, height * 0.22))
    roof_height = max(0.0, min(roof_height, height * 0.6))

    min_height = parse_length_m(tags.get("min_height")) or parse_length_m(tags.get("building:min_height"))
    if min_height is None:
        min_lvl = parse_int_tag(tags.get("building:min_level"))
        min_height = float(min_lvl) * 3.2 if (min_lvl is not None and min_lvl > 0) else 0.0
    min_height = max(0.0, min(min_height, max(0.0, height - 1.0)))

    roof_angle = parse_float_tag(tags.get("roof:angle"))
    roof_dir_raw = tags.get("roof:direction")
    roof_dir = parse_float_tag(roof_dir_raw) if roof_dir_raw is not None else None

    colour = parse_colour(tags.get("building:colour") or tags.get("colour"))
    material = str(tags.get("building:material") or tags.get("material") or "").strip().lower() or None
    roof_colour = parse_colour(tags.get("roof:colour"))
    roof_material = str(tags.get("roof:material") or "").strip().lower() or None

    return {
        "name": tags.get("name"),
        "kind": kind,
        "min_height": round(float(min_height), 2),
        "height": round(float(max(2.0, height)), 2),
        "levels": int(max(1, levels or 1)),
        "roof": {
            "shape": roof_shape,
            "height": round(float(roof_height), 2),
            "angle": round(roof_angle, 1) if roof_angle is not None else None,
            "direction": round(roof_dir, 1) if roof_dir is not None else None,
            "colour": roof_colour,
            "material": roof_material,
        },
        "colour": colour,
        "material": material,
    }


def parse_buildings(
    data: Dict[str, Any],
    enu: LocalENU,
    sampler: TerrainSampler,
    half_w: float,
    half_h: float,
) -> List[Dict[str, Any]]:
    """Convert Overpass buildings & building:part elements into contract building dicts."""
    main_buildings: List[Dict[str, Any]] = []
    main_rings: List[Tuple[List[Tuple[float, float]], List[List[Tuple[float, float]]]]] = []
    part_entries: List[Tuple[Dict[str, Any], Tuple[float, float]]] = []

    for el in data.get("elements") or []:
        tags = el.get("tags") or {}
        is_main = "building" in tags and str(tags.get("building")).lower() != "no"
        is_part = (not is_main) and ("building:part" in tags and str(tags.get("building:part")).lower() != "no")
        if not (is_main or is_part):
            continue

        outers, inners = _extract_polygon_rings(el, enu, half_w, half_h)
        if not outers:
            continue

        attrs = _parse_building_attrs(tags)
        el_type = el.get("type", "way")
        el_id = el.get("id", 0)
        prefix = "w" if el_type == "way" else "r"

        for idx, outer in enumerate(outers):
            # Assign inner rings that lie inside this outer ring
            my_holes = [h for h in inners if point_in_ring(h[0][0], h[0][1], outer)]
            cx, cy = _ring_centroid(outer)
            # Sample base_z as min terrain elevation across vertices + centroid
            sample_xs = np.array([p[0] for p in outer] + [cx], dtype=np.float64)
            sample_ys = np.array([p[1] for p in outer] + [cy], dtype=np.float64)
            base_z = float(np.min(sampler.heights_at(sample_xs, sample_ys)))

            entry = {
                "footprint": _round_ring(outer),
                "holes": [_round_ring(h) for h in my_holes],
                "base_z": round(base_z, 3),
                **attrs,
            }
            if is_main:
                suffix = f"_{idx}" if len(outers) > 1 else ""
                bldg = {
                    "id": f"{prefix}{el_id}{suffix}",
                    "osm": f"{el_type}/{el_id}",
                    **entry,
                    "parts": [],
                }
                main_buildings.append(bldg)
                main_rings.append((outer, my_holes))
            else:
                part_entries.append((entry, (cx, cy)))

    # Attach building:part to containing parent building, or emit standalone if orphan
    if part_entries:
        # Precompute parent AABBs for fast lookup
        parent_aabbs = [
            (
                min(p[0] for p in outer),
                min(p[1] for p in outer),
                max(p[0] for p in outer),
                max(p[1] for p in outer),
            )
            for outer, _ in main_rings
        ]
        orphan_idx = 0
        for part_entry, (px, py) in part_entries:
            attached = False
            for b_idx, (outer, holes) in enumerate(main_rings):
                bx0, by0, bx1, by1 = parent_aabbs[b_idx]
                if bx0 <= px <= bx1 and by0 <= py <= by1 and point_in_polygon(px, py, outer, holes):
                    main_buildings[b_idx]["parts"].append(part_entry)
                    attached = True
                    break
            if not attached:
                orphan_idx += 1
                main_buildings.append(
                    {
                        "id": f"bp_{orphan_idx}",
                        "osm": f"part/{orphan_idx}",
                        **part_entry,
                        "parts": [],
                    }
                )

    return main_buildings


def parse_roads(
    data: Dict[str, Any],
    enu: LocalENU,
    sampler: TerrainSampler,
    half_w: float,
    half_h: float,
) -> Tuple[List[Dict[str, Any]], float]:
    """Convert Overpass highway/railway ways into contract road dicts + total roads_km."""
    roads: List[Dict[str, Any]] = []
    total_len_m = 0.0
    margin = 5.0

    for el in data.get("elements") or []:
        if el.get("type") != "way" or not el.get("geometry"):
            continue
        tags = el.get("tags") or {}
        hw = str(tags.get("highway") or "").strip().lower()
        rw = str(tags.get("railway") or "").strip().lower()
        mm = str(tags.get("man_made") or "").strip().lower()
        fw = str(tags.get("footway") or "").strip().lower()

        if hw in _HIGHWAY_CLASS_MAP:
            rclass, def_w, def_lanes, def_spd = _HIGHWAY_CLASS_MAP[hw]
        elif fw == "sidewalk":
            rclass, def_w, def_lanes, def_spd = "footway", 2.0, 1, 5
        elif rw in ("rail", "light_rail", "subway", "monorail"):
            rclass, def_w, def_lanes, def_spd = "rail", 4.5, 1, 100
        elif rw == "tram":
            rclass, def_w, def_lanes, def_spd = "tram", 3.0, 1, 50
        elif mm == "bridge":
            rclass, def_w, def_lanes, def_spd = "service", 6.0, 2, 30
        else:
            continue

        pts_xy = _geom_to_xy(el["geometry"], enu)
        # Keep points within bbox + small margin
        kept = [
            (x, y)
            for x, y in pts_xy
            if (-half_w - margin <= x <= half_w + margin and -half_h - margin <= y <= half_h + margin)
        ]
        if len(kept) < 2:
            continue

        xs = np.array([p[0] for p in kept], dtype=np.float64)
        ys = np.array([p[1] for p in kept], dtype=np.float64)
        zs = sampler.heights_at(xs, ys)

        layer = parse_int_tag(tags.get("layer")) or 0
        bridge = (
            str(tags.get("bridge") or "").lower() not in ("", "no", "false", "0")
            or mm == "bridge"
        )
        tunnel = str(tags.get("tunnel") or "").lower() not in ("", "no", "false", "0")

        # Bridge deck elevation: interpolate linearly between endpoints + layer clearance
        if bridge and len(kept) >= 2:
            cum = np.zeros(len(kept), dtype=np.float64)
            for i in range(1, len(kept)):
                cum[i] = cum[i - 1] + math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1])
            tot = max(1e-6, cum[-1])
            t = cum / tot
            z_start = float(zs[0])
            z_end = float(zs[-1])
            clearance = max(0.0, float(layer)) * 4.2 if layer > 0 else 0.6
            # Smooth arch profile peaking in middle
            deck_z = z_start * (1.0 - t) + z_end * t + clearance * np.sin(np.pi * t)
            zs = np.maximum(zs + 0.15, deck_z)
        elif tunnel:
            zs = zs - max(1.0, abs(float(layer)) * 3.5)

        seg_len = float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))
        total_len_m += seg_len

        lanes = parse_int_tag(tags.get("lanes")) or def_lanes
        width = parse_length_m(tags.get("width"))
        if width is None or width <= 0.3:
            width = max(1.2, lanes * 3.25) if tags.get("lanes") else def_w
        oneway = str(tags.get("oneway") or "").lower() in ("yes", "true", "1", "-1")
        surface = str(tags.get("surface") or ("rail" if rclass in ("rail", "tram") else "asphalt")).lower()
        speed_kph = parse_speed_kph(tags.get("maxspeed"), def_spd)

        sidewalk_raw = str(tags.get("sidewalk") or "").strip().lower()
        is_sidewalk = fw == "sidewalk"
        is_steps = hw == "steps"
        crosswalk = (fw == "crossing") or (str(tags.get("crossing") or "").strip().lower() not in ("", "no", "false", "0"))
        sidewalk = sidewalk_raw if sidewalk_raw else ("separate" if is_sidewalk else "none")
        drivable = rclass in _DRIVABLE_ROAD_CLASSES and not is_sidewalk and not is_steps and not crosswalk
        walkable = (
            rclass in _WALKABLE_ROAD_CLASSES
            or is_sidewalk
            or is_steps
            or crosswalk
            or (sidewalk_raw in _SIDEWALK_PRESENT_VALUES)
        )
        deck_thickness_m = 1.2 if bridge else 0.0

        roads.append(
            {
                "id": f"w{el['id']}",
                "class": rclass,
                "name": tags.get("name"),
                "width_m": round(float(width), 2),
                "lanes": int(max(1, lanes)),
                "oneway": oneway,
                "surface": surface,
                "bridge": bridge,
                "tunnel": tunnel,
                "layer": int(layer),
                "points": [[round(float(xs[i]), 3), round(float(ys[i]), 3), round(float(zs[i]), 3)] for i in range(len(kept))],
                "speed_kph": speed_kph,
                "walkable": walkable,
                "drivable": drivable,
                "deck_thickness_m": deck_thickness_m,
                "sidewalk": sidewalk,
                "is_sidewalk": is_sidewalk,
                "crosswalk": crosswalk,
                "is_steps": is_steps,
            }
        )

    return roads, round(total_len_m / 1000.0, 3)


def compute_urban_profile(
    buildings: Sequence[Dict[str, Any]],
    roads: Sequence[Dict[str, Any]],
    area_km2: float,
) -> Dict[str, Any]:
    """Summarize urban density, bridge presence, and road/walkway network complexity."""
    building_count = len(buildings)
    max_building_height_m = max(
        (float(b.get("height") or 0.0) for b in buildings),
        default=0.0,
    )
    safe_area = max(1e-4, float(area_km2))
    density_per_km2 = float(building_count) / safe_area
    bridge_count = sum(1 for r in roads if r.get("bridge"))
    has_bridges = bridge_count > 0

    drivable_m = 0.0
    walkable_m = 0.0
    for r in roads:
        pts = r.get("points") or []
        seg_len = 0.0
        for i in range(1, len(pts)):
            seg_len += math.hypot(
                float(pts[i][0]) - float(pts[i - 1][0]),
                float(pts[i][1]) - float(pts[i - 1][1]),
            )
        rclass = str(r.get("class") or "")
        is_drivable = r.get("drivable")
        if is_drivable is None:
            is_drivable = rclass in _DRIVABLE_ROAD_CLASSES
        is_walkable = r.get("walkable")
        if is_walkable is None:
            is_walkable = rclass in _WALKABLE_ROAD_CLASSES
        if is_drivable:
            drivable_m += seg_len
        if is_walkable:
            walkable_m += seg_len

    if building_count >= 1500 or density_per_km2 >= 1800.0:
        tier = "megacity"
    elif building_count >= 400 or density_per_km2 >= 600.0 or max_building_height_m >= 50.0:
        tier = "dense_urban"
    elif building_count >= 80 or density_per_km2 >= 120.0:
        tier = "suburban"
    else:
        tier = "sparse"

    return {
        "building_count": int(building_count),
        "max_building_height_m": round(float(max_building_height_m), 2),
        "density_per_km2": round(float(density_per_km2), 1),
        "has_bridges": bool(has_bridges),
        "bridge_count": int(bridge_count),
        "drivable_road_km": round(drivable_m / 1000.0, 3),
        "walkable_path_km": round(walkable_m / 1000.0, 3),
        "complexity_tier": tier,
    }


def parse_water(
    data: Dict[str, Any],
    enu: LocalENU,
    sampler: TerrainSampler,
    half_w: float,
    half_h: float,
) -> List[Dict[str, Any]]:
    """Convert Overpass waterbodies and linear waterways into contract water dicts."""
    waters: List[Dict[str, Any]] = []

    for el in data.get("elements") or []:
        tags = el.get("tags") or {}
        nat = str(tags.get("natural") or "").lower()
        ww = str(tags.get("waterway") or "").lower()
        lu = str(tags.get("landuse") or "").lower()
        wt = str(tags.get("water") or "").lower()
        el_type = el.get("type", "way")
        el_id = el.get("id", 0)
        prefix = "w" if el_type == "way" else "r"

        is_linear = (el_type == "way") and ww in ("river", "canal", "stream") and nat not in ("water", "bay")
        if is_linear:
            geom = el.get("geometry") or []
            pts_xy = _geom_to_xy(geom, enu)
            kept = [(x, y) for x, y in pts_xy if (-half_w - 5 <= x <= half_w + 5 and -half_h - 5 <= y <= half_h + 5)]
            if len(kept) < 2:
                continue
            xs = np.array([p[0] for p in kept], dtype=np.float64)
            ys = np.array([p[1] for p in kept], dtype=np.float64)
            zs = sampler.heights_at(xs, ys)
            default_w = {"river": 12.0, "canal": 8.0, "stream": 2.5}.get(ww, 5.0)
            w_m = parse_length_m(tags.get("width")) or default_w
            waters.append(
                {
                    "id": f"{prefix}{el_id}",
                    "kind": ww,
                    "rings": [],
                    "holes": [],
                    "level_z": round(float(np.median(zs)), 3),
                    "line": [[round(float(xs[i]), 3), round(float(ys[i]), 3), round(float(zs[i]), 3)] for i in range(len(kept))],
                    "width_m": round(float(w_m), 2),
                }
            )
            continue

        is_water_area = (
            nat in ("water", "coastline", "bay")
            or ww in ("riverbank", "dock")
            or lu in ("reservoir", "basin")
            or wt in ("river", "canal", "pond", "lake", "stream", "reservoir", "basin", "lagoon")
        )
        if not is_water_area:
            continue

        outers, inners = _extract_polygon_rings(el, enu, half_w, half_h)
        if not outers:
            continue

        if nat in ("coastline", "bay"):
            kind = "sea"
        elif wt in ("river", "canal", "pond", "lake", "stream"):
            kind = wt
        elif ww == "riverbank":
            kind = "river"
        elif lu in ("reservoir", "basin"):
            kind = "lake"
        else:
            kind = "lake"

        sample_xs = np.array([p[0] for r in outers for p in r], dtype=np.float64)
        sample_ys = np.array([p[1] for r in outers for p in r], dtype=np.float64)
        level_z = float(np.median(sampler.heights_at(sample_xs, sample_ys)))

        waters.append(
            {
                "id": f"{prefix}{el_id}",
                "kind": kind,
                "rings": [_round_ring(r) for r in outers],
                "holes": [_round_ring(h) for h in inners],
                "level_z": round(level_z, 3),
                "line": None,
                "width_m": None,
            }
        )

    return waters


def parse_landcover(
    data: Dict[str, Any],
    enu: LocalENU,
    half_w: float,
    half_h: float,
) -> List[Dict[str, Any]]:
    """Convert Overpass landuse/natural/leisure polygons into contract landcover dicts."""
    items: List[Dict[str, Any]] = []
    for el in data.get("elements") or []:
        tags = el.get("tags") or {}
        raw = str(tags.get("natural") or tags.get("leisure") or tags.get("landuse") or tags.get("amenity") or "").strip().lower()
        kind = _LANDCOVER_MAP.get(raw)
        if not kind:
            continue
        outers, inners = _extract_polygon_rings(el, enu, half_w, half_h)
        if not outers:
            continue
        el_type = el.get("type", "way")
        prefix = "w" if el_type == "way" else "r"
        items.append(
            {
                "id": f"{prefix}{el['id']}",
                "kind": kind,
                "rings": [_round_ring(r) for r in outers],
                "holes": [_round_ring(h) for h in inners],
            }
        )
    return items


def _tree_species_from_tags(tags: Dict[str, Any]) -> str:
    leaf = str(tags.get("leaf_type") or "").lower()
    sp = str(tags.get("species") or tags.get("genus") or "").lower()
    if "palm" in sp or "phoenix" in sp or "cocos" in sp or "washingtonia" in sp:
        return "palm"
    if leaf == "needleleaved" or any(k in sp for k in ("pinus", "pine", "picea", "spruce", "abies", "fir", "cedrus", "cypress")):
        return "conifer"
    if leaf == "broadleaved":
        return "deciduous"
    return "unknown"


def _poisson_scatter_in_polygon(
    outer: List[Tuple[float, float]],
    holes: List[List[Tuple[float, float]]],
    min_dist: float,
    seed: int,
    max_points: int,
) -> List[Tuple[float, float]]:
    """Fast deterministic grid-accelerated Poisson-disc scatter inside a 2D polygon."""
    if len(outer) < 3 or max_points <= 0:
        return []
    min_x = min(p[0] for p in outer)
    max_x = max(p[0] for p in outer)
    min_y = min(p[1] for p in outer)
    max_y = max(p[1] for p in outer)
    if (max_x - min_x) < min_dist * 0.5 or (max_y - min_y) < min_dist * 0.5:
        return []

    rng = np.random.default_rng(seed)
    # Jittered grid Poisson approximation: deterministic, O(N), guaranteed minimum spacing
    step = min_dist
    nx = max(1, int((max_x - min_x) / step))
    ny = max(1, int((max_y - min_y) / step))
    # Cap candidate grid for huge polygons so we stay fast
    total_cells = nx * ny
    if total_cells > max_points * 4:
        scale = math.sqrt(total_cells / float(max_points * 4))
        step *= scale
        nx = max(1, int((max_x - min_x) / step))
        ny = max(1, int((max_y - min_y) / step))

    gx = min_x + (np.arange(nx, dtype=np.float64) + 0.5) * step
    gy = min_y + (np.arange(ny, dtype=np.float64) + 0.5) * step
    xx, yy = np.meshgrid(gx, gy)
    cand_x = xx.ravel() + rng.uniform(-0.32 * step, 0.32 * step, size=xx.size)
    cand_y = yy.ravel() + rng.uniform(-0.32 * step, 0.32 * step, size=yy.size)

    mask = points_in_ring_np(cand_x, cand_y, outer)
    for h in holes:
        if len(h) >= 3:
            mask &= ~points_in_ring_np(cand_x, cand_y, h)

    sel_x = cand_x[mask]
    sel_y = cand_y[mask]
    if sel_x.size > max_points:
        idx = rng.choice(sel_x.size, size=max_points, replace=False)
        sel_x = sel_x[idx]
        sel_y = sel_y[idx]
    return [(float(sel_x[i]), float(sel_y[i])) for i in range(sel_x.size)]


def parse_vegetation_and_furniture(
    data: Dict[str, Any],
    landcover: List[Dict[str, Any]],
    enu: LocalENU,
    sampler: TerrainSampler,
    half_w: float,
    half_h: float,
    *,
    include_vegetation: bool = True,
    include_furniture: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extract OSM trees, tree_rows, Poisson-scattered forest/park trees, and street furniture."""
    trees: List[Dict[str, Any]] = []
    furniture: List[Dict[str, Any]] = []

    for el in data.get("elements") or []:
        tags = el.get("tags") or {}
        el_type = el.get("type")

        if include_vegetation and el_type == "node" and tags.get("natural") == "tree":
            if "lat" not in el or "lon" not in el:
                continue
            x, y = enu.latlon_to_xy(float(el["lat"]), float(el["lon"]))
            if abs(x) > half_w or abs(y) > half_h:
                continue
            h = parse_length_m(tags.get("height")) or 9.0
            crown_r = (parse_length_m(tags.get("diameter_crown")) or 5.2) * 0.5
            z = sampler.height_at(x, y)
            trees.append(
                {
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "z": round(z, 3),
                    "height": round(max(2.5, min(45.0, h)), 2),
                    "crown_r": round(max(1.0, min(12.0, crown_r)), 2),
                    "species": _tree_species_from_tags(tags),
                    "source": "osm_node",
                }
            )
            continue

        if include_vegetation and el_type == "way" and tags.get("natural") == "tree_row":
            pts = _geom_to_xy(el.get("geometry") or [], enu)
            species = _tree_species_from_tags(tags)
            h = parse_length_m(tags.get("height")) or 8.5
            spacing = 7.0
            for i in range(len(pts) - 1):
                x0, y0 = pts[i]
                x1, y1 = pts[i + 1]
                seg_d = math.hypot(x1 - x0, y1 - y0)
                steps = max(1, int(round(seg_d / spacing)))
                for s in range(steps + (1 if i == len(pts) - 2 else 0)):
                    t = s / float(steps)
                    tx = x0 + (x1 - x0) * t
                    ty = y0 + (y1 - y0) * t
                    if abs(tx) <= half_w and abs(ty) <= half_h and len(trees) < MAX_TREES_TOTAL:
                        tz = sampler.height_at(tx, ty)
                        trees.append(
                            {
                                "x": round(tx, 3),
                                "y": round(ty, 3),
                                "z": round(tz, 3),
                                "height": round(max(2.5, min(35.0, h)), 2),
                                "crown_r": 2.4,
                                "species": species,
                                "source": "osm_row",
                            }
                        )
            continue

        if not include_furniture:
            continue

        # Street furniture & towers
        fkind: Optional[str] = None
        def_h = 6.0
        hw = str(tags.get("highway") or "").lower()
        pw = str(tags.get("power") or "").lower()
        mm = str(tags.get("man_made") or "").lower()
        am = str(tags.get("amenity") or "").lower()

        if hw == "street_lamp":
            fkind, def_h = "street_lamp", 7.0
        elif hw == "traffic_signals":
            fkind, def_h = "traffic_signal", 5.5
        elif am == "bench":
            fkind, def_h = "bench", 0.9
        elif pw == "pole":
            fkind, def_h = "power_pole", 10.0
        elif pw == "tower":
            fkind, def_h = "tower", 28.0
        elif mm in ("tower", "mast", "chimney", "wind_turbine"):
            fkind = mm
            def_h = {"tower": 30.0, "mast": 25.0, "chimney": 35.0, "wind_turbine": 80.0}[mm]

        if not fkind:
            continue

        if el_type == "node" and "lat" in el and "lon" in el:
            fx, fy = enu.latlon_to_xy(float(el["lat"]), float(el["lon"]))
        elif el_type == "way" and el.get("geometry"):
            pts = _geom_to_xy(el["geometry"], enu)
            if not pts:
                continue
            fx, fy = _ring_centroid(pts)
        else:
            continue

        if abs(fx) > half_w or abs(fy) > half_h:
            continue
        fh = parse_length_m(tags.get("height")) or def_h
        fz = sampler.height_at(fx, fy)
        furniture.append(
            {
                "kind": fkind,
                "x": round(fx, 3),
                "y": round(fy, 3),
                "z": round(fz, 3),
                "height": round(max(0.5, min(350.0, fh)), 2),
            }
        )

    # Deterministic Poisson-disc tree scatter inside forest / park landcover polygons
    if include_vegetation and landcover and len(trees) < MAX_TREES_TOTAL:
        for lc in landcover:
            kind = lc.get("kind")
            if kind == "forest":
                min_dist = 9.0
                species = "conifer"
            elif kind == "park":
                min_dist = 17.0
                species = "deciduous"
            else:
                continue

            budget = MAX_TREES_TOTAL - len(trees)
            if budget <= 0:
                break

            lc_id = str(lc.get("id") or "lc")
            seed_base = int(hashlib.sha256(lc_id.encode("utf-8")).hexdigest()[:8], 16)
            holes_t = [[(float(p[0]), float(p[1])) for p in h] for h in (lc.get("holes") or [])]

            for r_idx, ring_raw in enumerate(lc.get("rings") or []):
                budget = MAX_TREES_TOTAL - len(trees)
                if budget <= 0:
                    break
                outer_t = [(float(p[0]), float(p[1])) for p in ring_raw]
                pts = _poisson_scatter_in_polygon(
                    outer_t, holes_t, min_dist=min_dist, seed=seed_base + r_idx, max_points=min(budget, 8000)
                )
                if not pts:
                    continue
                xs = np.array([p[0] for p in pts], dtype=np.float64)
                ys = np.array([p[1] for p in pts], dtype=np.float64)
                zs = sampler.heights_at(xs, ys)
                rng = np.random.default_rng(seed_base + r_idx + 17)
                heights = rng.uniform(7.0, 15.0 if kind == "forest" else 12.0, size=len(pts))
                crowns = heights * rng.uniform(0.24, 0.34, size=len(pts))
                for i in range(len(pts)):
                    trees.append(
                        {
                            "x": round(float(xs[i]), 3),
                            "y": round(float(ys[i]), 3),
                            "z": round(float(zs[i]), 3),
                            "height": round(float(heights[i]), 2),
                            "crown_r": round(float(crowns[i]), 2),
                            "species": species,
                            "source": "scatter",
                        }
                    )

    return trees[:MAX_TREES_TOTAL], furniture
