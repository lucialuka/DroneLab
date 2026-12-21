"""Real-world GIS terrain & OSM building/tree/water fetcher using AWS Terrarium PNG tiles + Overpass API.

With disk caching in DRONELAB_HOME/assets/environments/ and graceful deterministic geo-seeded
fallback if network requests timeout or are rate-limited.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
from PIL import Image

from backend.config import ENV_ASSETS_DIR
from backend.schemas.models import (
    BuildingSpec,
    EnvironmentSpec,
    GeoBBox,
    IncidentSpec,
    PhysicsParams,
    TerrainData,
    TreeSpec,
    WaterZoneSpec,
)

TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
CACHE_DIR = ENV_ASSETS_DIR / "gis_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _latlon_to_tile(lat: float, lon: float, zoom: int) -> Tuple[int, int]:
    lat_r = math.radians(max(-85.0511, min(85.0511, lat)))
    n = 2.0 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return max(0, min(int(n) - 1, x)), max(0, min(int(n) - 1, y))


def _latlon_to_tile_float(lat: float, lon: float, zoom: int) -> Tuple[float, float]:
    lat_r = math.radians(max(-85.0511, min(85.0511, lat)))
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n
    return x, y


def decode_terrarium_png(png_bytes: bytes) -> np.ndarray:
    """Decode AWS Terrarium RGB PNG tile to meters: (R*256 + G + B/256) - 32768."""
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.float64)
    elev = (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0
    return elev


def _latlon_to_enu(lat: float, lon: float, c_lat: float, c_lon: float) -> Tuple[float, float]:
    m_per_deg_lat = 111132.95
    m_per_deg_lon = 111412.84 * math.cos(math.radians(c_lat))
    east = (lon - c_lon) * m_per_deg_lon
    north = (lat - c_lat) * m_per_deg_lat
    return east, north


def _bilinear_height(arr: np.ndarray, size_m: float, x: float, y: float) -> float:
    g = arr.shape[0]
    half = 0.5 * size_m
    cell = size_m / float(g - 1)
    u = float(np.clip((x + half) / cell, 0.0, g - 1.0001))
    v = float(np.clip((y + half) / cell, 0.0, g - 1.0001))
    c0, r0 = int(u), int(v)
    c1, r1 = min(g - 1, c0 + 1), min(g - 1, r0 + 1)
    fu, fv = u - c0, v - r0
    h0 = arr[r0, c0] * (1 - fu) + arr[r0, c1] * fu
    h1 = arr[r1, c0] * (1 - fu) + arr[r1, c1] * fu
    return float(h0 * (1 - fv) + h1 * fv)


def _deterministic_fallback_terrain(bbox: GeoBBox, grid_size: int = 65, size_m: float = 240.0) -> Tuple[np.ndarray, List[BuildingSpec], List[TreeSpec], List[WaterZoneSpec]]:
    """Deterministic geo-seeded terrain & city fallback when AWS/Overpass is offline or throttled."""
    seed_bytes = hashlib.sha256(f"{bbox.center_lat:.4f},{bbox.center_lon:.4f}".encode()).digest()
    seed = int.from_bytes(seed_bytes[:4], "little")
    rng = np.random.default_rng(seed)

    xs = np.linspace(-size_m * 0.5, size_m * 0.5, grid_size)
    ys = np.linspace(-size_m * 0.5, size_m * 0.5, grid_size)
    arr = np.zeros((grid_size, grid_size), dtype=np.float64)
    p1, p2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
    # Mountains higher near Alpine/Andes/Rockies latitudes, flatter near coast
    amp = 16.0 if (44 < abs(bbox.center_lat) < 49 or 35 < bbox.center_lat < 41) else 7.5
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            arr[r, c] = (
                amp * 0.55 * math.sin(x * 0.024 + p1) * math.cos(y * 0.022 + p2)
                + amp * 0.25 * math.sin((x + y) * 0.045)
                + amp * 0.12 * math.cos(y * 0.09 - x * 0.06)
            )
    arr -= float(arr.min())

    buildings: List[BuildingSpec] = []
    trees: List[TreeSpec] = []
    for i in range(14):
        bx = float(rng.uniform(-75, 75))
        by = float(rng.uniform(-75, 75))
        if math.hypot(bx, by) < 14.0:
            continue
        bz = _bilinear_height(arr, size_m, bx, by)
        buildings.append(
            BuildingSpec(
                id=f"geo_bldg_{i}",
                position=[round(bx, 2), round(by, 2), round(bz, 2)],
                size=[round(float(rng.uniform(7, 16)), 1), round(float(rng.uniform(7, 16)), 1), round(float(rng.uniform(8, 28)), 1)],
                color="#3b475c",
                kind="building",
            )
        )
    for i in range(28):
        tx = float(rng.uniform(-88, 88))
        ty = float(rng.uniform(-88, 88))
        if math.hypot(tx, ty) < 10.0:
            continue
        tz = _bilinear_height(arr, size_m, tx, ty)
        trees.append(TreeSpec(id=f"geo_tree_{i}", position=[round(tx, 2), round(ty, 2), round(tz, 2)], height_m=round(float(rng.uniform(6, 13)), 1), radius_m=round(float(rng.uniform(1.8, 3.0)), 1), kind="pine"))
    return arr, buildings, trees, []


async def _fetch_terrarium_heightfield(
    client: httpx.AsyncClient,
    bbox: GeoBBox,
    grid_size: int = 65,
) -> Tuple[np.ndarray, float, str, float]:
    """Fetch AWS Terrarium PNG tiles covering bbox and resample to metric grid_size x grid_size."""
    zoom = int(max(10, min(15, bbox.zoom or 14)))
    tx0, ty0 = _latlon_to_tile(bbox.north, bbox.west, zoom)
    tx1, ty1 = _latlon_to_tile(bbox.south, bbox.east, zoom)
    if tx1 < tx0:
        tx0, tx1 = tx1, tx0
    if ty1 < ty0:
        ty0, ty1 = ty1, ty0
    # Cap tile mosaic to at most 3x3 to keep latency fast
    tx1 = min(tx1, tx0 + 2)
    ty1 = min(ty1, ty0 + 2)

    nx = tx1 - tx0 + 1
    ny = ty1 - ty0 + 1
    mosaic = np.zeros((ny * 256, nx * 256), dtype=np.float64)

    for iy, ty in enumerate(range(ty0, ty1 + 1)):
        for ix, tx in enumerate(range(tx0, tx1 + 1)):
            tile_cache = CACHE_DIR / f"terrarium_{zoom}_{tx}_{ty}.png"
            if tile_cache.exists():
                png_bytes = tile_cache.read_bytes()
            else:
                url = TERRARIUM_URL.format(z=zoom, x=tx, y=ty)
                resp = await client.get(url)
                resp.raise_for_status()
                png_bytes = resp.content
                tile_cache.write_bytes(png_bytes)
            tile_arr = decode_terrarium_png(png_bytes)
            mosaic[iy * 256 : (iy + 1) * 256, ix * 256 : (ix + 1) * 256] = tile_arr

    # Crop exact bbox window in tile pixel space
    fx0, fy0 = _latlon_to_tile_float(bbox.north, bbox.west, zoom)
    fx1, fy1 = _latlon_to_tile_float(bbox.south, bbox.east, zoom)
    px0 = int(np.clip((fx0 - tx0) * 256, 0, mosaic.shape[1] - 2))
    px1 = int(np.clip((fx1 - tx0) * 256, px0 + 2, mosaic.shape[1]))
    py0 = int(np.clip((fy0 - ty0) * 256, 0, mosaic.shape[0] - 2))
    py1 = int(np.clip((fy1 - ty0) * 256, py0 + 2, mosaic.shape[0]))
    cropped = mosaic[py0:py1, px0:px1]

    # Resample to grid_size x grid_size via Pillow float image (FLIP_TOP_BOTTOM so row=0 is South/-Y, row=max is North/+Y!)
    pil_f = Image.fromarray(cropped.astype(np.float32), mode="F").resize((grid_size, grid_size), resample=Image.Resampling.BILINEAR)
    resampled = np.flipud(np.asarray(pil_f, dtype=np.float64))

    base_elev_m = float(np.median(resampled))
    # Compute physical metric span capped gently for DroneLab sim arena
    east_span, _ = _latlon_to_enu(bbox.center_lat, bbox.east, bbox.center_lat, bbox.west)
    _, north_span = _latlon_to_enu(bbox.north, bbox.center_lon, bbox.south, bbox.center_lon)
    raw_span_m = max(120.0, min(1200.0, max(abs(east_span), abs(north_span))))
    # Keep terrain relief relative to minimum for convenient flying/rendering while storing base MSL
    rel = resampled - float(resampled.min())
    # If terrain spans > 400m vertical across large bbox, preserve realistic scale up to 160m max relief
    max_rel = float(rel.max())
    if max_rel > 160.0:
        rel *= 160.0 / max_rel
    return rel, raw_span_m, "aws_terrarium_live", base_elev_m


async def _fetch_overpass_features(
    client: httpx.AsyncClient,
    bbox: GeoBBox,
    terrain_arr: np.ndarray,
    size_m: float,
) -> Tuple[List[BuildingSpec], List[TreeSpec], List[WaterZoneSpec], str]:
    key = hashlib.sha256(f"{bbox.south:.4f},{bbox.west:.4f},{bbox.north:.4f},{bbox.east:.4f}".encode()).hexdigest()[:12]
    cache_file = CACHE_DIR / f"osm_{key}.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        src = "overpass_cache"
    else:
        query = (
            f"[out:json][timeout:10];("
            f'way["building"]({bbox.south},{bbox.west},{bbox.north},{bbox.east});'
            f'node["natural"="tree"]({bbox.south},{bbox.west},{bbox.north},{bbox.east});'
            f'way["natural"="water"]({bbox.south},{bbox.west},{bbox.north},{bbox.east});'
            f");out body geom 120;"
        )
        resp = await client.post(OVERPASS_URL, data={"data": query})
        resp.raise_for_status()
        data = resp.json()
        cache_file.write_text(json.dumps(data), encoding="utf-8")
        src = "overpass_live"

    raw_east, _ = _latlon_to_enu(bbox.center_lat, bbox.east, bbox.center_lat, bbox.west)
    _, raw_north = _latlon_to_enu(bbox.north, bbox.center_lon, bbox.south, bbox.center_lon)
    raw_span = max(10.0, max(abs(raw_east), abs(raw_north)))
    scale = size_m / raw_span if raw_span > 1200.0 else 1.0

    buildings: List[BuildingSpec] = []
    trees: List[TreeSpec] = []
    water_zones: List[WaterZoneSpec] = []
    half = size_m * 0.48

    for el in data.get("elements", []):
        tags = el.get("tags") or {}
        if el.get("type") == "node" and tags.get("natural") == "tree":
            ex, ey = _latlon_to_enu(el["lat"], el["lon"], bbox.center_lat, bbox.center_lon)
            ex, ey = ex * scale, ey * scale
            if abs(ex) <= half and abs(ey) <= half and len(trees) < 80:
                gz = _bilinear_height(terrain_arr, size_m, ex, ey)
                trees.append(TreeSpec(id=f"osm_t_{el['id']}", position=[round(ex, 2), round(ey, 2), round(gz, 2)], height_m=9.5, radius_m=2.3, kind="oak"))
        elif el.get("type") == "way" and el.get("geometry"):
            pts = [_latlon_to_enu(p["lat"], p["lon"], bbox.center_lat, bbox.center_lon) for p in el["geometry"]]
            xs = [p[0] * scale for p in pts]
            ys = [p[1] * scale for p in pts]
            cx = float(sum(xs) / len(xs))
            cy = float(sum(ys) / len(ys))
            if abs(cx) > half or abs(cy) > half:
                continue
            sx = max(4.0, min(65.0, max(xs) - min(xs)))
            sy = max(4.0, min(65.0, max(ys) - min(ys)))
            gz = _bilinear_height(terrain_arr, size_m, cx, cy)
            if "building" in tags and len(buildings) < 60:
                levels = tags.get("building:levels")
                h_str = tags.get("height", "")
                bh = 12.0
                if h_str:
                    try:
                        bh = float(str(h_str).replace("m", "").strip())
                    except Exception:
                        bh = 12.0
                elif levels:
                    try:
                        bh = max(4.0, float(levels) * 3.4)
                    except Exception:
                        bh = 12.0
                buildings.append(
                    BuildingSpec(
                        id=f"osm_b_{el['id']}",
                        position=[round(cx, 2), round(cy, 2), round(gz, 2)],
                        size=[round(sx, 2), round(sy, 2), round(max(4.0, min(90.0, bh)), 2)],
                        color="#39465a",
                        kind="osm_building",
                    )
                )
            elif tags.get("natural") == "water" and len(water_zones) < 8:
                water_zones.append(
                    WaterZoneSpec(
                        id=f"osm_w_{el['id']}",
                        center=[round(cx, 2), round(cy, 2)],
                        size=[round(sx, 2), round(sy, 2)],
                        level_m=round(gz + 0.15, 2),
                        kind="lake",
                    )
                )
    return buildings, trees, water_zones, src


async def fetch_real_world_environment(
    south: float,
    west: float,
    north: float,
    east: float,
    location_name: str = "Selected Region",
    zoom: int = 14,
) -> EnvironmentSpec:
    """Fetch real-world elevation + OSM features with resilient offline fallback."""
    c_lat = 0.5 * (south + north)
    c_lon = 0.5 * (west + east)
    bbox = GeoBBox(
        south=round(south, 5),
        west=round(west, 5),
        north=round(north, 5),
        east=round(east, 5),
        center_lat=round(c_lat, 5),
        center_lon=round(c_lon, 5),
        zoom=int(max(10, min(15, zoom))),
        location_name=location_name or "Selected Region",
    )

    grid_size = 65
    terrain_source = "fallback_geo_seeded"
    osm_source = "fallback_geo_seeded"
    base_elev_m = 0.0
    size_m = 240.0
    errors: List[str] = []

    async with httpx.AsyncClient(timeout=10.0, headers={"User-Agent": "DroneLab-Simulator/1.0"}) as client:
        try:
            terrain_arr, size_m, terrain_source, base_elev_m = await _fetch_terrarium_heightfield(client, bbox, grid_size=grid_size)
        except Exception as exc:
            errors.append(f"AWS Terrarium fetch failed: {exc}")
            terrain_arr, fb_b, fb_t, fb_w = _deterministic_fallback_terrain(bbox, grid_size=grid_size, size_m=size_m)
        else:
            fb_b, fb_t, fb_w = [], [], []

        if terrain_source == "aws_terrarium_live":
            try:
                buildings, trees, water_zones, osm_source = await _fetch_overpass_features(client, bbox, terrain_arr, size_m)
            except Exception as exc:
                errors.append(f"Overpass OSM fetch failed: {exc}")
                _, buildings, trees, water_zones = _deterministic_fallback_terrain(bbox, grid_size=grid_size, size_m=size_m)
                osm_source = "fallback_osm"
        else:
            buildings, trees, water_zones = fb_b, fb_t, fb_w

    center_h = _bilinear_height(terrain_arr, size_m, 0.0, 0.0)
    td = TerrainData(
        grid_size=grid_size,
        size_m=round(size_m, 2),
        min_height_m=round(float(terrain_arr.min()), 3),
        max_height_m=round(float(terrain_arr.max()), 3),
        heights=[round(float(v), 3) for v in terrain_arr.ravel().tolist()],
    )

    # ISA air density adjustment for real-world base elevation
    pressure_hpa = 1013.25 * math.pow(max(0.1, 1.0 - 2.25577e-5 * max(0.0, base_elev_m)), 5.25588)
    temp_c = 15.0 - 0.0065 * max(0.0, base_elev_m)
    slug = hashlib.sha1(f"{south:.4f},{west:.4f},{north:.4f},{east:.4f}".encode()).hexdigest()[:8]

    return EnvironmentSpec(
        id=f"geo_{slug}",
        name=f"{location_name} (Real-World GIS)",
        source="real_world_map",
        description=f"Fetched {size_m:.0f}m x {size_m:.0f}m region at ({c_lat:.4f}, {c_lon:.4f}). Terrain: {terrain_source}; OSM: {osm_source}.",
        bounds_m=[round(size_m, 2), round(size_m, 2), round(max(90.0, float(terrain_arr.max()) + 65.0), 2)],
        geo_bbox=bbox,
        physics=PhysicsParams(
            temperature_c=round(temp_c, 1),
            pressure_hpa=round(pressure_hpa, 1),
            air_density_kgm3=round(1.225 * (pressure_hpa / 1013.25) * (288.15 / (temp_c + 273.15)), 3),
            wind_mps=[2.5, 1.2, 0.0],
            turbulence_intensity=0.22,
            water_enabled=len(water_zones) > 0,
            water_level_m=water_zones[0].level_m if water_zones else 0.0,
        ),
        terrain=td,
        buildings=buildings,
        trees=trees,
        water_zones=water_zones,
        waypoints=[
            [0.0, 0.0, round(center_h + 10.0, 2)],
            [round(size_m * 0.16, 1), round(size_m * 0.12, 1), round(_bilinear_height(terrain_arr, size_m, size_m * 0.16, size_m * 0.12) + 14.0, 2)],
            [round(-size_m * 0.14, 1), round(size_m * 0.16, 1), round(_bilinear_height(terrain_arr, size_m, -size_m * 0.14, size_m * 0.16) + 14.0, 2)],
        ],
        spawn_position=[0.0, 0.0, round(center_h + 6.0, 2)],
        incidents=[
            IncidentSpec(id="geo_gust", name="Regional Crosswind Gust", type="wind_gust", enabled=True, trigger_mode="manual", gust_mps=[7.5, -3.5, -1.0], duration_s=4.0),
            IncidentSpec(id="geo_bird", name="Regional Bird Strike", type="bird_strike", enabled=True, trigger_mode="manual", spawn_offset_m=[15.0, 4.0, 2.0], velocity_mps=[-10.0, -2.5, -0.4], mass_kg=0.55, radius_m=0.4),
        ],
        weather="clear",
        source_metadata={
            "terrain_source": terrain_source,
            "osm_source": osm_source,
            "base_elevation_msl_m": round(base_elev_m, 1),
            "building_count": len(buildings),
            "tree_count": len(trees),
            "water_zone_count": len(water_zones),
            "errors": errors,
        },
    )
