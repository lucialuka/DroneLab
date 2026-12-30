"""Offline tests for global marine bathymetry, ocean imagery, urban simplification, collision grids, builder, and presets."""

from __future__ import annotations

import asyncio
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import config as cfg
from backend.gis.presets import get_preset_by_id, list_presets
from backend.gis.realworld.builder import scene_to_environment_spec
from backend.gis.realworld.collision import RealWorldCollisionWorld
from backend.gis.realworld.geo import LocalENU, bbox_area_km2
from backend.gis.realworld.imagery import build_imagery, build_ocean_imagery
from backend.gis.realworld.terrain import (
    TerrainSampler,
    _fetch_bathymetry_mosaic,
    build_terrain,
    fuse_topobathymetry,
)
from backend.gis.realworld.tiles import (
    LAYER_SPECS,
    TileFetchError,
    get_capabilities,
    validate_tile_coords,
)
from backend.gis.realworld.vector import (
    build_combined_query,
    compute_urban_profile,
    parse_buildings,
    parse_roads,
    ring_signed_area,
    simplify_ring,
)
from backend.main import app


def _encode_terrarium_png(elev_grid: np.ndarray) -> bytes:
    raw = np.clip(elev_grid + 32768.0, 0.0, 65535.99)
    r = np.floor(raw / 256.0).astype(np.uint8)
    rem = raw - r.astype(np.float64) * 256.0
    g = np.floor(rem).astype(np.uint8)
    b = np.clip(np.round((rem - g.astype(np.float64)) * 256.0), 0, 255).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg_bytes(color=(15, 65, 115), size=(256, 256)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


# --- 1. Tiles & Capabilities ---


def test_ocean_base_layer_and_capabilities():
    assert "ocean_base" in LAYER_SPECS
    spec = LAYER_SPECS["ocean_base"]
    assert (
        spec["url"]
        == "https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}"
    )
    assert spec["content_type"] == "image/jpeg"
    assert spec["ext"] == "jpg"
    assert spec["max_zoom"] == 13

    validate_tile_coords("ocean_base", 13, 100, 100)
    with pytest.raises(TileFetchError):
        validate_tile_coords("ocean_base", 14, 100, 100)

    caps = get_capabilities()
    # Original keys preserved
    for key in ("google_photorealistic_3d", "imagery", "terrain", "vector", "geocoder", "max_area_km2"):
        assert key in caps
    # Additive marine keys
    assert caps["bathymetry"] == "aws_terrarium_global_bathy"
    assert {"noaa_challenger_multibeam", "gmrt_multibeam", "noaa_etopo_2022"} <= set(caps["bathymetry_sources"])
    assert caps["ocean_imagery"] == "esri_world_ocean_base"


# --- 2. Topobathymetric Fusion, Bathymetry Fallback, and Deep Trench ENU Precision ---


def test_fuse_topobathymetry_coastal_feather_and_thermocline():
    # Coastal 20x20 grid: west half land (+5..+40 m), east half zeroed ocean (0.0 m as in z15)
    rows, cols = 20, 20
    xs = np.linspace(-1.0, 1.0, cols)
    land_abs = np.where(xs[None, :] < 0.0, 5.0 + 35.0 * (-xs[None, :]), 0.0)
    land_abs = np.broadcast_to(land_abs, (rows, cols)).copy()
    # z10 bathymetry slopes smoothly from +5 m ashore down to -120 m offshore
    bathy_abs = np.where(xs[None, :] < 0.0, land_abs, -120.0 * xs[None, :])
    bathy_abs = np.broadcast_to(bathy_abs, (rows, cols)).copy()

    # 2-arg call compatibility
    fused_2, meta_2 = fuse_topobathymetry(land_abs, bathy_abs)
    assert fused_2.shape == land_abs.shape
    assert meta_2["has_marine"] is True
    assert meta_2["domain"] == "coastal"
    assert meta_2["source"] == "aws_terrarium_global_bathy"

    # Dry land side untouched
    assert np.allclose(fused_2[:, :10], land_abs[:, :10], atol=1e-6)
    # Shoreline feather: first ocean column drops gently rather than snapping to full depth
    assert fused_2[10, 10] <= 0.0
    assert abs(fused_2[10, 10]) < abs(bathy_abs[10, 10]) + 1.0
    # Offshore ocean matches bathymetry
    assert fused_2[10, -1] == pytest.approx(bathy_abs[10, -1], abs=1e-3)
    assert meta_2["max_depth_m"] == pytest.approx(120.0, abs=0.5)
    assert meta_2["seabed_slope_max_deg"] > 0.0
    assert meta_2["salinity_psu"] == pytest.approx(33.5)

    # Thermocline check: tropical shallow vs deep abyssal trench
    _, meta_tropics = fuse_topobathymetry(np.zeros((10, 10)), np.full((10, 10), -10.0), 0.0, 120.0)
    assert meta_tropics["water_temp_c"] > 26.0
    assert meta_tropics["domain"] == "marine"
    assert meta_tropics["salinity_psu"] == pytest.approx(35.0)
    assert len(meta_tropics["current_mps"]) == 3 and meta_tropics["current_mps"][2] == 0.0
    assert math.hypot(meta_tropics["current_mps"][0], meta_tropics["current_mps"][1]) > 0.05

    # Deep Mariana Trench (-10891 m) local ENU precision
    trench_bathy = np.linspace(-10850.0, -10930.0, 21 * 21).reshape((21, 21))
    fused_trench, meta_trench = fuse_topobathymetry(np.zeros((21, 21)), trench_bathy, 11.35, 142.20)
    origin_alt = float(fused_trench[10, 10])
    assert origin_alt == pytest.approx(-10890.0, abs=1.0)
    assert meta_trench["sea_level_z"] == pytest.approx(-origin_alt, abs=0.05)
    assert meta_trench["water_temp_c"] == pytest.approx(2.5, abs=0.05)
    assert meta_trench["min_depth_m"] == pytest.approx(10850.0, abs=0.5)
    assert meta_trench["max_depth_m"] == pytest.approx(10930.0, abs=0.5)

    rel_f32 = (fused_trench - origin_alt).astype(np.float32)
    assert abs(float(rel_f32[10, 10])) < 1e-4
    sampler = TerrainSampler(rel_f32, (200.0, 200.0))
    assert sampler.height_at(0.0, 0.0) == pytest.approx(0.0, abs=1e-4)
    # Depth recovered accurately from local z + sea_level_z
    assert meta_trench["sea_level_z"] - sampler.height_at(0.0, 0.0) == pytest.approx(10890.0, abs=1.0)


def test_build_terrain_z10_bathy_and_graceful_failure(monkeypatch):
    south, west, north, east = 36.79, -121.95, 36.81, -121.92
    z15_zero = _encode_terrarium_png(np.zeros((256, 256), dtype=np.float64))
    z9_canyon = _encode_terrarium_png(np.full((256, 256), -2835.0, dtype=np.float64))
    seen_zooms: List[int] = []

    async def no_regional_provider(*args, **kwargs):
        return None

    monkeypatch.setattr("backend.gis.realworld.terrain.fetch_etopo_grid", no_regional_provider)
    monkeypatch.setattr("backend.gis.realworld.terrain.fetch_gmrt_grid", no_regional_provider)

    async def _mock_bathy_z9_fallback(layer, z, x, y, **kwargs):
        seen_zooms.append(z)
        if z == 10:
            raise TileFetchError(404, "z10 missing")
        if z == 9:
            return z9_canyon, "image/png", False
        if z >= 12:
            return z15_zero, "image/png", False
        raise TileFetchError(404, f"unexpected z{z}")

    monkeypatch.setattr("backend.gis.realworld.terrain.fetch_tile", _mock_bathy_z9_fallback)

    sampler, origin_alt_m, meta, src_status = asyncio.run(
        build_terrain(south, west, north, east, terrain_cell_m=150.0)
    )
    assert 10 in seen_zooms and 9 in seen_zooms
    assert origin_alt_m == pytest.approx(-2835.0, abs=1.0)
    assert sampler.height_at(0.0, 0.0) == pytest.approx(0.0, abs=0.05)
    assert meta["bathymetry"]["has_marine"] is True
    assert meta["bathymetry"]["sea_level_z"] == pytest.approx(2835.0, abs=1.0)
    assert meta["bathymetry"]["domain"] == "marine"
    assert src_status == "live"

    # Now mock ONLY z15 (z10/z9/z8 all fail) -> _fetch_bathymetry_mosaic returns None gracefully
    async def _mock_only_z15(layer, z, x, y, **kwargs):
        if z >= 12:
            return _encode_terrarium_png(np.full((256, 256), 42.0, dtype=np.float64)), "image/png", False
        raise TileFetchError(502, "offline bathy")

    monkeypatch.setattr("backend.gis.realworld.terrain.fetch_tile", _mock_only_z15)

    async def _check_none():
        async with httpx.AsyncClient() as client:
            return await _fetch_bathymetry_mosaic(client, south, west, north, east, 17, 17)

    assert asyncio.run(_check_none()) is None
    _, origin_land, meta_land, _ = asyncio.run(build_terrain(south, west, north, east, terrain_cell_m=150.0))
    assert origin_land == pytest.approx(42.0, abs=0.2)
    assert meta_land["bathymetry"]["has_marine"] is False
    assert meta_land["bathymetry"]["domain"] == "land"
    assert meta_land["bathymetry"]["source"] == "aws_terrarium_topo_only"


# --- 3. Ocean Base Imagery Selection & Fallback ---


def test_ocean_base_imagery_and_fallback(monkeypatch):
    south, west, north, east = 11.34, 142.19, 11.36, 142.21
    ocean_jpg = _make_jpeg_bytes((5, 35, 90))
    sat_jpg = _make_jpeg_bytes((40, 80, 50))
    calls: List[tuple[str, int]] = []

    async def _mock_both(layer, z, x, y, **kwargs):
        calls.append((layer, z))
        return (ocean_jpg if layer == "ocean_base" else sat_jpg), "image/jpeg", False

    monkeypatch.setattr("backend.gis.realworld.imagery.fetch_tile", _mock_both)
    _, w, h, z, _ = asyncio.run(build_ocean_imagery(south, west, north, east))
    assert w >= 2 and h >= 2 and z <= 13
    assert all(layer == "ocean_base" and z_val <= 13 for layer, z_val in calls)

    # Prefer ocean_base fallback to imagery when ocean_base fails
    calls.clear()

    async def _mock_ocean_fail(layer, z, x, y, **kwargs):
        calls.append((layer, z))
        if layer == "ocean_base":
            raise TileFetchError(502, "ocean base unavailable")
        return sat_jpg, "image/jpeg", False

    monkeypatch.setattr("backend.gis.realworld.imagery.fetch_tile", _mock_ocean_fail)
    _, w2, h2, z2, _ = asyncio.run(build_imagery(south, west, north, east, prefer_ocean_base=True))
    assert w2 >= 2 and h2 >= 2
    assert any(layer == "ocean_base" for layer, _ in calls)
    assert any(layer == "imagery" for layer, _ in calls)
    assert z2 >= 10


# --- 4. Vector Simplification, Enhanced Query, Road Attributes & Urban Profile ---


def test_vector_simplify_query_roads_and_urban_profile():
    # <= 28 vertices untouched
    ring_20 = [(10.0 * math.cos(2 * math.pi * i / 20), 10.0 * math.sin(2 * math.pi * i / 20)) for i in range(20)]
    assert simplify_ring(ring_20, tol=0.25) == ring_20

    # > 28 vertices with nearly collinear points on a square -> drastically simplified while preserving area
    pts_sq: List[tuple[float, float]] = []
    for i in range(10):
        pts_sq.append((-20.0 + i * 4.0, -20.0))
    for i in range(10):
        pts_sq.append((20.0, -20.0 + i * 4.0))
    for i in range(10):
        pts_sq.append((20.0 - i * 4.0, 20.0))
    for i in range(10):
        pts_sq.append((-20.0, 20.0 - i * 4.0))
    assert len(pts_sq) == 40
    simp = simplify_ring(pts_sq, tol=0.25)
    assert len(simp) < 12
    assert ring_signed_area(simp) == pytest.approx(ring_signed_area(pts_sq), abs=1.0)

    # Combined query contains all new urban tags
    q = build_combined_query(35.65, 139.69, 35.66, 139.71)
    for token in (
        'area:highway',
        '"amenity"="parking"',
        '"man_made"="bridge"',
        '"highway"="steps"',
        '"footway"="sidewalk"',
        'leisure"~"^',
        '|square)',
    ):
        assert token in q, f"Missing {token} in Overpass query"

    # Parse roads with new fields while preserving existing contract fields
    enu = LocalENU(35.6595, 139.7005, 10.0)
    flat = TerrainSampler(np.zeros((17, 17), dtype=np.float32), (300.0, 300.0))

    def _pt(x: float, y: float) -> Dict[str, float]:
        lat, lon, _ = enu.enu_to_geodetic(x, y, 0.0)
        return {"lat": lat, "lon": lon}

    road_osm = {
        "elements": [
            {
                "type": "way",
                "id": 1,
                "tags": {
                    "highway": "primary",
                    "name": "Metro Overpass",
                    "bridge": "yes",
                    "layer": "1",
                    "sidewalk": "both",
                },
                "geometry": [_pt(-60, 0), _pt(0, 0), _pt(60, 0)],
            },
            {
                "type": "way",
                "id": 2,
                "tags": {"highway": "footway", "footway": "sidewalk", "name": "North Walk"},
                "geometry": [_pt(-40, 8), _pt(40, 8)],
            },
            {
                "type": "way",
                "id": 3,
                "tags": {"highway": "steps", "name": "Plaza Stairs"},
                "geometry": [_pt(0, 8), _pt(0, 18)],
            },
            {
                "type": "way",
                "id": 4,
                "tags": {"highway": "footway", "footway": "crossing"},
                "geometry": [_pt(10, -5), _pt(10, 5)],
            },
        ]
    }
    roads, total_km = parse_roads(road_osm, enu, flat, 150.0, 150.0)
    by_id = {r["id"]: r for r in roads}
    assert total_km > 0.2
    assert by_id["w1"]["drivable"] is True and by_id["w1"]["walkable"] is True
    assert by_id["w1"]["deck_thickness_m"] == pytest.approx(1.2)
    assert by_id["w1"]["sidewalk"] == "both"
    assert by_id["w2"]["walkable"] is True and by_id["w2"]["drivable"] is False and by_id["w2"]["is_sidewalk"] is True
    assert by_id["w3"]["walkable"] is True and by_id["w3"]["drivable"] is False and by_id["w3"]["is_steps"] is True
    assert by_id["w4"]["crosswalk"] is True and by_id["w4"]["walkable"] is True

    # Urban profile tiers
    p_sparse = compute_urban_profile([], [], 1.0)
    assert p_sparse["complexity_tier"] == "sparse" and p_sparse["has_bridges"] is False

    bldgs_sub = [{"height": 10.0} for _ in range(100)]
    p_sub = compute_urban_profile(bldgs_sub, roads, 0.5)
    assert p_sub["complexity_tier"] == "suburban"
    assert p_sub["has_bridges"] is True and p_sub["bridge_count"] == 1
    assert p_sub["drivable_road_km"] == pytest.approx(0.12, abs=0.01)
    assert p_sub["walkable_path_km"] > 0.2

    bldgs_dense = [{"height": 35.0} for _ in range(450)]
    assert compute_urban_profile(bldgs_dense, roads, 0.5)["complexity_tier"] == "dense_urban"

    bldgs_mega = [{"height": 80.0} for _ in range(1600)]
    assert compute_urban_profile(bldgs_mega, roads, 1.0)["complexity_tier"] == "megacity"


# --- 5. Adaptive Megacity Grid, Bridge Deck, Road Context, Marine Context ---


def test_collision_adaptive_grid_bridge_road_and_marine_contexts():
    sampler = TerrainSampler(np.zeros((25, 25), dtype=np.float32), (240.0, 240.0))

    def _make_bldg(i: int) -> Dict[str, Any]:
        x = (i % 40) * 5.0 - 100.0
        y = (i // 40) * 5.0 - 100.0
        return {
            "id": f"b{i}",
            "footprint": [[x, y], [x + 2, y], [x + 2, y + 2], [x, y + 2]],
            "base_z": 0.0,
            "height": 12.0,
        }

    # Adaptive cell sizes + explicit override
    cw_small = RealWorldCollisionWorld({"buildings": [_make_bldg(i) for i in range(50)]}, sampler)
    cw_mid = RealWorldCollisionWorld({"buildings": [_make_bldg(i) for i in range(600)]}, sampler)
    cw_mega = RealWorldCollisionWorld({"buildings": [_make_bldg(i) for i in range(1600)]}, sampler)
    cw_ovr = RealWorldCollisionWorld({"buildings": [_make_bldg(i) for i in range(1600)]}, sampler, cell_size_m=32.0)
    assert cw_small.cell_size == pytest.approx(25.0)
    assert cw_mid.cell_size == pytest.approx(20.0)
    assert cw_mega.cell_size == pytest.approx(15.0)
    assert cw_ovr.cell_size == pytest.approx(32.0)

    # Bridge deck surface_height_at + road_context_at
    scene_urban = {
        "id": "rw_urban_ctx",
        "buildings": [],
        "roads": [
            {
                "id": "r_bridge",
                "class": "primary",
                "name": "Harbor Overpass",
                "width_m": 10.0,
                "bridge": True,
                "deck_thickness_m": 1.2,
                "speed_kph": 60,
                "points": [[-40.0, 0.0, 6.0], [40.0, 0.0, 6.0]],
            },
            {
                "id": "r_walk",
                "class": "footway",
                "name": "Sidewalk",
                "width_m": 3.0,
                "is_sidewalk": True,
                "bridge": False,
                "speed_kph": 5,
                "points": [[-40.0, 12.0, 0.0], [40.0, 12.0, 0.0]],
            },
        ],
    }
    cw_u = RealWorldCollisionWorld(scene_urban, sampler)
    assert cw_u.surface_height_at(0.0, 0.0) == pytest.approx(6.0, abs=0.05)
    assert cw_u.surface_height_at(0.0, 0.0, current_z=6.2) == pytest.approx(6.0, abs=0.05)
    assert cw_u.surface_height_at(0.0, 0.0, current_z=4.6) == pytest.approx(6.0, abs=0.05)
    # Below bridge tolerance -> stays on terrain underneath
    assert cw_u.surface_height_at(0.0, 0.0, current_z=1.0) == pytest.approx(0.0, abs=0.05)

    rc_bridge = cw_u.road_context_at(0.0, 1.5)
    assert rc_bridge["on_road"] is True
    assert rc_bridge["on_bridge"] is True
    assert rc_bridge["road_class"] == "primary"
    assert rc_bridge["road_name"] == "Harbor Overpass"
    assert rc_bridge["road_offset_m"] == pytest.approx(1.5, abs=0.05)
    assert rc_bridge["speed_kph"] == 60
    assert rc_bridge["heading_rad"] == pytest.approx(0.0, abs=1e-3)

    rc_walk = cw_u.road_context_at(0.0, 12.5)
    assert rc_walk["on_sidewalk"] is True
    assert rc_walk["on_road"] is False
    assert rc_walk["on_bridge"] is False

    rc_off = cw_u.road_context_at(0.0, 40.0)
    assert rc_off["on_road"] is False and rc_off["on_sidewalk"] is False and rc_off["road_class"] is None

    # Marine context + bathymetric water_level_at without explicit OSM water ring
    seabed = np.full((25, 25), -20.0, dtype=np.float32)
    marine_sampler = TerrainSampler(seabed, (200.0, 200.0))
    scene_marine = {
        "id": "rw_marine_ctx",
        "bathymetry": {
            "has_marine": True,
            "sea_level_z": 100.0,
            "water_temp_c": 14.0,
            "salinity_psu": 35.0,
            "current_mps": [0.25, -0.1, 0.0],
        },
        "water": [],
    }
    cw_m = RealWorldCollisionWorld(scene_marine, marine_sampler)
    in_w, lvl = cw_m.water_level_at(0.0, 0.0)
    assert in_w is True and lvl == pytest.approx(100.0)

    mc_sub = cw_m.marine_context_at(0.0, 0.0, 60.0)
    assert mc_sub["in_water"] is True
    assert mc_sub["sea_level_z"] == pytest.approx(100.0)
    assert mc_sub["depth_m"] == pytest.approx(40.0, abs=0.05)
    assert mc_sub["altitude_above_seabed_m"] == pytest.approx(80.0, abs=0.05)
    exp_bar = 1.01325 + (1025.0 * 9.80665 * 40.0) / 1e5
    assert mc_sub["hydrostatic_pressure_bar"] == pytest.approx(exp_bar, abs=1e-3)
    assert mc_sub["current_mps"] == [0.25, -0.1, 0.0]

    mc_air = cw_m.marine_context_at(0.0, 0.0, 120.0)
    assert mc_air["in_water"] is False
    assert mc_air["depth_m"] == 0.0
    assert mc_air["hydrostatic_pressure_bar"] == pytest.approx(1.01325, abs=1e-4)
    assert mc_air["current_mps"] == [0.0, 0.0, 0.0]


# --- 6. Open-Ocean Scene Build Without OSM Failure ---


def test_open_ocean_build_succeeds_without_osm_and_wires_env_spec(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "REALWORLD_SCENES_DIR", tmp_path / "scenes")
    monkeypatch.setattr(cfg, "TILES_CACHE_DIR", tmp_path / "tiles")
    monkeypatch.setattr(cfg, "OVERPASS_CACHE_DIR", tmp_path / "overpass")

    south, west, north, east = 11.34, 143.19, 11.36, 143.21
    z15_zero = _encode_terrarium_png(np.zeros((256, 256), dtype=np.float64))
    z10_trench = _encode_terrarium_png(np.full((256, 256), -10891.0, dtype=np.float64))
    ocean_jpg = _make_jpeg_bytes((8, 42, 92))
    used_imagery_layers: List[str] = []

    async def _mock_terrain_tile(layer, z, x, y, **kwargs):
        return (z10_trench if z <= 10 else z15_zero), "image/png", False

    async def _mock_imagery_tile(layer, z, x, y, **kwargs):
        used_imagery_layers.append(layer)
        return ocean_jpg, "image/jpeg", False

    async def _fail_overpass(query, **kwargs):
        raise RuntimeError("All Overpass mirrors failed: ocean timeout")

    async def unavailable_grid(*args, **kwargs):
        return None

    monkeypatch.setattr("backend.gis.realworld.terrain.fetch_tile", _mock_terrain_tile)
    monkeypatch.setattr("backend.gis.realworld.terrain.fetch_etopo_grid", unavailable_grid)
    monkeypatch.setattr("backend.gis.realworld.terrain.fetch_gmrt_grid", unavailable_grid)
    monkeypatch.setattr("backend.gis.realworld.imagery.fetch_tile", _mock_imagery_tile)
    monkeypatch.setattr("backend.gis.realworld.builder.query_overpass", _fail_overpass)

    with TestClient(app) as client:
        r_build = client.post(
            "/api/environments/realworld/build",
            json={
                "south": south,
                "west": west,
                "north": north,
                "east": east,
                "name": "Challenger Deep",
                "terrain_cell_m": 50.0,
            },
        )
        assert r_build.status_code == 202
        job_id = r_build.json()["job_id"]

        snap = {}
        for _ in range(60):
            snap = client.get(f"/api/environments/realworld/jobs/{job_id}").json()
            if snap["status"] in ("done", "error"):
                break
            time.sleep(0.05)

        assert snap["status"] == "done", f"Open-ocean build should succeed without Overpass: {snap}"
        scene_id = snap["scene_id"]
        scene = client.get(f"/api/environments/realworld/{scene_id}").json()

        assert scene["bathymetry"]["has_marine"] is True
        assert scene["bathymetry"]["ocean_fraction"] >= 0.99
        assert scene["bathymetry"]["domain"] == "marine"
        assert scene["bathymetry"]["sea_level_z"] == pytest.approx(10891.0, abs=1.0)
        assert scene["urban_profile"]["complexity_tier"] == "sparse"
        assert scene["imagery"]["source"] == "Esri World Ocean Base"
        assert "ocean_base" in used_imagery_layers
        assert scene["source_status"]["vector"] == "ocean_empty_osm"

        ocean_rings = [w for w in scene["water"] if w["id"] == "global_ocean_surface"]
        assert len(ocean_rings) == 1
        assert ocean_rings[0]["kind"] == "sea"
        assert ocean_rings[0]["level_z"] == pytest.approx(scene["bathymetry"]["sea_level_z"], abs=0.05)

        env = scene_to_environment_spec(scene)
        assert env.physics.water_enabled is True
        assert env.physics.water_level_m == pytest.approx(scene["bathymetry"]["sea_level_z"], abs=0.05)
        assert env.physics.water_current_mps == scene["bathymetry"]["current_mps"]
        assert env.bounds_m[2] >= scene["bathymetry"]["sea_level_z"] + 60.0
        assert env.source_metadata["bathymetry"]["domain"] == "marine"
        assert env.source_metadata["urban_profile"]["complexity_tier"] == "sparse"


# --- 7. Presets ---


def test_presets_preserve_existing_six_and_add_marine_and_metropolis():
    presets = list_presets()
    ids = {p.id for p in presets}
    original_six = {
        "alpine_canyon",
        "urban_corridor",
        "pine_forest",
        "industrial_warehouse",
        "coastal_harbor",
        "mojave_test_range",
    }
    assert original_six.issubset(ids)
    assert "deep_sea_trench" in ids
    assert "metropolis_av_district" in ids
    assert len(presets) == 8

    # deep_sea_trench checks
    trench = get_preset_by_id("deep_sea_trench")
    assert trench is not None
    assert trench.name == "Deep Sea Submarine Canyon & Reef"
    assert trench.bounds_m == [240.0, 240.0, 90.0]
    assert trench.physics.water_enabled is True
    assert trench.physics.water_level_m == pytest.approx(0.0)
    assert trench.physics.water_density_kgm3 == pytest.approx(1025.0)
    assert trench.spawn_position == [0.0, -25.0, -14.0]
    assert trench.terrain.min_height_m <= -45.0
    assert trench.terrain.max_height_m >= -7.0
    assert trench.terrain.max_height_m <= -5.5
    assert len(trench.terrain.heights) == trench.terrain.grid_size ** 2
    assert len(trench.buildings) >= 4
    assert trench.source_metadata["bathymetry"]["has_marine"] is True
    assert trench.source_metadata["bathymetry"]["domain"] == "marine"
    assert trench.source_metadata["bathymetry"]["ocean_fraction"] == pytest.approx(1.0)
    assert trench.source_metadata["bathymetry"]["min_depth_m"] == -trench.terrain.max_height_m
    assert trench.source_metadata["bathymetry"]["max_depth_m"] == -trench.terrain.min_height_m

    assert not trench.waypoints
    assert trench.marine_obstacles

    # metropolis_av_district checks
    metro = get_preset_by_id("metropolis_av_district")
    assert metro is not None
    assert metro.name == "Smart City AV & Humanoid District"
    assert metro.bounds_m == [220.0, 220.0, 95.0]
    assert len(metro.terrain.heights) == metro.terrain.grid_size ** 2
    assert len(metro.buildings) >= 16
    assert any(b.kind == "pillar" for b in metro.buildings)
    assert len(metro.trees) >= 8
    assert metro.spawn_position[2] <= 2.0
    assert not metro.waypoints
    assert metro.source_metadata["urban_profile"]["complexity_tier"] == "dense_urban"
    assert metro.source_metadata["urban_profile"]["has_bridges"] is True

    # Verify spawn & waypoints are clear of building footprints in metropolis_av_district
    for pt in [metro.spawn_position] + metro.waypoints:
        px, py = pt[0], pt[1]
        for b in metro.buildings:
            bx, by = b.position[0], b.position[1]
            hx, hy = b.size[0] * 0.5, b.size[1] * 0.5
            assert not (abs(px - bx) < hx and abs(py - by) < hy), f"Point {pt} overlaps building {b.id}"
