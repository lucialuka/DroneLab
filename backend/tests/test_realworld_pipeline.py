"""Comprehensive offline tests for DroneLab real-world GIS pipeline, router, and PhysicsEngine integration."""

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
from backend.catalog import get_default_robot, get_robot_by_id
from backend.gis.realworld.builder import scene_to_environment_spec
from backend.gis.realworld.geo import (
    MAX_AREA_KM2,
    LocalENU,
    bbox_area_km2,
    bbox_size_m,
    tile_to_bbox,
    validate_bbox,
)
from backend.gis.realworld.geocode import parse_coordinate_query
from backend.gis.realworld.terrain import (
    TerrainSampler,
    _resample_and_smooth_dem,
    build_terrain,
    decode_terrarium_png,
)
from backend.gis.realworld.tiles import TileFetchError
from backend.gis.realworld.vector import (
    parse_buildings,
    parse_landcover,
    parse_roads,
    parse_vegetation_and_furniture,
    query_overpass,
    ring_signed_area,
)
from backend.main import app
from backend.physics.engine import PhysicsEngine


def _encode_terrarium_png(elev_grid: np.ndarray) -> bytes:
    """Encode a 2D elevation array (metres) into an AWS Terrarium RGB PNG."""
    raw = np.clip(elev_grid + 32768.0, 0.0, 65535.99)
    r = np.floor(raw / 256.0).astype(np.uint8)
    rem = raw - r.astype(np.float64) * 256.0
    g = np.floor(rem).astype(np.uint8)
    b = np.clip(np.round((rem - g.astype(np.float64)) * 256.0), 0, 255).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg_bytes(color=(60, 120, 80), size=(256, 256)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


# --- 1. Geodesy & BBox ---


def test_wgs84_enu_roundtrip_and_bbox_area():
    lat0, lon0, alt0 = 35.6595, 139.7005, 32.5
    enu = LocalENU(lat0, lon0, alt0)

    # Test 3 km diagonal offsets + vertical offset
    for e_in, n_in, u_in in [
        (0.0, 0.0, 0.0),
        (3000.0, 0.0, 15.0),
        (0.0, -3000.0, -10.0),
        (2121.32, 2121.32, 125.0),
        (-2500.0, 1800.0, 42.7),
    ]:
        lat, lon, alt = enu.enu_to_geodetic(e_in, n_in, u_in)
        e_out, n_out, u_out = enu.geodetic_to_enu(lat, lon, alt)
        err = math.sqrt((e_out - e_in) ** 2 + (n_out - n_in) ** 2 + (u_out - u_in) ** 2)
        assert err < 0.01, f"ENU round-trip error {err:.6f} m exceeded 0.01 m"

    # Compact ~300m x 300m bbox around Shibuya Crossing
    w_m, h_m = bbox_size_m(35.6581, 139.6988, 35.6609, 139.7022)
    assert 250.0 < w_m < 360.0
    assert 250.0 < h_m < 360.0
    area = bbox_area_km2(35.6581, 139.6988, 35.6609, 139.7022)
    assert 0.07 < area < 0.13
    assert validate_bbox(35.6581, 139.6988, 35.6609, 139.7022) == pytest.approx(area)

    # Oversized > 25 km^2 must fail validation
    with pytest.raises(ValueError, match="exceeds the maximum allowed area"):
        validate_bbox(35.60, 139.65, 35.70, 139.75, max_area_km2=MAX_AREA_KM2)


# --- 2. Offline Coordinate & Map URL Geocoder ---


def test_geocoder_raw_coordinate_parsing_offline(monkeypatch):
    async def _forbid_network(*args, **kwargs):
        raise AssertionError("Nominatim network call should NOT happen for raw coordinates/URLs")

    monkeypatch.setattr(httpx.AsyncClient, "get", _forbid_network)

    gmaps_sample = "maps/@35.6595,139.7005,17z"
    osm_sample = "osm/#map=17/35.6595/139.7005"
    cases = [
        ("35.6595,139.7005", 35.6595, 139.7005),
        ("35.6595 139.7005", 35.6595, 139.7005),
        ("35°39'34.2\"N 139°42'01.8\"E", 35.6595, 139.7005),
        (gmaps_sample, 35.6595, 139.7005),
        (osm_sample, 35.6595, 139.7005),
    ]
    for query, exp_lat, exp_lon in cases:
        parsed = parse_coordinate_query(query)
        assert parsed is not None, f"Failed parsing {query}"
        assert parsed[0] == pytest.approx(exp_lat, abs=1e-3)
        assert parsed[1] == pytest.approx(exp_lon, abs=1e-3)

    with TestClient(app) as client:
        for query, exp_lat, exp_lon in cases:
            r = client.get("/api/geo/search", params={"q": query, "limit": 8})
            assert r.status_code == 200
            items = r.json()
            assert len(items) == 1
            assert items[0]["lat"] == pytest.approx(exp_lat, abs=1e-3)
            assert items[0]["lon"] == pytest.approx(exp_lon, abs=1e-3)
            assert items[0]["type"] == "coordinate"
            assert len(items[0]["bbox"]) == 4


# --- 3. Tile Proxy Caching & Google 3D Proxy Security ---


def test_tile_proxy_caching_and_google3d_security(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "TILES_CACHE_DIR", tmp_path / "tiles")
    tile_bytes = _make_jpeg_bytes((40, 80, 120))
    call_count = {"n": 0}

    async def _fake_get(self, url, *args, **kwargs):
        call_count["n"] += 1
        return httpx.Response(200, content=tile_bytes, headers={"content-type": "image/jpeg"})

    monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get)

    with TestClient(app) as client:
        # 1st fetch hits mocked upstream, 2nd fetch served from disk cache
        r1 = client.get("/api/geo/tiles/imagery/14/14552/6451")
        assert r1.status_code == 200
        assert r1.content == tile_bytes
        assert "max-age=86400" in r1.headers.get("cache-control", "")
        assert call_count["n"] == 1

        r2 = client.get("/api/geo/tiles/imagery/14/14552/6451")
        assert r2.status_code == 200
        assert r2.content == tile_bytes
        assert call_count["n"] == 1  # cached!

        # Google 3D unconfigured -> 404 {"error": "google_3d_not_configured"}
        monkeypatch.setattr("backend.gis.realworld.tiles.get_google_maps_api_key", lambda: "")
        cap_off = client.get("/api/geo/capabilities")
        assert cap_off.status_code == 200
        assert cap_off.json()["google_photorealistic_3d"] is False
        assert cap_off.json()["max_area_km2"] == 25

        g_off = client.get("/api/geo/google3d/v1/3dtiles/root.json")
        assert g_off.status_code == 404
        assert g_off.json() == {"error": "google_3d_not_configured"}

        # Google 3D configured -> injects key server-side, NEVER leaks key in body/headers
        secret_key = "AIzaSyFAKE_SUPER_SECRET_TEST_KEY_999"
        monkeypatch.setattr("backend.gis.realworld.tiles.get_google_maps_api_key", lambda: secret_key)

        cap_on = client.get("/api/geo/capabilities")
        assert cap_on.status_code == 200
        assert cap_on.json()["google_photorealistic_3d"] is True
        assert secret_key not in cap_on.text

        seen_urls: List[str] = []

        class _FakeStreamResp:
            status_code = 200
            headers = {
                "content-type": "application/json",
                "etag": f'"etag-{secret_key}"',
                "cache-control": "public, max-age=600",
            }

            async def aiter_bytes(self, chunk_size=65536):
                yield f'{{"asset":{{"version":"1.0"}},"debug":"{secret_key}"}}'.encode("utf-8")

            async def aclose(self):
                return None

        async def _fake_send(self, request, stream=False, **kwargs):
            seen_urls.append(str(request.url))
            return _FakeStreamResp()

        monkeypatch.setattr(httpx.AsyncClient, "send", _fake_send)

        g_on = client.get("/api/geo/google3d/v1/3dtiles/root.json?session=abc123&key=spoofed")
        assert g_on.status_code == 200
        assert len(seen_urls) == 1
        assert f"key={secret_key}" in seen_urls[0]
        assert "session=abc123" in seen_urls[0]
        assert "spoofed" not in seen_urls[0]
        assert secret_key not in g_on.text
        for hk, hv in g_on.headers.items():
            assert secret_key not in hv, f"Secret leaked in header {hk}"


# --- 4. Terrain Decoding, Bicubic Resampling, Orientation, and Sampler ---


def test_terrain_decode_resample_orientation_and_sampler(tmp_path):
    # Create a 256x256 Terrarium tile where elevation increases toward North (smaller row y) and East (larger col x)
    # In Web-Mercator tile space: row 0 = North, row 255 = South; col 0 = West, col 255 = East
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float64)
    # Elevation = 100m at SW (y=255, x=0), rising +40m going East and +60m going North
    elev_tile = 100.0 + (xx / 255.0) * 40.0 + ((255.0 - yy) / 255.0) * 60.0
    png_bytes = _encode_terrarium_png(elev_tile)
    decoded = decode_terrarium_png(png_bytes)
    assert decoded.shape == (256, 256)
    assert np.max(np.abs(decoded - elev_tile)) < 0.02

    # Resample a bbox completely inside tile (z=15, tx=29104, ty=12902)
    from backend.gis.realworld.geo import tile_to_bbox

    z, tx, ty = 15, 29104, 12902
    s_t, w_t, n_t, e_t = tile_to_bbox(z, tx, ty)
    lat_pad = (n_t - s_t) * 0.2
    lon_pad = (e_t - w_t) * 0.2
    south, north = s_t + lat_pad, n_t - lat_pad
    west, east = w_t + lon_pad, e_t - lon_pad
    width_m, height_m = bbox_size_m(south, west, north, east)

    sampler, origin_alt_m = _resample_and_smooth_dem(
        decoded, tx, ty, z, south, west, north, east, width_m, height_m, terrain_cell_m=5.0
    )

    # Center is ~0 relative to origin_alt_m
    assert abs(sampler.height_at(0.0, 0.0)) < 0.05
    assert 130.0 < origin_alt_m < 170.0

    # Orientation contract: row 0 = SOUTH, row -1 = NORTH; col 0 = WEST, col -1 = EAST
    assert sampler.heights[-1, 0] > sampler.heights[0, 0] + 10.0, "North edge must be higher than South edge"
    assert sampler.heights[0, -1] > sampler.heights[0, 0] + 10.0, "East edge must be higher than West edge"

    # Bilinear vs bicubic interpolation & vectorized heights_at
    h_lin = sampler.height_at(12.0, -8.0, bicubic=False)
    h_cub = sampler.height_at(12.0, -8.0, bicubic=True)
    assert abs(h_lin - h_cub) < 0.5
    vec = sampler.heights_at(np.array([-20.0, 0.0, 20.0]), np.array([-20.0, 0.0, 20.0]))
    assert vec[2] > vec[1] > vec[0]

    # Normal tilts opposite to +x/+y slope (so nx < 0, ny < 0, nz > 0)
    nrm = sampler.normal_at(0.0, 0.0)
    assert np.linalg.norm(nrm) == pytest.approx(1.0, abs=1e-6)
    assert nrm[0] < 0.0 and nrm[1] < 0.0 and nrm[2] > 0.9

    # terrain.f32 persistence round-trip
    f32_path = tmp_path / "terrain.f32"
    f32_path.write_bytes(sampler.to_f32_bytes())
    reloaded = TerrainSampler.from_f32_file(f32_path, sampler.rows, sampler.cols, (width_m, height_m))
    assert np.allclose(reloaded.heights, sampler.heights, atol=1e-6)


@pytest.mark.asyncio
async def test_terrain_build_repairs_bad_samples_before_draping_roads(monkeypatch):
    south_edge, west_edge, north_edge, east_edge = tile_to_bbox(15, 29104, 12902)
    lat_pad = (north_edge - south_edge) * 0.25
    lon_pad = (east_edge - west_edge) * 0.25
    south, north = south_edge + lat_pad, north_edge - lat_pad
    west, east = west_edge + lon_pad, east_edge - lon_pad
    yy, xx = np.mgrid[:256, :256]
    healthy = 34.0 + 0.10 * xx - 0.05 * yy + np.where(xx >= 168, 85.0, 0.0)
    damaged = healthy.copy()
    damaged[127:129, 127:129] = -1700.0
    damaged[109, 125] = 1200.0
    tile = _encode_terrarium_png(damaged)

    async def fetch_terrain_tile(layer, zoom, x, y, **kwargs):
        if zoom < 12:
            raise TileFetchError(404, "no bathymetry in this test")
        return tile, "image/png", True

    monkeypatch.setattr("backend.gis.realworld.terrain.fetch_tile", fetch_terrain_tile)
    sampler, origin_alt, _, _ = await build_terrain(south, west, north, east)
    assert 35.0 < origin_alt < 55.0
    assert sampler.min_z > -12.0
    assert 85.0 < sampler.max_z < 95.0

    enu = LocalENU((south + north) * 0.5, (west + east) * 0.5, origin_alt)
    points = [enu.enu_to_geodetic(x, 0.0, 0.0) for x in (-20.0, 0.0, 20.0)]
    way = {
        "id": 27,
        "type": "way",
        "tags": {"highway": "residential"},
        "geometry": [{"lat": lat, "lon": lon} for lat, lon, _ in points],
    }
    roads, _ = parse_roads({"elements": [way]}, enu, sampler, sampler.half_w, sampler.half_h)
    assert len(roads) == 1
    heights = [point[2] for point in roads[0]["points"]]
    assert max(heights) - min(heights) < 2.0
    for x, y, z in roads[0]["points"]:
        assert z == pytest.approx(sampler.height_at(x, y), abs=0.01)


# --- 5. Overpass Vector Parsing ---


def test_overpass_vector_parsing_multipolygon_roofs_bridges_and_trees():
    clat, clon = 35.6595, 139.7005
    enu = LocalENU(clat, clon, 20.0)
    flat = TerrainSampler(np.zeros((17, 17), dtype=np.float32), (300.0, 300.0))

    def _pt(x: float, y: float) -> Dict[str, float]:
        lat, lon, _ = enu.enu_to_geodetic(x, y, 0.0)
        return {"lat": lat, "lon": lon}

    # Building multipolygon with courtyard hole (outer passed CW intentionally to verify CCW fix)
    outer_pts = [_pt(0, 0), _pt(0, 20), _pt(20, 20), _pt(20, 0), _pt(0, 0)]
    hole_pts = [_pt(6, 6), _pt(14, 6), _pt(14, 14), _pt(6, 14), _pt(6, 6)]
    part_pts = [_pt(1, 1), _pt(5, 1), _pt(5, 5), _pt(1, 5), _pt(1, 1)]

    bldg_data = {
        "elements": [
            {
                "type": "relation",
                "id": 1001,
                "tags": {
                    "building": "commercial",
                    "building:levels": "5",
                    "roof:shape": "gabled",
                    "roof:height": "3.0",
                    "roof:colour": "terracotta",
                    "building:colour": "#d8cab2",
                    "building:material": "concrete",
                },
                "members": [
                    {"type": "way", "role": "outer", "geometry": outer_pts},
                    {"type": "way", "role": "inner", "geometry": hole_pts},
                ],
            },
            {
                "type": "way",
                "id": 1002,
                "tags": {
                    "building:part": "yes",
                    "height": "28 m",
                    "min_height": "10 m",
                    "roof:shape": "flat",
                },
                "geometry": part_pts,
            },
        ]
    }
    buildings = parse_buildings(bldg_data, enu, flat, 150.0, 150.0)
    assert len(buildings) == 1
    b = buildings[0]
    assert b["id"] == "r1001"
    assert b["footprint"][0] != b["footprint"][-1]
    assert ring_signed_area([(p[0], p[1]) for p in b["footprint"]]) > 0.0  # CCW
    assert len(b["holes"]) == 1
    assert ring_signed_area([(p[0], p[1]) for p in b["holes"][0]]) < 0.0  # CW
    assert b["roof"]["shape"] == "gabled"
    assert b["roof"]["height"] == pytest.approx(3.0)
    assert b["roof"]["colour"] == "#b86448"
    assert len(b["parts"]) == 1
    assert b["parts"][0]["height"] == pytest.approx(28.0)
    assert b["parts"][0]["min_height"] == pytest.approx(10.0)

    # Bridge road
    road_data = {
        "elements": [
            {
                "type": "way",
                "id": 2001,
                "tags": {"highway": "primary", "name": "Sky Bridge", "bridge": "yes", "layer": "1", "lanes": "4"},
                "geometry": [_pt(-50, 0), _pt(0, 0), _pt(50, 0)],
            }
        ]
    }
    roads, roads_km = parse_roads(road_data, enu, flat, 150.0, 150.0)
    assert len(roads) == 1
    assert roads[0]["bridge"] is True
    assert roads[0]["points"][1][2] > 3.5  # elevated mid-span
    assert roads_km == pytest.approx(0.1, abs=0.01)

    # Landcover forest + tree_row + tree node -> deterministic scatter
    lc_data = {
        "elements": [
            {
                "type": "way",
                "id": 3001,
                "tags": {"landuse": "forest"},
                "geometry": [_pt(-80, -80), _pt(-30, -80), _pt(-30, -30), _pt(-80, -30), _pt(-80, -80)],
            }
        ]
    }
    landcover = parse_landcover(lc_data, enu, 150.0, 150.0)
    assert len(landcover) == 1 and landcover[0]["kind"] == "forest"

    vf_data = {
        "elements": [
            {"type": "node", "id": 4001, "tags": {"natural": "tree", "height": "12"}, **_pt(30, 30)},
            {
                "type": "way",
                "id": 4002,
                "tags": {"natural": "tree_row"},
                "geometry": [_pt(-20, 40), _pt(20, 40)],
            },
            {"type": "node", "id": 4003, "tags": {"highway": "street_lamp"}, **_pt(10, -10)},
        ]
    }
    trees1, furn1 = parse_vegetation_and_furniture(vf_data, landcover, enu, flat, 150.0, 150.0)
    trees2, _ = parse_vegetation_and_furniture(vf_data, landcover, enu, flat, 150.0, 150.0)
    sources = {t["source"] for t in trees1}
    assert {"osm_node", "osm_row", "scatter"}.issubset(sources)
    assert trees1 == trees2  # strictly deterministic
    assert len(furn1) == 1 and furn1[0]["kind"] == "street_lamp"


# --- 6. Async Build Job Flow, 422 Oversized, and Honest Error (No Synthetic Fallback) ---


def test_async_build_job_flow_422_and_honest_overpass_error(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "REALWORLD_SCENES_DIR", tmp_path / "scenes")
    monkeypatch.setattr(cfg, "TILES_CACHE_DIR", tmp_path / "tiles")
    monkeypatch.setattr(cfg, "OVERPASS_CACHE_DIR", tmp_path / "overpass")

    south, west, north, east = 35.6585, 139.6992, 35.6605, 139.7018
    clat, clon = 0.5 * (south + north), 0.5 * (west + east)
    enu = LocalENU(clat, clon, 25.0)

    def _pt(x: float, y: float) -> Dict[str, float]:
        lat, lon, _ = enu.enu_to_geodetic(x, y, 0.0)
        return {"lat": lat, "lon": lon}

    terrarium_png = _encode_terrarium_png(np.full((256, 256), 25.0, dtype=np.float64))
    imagery_jpg = _make_jpeg_bytes((75, 110, 85))

    async def _mock_fetch_tile(layer, z, x, y, **kwargs):
        if layer == "terrain":
            return terrarium_png, "image/png", False
        return imagery_jpg, "image/jpeg", False

    sample_osm = {
        "elements": [
            {
                "type": "way",
                "id": 9001,
                "tags": {"building": "office", "height": "18"},
                "geometry": [_pt(10, -5), _pt(20, -5), _pt(20, 5), _pt(10, 5), _pt(10, -5)],
            },
            {
                "type": "way",
                "id": 9002,
                "tags": {"highway": "residential", "name": "Test Ave"},
                "geometry": [_pt(-30, 0), _pt(30, 0)],
            },
            {"type": "node", "id": 9003, "tags": {"natural": "tree"}, **_pt(-10, 12)},
        ]
    }

    async def _mock_overpass(query, **kwargs):
        return sample_osm, "live:overpass-api.de"

    monkeypatch.setattr("backend.gis.realworld.terrain.fetch_tile", _mock_fetch_tile)
    monkeypatch.setattr("backend.gis.realworld.imagery.fetch_tile", _mock_fetch_tile)
    monkeypatch.setattr("backend.gis.realworld.builder.query_overpass", _mock_overpass)

    with TestClient(app) as client:
        # Oversized bbox (> 25 km^2) -> 422
        r_big = client.post(
            "/api/environments/realworld/build",
            json={"south": 35.60, "west": 139.65, "north": 35.70, "east": 139.75, "name": "Too Big"},
        )
        assert r_big.status_code == 422

        # Valid build -> 202
        r_build = client.post(
            "/api/environments/realworld/build",
            json={
                "south": south,
                "west": west,
                "north": north,
                "east": east,
                "name": "Shibuya Mock",
                "terrain_cell_m": 4.0,
            },
        )
        assert r_build.status_code == 202
        job_id = r_build.json()["job_id"]

        # Poll job until done
        snap = {}
        for _ in range(60):
            rj = client.get(f"/api/environments/realworld/jobs/{job_id}")
            assert rj.status_code == 200
            snap = rj.json()
            if snap["status"] in ("done", "error"):
                break
            time.sleep(0.05)
        assert snap["status"] == "done", f"Job did not complete: {snap}"
        scene_id = snap["scene_id"]
        assert scene_id and scene_id.startswith("rw_")

        # GET /scenes must resolve BEFORE /{scene_id}
        r_scenes = client.get("/api/environments/realworld/scenes")
        assert r_scenes.status_code == 200
        scenes = r_scenes.json()
        assert any(s["id"] == scene_id for s in scenes)

        # GET /{scene_id}, terrain.f32, imagery.jpg
        r_scene = client.get(f"/api/environments/realworld/{scene_id}")
        assert r_scene.status_code == 200
        scene = r_scene.json()
        assert scene["stats"]["buildings"] == 1
        assert scene["stats"]["trees"] == 1
        assert scene["source_status"]["vector"] == "live:overpass-api.de"

        r_ter = client.get(f"/api/environments/realworld/{scene_id}/terrain.f32")
        assert r_ter.status_code == 200
        assert len(r_ter.content) == scene["terrain"]["rows"] * scene["terrain"]["cols"] * 4
        assert "max-age=86400" in r_ter.headers.get("cache-control", "")

        r_img = client.get(f"/api/environments/realworld/{scene_id}/imagery.jpg")
        assert r_img.status_code == 200
        assert r_img.headers.get("content-type", "").startswith("image/jpeg")

        # Activate real-world scene into PhysicsEngine via PUT /api/environments/active
        r_act = client.put("/api/environments/active", json={"real_world_scene_id": scene_id})
        assert r_act.status_code == 200
        assert r_act.json()["real_world_scene_id"] == scene_id
        assert app.state.physics_engine._rw_collision is not None

        # Restore default synthetic preset cleanly
        client.put("/api/environments/active", json={"preset_id": "urban_corridor"})

        # Honest error (NO synthetic fallback) when all Overpass mirrors fail
        async def _fail_overpass(query, **kwargs):
            raise RuntimeError("All Overpass mirrors failed after retries: HTTP 504")

        monkeypatch.setattr("backend.gis.realworld.builder.query_overpass", _fail_overpass)

        r_fail = client.post(
            "/api/environments/realworld/build",
            json={"south": south, "west": west, "north": north, "east": east, "name": "Offline Fail"},
        )
        assert r_fail.status_code == 202
        fail_job_id = r_fail.json()["job_id"]
        fail_snap = {}
        for _ in range(60):
            rj = client.get(f"/api/environments/realworld/jobs/{fail_job_id}")
            fail_snap = rj.json()
            if fail_snap["status"] in ("done", "error"):
                break
            time.sleep(0.05)
        assert fail_snap["status"] == "error"
        assert fail_snap["scene_id"] is None
        assert "Overpass" in (fail_snap["error"] or "")

        # Legacy /api/environments/fetch-geo must ALSO fail honestly (HTTP 502), never synthesize fake terrain
        r_fg = client.post(
            "/api/environments/fetch-geo",
            json={"south": south, "west": west, "north": north, "east": east, "location_name": "Offline Fail"},
        )
        assert r_fg.status_code == 502
        assert "no synthetic fallback" in r_fg.text.lower()


def test_overpass_mirror_rotation_all_fail_honest_error(tmp_path, monkeypatch):
    attempted: List[str] = []

    async def _always_504(self, url, *args, **kwargs):
        attempted.append(url)
        return httpx.Response(504, text="Gateway Timeout")

    async def _no_sleep(_sec):
        return None

    monkeypatch.setattr(httpx.AsyncClient, "post", _always_504)
    monkeypatch.setattr("backend.gis.realworld.vector.asyncio.sleep", _no_sleep)

    with pytest.raises(RuntimeError, match="All Overpass mirrors failed"):
        asyncio.run(query_overpass("[out:json];node(0,0,0.001,0.001);out;", cache_dir=tmp_path, retries_per_mirror=1))
    assert len(attempted) == 4  # rotated across all 4 mirrors


def test_osm_v06_hydration_and_html_rejection(tmp_path, monkeypatch):
    from backend.gis.realworld.vector import _hydrate_osm_v06_elements

    raw = {
        "elements": [
            {"type": "node", "id": 1, "lat": 35.6590, "lon": 139.7000},
            {"type": "node", "id": 2, "lat": 35.6590, "lon": 139.7002},
            {"type": "node", "id": 3, "lat": 35.6592, "lon": 139.7002},
            {"type": "node", "id": 4, "lat": 35.6592, "lon": 139.7000},
            {"type": "node", "id": 5, "lat": 35.6591, "lon": 139.7001, "tags": {"natural": "tree"}},
            {"type": "way", "id": 10, "nodes": [1, 2, 3, 4, 1], "tags": {"building": "commercial"}},
        ]
    }
    hyd = _hydrate_osm_v06_elements(raw)
    ways = [e for e in hyd["elements"] if e["type"] == "way"]
    trees = [e for e in hyd["elements"] if e["type"] == "node"]
    assert len(ways) == 1 and len(ways[0]["geometry"]) == 5
    assert len(trees) == 1 and trees[0]["tags"]["natural"] == "tree"

    async def _html_200(self, url, *args, **kwargs):
        return httpx.Response(200, headers={"content-type": "text/html"}, text="<html>Error</html>")

    async def _no_sleep(_sec):
        return None

    monkeypatch.setattr(httpx.AsyncClient, "post", _html_200)
    monkeypatch.setattr("backend.gis.realworld.vector.asyncio.sleep", _no_sleep)
    with pytest.raises(RuntimeError, match="HTML error payload"):
        asyncio.run(query_overpass("[out:json];node(0,0,0.001,0.001);out;", cache_dir=tmp_path, retries_per_mirror=1))


# --- 7. PhysicsEngine Collision, Water Buoyancy, LiDAR Accuracy & Performance ---


def test_physics_engine_realworld_collision_water_lidar_and_perf(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "REALWORLD_SCENES_DIR", tmp_path / "scenes")
    scene_id = "rw_phys_test"
    sdir = tmp_path / "scenes" / scene_id
    sdir.mkdir(parents=True, exist_ok=True)

    rows, cols = 41, 41
    width_m, height_m = 200.0, 200.0
    xs = np.linspace(-100.0, 100.0, cols, dtype=np.float32)
    ys = np.linspace(-100.0, 100.0, rows, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    # Gentle slope: z = 0.05 * x + 0.02 * y (row 0 = south, col 0 = west)
    heights = (0.05 * xx + 0.02 * yy).astype(np.float32)
    sampler = TerrainSampler(heights, (width_m, height_m))
    (sdir / "terrain.f32").write_bytes(sampler.to_f32_bytes())
    (sdir / "imagery.jpg").write_bytes(_make_jpeg_bytes())

    scene = {
        "version": 1,
        "id": scene_id,
        "name": "Physics Test RealWorld",
        "created_at": "2026-12-22T00:00:00Z",
        "bbox": {"south": 35.6585, "west": 139.6992, "north": 35.6603, "east": 139.7014},
        "origin": {"lat": 35.6594, "lon": 139.7003, "alt_m": 10.0},
        "size_m": [width_m, height_m],
        "terrain": {
            "cols": cols,
            "rows": rows,
            "cell_m": [sampler.dx, sampler.dy],
            "min_z": sampler.min_z,
            "max_z": sampler.max_z,
            "heights_url": f"/api/environments/realworld/{scene_id}/terrain.f32",
            "source": "aws_terrarium z15 + bicubic",
        },
        "imagery": {"url": f"/api/environments/realworld/{scene_id}/imagery.jpg", "width": 256, "height": 256, "zoom": 18, "source": "Esri World Imagery"},
        "buildings": [
            {
                "id": "w_wall",
                "osm": "way/1",
                "name": "East Tower",
                "kind": "office",
                "footprint": [[8.0, -6.0], [16.0, -6.0], [16.0, 6.0], [8.0, 6.0]],
                "holes": [],
                "base_z": 0.0,
                "min_height": 0.0,
                "height": 25.0,
                "levels": 7,
                "roof": {"shape": "flat", "height": 0.0, "angle": None, "direction": None, "colour": None, "material": None},
                "colour": "#cccccc",
                "material": "concrete",
                "parts": [],
            }
        ],
        "roads": [],
        "water": [
            {
                "id": "w_lake",
                "kind": "lake",
                "rings": [[[-35.0, -10.0], [-10.0, -10.0], [-10.0, 10.0], [-35.0, 10.0]]],
                "holes": [],
                "level_z": 6.0,
                "line": None,
                "width_m": None,
            }
        ],
        "landcover": [],
        "trees": [{"x": 0.0, "y": 14.0, "z": 0.28, "height": 12.0, "crown_r": 3.0, "species": "deciduous", "source": "osm_node"}],
        "furniture": [{"kind": "street_lamp", "x": 0.0, "y": -9.0, "z": -0.18, "height": 8.0}],
        "attribution": [],
        "stats": {"buildings": 1, "roads_km": 0.0, "trees": 1, "build_seconds": 0.1},
        "source_status": {"terrain": "cache", "imagery": "cache", "vector": "cache"},
    }
    (sdir / "scene.json").write_text(json.dumps(scene), encoding="utf-8")

    env = scene_to_environment_spec(scene)
    env = env.model_copy(
        update={
            "physics": env.physics.model_copy(update={"physics_hz": 100, "turbulence_intensity": 0.0, "wind_mps": [0.0, 0.0, 0.0]}),
        }
    )
    robot = get_default_robot()
    eng = PhysicsEngine(robot, env)

    # 1. Terrain height & normal match TerrainSampler
    assert eng._rw_collision is not None
    assert eng.terrain_height(20.0, 10.0) == pytest.approx(0.05 * 20.0 + 0.02 * 10.0, abs=0.02)
    nrm = eng.terrain_normal(0.0, 0.0)
    assert nrm[0] < 0.0 and nrm[1] < 0.0 and nrm[2] > 0.99

    # 2. LiDAR raycasting hits East Tower wall at x=8.0 from pos=(0, 0, 10) -> ~8.0 m
    eng.pos = np.array([0.0, 0.0, 10.0], dtype=np.float64)
    eng.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    eng._update_lidar()
    assert eng.lidar_ranges.shape[0] >= 16
    assert float(np.min(eng.lidar_ranges)) == pytest.approx(8.0, abs=0.25)

    # 3. Building prism collision triggers crash when impacting wall at >2.2 m/s
    eng.pos = np.array([7.9, 0.0, 10.0], dtype=np.float64)
    eng.vel = np.array([5.0, 0.0, 0.0], dtype=np.float64)
    eng.crashed = False
    eng.crash_reason = ""
    eng._resolve_contacts(1.0 / 100.0)
    assert eng.crashed is True
    assert "building_collision" in eng.crash_reason
    assert eng.pos[0] <= 8.0 - eng.body_radius + 1e-3

    # 4. Water polygon buoyancy & in_water detection
    auv = get_robot_by_id("bluerov2_heavy")
    assert auv is not None
    eng_w = PhysicsEngine(auv, env)
    eng_w.pos = np.array([-20.0, 0.0, 3.0], dtype=np.float64)
    eng_w.vel = np.zeros(3, dtype=np.float64)
    _, sd_w = eng_w.step([0.0] * eng_w.action_dim, dt=1.0 / 30.0)
    assert sd_w["in_water"] is True

    # Outside water polygon -> not in water
    eng_w.pos = np.array([0.0, 0.0, 3.0], dtype=np.float64)
    _, sd_dry = eng_w.step([0.0] * eng_w.action_dim, dt=1.0 / 30.0)
    assert sd_dry["in_water"] is False

    # 5. Performance check: 32-ray LiDAR + 100 Hz physics substepping >= 25 FPS
    eng.reset()
    n_frames = 30
    t0 = time.perf_counter()
    for _ in range(n_frames):
        eng.step([0.0] * eng.action_dim, dt=1.0 / 30.0)
    elapsed = time.perf_counter() - t0
    fps = n_frames / max(1e-6, elapsed)
    assert fps >= 25.0, f"Real-world physics+LiDAR too slow: {fps:.1f} FPS (< 25 FPS)"
