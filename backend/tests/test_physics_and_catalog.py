"""Comprehensive tests for DroneLab physics engine, catalog, CAD/manual importers, GIS, and core API."""

from __future__ import annotations

import io
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from backend.catalog import (
    export_urdf,
    get_default_robot,
    get_robot_by_id,
    import_robot_file,
    list_robots,
    parse_manual_bytes,
    search_robots,
)
from backend.config import get_env_api_key, get_env_key_status
from backend.gis import get_default_environment, get_preset_by_id, list_presets
from backend.gis.world_fetcher import _deterministic_fallback_terrain, decode_terrarium_png
from backend.main import app
from backend.physics.control_mixer import compute_allocation_matrix, compute_derived_metrics
from backend.physics.engine import PhysicsEngine
from backend.schemas.models import BuildingSpec, EnvironmentSpec, GeoBBox, PhysicsParams, RobotSpec, TerrainData


def _flat_env(wind=(0.0, 0.0, 0.0), water_enabled=False, water_level=0.0, buildings=None) -> EnvironmentSpec:
    g = 33
    return EnvironmentSpec(
        id="test_flat",
        name="Test Flat Arena",
        terrain=TerrainData(grid_size=g, size_m=120.0, min_height_m=0.0, max_height_m=0.0, heights=[0.0] * (g * g)),
        physics=PhysicsParams(
            wind_mps=list(wind),
            turbulence_intensity=0.0,
            water_enabled=water_enabled,
            water_level_m=water_level,
            ground_effect_enabled=False,
        ),
        buildings=buildings or [],
        spawn_position=[0.0, 0.0, 6.0],
        waypoints=[[0.0, 0.0, 6.0], [20.0, 0.0, 6.0]],
        incidents=[],
    )


# --- Physics Tests ---

def test_quadrotor_hover_stability():
    robot = get_default_robot()
    env = _flat_env()
    eng = PhysicsEngine(robot, env)
    z0 = eng.pos[2]
    for _ in range(90):  # 3 seconds
        obs, sd = eng.step([0.0, 0.0, 0.0, 0.0], dt=1.0 / 30.0)
        assert np.all(np.isfinite(obs))
        assert not sd["crashed"]
    assert abs(eng.pos[2] - z0) < 1.2, f"Expected hover near {z0}, got {eng.pos[2]}"


def test_com_offset_creates_torque():
    robot = get_default_robot().model_copy(update={"com_offset_m": [0.06, 0.0, 0.0]})
    env = _flat_env()
    eng = PhysicsEngine(robot, env)
    # Direct equal motor thrust with shifted CoM must induce non-zero pitch angular velocity
    robot_direct = robot.model_copy(update={"control_mode": "direct_motor"})
    eng.set_robot(robot_direct)
    for _ in range(15):
        eng.step([0.3, 0.3, 0.3, 0.3], dt=1.0 / 30.0)
    assert abs(eng.omega[1]) > 0.05 or abs(eng.vel[0]) > 0.05


def test_wind_drift_moves_drone():
    robot = get_default_robot()
    env_calm = _flat_env(wind=(0.0, 0.0, 0.0))
    env_wind = _flat_env(wind=(10.0, 0.0, 0.0))
    eng_calm = PhysicsEngine(robot, env_calm)
    eng_wind = PhysicsEngine(robot, env_wind)
    for _ in range(60):
        eng_calm.step([0.0, 0.0, 0.0, 0.0], dt=1.0 / 30.0)
        eng_wind.step([0.0, 0.0, 0.0, 0.0], dt=1.0 / 30.0)
    assert eng_wind.pos[0] > eng_calm.pos[0] + 0.5


def test_water_buoyancy_and_auv():
    auv = get_robot_by_id("bluerov2_heavy")
    assert auv is not None
    env = _flat_env(water_enabled=True, water_level=10.0)
    env = env.model_copy(update={"spawn_position": [0.0, 0.0, 6.0]})
    eng = PhysicsEngine(auv, env)
    assert eng.pos[2] < 10.0
    for _ in range(45):
        _, sd = eng.step([0.4, 0.0, 0.0, 0.0, 0.0, 0.0], dt=1.0 / 30.0)
    assert sd["in_water"] is True
    assert eng.pos[0] > 0.1


def test_ground_friction_slows_rover():
    rover = get_robot_by_id("clearpath_husky_a200")
    assert rover is not None
    env = _flat_env()
    eng = PhysicsEngine(rover, env)
    eng.vel = np.array([4.0, 0.0, 0.0], dtype=np.float64)
    for _ in range(25):
        eng.step([0.0, 0.0], dt=1.0 / 30.0)
    assert eng.vel[0] < 2.0


def test_all_seven_incidents_and_effects():
    robot = get_default_robot()
    env = _flat_env()
    eng = PhysicsEngine(robot, env)

    for itype in (
        "dropped_object",
        "bird_strike",
        "projectile_bullet",
        "wind_gust",
        "moving_obstacle",
        "motor_failure",
        "gps_jamming",
    ):
        evt = eng.trigger_incident(incident_type=itype)
        assert evt is not None and evt["type"] == itype

    for _ in range(15):
        _, sd = eng.step([0.0, 0.0, 0.0, 0.0], dt=1.0 / 30.0)

    assert sd["gps_jammed"] is True
    assert len(sd["failed_motors"]) >= 1
    failed_idx = sd["failed_motors"][0]
    assert sd["actuator_outputs"][failed_idx] == 0.0


def test_lidar_detects_building():
    robot = get_default_robot()
    bldg = BuildingSpec(id="wall", position=[6.0, 0.0, 0.0], size=[2.0, 20.0, 20.0])
    env = _flat_env(buildings=[bldg])
    eng = PhysicsEngine(robot, env)
    _, sd = eng.step([0.0, 0.0, 0.0, 0.0], dt=1.0 / 30.0)
    assert 16 <= len(sd["lidar_ranges"]) <= 64
    assert sd["min_lidar_m"] < 7.0


def test_allocation_matrix_and_derived_metrics():
    quad = get_default_robot()
    B_q, rank_q = compute_allocation_matrix(quad)
    assert B_q.shape == (6, 4)
    assert rank_q == 4

    auv = get_robot_by_id("bluerov2_heavy")
    assert auv is not None
    B_a, rank_a = compute_allocation_matrix(auv)
    assert B_a.shape == (6, 8)
    assert rank_a == 6
    dm = compute_derived_metrics(quad)
    assert dm.hover_twr > 1.5
    assert dm.est_endurance_min > 5.0


# --- Catalog Tests ---

def test_catalog_count_and_search():
    catalog = list_robots()
    assert len(catalog) >= 25
    ids = {r.id for r in catalog}
    assert len(ids) == len(catalog)
    categories = {r.category for r in catalog}
    assert {"quadrotor_x", "hexarotor", "octorotor", "fixed_wing", "vtol_tiltrotor", "ugv_rover", "quadruped", "humanoid", "auv_underwater"}.issubset(categories)
    assert any(r.id == "unitree_go2" for r in search_robots("go2"))
    assert any(r.id == "holybro_x500_v2" for r in search_robots("px4"))


# --- CAD Importer & Exporter Tests ---

def test_urdf_export_and_reimport_roundtrip():
    robot = get_default_robot()
    xml_str = export_urdf(robot)
    assert "<robot" in xml_str and "base_link" in xml_str
    res = import_robot_file("roundtrip.urdf", xml_str.encode("utf-8"))
    parsed = RobotSpec(**res["robot"])
    assert abs(parsed.mass_kg - (robot.mass_kg + robot.payload_kg)) < 0.2
    assert len(parsed.actuators) == 4


def test_sdf_mjcf_stl_obj_step_usd_param_import():
    sdf = b'<sdf version="1.6"><model name="test_sdf_quad"><link name="base"><inertial><mass>2.4</mass><inertia><ixx>0.04</ixx><iyy>0.04</iyy><izz>0.08</izz></inertia></inertial></link><joint name="rotor_0" type="revolute"><pose>0.2 0.2 0 0 0 0</pose><axis><xyz>0 0 1</xyz></axis></joint></model></sdf>'
    r_sdf = import_robot_file("quad.sdf", sdf)
    assert r_sdf["robot"]["mass_kg"] == pytest.approx(2.4, abs=0.01)

    mjcf = b'<mujoco model="test_mjcf"><worldbody><body name="b"><inertial pos="0 0 0" mass="3.1" diaginertia="0.05 0.05 0.09"/></body></worldbody><actuator><motor name="m1"/></actuator></mujoco>'
    r_mjcf = import_robot_file("bot.xml", mjcf)
    assert r_mjcf["robot"]["mass_kg"] == pytest.approx(3.1, abs=0.01)

    # Real STL via trimesh
    box = trimesh.creation.box(extents=[0.4, 0.4, 0.15])
    stl_bytes = box.export(file_type="stl")
    r_stl = import_robot_file("frame.stl", stl_bytes)
    assert r_stl["robot"]["model_asset_url"].startswith("/api/assets/robots/")
    assert r_stl["robot"]["mass_kg"] > 0.1

    # Real OBJ
    obj_bytes = box.export(file_type="obj").encode("utf-8")
    r_obj = import_robot_file("frame.obj", obj_bytes)
    assert r_obj["robot"]["dimensions_m"][0] == pytest.approx(0.4, abs=0.05)

    # STEP header/points
    step = b"ISO-10303-21;\nDATA;\n#1=SI_UNIT(.MILLI.,.METRE.);\n#2=CARTESIAN_POINT('',(0.0,0.0,0.0));\n#3=CARTESIAN_POINT('',(500.0,500.0,200.0));\nEND-ISO-10303-21;"
    r_step = import_robot_file("drone.step", step)
    assert r_step["robot"]["dimensions_m"][0] == pytest.approx(0.5, abs=0.02)

    # USD ASCII
    usda = b'#usda 1.0\ndef Xform "CustomDrone" {\n  float physics:mass = 2.75\n}\n'
    r_usd = import_robot_file("drone.usda", usda)
    assert r_usd["robot"]["mass_kg"] == pytest.approx(2.75, abs=0.01)

    # PX4 .param
    param = b"1\t1\tBAT1_N_CELLS\t6\t6\n1\t1\tBAT1_CAPACITY\t8000\t6\n"
    r_param = import_robot_file("px4.param", param)
    assert r_param["robot"]["battery"]["cells_s"] == 6
    assert r_param["robot"]["battery"]["capacity_mah"] == 8000.0


def test_manual_parser_extracts_specs_and_citations():
    spec_text = (
        "DroneLab X1 Technical Specification\n"
        "Takeoff Weight: 2.35 kg\n"
        "Diagonal Wheelbase: 550 mm\n"
        "Battery: 6S LiPo 6000 mAh\n"
        "Motor: 750 KV brushless\n"
        "Max Thrust: 58 N\n"
        "Flight Time: 34 min\n"
        "Dimensions: 550 x 550 x 240 mm\n"
    ).encode("utf-8")
    parsed = parse_manual_bytes("manual.txt", spec_text)
    patch = parsed["extracted_patch"]
    assert patch["mass_kg"] == pytest.approx(2.35, abs=0.01)
    assert patch["wheelbase_m"] == pytest.approx(0.55, abs=0.01)
    assert patch["battery"]["cells_s"] == 6
    assert patch["battery"]["capacity_mah"] == 6000.0
    assert patch["kv_rpm_per_v"] == 750.0
    assert patch["est_endurance_min"] == 34.0
    assert len(parsed["citations"]) >= 6


# --- GIS Tests ---

def test_gis_presets_and_terrarium_decoder():
    presets = list_presets()
    assert len(presets) >= 6
    for p in presets:
        assert len(p.terrain.heights) == p.terrain.grid_size * p.terrain.grid_size
    assert get_preset_by_id("urban_corridor") is not None

    # Test exact AWS Terrarium elevation formula: (R*256 + G + B/256) - 32768
    # Encode target elevation = 123.5 m -> raw = 32891.5 -> R=128, G=123, B=128
    img = Image.new("RGB", (4, 4), (128, 123, 128))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    decoded = decode_terrarium_png(buf.getvalue())
    assert decoded.shape == (4, 4)
    assert decoded[0, 0] == pytest.approx(123.5, abs=0.01)

    bbox = GeoBBox(south=46.5, west=7.9, north=46.52, east=7.92, center_lat=46.51, center_lon=7.91, zoom=14)
    arr, bldgs, trees, _ = _deterministic_fallback_terrain(bbox, grid_size=65, size_m=240.0)
    assert arr.shape == (65, 65)
    assert len(bldgs) > 0 and len(trees) > 0


# --- FastAPI Routes & WebSocket Smoke Tests ---

def test_api_routes_and_no_secret_leak():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        text = r.text
        for prov in ("nvidia", "openrouter", "anthropic", "gemini", "openai", "deepseek", "qwen"):
            raw = get_env_api_key(prov)
            if raw and len(raw) >= 8:
                assert raw not in text, f"Raw {prov} API key leaked in /api/health!"
        assert get_env_key_status()["nvidia"]["configured"] == bool(get_env_api_key("nvidia"))

        cat = client.get("/api/robots/catalog")
        assert cat.status_code == 200 and cat.json()["count"] >= 25

        pre = client.get("/api/environments/presets")
        assert pre.status_code == 200 and pre.json()["count"] >= 6

        urdf_resp = client.get("/api/robots/export-urdf")
        assert urdf_resp.status_code == 200 and "<robot" in urdf_resp.text

        trig = client.post("/api/environments/incidents/trigger", json={"incident_type": "bird_strike"})
        assert trig.status_code == 200 and trig.json()["triggered"] is True

        # Switch active robot by catalog ID
        sw = client.put("/api/robots/active", json={"robot_id": "unitree_go2"})
        assert sw.status_code == 200 and sw.json()["id"] == "unitree_go2"
        client.put("/api/robots/active", json={"robot_id": "holybro_x500_v2"})


def test_websocket_sim_stream_and_manual_override():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/sim") as ws:
            first = ws.receive_json()
            assert first["type"] == "sim_frame"
            ws.send_json(
                {
                    "type": "manual_control",
                    "active": True,
                    "sticky": True,
                    "throttle": 0.2,
                    "pitch": 0.3,
                    "roll": 0.0,
                    "yaw": 0.0,
                }
            )
            found_override = False
            for _ in range(15):
                frame = ws.receive_json()
                if frame.get("type") == "sim_frame" and frame.get("control_source") == "human_override":
                    found_override = True
                    break
            assert found_override is True
            ws.send_json({"type": "manual_control", "active": False, "sticky": False, "throttle": 0, "pitch": 0, "roll": 0, "yaw": 0})
