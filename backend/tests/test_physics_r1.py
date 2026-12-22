"""Milestone M1 / R1 verification tests: fixed constants, 6-DoF stability, OBB/Tree/Mesh collision, vectorized LiDAR, SensorSuite, and determinism."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import trimesh

from backend import config as cfg
from backend.catalog import get_default_robot, get_robot_by_id
from backend.gis.realworld.builder import scene_to_environment_spec
from backend.gis.realworld.terrain import TerrainSampler
from backend.physics import (
    DRYDEN_TAU_S,
    FIXED_CONTROL_DT,
    FIXED_CONTROL_HZ,
    FIXED_PHYSICS_HZ,
    FIXED_SUBSTEP_DT,
    G0,
    MAX_ANG_VEL_RADS,
    MAX_LIN_VEL_MPS,
    MIN_MOTOR_TAU_S,
    RHO_STD,
    SUBSTEPS_PER_CONTROL_STEP,
    MeshCollider,
    PhysicsEngine,
    resolve_env_asset_path,
    three_to_enu,
)
from backend.schemas.models import (
    BuildingSpec,
    CourseBuildRequest,
    DomainRandomizationConfig,
    EnvironmentSpec,
    HeadlessTrainRequest,
    IncidentSpec,
    JobStatusResponse,
    LoadPolicyRequest,
    Local1BExperimentRequest,
    ParallelCollectRequest,
    PhysicsParams,
    PolicyEvalRequest,
    RLConfig,
    SimStateSnapshot,
    TerrainData,
    TreeSpec,
)


def _flat_env(
    wind=(0.0, 0.0, 0.0),
    turbulence=0.0,
    buildings=None,
    trees=None,
    incidents=None,
    spawn=(0.0, 0.0, 6.0),
    world_asset_url=None,
) -> EnvironmentSpec:
    g = 33
    return EnvironmentSpec(
        id="r1_test_flat",
        name="R1 Test Flat",
        terrain=TerrainData(
            grid_size=g,
            size_m=120.0,
            min_height_m=0.0,
            max_height_m=0.0,
            heights=[0.0] * (g * g),
        ),
        physics=PhysicsParams(
            wind_mps=list(wind),
            turbulence_intensity=turbulence,
            ground_effect_enabled=False,
        ),
        buildings=buildings or [],
        trees=trees or [],
        incidents=incidents or [],
        spawn_position=list(spawn),
        waypoints=[list(spawn), [25.0, 0.0, spawn[2]]],
        world_asset_url=world_asset_url,
    )


def test_fixed_constants_and_default_step_dt():
    assert G0 == pytest.approx(9.80665, abs=1e-9)
    assert RHO_STD == pytest.approx(1.225, abs=1e-9)
    assert FIXED_CONTROL_HZ == 30
    assert FIXED_CONTROL_DT == pytest.approx(1.0 / 30.0, abs=1e-12)
    assert FIXED_PHYSICS_HZ == 240
    assert FIXED_SUBSTEP_DT == pytest.approx(1.0 / 240.0, abs=1e-12)
    assert SUBSTEPS_PER_CONTROL_STEP == 8
    assert DRYDEN_TAU_S == pytest.approx(1.8, abs=1e-9)
    assert MIN_MOTOR_TAU_S == pytest.approx(0.005, abs=1e-9)
    assert MAX_LIN_VEL_MPS == pytest.approx(80.0, abs=1e-9)
    assert MAX_ANG_VEL_RADS == pytest.approx(25.0, abs=1e-9)

    eng = PhysicsEngine(get_default_robot(), _flat_env())
    assert eng.obs_dim == 18 + eng.robot.sensors.lidar_rays
    obs, sd = eng.step([0.0, 0.0, 0.0, 0.0])  # default dt=None, fixed_step=True
    assert eng.t == pytest.approx(FIXED_CONTROL_DT, abs=1e-9)
    assert obs.shape == (eng.obs_dim,)
    assert sd["t"] == pytest.approx(FIXED_CONTROL_DT, abs=1e-4)


def test_hover_calibration_low_soc_sag_and_wind_shear():
    robot = get_default_robot()
    env = _flat_env()
    eng = PhysicsEngine(robot, env)
    z0 = eng.pos[2]
    for _ in range(90):
        _, sd = eng.step([0.0, 0.0, 0.0, 0.0])
        assert not sd["crashed"]
    assert abs(eng.pos[2] - z0) < 0.8

    # Low-SoC voltage sag caps peak RPM without breaking SoC=1.0 hover
    eng_hi = PhysicsEngine(robot, _flat_env())
    eng_lo = PhysicsEngine(robot, _flat_env())
    eng_lo.battery_soc = 0.05
    eng_lo.battery_voltage_v = robot.battery.cutoff_voltage_v

    for _ in range(24):
        eng_hi.step([1.0, 0.0, 0.0, 0.0])
        eng_lo.step([1.0, 0.0, 0.0, 0.0])

    sag_ratio_used = float(np.clip(eng_lo.battery_voltage_v / robot.battery.nominal_voltage_v, 0.65, 1.0))
    eng_hi.step([1.0, 0.0, 0.0, 0.0])
    eng_lo.step([1.0, 0.0, 0.0, 0.0])

    omega_max = robot.actuators[0].max_rpm * (2.0 * math.pi / 60.0)
    assert sag_ratio_used < 0.92
    assert np.max(eng_lo.motor_omegas) < np.max(eng_hi.motor_omegas) * 0.95
    assert np.max(eng_lo.motor_omegas) <= omega_max * sag_ratio_used + 1.0

    # Boundary-layer wind shear near terrain surface vs higher altitude
    eng_low_alt = PhysicsEngine(robot, _flat_env(wind=(10.0, 0.0, 0.0), spawn=(0.0, 0.0, 0.8)))
    eng_high_alt = PhysicsEngine(robot, _flat_env(wind=(10.0, 0.0, 0.0), spawn=(0.0, 0.0, 15.0)))
    _, sd_low = eng_low_alt.step([0.0, 0.0, 0.0, 0.0])
    _, sd_high = eng_high_alt.step([0.0, 0.0, 0.0, 0.0])
    assert sd_low["wind_mps"][0] < sd_high["wind_mps"][0]
    assert sd_high["wind_mps"][0] == pytest.approx(10.0, abs=0.05)


def test_rotor_flapping_drag_and_terrain_slope_resting_contact():
    # Rotor induced / blade-flapping drag opposes lateral airspeed even with Cd=0
    robot = get_default_robot().model_copy(update={"drag_coeffs": [0.0, 0.0, 0.0]})
    eng = PhysicsEngine(robot, _flat_env())
    eng.vel = np.array([8.0, 0.0, 0.0], dtype=np.float64)
    eng.step([0.0, 0.0, 0.0, 0.0])
    assert eng.vel[0] < 8.0

    # Sloped terrain resting-contact normal velocity zeroing + Coulomb friction
    g = 33
    xs = np.linspace(-60.0, 60.0, g)
    ys = np.linspace(-60.0, 60.0, g)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    heights = (0.12 * xx).ravel().tolist()  # ~6.8 deg slope
    slope_env = EnvironmentSpec(
        id="slope",
        name="Slope",
        terrain=TerrainData(
            grid_size=g,
            size_m=120.0,
            min_height_m=min(heights),
            max_height_m=max(heights),
            heights=heights,
        ),
        physics=PhysicsParams(wind_mps=[0.0, 0.0, 0.0], turbulence_intensity=0.0),
        spawn_position=[0.0, 0.0, 0.5],
        waypoints=[[0.0, 0.0, 0.5], [10.0, 0.0, 2.0]],
    )
    rover = get_robot_by_id("clearpath_husky_a200")
    assert rover is not None
    eng_r = PhysicsEngine(rover, slope_env)
    eng_r.vel = np.array([2.5, 0.0, -0.04], dtype=np.float64)
    for _ in range(30):
        _, sd = eng_r.step([0.0, 0.0])
        assert np.all(np.isfinite(eng_r.pos))
        assert np.all(np.isfinite(eng_r.vel))
    assert eng_r.grounded is True
    assert abs(eng_r.vel[2]) < 0.15
    assert eng_r.vel[0] < 1.5
    assert sd["contact_count"] >= 1
    assert sd["contact_impulse_n_s"] >= 0.0


def test_rotated_building_obb_collision_and_lidar():
    # Thin wall: 12 m along local X, 2 m along local Y, rotated +45 deg around Z
    # At center (10, 0), the +45 deg wall runs from ~(10 - 4.24, -4.24) to ~(10 + 4.24, +4.24).
    theta = math.pi / 4.0
    bldg = BuildingSpec(
        id="rot_wall",
        position=[10.0, 0.0, 0.0],
        size=[12.0, 2.0, 12.0],
        rotation_y=theta,
    )
    robot = get_default_robot()
    eng = PhysicsEngine(robot, _flat_env(buildings=[bldg], spawn=(0.0, 0.0, 5.0)))

    # Ray along +X from (0, 0, 5) hits the rotated wall face:
    # In local frame: origin = (-10*c, +10*s) = (-7.071, +7.071), dir = (c, -s) = (0.7071, -0.7071)
    # Hits y_l = +1.0 at t = (7.071 - 1.0) / 0.7071 = 10.0 - sqrt(2) = 8.5858 m!
    # (An unrotated AABB would have hit at x = 10 - 6 = 4.0 m!)
    eng.pos = np.array([0.0, 0.0, 5.0], dtype=np.float64)
    eng.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    eng._update_lidar()
    # Find ray pointing along +X
    dirs_w = (np.eye(3) @ eng._lidar_dirs_body.T).T
    fwd_idx = int(np.argmax(dirs_w[:, 0]))
    expected_t = 10.0 - math.sqrt(2.0)
    assert eng.lidar_ranges[fwd_idx] == pytest.approx(expected_t, abs=0.05)

    # Sphere impact against rotated wall face near (10 - 0.7071, +0.7071, 5) -> normal (-sin(45), cos(45), 0)
    rad = eng.body_radius
    n_expected = np.array([-math.sin(theta), math.cos(theta), 0.0], dtype=np.float64)
    eng.pos = np.array([10.0, 0.0, 5.0], dtype=np.float64) + n_expected * (1.0 + rad - 0.05)
    eng.vel = -5.0 * n_expected
    eng.contact_count = 0
    eng.contact_impulse_n_s = 0.0
    eng._resolve_contacts(1.0 / 240.0)
    assert eng.crashed is True
    assert "rot_wall" in eng.crash_reason
    assert eng.contact_count >= 1
    assert eng.contact_impulse_n_s > 0.0
    # Rebounded along outward OBB normal
    assert float(np.dot(eng.vel, n_expected)) > 0.5


def test_tree_pine_cone_and_deciduous_ellipsoid_alignment():
    # Pine tree: h=10, r=3.0 -> cone z in [2.294, 10.094], radius(z) = 3 * (1 - (z - 2.294) / 7.8)
    pine = TreeSpec(id="pine_1", position=[10.0, 0.0, 0.0], height_m=10.0, radius_m=3.0, trunk_radius_m=0.3, kind="pine")
    # Deciduous tree: h=10, r=3.0 -> ellipsoid center z = 4.8 + 1.74 = 6.54, semi-axes (3.0, 3.0, 2.76)
    dec = TreeSpec(id="oak_1", position=[-10.0, 0.0, 0.0], height_m=10.0, radius_m=3.0, trunk_radius_m=0.3, kind="deciduous")
    robot = get_default_robot()
    eng = PhysicsEngine(robot, _flat_env(trees=[pine, dec], spawn=(0.0, 0.0, 5.0)))

    dirs_w = eng._lidar_dirs_body
    fwd_idx = int(np.argmax(dirs_w[:, 0]))
    back_idx = int(np.argmin(dirs_w[:, 0]))

    # Near pine apex z = 9.0: cone radius = 3.0 * (1 - (9.0 - 2.294) / 7.8) = 0.4208 m
    eng.pos = np.array([0.0, 0.0, 9.0], dtype=np.float64)
    eng.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    eng._update_lidar()
    r_at_9 = 3.0 * (1.0 - (9.0 - 2.294) / 7.8)
    assert eng.lidar_ranges[fwd_idx] == pytest.approx(10.0 - r_at_9, abs=0.05)

    # Near pine base z = 3.5: cone radius = 3.0 * (1 - (3.5 - 2.294) / 7.8) = 2.536 m
    eng.pos = np.array([0.0, 0.0, 3.5], dtype=np.float64)
    eng._update_lidar()
    r_at_3_5 = 3.0 * (1.0 - (3.5 - 2.294) / 7.8)
    assert eng.lidar_ranges[fwd_idx] == pytest.approx(10.0 - r_at_3_5, abs=0.05)

    # Deciduous ellipsoid at z = 6.54 (equator, full radius 3.0 m -> hits at 10 - 3.0 = 7.0 m)
    eng.pos = np.array([0.0, 0.0, 6.54], dtype=np.float64)
    eng._update_lidar()
    assert eng.lidar_ranges[back_idx] == pytest.approx(7.0, abs=0.05)

    # Deciduous ellipsoid collision pushes sphere outside ellipsoid surface
    rad = eng.body_radius
    eng.pos = np.array([-10.0 + 2.8, 0.0, 6.54], dtype=np.float64)
    eng.vel = np.array([-4.0, 0.0, 0.0], dtype=np.float64)
    eng._resolve_contacts(1.0 / 240.0)
    assert eng.crashed is True
    assert eng.pos[0] >= -10.0 + 3.0 + rad - 0.02

    # Tiny clamped tree (h < 2.0, r < 0.8) still matches WorldBuilder3D.ts clamps (h=2.0, r=0.8)
    tiny_dec = TreeSpec(id="tiny_oak", position=[5.0, 0.0, 0.0], height_m=0.5, radius_m=0.1, trunk_radius_m=0.02, kind="oak")
    eng_tiny = PhysicsEngine(robot, _flat_env(trees=[tiny_dec], spawn=(0.0, 0.0, 1.5)))
    # Center z = 0.48*2.0 + 0.58*0.8 = 1.424 m, rx = 0.8 m
    eng_tiny.pos = np.array([0.0, 0.0, 1.424], dtype=np.float64)
    eng_tiny._update_lidar()
    assert eng_tiny.lidar_ranges[fwd_idx] == pytest.approx(5.0 - 0.8, abs=0.05)


def test_mesh_collider_formats_security_and_alignment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("backend.physics.collision_mesh.ENV_ASSETS_DIR", tmp_path)

    # Verify Three.js Y-up <-> ENU coordinate inverse
    enu_pt = np.array([4.0, -7.0, 3.5])
    three_pt = np.array([enu_pt[0], enu_pt[2], -enu_pt[1]])  # enuToThree
    assert np.allclose(three_to_enu(three_pt), enu_pt)

    # Path traversal & bad extension rejected
    with pytest.raises(ValueError):
        resolve_env_asset_path("/api/assets/environments/../secret.glb", assets_dir=tmp_path)
    with pytest.raises(ValueError):
        resolve_env_asset_path("/api/assets/environments/scene.fbx", assets_dir=tmp_path)

    # Create a trimesh Scene with a translated 2x2x2 box in Three.js Y-up coordinates at [8, 5, -3]
    # In ENU this box is centered at [8, 3, 5], spanning X:[7,9], Y:[2,4], Z:[4,6]
    scene = trimesh.Scene()
    box = trimesh.creation.box(extents=[2.0, 2.0, 2.0])
    tf = np.eye(4)
    tf[:3, 3] = [8.0, 5.0, -3.0]
    scene.add_geometry(box, transform=tf)

    glb_path = tmp_path / "world_box.glb"
    glb_path.write_bytes(scene.export(file_type="glb"))
    obj_path = tmp_path / "world_box.obj"
    obj_path.write_text(scene.to_mesh().export(file_type="obj"), encoding="utf-8")
    stl_path = tmp_path / "world_box.stl"
    stl_path.write_bytes(scene.to_mesh().export(file_type="stl"))

    for fname in ("world_box.glb", "world_box.obj", "world_box.stl"):
        mc = MeshCollider.from_asset_url(f"/api/assets/environments/{fname}", assets_dir=tmp_path)
        assert mc.triangle_count >= 12
        hit_r = mc.cast_rays(np.array([0.0, 3.0, 5.0]), np.array([[1.0, 0.0, 0.0]]), 25.0)
        assert hit_r[0] == pytest.approx(7.0, abs=0.05)

    # PhysicsEngine integration with world_asset_url
    env = _flat_env(world_asset_url="/api/assets/environments/world_box.glb", spawn=(0.0, 3.0, 5.0))
    eng = PhysicsEngine(get_default_robot(), env)
    assert eng._mesh_collider is not None
    dirs_w = eng._lidar_dirs_body
    fwd_idx = int(np.argmax(dirs_w[:, 0]))
    assert eng.lidar_ranges[fwd_idx] == pytest.approx(7.0, abs=0.05)

    # Sphere contact against mesh box at x=6.85
    eng.pos = np.array([6.85, 3.0, 5.0], dtype=np.float64)
    eng.vel = np.array([4.0, 0.0, 0.0], dtype=np.float64)
    eng._resolve_contacts(1.0 / 240.0)
    assert eng.crashed is True
    assert "mesh_collision" in eng.crash_reason
    assert eng.pos[0] <= 7.0 - eng.body_radius + 0.02


def test_realworld_plus_synthetic_overlay_additive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cfg, "REALWORLD_SCENES_DIR", tmp_path / "scenes")
    scene_id = "rw_overlay_test"
    sdir = tmp_path / "scenes" / scene_id
    sdir.mkdir(parents=True, exist_ok=True)
    sampler = TerrainSampler(np.zeros((21, 21), dtype=np.float32), (100.0, 100.0))
    (sdir / "terrain.f32").write_bytes(sampler.to_f32_bytes())
    scene = {
        "version": 1,
        "id": scene_id,
        "name": "Overlay Test",
        "created_at": "2026-12-22T00:00:00Z",
        "bbox": {"south": 35.65, "west": 139.70, "north": 35.651, "east": 139.701},
        "origin": {"lat": 35.6505, "lon": 139.7005, "alt_m": 0.0},
        "size_m": [100.0, 100.0],
        "terrain": {"cols": 21, "rows": 21, "cell_m": [5.0, 5.0], "min_z": 0.0, "max_z": 0.0},
        "imagery": {"url": "", "width": 64, "height": 64, "zoom": 18},
        "buildings": [
            {
                "id": "rw_east",
                "footprint": [[12.0, -4.0], [18.0, -4.0], [18.0, 4.0], [12.0, 4.0]],
                "holes": [],
                "base_z": 0.0,
                "min_height": 0.0,
                "height": 20.0,
                "roof": {"shape": "flat", "height": 0.0},
            }
        ],
        "water": [],
        "trees": [],
        "furniture": [],
    }
    (sdir / "scene.json").write_text(json.dumps(scene), encoding="utf-8")

    # Add synthetic overlay building on -X side
    overlay_bldg = BuildingSpec(id="overlay_west", position=[-6.0, 0.0, 0.0], size=[2.0, 8.0, 20.0])
    env = scene_to_environment_spec(scene).model_copy(update={"buildings": [overlay_bldg]})
    eng = PhysicsEngine(get_default_robot(), env)
    eng.pos = np.array([0.0, 0.0, 8.0], dtype=np.float64)
    eng.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    eng._update_lidar()

    dirs_w = eng._lidar_dirs_body
    fwd_idx = int(np.argmax(dirs_w[:, 0]))
    back_idx = int(np.argmin(dirs_w[:, 0]))
    assert eng.lidar_ranges[fwd_idx] == pytest.approx(12.0, abs=0.1)
    assert eng.lidar_ranges[back_idx] == pytest.approx(5.0, abs=0.1)

    # Colliding with overlay building in a real-world scene still resolves
    eng.pos = np.array([-4.9, 0.0, 8.0], dtype=np.float64)
    eng.vel = np.array([-4.0, 0.0, 0.0], dtype=np.float64)
    eng._resolve_contacts(1.0 / 240.0)
    assert eng.crashed is True
    assert "overlay_west" in eng.crash_reason


def test_vectorized_terrain_lidar_bisection_accuracy():
    g = 65
    xs = np.linspace(-60.0, 60.0, g)
    ys = np.linspace(-60.0, 60.0, g)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    # Smooth hill z = 0.25 * x + 2.0 (at x=0, z=2.0; rising toward +X)
    heights = (0.25 * xx + 2.0).ravel().tolist()
    env = EnvironmentSpec(
        id="hill",
        name="Hill",
        terrain=TerrainData(grid_size=g, size_m=120.0, min_height_m=min(heights), max_height_m=max(heights), heights=heights),
        spawn_position=[0.0, 0.0, 5.0],
        waypoints=[[0.0, 0.0, 5.0]],
    )
    eng = PhysicsEngine(get_default_robot(), env)
    eng.pos = np.array([0.0, 0.0, 5.0], dtype=np.float64)
    eng.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    eng._update_lidar()

    # Exact ray intersection with plane z = 0.25 * x + 2.0 from (0, 0, 5.0):
    # For each ray d = (dx, dy, dz): 5.0 + t*dz = 0.25*(t*dx) + 2.0 => t = 3.0 / (0.25*dx - dz)
    for i, d in enumerate(eng._lidar_dirs_body):
        denom = 0.25 * d[0] - d[2]
        if denom > 3.0 / eng._lidar_max_range():
            t_exact = 3.0 / denom
            if 0.05 < t_exact < eng._lidar_max_range():
                assert eng.lidar_ranges[i] == pytest.approx(t_exact, abs=0.14)


def test_onboard_sensors_imu_baro_gps_flow_lidar_vision():
    robot = get_default_robot()
    bldg = BuildingSpec(id="b_front", position=[10.0, 0.0, 0.0], size=[2.0, 12.0, 12.0])
    env = _flat_env(buildings=[bldg], spawn=(0.0, 0.0, 4.0))
    eng = PhysicsEngine(robot, env)

    _, sd = eng.step([0.0, 0.0, 0.0, 0.0])
    s = eng.get_sensor_dict()
    assert sd["sensors"] == s
    snap = SimStateSnapshot(**sd)
    assert snap.sensors["gps_valid"] is True
    assert snap.sensors["optical_flow_valid"] is True
    assert snap.sensors["camera_frame"] is None
    assert eng.sensors.camera_frame is None
    assert abs(s["accel_mps2"][2] - G0) < 1.0
    assert abs(s["baro_alt_m"] - eng.pos[2]) < 1.0
    assert len(s["lidar_ranges_m"]) == robot.sensors.lidar_rays

    # Optical flow scales body velocity by AGL when < 15 m, and disables when >= 15 m
    eng.vel = np.array([3.0, 0.0, 0.0], dtype=np.float64)
    eng.pos = np.array([0.0, 0.0, 3.0], dtype=np.float64)
    eng._update_sensors(render_vision=False)
    assert eng.get_sensor_dict()["optical_flow_mps"][0] == pytest.approx(1.0, abs=0.15)

    eng.pos = np.array([0.0, 0.0, 18.0], dtype=np.float64)
    eng._update_sensors(render_vision=False)
    assert eng.get_sensor_dict()["optical_flow_valid"] is False

    # GPS jamming triggers drift and gps_valid=False
    eng.trigger_incident(incident_type="gps_jamming")
    _, sd_jam = eng.step([0.0, 0.0, 0.0, 0.0])
    assert sd_jam["gps_jammed"] is True
    assert sd_jam["sensors"]["gps_valid"] is False


def test_long_horizon_2000_step_stability():
    robot = get_default_robot()
    bldg = BuildingSpec(id="pillar", position=[12.0, 0.0, 0.0], size=[3.0, 3.0, 15.0])
    inc_gust = IncidentSpec(id="g1", name="Gust", type="wind_gust", trigger_mode="random_interval", trigger_value=3.0, duration_s=2.0)
    inc_bird = IncidentSpec(id="b1", name="Bird", type="bird_strike", trigger_mode="random_interval", trigger_value=4.0, duration_s=2.5)
    env = _flat_env(wind=(4.0, -2.0, 0.0), turbulence=0.6, buildings=[bldg], incidents=[inc_gust, inc_bird])
    eng = PhysicsEngine(robot, env)
    eng.trigger_incident(incident_type="motor_failure")

    for step_idx in range(2100):
        act = [0.15 * math.sin(step_idx * 0.05), 0.3 * math.cos(step_idx * 0.07), -0.2, 0.25]
        obs, sd = eng.step(act)
        assert np.all(np.isfinite(obs))
        assert np.all(np.isfinite(eng.pos))
        assert np.all(np.isfinite(eng.vel))
        assert np.all(np.isfinite(eng.quat))
        assert np.all(np.isfinite(eng.omega))
        assert np.all(np.isfinite(eng.motor_omegas))
        assert abs(float(np.linalg.norm(eng.quat)) - 1.0) < 1e-6
        assert float(np.linalg.norm(eng.vel, ord=np.inf)) <= MAX_LIN_VEL_MPS + 1e-6
        assert float(np.linalg.norm(eng.omega, ord=np.inf)) <= MAX_ANG_VEL_RADS + 1e-6
        assert len(sd["sensors"]["lidar_ranges_m"]) == robot.sensors.lidar_rays


def test_fixed_seed_determinism_across_resets():
    robot = get_default_robot()
    inc_rand = IncidentSpec(id="r1", name="RandGust", type="wind_gust", trigger_mode="random_interval", trigger_value=2.0, duration_s=1.5)
    env = _flat_env(wind=(3.0, -1.5, 0.2), turbulence=0.35, incidents=[inc_rand])
    eng = PhysicsEngine(robot, env)

    def _rollout(seed: int):
        obs0 = eng.reset(seed=seed)
        traj_obs = [obs0.copy()]
        traj_sd = []
        for k in range(50):
            act = [0.1 * math.sin(k * 0.2), 0.2 * math.cos(k * 0.1), -0.1, 0.05]
            obs, sd = eng.step(act)
            traj_obs.append(obs.copy())
            traj_sd.append(sd)
        return traj_obs, traj_sd

    obs_a, sd_a = _rollout(777)
    obs_b, sd_b = _rollout(777)

    for oa, ob in zip(obs_a, obs_b):
        assert np.array_equal(oa, ob)
    for sa, sb in zip(sd_a, sd_b):
        assert sa == sb


def test_m1_shared_schemas_backward_compat_and_defaults():
    cfg_dr = DomainRandomizationConfig()
    assert cfg_dr.enabled is False and cfg_dr.extra_obstacles == 0

    rl = RLConfig(unknown_future_field="ignored")
    assert rl.task == "obstacle_avoidance"
    assert rl.num_envs == 4
    assert rl.headless is False
    assert rl.render_vision is False

    snap = SimStateSnapshot(unknown_field=123)
    assert snap.sensors == {}
    assert snap.contact_count == 0
    assert snap.contact_impulse_n_s == 0.0

    # Verify all new request/response models instantiate with defaults and ignore extras
    assert CourseBuildRequest(extra_x=1).course_type == "pillars"
    assert ParallelCollectRequest(extra_x=1).num_envs == 4
    assert HeadlessTrainRequest(extra_x=1).total_steps == 8192
    assert PolicyEvalRequest(extra_x=1).num_episodes == 5
    assert LoadPolicyRequest(artifact_path="/tmp/p.pt", extra_x=1).start_eval_preview is True
    assert Local1BExperimentRequest(extra_x=1).model_id is None
    assert Local1BExperimentRequest(extra_x=1).selection_mode == "auto"
    assert JobStatusResponse(job_id="j1", kind="train", status="queued", progress_pct=0.0, message="ok").status == "queued"
