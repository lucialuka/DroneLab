"""Fleet integration, hydrostatics, real terrain and rotor alignment regressions."""
import asyncio
from pathlib import Path

import numpy as np
import pytest
import trimesh

from backend import config
from backend.catalog.robot_catalog import list_robots
from backend.gis.ocean import apply_ocean_season, ocean_conditions
from backend.gis.presets import get_preset_by_id
from backend.gis.realworld import builder
from backend.physics.engine import PhysicsEngine
from backend.physics.marine import MarineCraft


@pytest.fixture(scope="module")
def robots():
    return {r.id: r for r in list_robots()}


@pytest.mark.parametrize("rid", ["ctu_mrs_robofly", "tdrones_m690b", "px4_vision", "skydio_x2"])
def test_shipped_rotor_axes_intersect_metric_airframe(robots, rid):
    model = Path(__file__).parents[2] / "frontend/public/models/drones" / (rid + ".glb")
    scene = trimesh.load(model, force="scene")
    # The checked-in assets are pre-oriented in Three.js space (X, Z, -Y).
    vertices = np.vstack([mesh.vertices for mesh in scene.geometry.values()])
    robot = robots[rid]
    assert robot.structure_profile["rotor_plane_mounts"]
    assert len(robot.actuators) == 4
    for rotor in robot.actuators:
        x, y, z = rotor.position
        axis_distance = np.linalg.norm(vertices[:, [0, 2]] - [x, -y], axis=1)
        axial = vertices[axis_distance < .009, 1] - z
        # The M690B ships its motor separately from the mounting plate.
        assert len(axial) and np.min(abs(axial)) < (.075 if rid == "tdrones_m690b" else .013)
        assert rotor.axis == [0., 0., 1.]
    if rid == "skydio_x2":
        assert robot.structure_profile["underslung_rotors"] == [r.id for r in robot.actuators[:2]]


def test_marine_roster_and_surface_equilibrium(robots):
    fleet = [r for r in robots.values() if r.control_mode == "auv_wrench"]
    assert sum(r.category == "auv_underwater" for r in fleet) == 9
    assert sum(r.category == "usv_surface" for r in fleet) == 6
    for robot in fleet:
        env = get_preset_by_id("deep_sea_trench")
        env.physics.wave_height_m = 0
        engine = PhysicsEngine(robot, env)
        assert engine.spawn_issue is None
        obs, state = engine.step(np.zeros(6))
        assert np.all(np.isfinite(obs)) and state["in_water"] is True
        info, sensors = state["domain_context"], state["sensors"]
        if robot.category == "usv_surface":
            assert info["surface_craft"] and info["hull_submerged_fraction"] == pytest.approx(.4, abs=.01)
            assert sensors["gps_valid"] and sensors["sounder_depth_m"] > 0
            assert sensors["radar_ranges_m"] and "dvl_velocity_body_mps" not in sensors
            cmds = engine.mixer.mix(np.array([0,1,1,1,1,.8]), engine.quat, engine.omega, .01)
            np.testing.assert_allclose(cmds, [-.8, .8])
        else:
            assert info["depth_m"] > 1 and sensors["gps_valid"] is False
            assert sensors["pressure_depth_m"] > 1


def test_directional_wave_attenuation_and_restoring_torque(robots):
    craft = MarineCraft(robots["blueboat"])
    p = get_preset_by_id("deep_sea_trench").physics
    p.wave_height_m, p.wave_period_s, p.wave_heading_deg = .4, 4., 90.
    def sample(z, t):
        return craft.sample_water(np.array([0.,0.,z]), np.eye(3), True, 0., np.zeros(3),
                                  1025., 9.81, t, {}, p)
    crest, trough = sample(0., 0), sample(0., 2)
    assert crest.level - trough.level == pytest.approx(.4)
    assert crest.current[1] > 0 and abs(crest.current[0]) < 1e-8
    assert np.linalg.norm(sample(-100.,0).current) < .001
    roll = .15
    c, s = np.cos(roll), np.sin(roll)
    rotation = np.array([[1,0,0],[0,c,-s],[0,s,c]])
    _, torque, _ = craft.passive_loads(rotation, crest.current, np.zeros(3), crest, 9.81, {})
    assert torque[0] < 0


def test_control_surfaces_need_flow_and_glider_uses_buoyancy(robots):
    for rid in ("remus_100", "seaglider"):
        craft = MarineCraft(robots[rid])
        wet = craft.sample_water(np.array([0.,0.,-12.]), np.eye(3), True, 0., np.zeros(3), 1025., 9.81, 0, {})
        force, torque = np.zeros(3), np.zeros(3)
        craft.control_loads([1,0,1], np.zeros(3), wet, 9.81, np.eye(3), force, torque)
        assert torque[2] == 0
        if rid == "seaglider":
            assert force[2] > 0 and all(a.type != "thruster" for a in robots[rid].actuators)
        else:
            assert force[2] == 0
        craft.control_loads([0,1,1], np.array([1.,0.,0.]), wet, 9.81, np.eye(3), force, torque)
        assert torque[2] > 0 and torque[1] > 0


def test_school_and_surge_are_water_events(robots):
    env = get_preset_by_id("deep_sea_trench")
    env.physics.turbulence_intensity = 0
    engine = PhysicsEngine(robots["bluerov2_heavy"], env)
    engine.trigger_incident(incident_type="fish_school")
    engine.trigger_incident(incident_type="current_surge")
    for _ in range(16):
        engine.step(np.zeros(6))
    school = next(i for i in engine.incidents.active if i.spec.type == "fish_school")
    x, y, z = school.position
    assert engine.terrain_height(x,y) < z < 0
    assert np.linalg.norm(engine._marine_surge) > 0
    np.testing.assert_allclose(engine.current_wind, 0.)
    engine.reset()
    np.testing.assert_allclose(engine._marine_surge, 0.)


def test_season_location_and_dateline():
    winter = ocean_conditions(36.77, -121.98, "winter", False)
    summer = ocean_conditions(36.77, -121.98, "summer", False)
    south = ocean_conditions(-34, 151.6, "summer", False)
    assert winter["month"] == south["month"] == 1 and summer["month"] == 7
    assert summer["water_conditions_source"].startswith("NOAA")
    assert summer["current_mps"] != winter["current_mps"] != south["current_mps"]
    assert ocean_conditions(0.,180.,"spring",False) == ocean_conditions(0.,-180.,"spring",False)
    assert ocean_conditions(89.,0.,"winter",False)["water_conditions_source"] == "Seasonal estimate"


def test_offline_monterey_surface_bottom_and_flight(monkeypatch, tmp_path, robots):
    monkeypatch.setattr(config, "REALWORLD_SCENES_DIR", tmp_path)
    async def no_network(*args, **kw):
        pytest.fail("A covered offshore scene should build from the stored survey")
    monkeypatch.setattr(builder, "query_overpass", no_network)
    monkeypatch.setattr(builder, "build_ocean_imagery", no_network)
    request = builder.BuildRealWorldRequest(south=36.755, west=-121.998, north=36.785, east=-121.962,
                                            terrain_cell_m=16, prefer_marine=True, season="winter")
    job = builder.BuildJob("test", request)
    asyncio.run(builder._run_build_job(job))
    assert job.status == "done", job.error
    scene = builder.load_realworld_scene(job.scene_id)
    bathy = scene["bathymetry"]
    assert bathy["source"] == "gmrt_multibeam" and bathy["regional_coverage"] == 1
    assert bathy["max_depth_m"] - bathy["min_depth_m"] > 500
    env = builder.scene_to_environment_spec(scene)
    original = list(env.physics.water_current_mps)
    apply_ocean_season(env, "summer")
    assert env.physics.water_current_mps != original and bathy["season"] == "winter"
    boat = PhysicsEngine(robots["blueboat"], env)
    glider = PhysicsEngine(robots["slocum_g3"], env)
    drone = PhysicsEngine(robots["px4_vision"], env)
    assert abs(boat.pos[2]-bathy["sea_level_z"]) < .2
    assert glider.pos[2] - glider.terrain_height(0,0) == pytest.approx(5.)
    assert glider.get_sensor_dict()["dvl_altitude_m"] == pytest.approx(5., abs=.3)
    assert drone.pos[2] > bathy["sea_level_z"]
    for craft in (boat,glider):
        assert craft.total_waypoints and craft.spawn_issue is None
    ground = PhysicsEngine(next(r for r in robots.values() if r.category=="ugv_rover" and
                               not r.structure_profile.get("amphibious")), env)
    assert ground.spawn_issue and "Ground vehicle submerged" in ground.spawn_issue
