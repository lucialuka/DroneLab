import asyncio
import io
import json
import math

import httpx
import numpy as np
import pytest
from scipy.io import netcdf_file

from backend.catalog.robot_catalog import get_robot_by_id, list_robots
from backend.gis.realworld import builder, terrain
from backend.gis.realworld.bathymetry import fetch_etopo_grid
from backend.physics.engine import PhysicsEngine
from backend.rl.collector import HeadlessDataCollector
from backend.rl.reward import compute_reward
from backend.rl.vec_env import VectorizedDroneEnv
from backend.schemas.models import DomainRandomizationConfig, EnvironmentSpec, RewardConfig, TerrainData, WaterZoneSpec


def test_challenger_deep_builds_offline_with_survey_and_rated_spawn(tmp_path, monkeypatch):
    async def no_network(*args, **kwargs):
        pytest.fail("The bundled Challenger Deep selection should build offline")

    monkeypatch.setattr(builder, "query_overpass", no_network)
    monkeypatch.setattr(terrain, "fetch_tile", no_network)
    monkeypatch.setattr("backend.config.REALWORLD_SCENES_DIR", tmp_path)
    request = builder.BuildRealWorldRequest(
        south=11.349, west=142.567, north=11.389, east=142.607, prefer_marine=True,
        name="Challenger Deep", terrain_cell_m=15,
    )
    job = builder.BuildJob("challenger_test", request)
    asyncio.run(builder._run_build_job(job, base_dir=tmp_path))
    assert job.status == "done", job.error
    scene = builder.load_realworld_scene(job.scene_id)
    assert scene["bathymetry"]["source"] == "noaa_challenger_multibeam"
    assert scene["bathymetry"]["max_depth_m"] > 10900
    assert scene["terrain"]["max_z"] - scene["terrain"]["min_z"] > 250
    assert scene["marine_obstacles"]
    env = builder.scene_to_environment_spec(scene)
    assert env.waypoints == []
    full_ocean = PhysicsEngine(get_robot_by_id("dronelab_hadal_survey"), env)
    portable = PhysicsEngine(get_robot_by_id("remus_100"), env)
    state = full_ocean.get_state_dict()
    assert full_ocean.spawn_issue is None
    assert state["domain_context"]["depth_m"] > 10800
    assert state["domain_context"]["hydrostatic_pressure_bar"] > 1000
    assert 1.0 < state["domain_context"]["altitude_above_seabed_m"] < 10
    assert state["sensors"]["gps_valid"] is False
    assert state["sensors"]["ambient_light_fraction"] < 1e-100
    assert state["sensors"]["optical_visibility_m"] < 15
    assert portable.get_state_dict()["domain_context"]["depth_m"] < 100
    assert portable.current_goal().tolist() == portable.pos.tolist()
    assert portable.training_issue("waypoint_nav")


def test_etopo_subset_coordinates_and_depth_used_in_fusion(monkeypatch):
    data = io.BytesIO()
    with netcdf_file(data, "w") as dataset:
        for key, values in {"latitude": [11.0, 11.01, 11.02], "longitude": [142.0, 142.01, 142.02]}.items():
            dataset.createDimension(key, 3)
            dataset.createVariable(key, "d", (key,))[:] = values
        dataset.createVariable("z", "f", ("latitude", "longitude"))[:] = [
            [-9200, -9400, -9400], [-9400, -10400, -9700], [-9600, -10000, -9800],
        ]
        dataset.flush()
        raw = data.getvalue()

    async def get_grid():
        def respond(request):
            assert request.url.host == "coastwatch.pfeg.noaa.gov"
            return httpx.Response(200, content=raw)

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            return await fetch_etopo_grid(client, (11.002, 142.001, 11.018, 142.019), (9, 9))

    grid = asyncio.run(get_grid())
    assert grid[4, 4] == pytest.approx(-10400)
    fused, metadata = terrain.fuse_topobathymetry(
        np.zeros_like(grid), grid, global_source="noaa_etopo_2022",
    )
    assert metadata["vertical_datum"] == "EGM2008"
    assert metadata["sea_level_z"] == pytest.approx(10400)
    assert np.array_equal(fused, grid)


def test_ground_mission_routes_around_water_and_penalizes_attempted_entry():
    robot = next(robot for robot in list_robots() if robot.category == "ugv_rover")
    env = EnvironmentSpec(
        bounds_m=[56, 56, 30], terrain=TerrainData(grid_size=2, size_m=56, heights=[0, 0, 0, 0]),
        water_zones=[WaterZoneSpec(center=[0, 0], size=[8, 16], level_m=0.5, kind="lake")],
        spawn_position=[-12, 0, 1], spawn_user_defined=True, waypoints=[[12, 0, 1], [14, 3, 1]],
    )
    engine = PhysicsEngine(robot, env)
    plan = engine.mission_plan()
    assert not plan["error"], plan["error"]
    assert len(plan["path"]) > 3
    assert plan["spawn_position"][:2] == [-12, 0]
    assert [wp[:2] for wp in plan["waypoints"]] == [[12, 0], [14, 3]]
    assert math.dist(plan["path"][1], plan["waypoints"][0]) > 1
    for a, b in zip(plan["path"], plan["path"][1:]):
        for point in np.linspace(a, b, 60):
            assert not engine._ground_encroaches_water(point)

    engine.pos[:] = [-4.05 - engine.body_radius, 0, engine.body_half_height]
    engine.vel[:] = [5.0, 0, 0]
    _, state = engine.step(np.zeros(engine.action_dim))
    assert state["crash_reason"] == "water_entry"
    assert not engine._ground_encroaches_water(engine.pos)
    reward, _ = compute_reward(RewardConfig(), 1.0, state, robot_category=robot.category)
    assert reward <= -35

    engine.set_environment(env.model_copy(update={"waypoints": [[0, 0, 0]]}))
    assert "Waypoint 1" in engine.mission_plan()["error"]
    assert engine.mission_plan()["path"] == []
    assert engine.training_issue("obstacle_avoidance")


def test_headless_collection_records_ordered_mission_completion(tmp_path):
    robot = get_robot_by_id("clearpath_jackal")
    env = EnvironmentSpec(
        spawn_position=[-4, 0, 1], spawn_user_defined=True,
        waypoints=[[-3.9, 0, 1], [-4.1, 0, 1]],
    )
    path = tmp_path / "mission.jsonl"
    with VectorizedDroneEnv(
        robot, env, num_envs=1, task="waypoint_nav", backend="serial",
        domain_rand=DomainRandomizationConfig(enabled=False), render_vision=False,
    ) as sim:
        result = HeadlessDataCollector.collect(sim, None, num_steps_per_env=2, output_path=path, seed=1)

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert result["ok"] and result["episodes_completed"] == 1
    assert [row["waypoints_completed"] for row in rows] == [1, 2]
    assert all(row["total_waypoints"] == 2 and row["domain_context"] for row in rows)
    assert not rows[0]["task_completed"]
    assert rows[1]["task_completed"] and rows[1]["terminated"] and not rows[1]["crashed"]
