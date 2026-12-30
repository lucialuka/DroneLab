"""Marine sensor, dynamics and training integration regressions."""

import numpy as np
import pytest

from backend.catalog.robot_catalog import list_robots
from backend.gis.presets import get_preset_by_id
from backend.physics.engine import PhysicsEngine
from backend.rl.marine_training import marine_episode_conditions
from backend.rl.reward import compute_reward
from backend.rl.vec_env import VectorizedDroneEnv
from backend.schemas.models import DomainRandomizationConfig, RewardConfig


def _vehicle_and_world():
    robot = next(robot for robot in list_robots() if robot.category == "auv_underwater")
    return robot, get_preset_by_id("deep_sea_trench")


def test_submerged_hull_uses_pressure_and_added_inertia():
    robot, env = _vehicle_and_world()
    engine = PhysicsEngine(robot, env)
    assert engine.in_water and engine.total_waypoints == 0
    assert engine.mission_plan()["path"] == []
    sensors = engine.get_sensor_dict()
    assert sensors["gps_valid"] is False
    assert sensors["gps_pos_m"] == []
    assert sensors["baro_alt_m"] is None
    assert sensors["pressure_depth_m"] == pytest.approx(14.0, abs=0.15)
    assert sensors["pressure_kpa"] > 230
    assert len(sensors["sonar_ranges_m"]) == engine.obs_dim - 18

    engine.vel[:] = [1.5, 0.0, 0.0]
    engine.marine_randomization = {"added_mass_scale": 0.0}
    _, base = engine.step(np.zeros(engine.action_dim))
    engine.reset(seed=42)
    engine.vel[:] = [1.5, 0.0, 0.0]
    engine.marine_randomization = {"added_mass_scale": 1.0}
    _, added = engine.step(np.zeros(engine.action_dim))
    assert base["velocity"][0] < added["velocity"][0] < 1.5


def test_vector_curriculum_is_seeded_and_records_terminal_sensor_data():
    robot, env = _vehicle_and_world()
    with VectorizedDroneEnv(robot, env, num_envs=1, backend="serial", max_episode_steps=2) as vec:
        obs1, info1 = vec.reset(seed=731)
        obs2, info2 = vec.reset(seed=731)
        np.testing.assert_allclose(obs1, obs2)
        assert info1[0]["domain_randomization"] == info2[0]["domain_randomization"]
        assert vec.reward_cfg.preset_name == "marine_bathymetry_nav"
        for _ in range(2):
            _, rewards, terminated, truncated, infos = vec.step(np.zeros((1, vec.action_dim)))
        assert np.isfinite(rewards).all()
        assert not terminated[0] and truncated[0]
        terminal = infos[0]["terminal_info"]
        first = terminal["domain_randomization"]["marine"]
        second = infos[0]["reset_domain_randomization"]["marine"]
        assert first["difficulty"] < second["difficulty"]
        assert first["current_delta_mps"] != second["current_delta_mps"]
        assert terminal["sensors"]["gps_valid"] is False
        assert "subsea_progress" in terminal["reward_components"]

    cfg = DomainRandomizationConfig()
    assert marine_episode_conditions(cfg, 731, 0, 12) != marine_episode_conditions(cfg, 731, 0, 12, evaluation=True)


def test_waypoint_reward_uses_distance_to_reached_point_at_goal_switch():
    robot, env = _vehicle_and_world()
    engine = PhysicsEngine(robot, env)
    state = engine.get_state_dict()
    state.update(dist_goal_m=30.0)
    event = {"kind": "waypoint_reached", "distance_to_reached_m": 1.4}
    _, breakdown = compute_reward(
        RewardConfig(preset_name="marine_bathymetry_nav"),
        prev_dist_goal=1.5, state_dict=state, events=[event], robot_category=robot.category,
    )
    assert breakdown["subsea_progress"] > 0.0
    assert breakdown["seabed_clearance"] == 0.0
