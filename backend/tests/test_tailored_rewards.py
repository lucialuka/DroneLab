import math

from fastapi.testclient import TestClient

from backend.main import app
from backend.rl.reward import compute_reward
from backend.rl.reward_profiles import build_reward_config_for_case, list_reward_profiles


def test_each_profile_produces_its_configured_terms():
    state = {
        "dist_goal_m": 3.0, "power_w": 100.0, "min_lidar_m": 2.0,
        "velocity": [3.0, 0.0, 0.0], "position": [2.0, 0.0, 4.0], "goal_position": [5.0, 0.0, 4.0],
        "battery": {"soc_pct": 30.0, "c_rate": 2.0, "voltage_sag_v": 0.8},
        "thermal": {"motor_temp_c": 110.0, "battery_temp_c": 60.0, "compute_junction_temp_c": 91.0, "added_latency_ms": 8.0},
        "domain_context": {
            "robot_domain": "marine",
            "env_domain": "marine",
            "depth_m": 12.0,
            "altitude_above_seabed_m": 1.2,
            "hydrostatic_pressure_bar": 2.22,
            "surface_slope_deg": 4.0,
            "on_road": True,
            "on_sidewalk": False,
            "on_bridge": False,
            "road_offset_m": 0.4,
            "road_class": "primary",
        },
    }
    vehicle_categories = {
        "marine_bathymetry_nav": "auv_underwater",
        "humanoid_urban_locomotion": "humanoid",
        "av_urban_driving": "ugv_rover",
    }
    profiles = list_reward_profiles()
    assert len(profiles) == 11
    for profile in profiles:
        config = build_reward_config_for_case(profile.id)
        category = vehicle_categories.get(profile.id, "quadrotor_x")
        total, breakdown = compute_reward(config, 3.1, state, robot_category=category)
        assert math.isfinite(total)
        assert {component.id for component in profile.components} <= set(breakdown)
        first = profile.components[0].id
        config.component_enabled[first] = False
        _, toggled = compute_reward(config, 3.1, state, robot_category=category)
        assert toggled[first] == 0
        if profile.id in vehicle_categories:
            _, aerial = compute_reward(config, 3.1, state, robot_category="quadrotor_x")
            assert {component.id for component in profile.components}.isdisjoint(aerial)
    _, avoidance = compute_reward(build_reward_config_for_case("obstacle_avoidance"), 3.1, state)
    assert avoidance["compute_latency_guard"] < 0
    _, endurance = compute_reward(build_reward_config_for_case("endurance_energy"), 3.1, state)
    assert endurance["multi_node_thermal"] < 0
    assert endurance["c_rate_sag"] < 0
    # Verify each domain-specific profile against the appropriate vehicle.
    _, marine = compute_reward(build_reward_config_for_case("marine_bathymetry_nav"), 3.1, state, robot_category="auv_underwater")
    assert marine["depth_envelope"] == 0.0
    assert marine["seabed_clearance"] < 0.0
    _, humanoid = compute_reward(build_reward_config_for_case("humanoid_urban_locomotion"), 3.1, state, robot_category="humanoid")
    assert humanoid["upright_balance"] > 0.0
    assert humanoid["pedestrian_clearance"] > 0.0
    _, av_on_road = compute_reward(build_reward_config_for_case("av_urban_driving"), 3.1, state, robot_category="ugv_rover")
    off_road_state = {**state, "domain_context": {**state["domain_context"], "on_road": False, "on_sidewalk": True, "road_offset_m": 3.0}}
    _, av_off_road = compute_reward(build_reward_config_for_case("av_urban_driving"), 3.1, off_road_state, robot_category="ugv_rover")
    assert av_on_road["lane_adherence"] > av_off_road["lane_adherence"]
    assert av_on_road["urban_clearance"] > av_off_road["urban_clearance"]


def test_reward_api_config_preview_and_invalid_expression():
    with TestClient(app) as client:
        profiles = client.get("/api/rl/reward-profiles").json()["profiles"]
        assert len(profiles) == 11
        assert client.get("/api/rl/reward-profiles/unknown").status_code == 404
        payload = {"case_id": "hover_stabilize", "component_enabled": {"position_hold": False}}
        preview = client.post("/api/rl/reward-preview", json=payload)
        assert preview.status_code == 200
        assert preview.json()["components"]["position_hold"] == 0
        assert client.post("/api/rl/reward-preview", json={**payload, "custom_expression": "unknown_fn(speed)"}).status_code == 422

        current = client.get("/api/rl/config").json()
        modified = {**current, "reward": {**current["reward"], **payload}}
        try:
            assert client.put("/api/rl/config", json=modified).status_code == 200
            assert client.get("/api/rl/config").json()["reward"]["component_enabled"] == payload["component_enabled"]
        finally:
            client.put("/api/rl/config", json=current)
