"""Tests for Fix #1 (Training Readiness Guard) and multi-domain marine/humanoid/AV physics & RL."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.catalog import get_default_robot, get_robot_by_id, list_robots
from backend.gis import get_default_environment
from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.engine import PhysicsEngine
from backend.rl.dataset import DatasetPipeline
from backend.rl.readiness import TrainingReadinessError, validate_training_readiness
from backend.rl.reward import compute_reward
from backend.rl.reward_profiles import build_reward_config_for_case
from backend.rl.trainer import OnlineRLManager
from backend.schemas.models import (
    BatterySpec,
    EdgeHardwareTarget,
    EnvironmentSpec,
    PhysicsParams,
    RLConfig,
    RewardConfig,
    RobotSpec,
    SimStateSnapshot,
    TerrainData,
)


def _ocean_env(env_id: str = "test_deep_ocean") -> EnvironmentSpec:
    g = 17
    heights = [-30.0] * (g * g)
    return EnvironmentSpec(
        id=env_id,
        name="Deep Sea Basin",
        bounds_m=[200.0, 200.0, 80.0],
        terrain=TerrainData(
            grid_size=g,
            size_m=200.0,
            min_height_m=-30.0,
            max_height_m=-30.0,
            heights=heights,
        ),
        physics=PhysicsParams(
            water_enabled=True,
            water_level_m=0.0,
            water_density_kgm3=1025.0,
            water_current_mps=[0.3, -0.1, 0.0],
        ),
        spawn_position=[0.0, 0.0, 5.0],  # Intentionally above water to verify safe underwater clamp
        waypoints=[[0.0, 0.0, 2.0], [15.0, 8.0, -10.0], [30.0, 0.0, -50.0]],
        source_metadata={"domain": "marine", "bathymetry": {"has_marine": True, "ocean_fraction": 1.0}},
    )


def _urban_env(env_id: str = "test_urban_district") -> EnvironmentSpec:
    g = 17
    return EnvironmentSpec(
        id=env_id,
        name="Urban AV District",
        bounds_m=[200.0, 200.0, 80.0],
        terrain=TerrainData(grid_size=g, size_m=200.0, min_height_m=0.0, max_height_m=0.0, heights=[0.0] * (g * g)),
        physics=PhysicsParams(wind_mps=[0.0, 0.0, 0.0], turbulence_intensity=0.0),
        spawn_position=[0.0, 0.0, 0.5],
        waypoints=[[0.0, 0.0, 0.5], [16.0, 0.0, 0.5], [32.0, 4.0, 0.5]],
        source_metadata={"domain": "urban"},
    )


def _get_robot_by_category(cat: str) -> RobotSpec:
    for r in list_robots():
        if r.category == cat:
            return r.model_copy(deep=True)
    raise AssertionError(f"No robot found for category {cat}")


def test_schema_additive_fields_round_trip() -> None:
    robot = get_default_robot().model_copy(
        update={
            "base_robot_id": "holybro_x500_v2",
            "component_overrides": {"battery": {"capacity_mah": 6000}},
        }
    )
    assert robot.base_robot_id == "holybro_x500_v2"
    assert robot.component_overrides["battery"]["capacity_mah"] == 6000

    snap = SimStateSnapshot(domain_context={"robot_domain": "aerial", "on_bridge": False})
    assert snap.domain_context["robot_domain"] == "aerial"


def test_readiness_guard_default_ready_and_blocking_checks() -> None:
    robot = get_default_robot()
    env = get_default_environment()
    cfg = RLConfig()

    # Default Holybro X500 V2 + Alpine Canyon + default RLConfig must be ready=True
    ok = validate_training_readiness(robot=robot, env=env, rl_config=cfg)
    assert ok.ready is True, ok.to_dict()
    assert ok.blocking_issues == []
    assert ok.fit_level == "fit"

    # Barely Fit passes readiness with warnings
    barely = validate_training_readiness(
        robot=robot,
        env=env,
        rl_config=RLConfig(model_selection_mode="explicit", selected_model_id="Qwen/Qwen2.5-1.5B-Instruct", target_sim_hz=10),
    )
    assert barely.ready is True
    assert barely.fit_level == "barely_fit"
    assert barely.warnings

    # Group 1: robot failures
    bad_robot = robot.model_copy(update={"id": "", "mass_kg": -1.0, "actuators": []})
    r_bad = validate_training_readiness(robot=bad_robot, env=env, rl_config=cfg)
    assert r_bad.ready is False
    codes = {i["code"] for i in r_bad.blocking_issues}
    assert {"missing_robot_id", "invalid_mass", "missing_actuators"} <= codes

    low_twr = robot.model_copy(update={"derived_metrics": robot.derived_metrics.model_copy(update={"hover_twr": 0.8})})
    r_twr = validate_training_readiness(robot=low_twr, env=env, rl_config=cfg)
    assert not r_twr.ready and any(i["code"] == "insufficient_hover_twr" for i in r_twr.blocking_issues)

    bad_batt = robot.model_copy(update={"battery": BatterySpec(cells_s=0, capacity_mah=0, nominal_voltage_v=0)})
    bad_et = bad_batt.model_copy(update={"edge_target": EdgeHardwareTarget(tops=0, vram_mb=0, target_hz=0)})
    r_be = validate_training_readiness(robot=bad_et, env=env, rl_config=cfg)
    assert {"invalid_battery", "invalid_edge_target"} <= {i["code"] for i in r_be.blocking_issues}

    # Group 2: environment & domain compatibility failures
    no_wp = env.model_copy(update={"waypoints": []})
    assert not validate_training_readiness(robot=robot, env=no_wp, rl_config=RLConfig(task="waypoint_nav")).ready
    # flight_control allows 0 waypoints
    assert validate_training_readiness(robot=robot, env=no_wp, rl_config=RLConfig(task="flight_control")).ready

    oob_env = env.model_copy(update={"spawn_position": [999.0, 0.0, 5.0]})
    assert any(
        i["code"] == "spawn_out_of_bounds"
        for i in validate_training_readiness(robot=robot, env=oob_env, rl_config=cfg).blocking_issues
    )

    auv = _get_robot_by_category("auv_underwater")
    dry_env = _urban_env()
    auv_dry = validate_training_readiness(robot=auv, env=dry_env, rl_config=cfg)
    assert auv_dry.ready is False
    assert any(i["code"] == "marine_requires_water" for i in auv_dry.blocking_issues)
    assert validate_training_readiness(robot=auv, env=_ocean_env(), rl_config=cfg).ready is True

    rover = _get_robot_by_category("ugv_rover")
    ocean = _ocean_env()
    rover_ocean = validate_training_readiness(robot=rover, env=ocean, rl_config=cfg)
    assert rover_ocean.ready is False
    assert any(i["code"] == "land_robot_in_open_ocean" for i in rover_ocean.blocking_issues)

    amphib = rover.model_copy(update={"name": "Amphibious Recon Rover", "structure_profile": {**rover.structure_profile, "amphibious": True}})
    assert validate_training_readiness(robot=amphib, env=ocean, rl_config=cfg).ready is True

    # Group 3: model failures
    not_fit = validate_training_readiness(
        robot=robot,
        env=env,
        rl_config=RLConfig(model_selection_mode="explicit", selected_model_id="Qwen/Qwen3-1.7B", target_sim_hz=50),
    )
    assert not_fit.ready is False and not_fit.fit_level == "not_fit"

    # Group 4: parameter failures
    bad_cfg = RLConfig(
        learning_rate=0.5,
        gamma=1.0,
        batch_size=2,
        rollout_steps=4,
        max_episode_steps=10,
        num_episodes=0,
        num_envs=128,
        target_sim_hz=300,
        execution_target="remote_ssh",
        reward=RewardConfig(custom_expression="import_os(1)"),
    )
    r_params = validate_training_readiness(robot=robot, env=env, rl_config=bad_cfg, ssh_connected=False)
    assert r_params.ready is False
    p_codes = {i["code"] for i in r_params.blocking_issues}
    assert {
        "invalid_learning_rate",
        "invalid_gamma",
        "invalid_batch_size",
        "invalid_rollout_steps",
        "invalid_max_episode_steps",
        "invalid_num_episodes",
        "invalid_num_envs",
        "invalid_target_sim_hz",
        "invalid_reward_expression",
        "ssh_not_connected",
    } <= p_codes

    zero_rew = RLConfig(
        reward=RewardConfig(
            goal_progress_weight=0.0,
            goal_reached_bonus=0.0,
            obstacle_clearance_weight=0.0,
            stability_weight=0.0,
            incident_survival_bonus=0.0,
            human_bc_weight=0.0,
        )
    )
    assert any(
        i["code"] == "empty_reward_config"
        for i in validate_training_readiness(robot=robot, env=env, rl_config=zero_rew).blocking_issues
    )


def test_readiness_endpoint_and_start_guard() -> None:
    from backend.main import app

    with TestClient(app) as client:
        res = client.post("/api/rl/readiness")
        assert res.status_code == 200
        body = res.json()
        assert body["ready"] is True
        assert body["fit_level"] == "fit"
        assert isinstance(body["checks"], list) and body["checks"]

        bad_res = client.post(
            "/api/rl/readiness",
            json={"rl_config": {"execution_target": "remote_ssh"}},
        )
        assert bad_res.status_code == 200
        assert bad_res.json()["ready"] is False
        assert any(i["code"] == "ssh_not_connected" for i in bad_res.json()["blocking_issues"])

        # Req #10: readiness stays advisory; POST /api/rl/start gracefully falls back SSH->local and returns 200
        prev_cfg = client.get("/api/rl/config").json()
        ssh_start = client.post("/api/rl/start", json={"execution_target": "remote_ssh"})
        try:
            assert ssh_start.status_code == 200, ssh_start.text
            s_body = ssh_start.json()
            assert s_body["mode"] == "training"
            assert s_body["execution_mode"] == "local"
            assert any("SSH" in w for w in s_body.get("advisory_warnings", []))
        finally:
            client.post("/api/rl/stop")
            client.put("/api/rl/config", json=prev_cfg)


def test_marine_auv_rollout_physics_and_training(tmp_path: Path) -> None:
    auv = _get_robot_by_category("auv_underwater")
    ocean = _ocean_env()
    eng = PhysicsEngine(auv, ocean)
    obs_dim_expected = 18 + eng._lidar_ray_count()
    assert eng.obs_dim == obs_dim_expected

    # Spawn must be safely submerged below water level and above seabed
    assert -30.0 < eng.pos[2] < 0.0
    # Waypoints must be projected into submerged corridor [th + 1.5, w_lvl - 1.0]
    goal_far = ocean.waypoints[2]
    eng.goal_index = 2
    proj = eng.current_goal()
    assert -28.5 <= proj[2] <= -1.0
    assert goal_far[2] == -50.0  # original waypoint untouched
    eng.goal_index = 1

    # Check marine domain_context & hydrostatic pressure
    st = eng.get_state_dict()
    dc = st["domain_context"]
    assert dc["robot_domain"] == "marine"
    assert dc["env_domain"] == "marine"
    assert dc["depth_m"] > 0.0
    assert dc["altitude_above_seabed_m"] > 0.0
    assert dc["hydrostatic_pressure_bar"] > 1.01325

    # Legacy compute_reward must NOT penalize in_water for auv_underwater
    st_sub = {**st, "in_water": True, "crashed": False}
    _, legacy_bd = compute_reward(RewardConfig(preset_name="balanced_flight"), prev_dist_goal=st["dist_goal_m"], state_dict=st_sub, robot_category="auv_underwater")
    assert legacy_bd["crash"] == 0.0

    # Rollout + dataset recording + training step
    ds = DatasetPipeline(jsonl_path=tmp_path / "auv.jsonl", exports_dir=tmp_path / "exp_auv")
    cfg = RLConfig(
        algorithm="ppo",
        policy_type="edge_mlp",
        rollout_steps=16,
        batch_size=8,
        device="cpu",
        reward=build_reward_config_for_case("marine_bathymetry_nav"),
    )
    mgr = OnlineRLManager(engine=eng, dataset=ds, config=cfg)
    mgr.mode = "training"
    for _ in range(18):
        frame = mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
        assert math.isfinite(frame["reward"])
        assert frame["state"]["domain_context"]["robot_domain"] == "marine"
    ds.flush()
    assert ds.check_integrity()["valid"] is True
    q = ds.query_transitions(limit=5, tail=True)
    assert q["rows"][0]["domain_context"]["robot_domain"] == "marine"


class _MockBridgeCollision:
    """Minimal collision stub exposing surface_height_at and road_context_at."""

    def water_level_at(self, x: float, y: float) -> Tuple[bool, float]:
        return (True, 0.0)

    def resolve_sphere_contacts(self, pos: np.ndarray, vel: np.ndarray, rad: float) -> Tuple[np.ndarray, np.ndarray, str]:
        return pos, vel, ""

    def cast_lidar_rays(self, pos: np.ndarray, dirs: np.ndarray, max_r: float) -> np.ndarray:
        return np.full(dirs.shape[0], max_r, dtype=np.float64)

    def surface_height_at(self, x: float, y: float, current_z: float | None = None) -> float:
        return 6.0 if abs(x) < 20.0 and abs(y) < 6.0 else 0.0

    def road_context_at(self, x: float, y: float) -> Dict[str, Any]:
        return {
            "on_road": abs(y) < 4.0,
            "on_sidewalk": 4.0 <= abs(y) < 6.0,
            "on_bridge": abs(x) < 20.0 and abs(y) < 6.0,
            "road_offset_m": abs(y),
            "road_class": "bridge_deck",
            "env_domain": "urban",
        }


def test_humanoid_and_av_bridge_water_hazard_and_training(tmp_path: Path) -> None:
    # 1. Humanoid urban locomotion + non-amphibious submersion crash
    humanoid = get_robot_by_id("unitree_g1") or _get_robot_by_category("humanoid")
    urban = _urban_env()
    eng_h = PhysicsEngine(humanoid, urban)
    assert eng_h.get_state_dict()["domain_context"]["robot_domain"] == "humanoid"

    ds_h = DatasetPipeline(jsonl_path=tmp_path / "hum.jsonl", exports_dir=tmp_path / "exp_h")
    mgr_h = OnlineRLManager(
        engine=eng_h,
        dataset=ds_h,
        config=RLConfig(
            algorithm="ppo",
            policy_type="edge_mlp",
            rollout_steps=16,
            batch_size=8,
            device="cpu",
            reward=build_reward_config_for_case("humanoid_urban_locomotion"),
        ),
    )
    mgr_h.mode = "training"
    for _ in range(18):
        frame = mgr_h.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
        assert math.isfinite(frame["reward"])
        assert frame["state"]["domain_context"]["robot_domain"] == "humanoid"
    ds_h.flush()
    assert ds_h.check_integrity()["valid"] is True

    # Verify water_submersion crash for non-amphibious humanoid
    eng_wet = PhysicsEngine(humanoid, _ocean_env())
    eng_wet.pos = np.array([0.0, 0.0, -2.0], dtype=np.float64)
    eng_wet._resolve_contacts(FIXED_CONTROL_DT)
    assert eng_wet.crashed is True
    assert eng_wet.crash_reason == "water_submersion"

    # 2. AV rover bridge deck traversal & road context via _rw_collision hooks
    rover = _get_robot_by_category("ugv_rover")
    eng_av = PhysicsEngine(rover, _urban_env())
    eng_av._rw_collision = _MockBridgeCollision()  # type: ignore[assignment]
    eng_av.reset()
    assert eng_av.pos[2] >= 6.0 + eng_av.body_half_height - 1e-3
    goal_av = eng_av.current_goal()
    assert goal_av[2] == pytest.approx(6.0 + eng_av.body_half_height, abs=1e-3)
    dc_av = eng_av.get_state_dict()["domain_context"]
    assert dc_av["robot_domain"] == "av_ground"
    assert dc_av["on_bridge"] is True
    assert dc_av["on_road"] is True
    assert dc_av["road_class"] == "bridge_deck"

    ds_av = DatasetPipeline(jsonl_path=tmp_path / "av.jsonl", exports_dir=tmp_path / "exp_av")
    mgr_av = OnlineRLManager(
        engine=eng_av,
        dataset=ds_av,
        config=RLConfig(
            algorithm="ppo",
            policy_type="edge_mlp",
            rollout_steps=16,
            batch_size=8,
            device="cpu",
            reward=build_reward_config_for_case("av_urban_driving"),
        ),
    )
    mgr_av.mode = "training"
    for _ in range(18):
        frame = mgr_av.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
        assert math.isfinite(frame["reward"])
        assert frame["state"]["position"][2] >= 6.0 + eng_av.body_half_height - 0.05
    ds_av.flush()
    assert ds_av.check_integrity()["valid"] is True
    assert ds_av.query_transitions(limit=1, tail=True)["rows"][0]["domain_context"]["on_bridge"] is True
