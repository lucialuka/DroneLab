"""Regression tests for Reqs #7 (stopped parked drone), #8 (strict physical boundaries),
#9 (multi-goal rewards), and #10 (never reject Start Online RL / config / headless)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.catalog import get_default_robot, get_robot_by_id
from backend.gis.realworld.collision import RealWorldCollisionWorld
from backend.gis.realworld.terrain import TerrainSampler
from backend.physics.collision_mesh import MeshCollider
from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.engine import PhysicsEngine
from backend.physics.incidents import IncidentManager
from backend.rl.reward import compute_reward, compute_reward_with_objectives
from backend.rl.reward_profiles import build_reward_config_for_case
from backend.schemas.models import (
    BuildingSpec,
    EnvironmentSpec,
    IncidentSpec,
    PhysicsParams,
    RLConfig,
    RewardConfig,
    TerrainData,
    TreeSpec,
)
import trimesh


def _flat_env(
    *,
    spawn=(0.0, 0.0, 5.0),
    waypoints=None,
    buildings=None,
    trees=None,
    incidents=None,
    water_enabled=False,
    water_level_m=0.0,
    bounds_m=(200.0, 200.0, 80.0),
) -> EnvironmentSpec:
    g = 9
    return EnvironmentSpec(
        id="bugfix_flat",
        name="Bugfix Flat",
        bounds_m=list(bounds_m),
        physics=PhysicsParams(
            wind_mps=[0.0, 0.0, 0.0],
            turbulence_intensity=0.0,
            ground_effect_enabled=False,
            water_enabled=water_enabled,
            water_level_m=water_level_m,
        ),
        terrain=TerrainData(
            grid_size=g,
            size_m=200.0,
            min_height_m=0.0,
            max_height_m=0.0,
            heights=[0.0] * (g * g),
        ),
        buildings=buildings or [],
        trees=trees or [],
        water_zones=[],
        spawn_position=list(spawn),
        waypoints=waypoints if waypoints is not None else [[0.0, 0.0, 5.0], [15.0, 0.0, 5.0]],
        incidents=incidents or [],
    )


def _quat_roll(rad: float) -> np.ndarray:
    return np.array([math.cos(0.5 * rad), math.sin(0.5 * rad), 0.0, 0.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Req #8: Strict Physical Boundaries
# ---------------------------------------------------------------------------

def test_aerial_ground_boundaries_and_no_bounce() -> None:
    robot = get_default_robot()

    # 1. Gentle upright controlled landing does NOT crash
    eng_ok = PhysicsEngine(robot, _flat_env())
    eng_ok.pos = np.array([0.0, 0.0, eng_ok.body_half_height], dtype=np.float64)
    eng_ok.vel = np.array([0.0, 0.0, -0.6], dtype=np.float64)
    eng_ok.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    eng_ok._resolve_contacts(1.0 / 240.0)
    assert eng_ok.crashed is False
    assert eng_ok.vel[2] == pytest.approx(0.0, abs=1e-10)

    # 2. Hard vertical landing >= 2.8 m/s crashes with zero bounce (no positive vz rebound)
    eng_hard = PhysicsEngine(robot, _flat_env())
    eng_hard.pos = np.array([0.0, 0.0, eng_hard.body_half_height], dtype=np.float64)
    eng_hard.vel = np.array([0.0, 0.0, -3.0], dtype=np.float64)
    eng_hard.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    eng_hard.omega = np.array([1.0, 1.0, 0.0], dtype=np.float64)
    eng_hard._resolve_contacts(1.0 / 240.0)
    assert eng_hard.crashed is True
    assert "hard_terrain_impact" in eng_hard.crash_reason
    assert eng_hard.vel[2] <= 1e-9
    assert float(np.linalg.norm(eng_hard.omega)) < 0.5

    # 3. Moderate drop (1.5 m/s): no crash, still NO rubber-ball bounce
    eng_mid = PhysicsEngine(robot, _flat_env())
    eng_mid.pos = np.array([0.0, 0.0, eng_mid.body_half_height], dtype=np.float64)
    eng_mid.vel = np.array([0.0, 0.0, -1.5], dtype=np.float64)
    eng_mid._resolve_contacts(1.0 / 240.0)
    assert eng_mid.crashed is False
    assert eng_mid.vel[2] <= 1e-9

    # 4. Tilt > 38 deg on terrain contact -> terrain_prop_strike
    eng_tilt = PhysicsEngine(robot, _flat_env())
    eng_tilt.pos = np.array([0.0, 0.0, eng_tilt.body_half_height], dtype=np.float64)
    eng_tilt.vel = np.array([0.0, 0.0, -0.2], dtype=np.float64)
    eng_tilt.quat = _quat_roll(math.radians(45.0))
    eng_tilt._resolve_contacts(1.0 / 240.0)
    assert eng_tilt.crashed is True
    assert "terrain_prop_strike" in eng_tilt.crash_reason

    # 5. Horizontal skid >= 3.5 m/s on terrain -> terrain_skid_crash
    eng_skid = PhysicsEngine(robot, _flat_env())
    eng_skid.pos = np.array([0.0, 0.0, eng_skid.body_half_height], dtype=np.float64)
    eng_skid.vel = np.array([4.0, 0.0, -0.1], dtype=np.float64)
    eng_skid._resolve_contacts(1.0 / 240.0)
    assert eng_skid.crashed is True
    assert "terrain_skid_crash" in eng_skid.crash_reason

    # 6. Inverted low-altitude crash (>105 deg, agl < 2.0) in step()
    eng_inv = PhysicsEngine(robot, _flat_env(spawn=(0.0, 0.0, 1.2)))
    eng_inv.pos = np.array([0.0, 0.0, 1.2], dtype=np.float64)
    eng_inv.quat = _quat_roll(math.radians(130.0))
    eng_inv.vel = np.zeros(3, dtype=np.float64)
    _, sd_inv = eng_inv.step([0.0] * eng_inv.action_dim, dt=FIXED_CONTROL_DT)
    assert sd_inv["crashed"] is True
    assert sd_inv["crash_reason"] == "inverted_ground_crash"
    assert any(e.get("kind") == "crash" for e in sd_inv["events"])


def test_aerial_water_any_speed_oob_and_obstacle_thresholds() -> None:
    robot = get_default_robot()

    # Water crash at low speed (0.2 m/s, no >6.0 loophole)
    eng_w = PhysicsEngine(robot, _flat_env(water_enabled=True, water_level_m=2.0, spawn=(0.0, 0.0, 1.5)))
    eng_w.pos = np.array([0.0, 0.0, 1.5], dtype=np.float64)
    eng_w.vel = np.array([0.2, 0.0, -0.1], dtype=np.float64)
    eng_w._resolve_contacts(1.0 / 240.0)
    assert eng_w.crashed is True
    assert eng_w.crash_reason == "water_impact"

    # Hard arena OOB crash in step()
    eng_oob = PhysicsEngine(robot, _flat_env(bounds_m=(100.0, 100.0, 50.0)))
    eng_oob.pos = np.array([55.0, 0.0, 10.0], dtype=np.float64)
    _, sd_oob = eng_oob.step([0.0] * eng_oob.action_dim, dt=FIXED_CONTROL_DT)
    assert sd_oob["crashed"] is True
    assert sd_oob["crash_reason"] == "out_of_bounds"

    eng_oob_z = PhysicsEngine(robot, _flat_env(bounds_m=(100.0, 100.0, 50.0)))
    eng_oob_z.pos = np.array([0.0, 0.0, 62.0], dtype=np.float64)
    _, sd_oob_z = eng_oob_z.step([0.0] * eng_oob_z.action_dim, dt=FIXED_CONTROL_DT)
    assert sd_oob_z["crashed"] is True
    assert sd_oob_z["crash_reason"] == "out_of_bounds"

    # Synthetic building crash at vn = -1.2 m/s (lower than old -2.2)
    wall = BuildingSpec(id="low_wall", position=[10.0, 0.0, 0.0], size=[2.0, 10.0, 10.0])
    eng_b = PhysicsEngine(robot, _flat_env(buildings=[wall]))
    eng_b.pos = np.array([10.0 - 1.0 - eng_b.body_radius + 0.05, 0.0, 5.0], dtype=np.float64)
    eng_b.vel = np.array([1.2, 0.0, 0.0], dtype=np.float64)
    eng_b._resolve_contacts(1.0 / 240.0)
    assert eng_b.crashed is True
    assert "low_wall" in eng_b.crash_reason

    # Subsequent contact when already crashed has zero bounce
    eng_b.pos = np.array([10.0 - 1.0 - eng_b.body_radius + 0.05, 0.0, 5.0], dtype=np.float64)
    eng_b.vel = np.array([3.0, 0.0, 0.0], dtype=np.float64)
    eng_b._resolve_contacts(1.0 / 240.0)
    assert eng_b.vel[0] >= 0.0

    # Synthetic tree crash at vn = -1.2 m/s
    tree = TreeSpec(id="pine_x", position=[8.0, 0.0, 0.0], height_m=10.0, radius_m=2.0, trunk_radius_m=0.3, kind="pine")
    eng_t = PhysicsEngine(robot, _flat_env(trees=[tree]))
    eng_t.pos = np.array([8.0 - 0.3 - eng_t.body_radius + 0.02, 0.0, 1.5], dtype=np.float64)
    eng_t.vel = np.array([1.2, 0.0, 0.0], dtype=np.float64)
    eng_t._resolve_contacts(1.0 / 240.0)
    assert eng_t.crashed is True
    assert "pine_x" in eng_t.crash_reason

    # Real-world collision world: aerial crash at vn = -1.2 m/s, zero bounce if already_crashed
    sampler = TerrainSampler(np.zeros((5, 5), dtype=np.float32), (100.0, 100.0))
    rw_scene = {
        "id": "rw_test",
        "buildings": [
            {
                "id": "rw_b",
                "footprint": [[4.0, -3.0], [8.0, -3.0], [8.0, 3.0], [4.0, 3.0]],
                "holes": [],
                "base_z": 0.0,
                "min_height": 0.0,
                "height": 15.0,
                "roof": {"shape": "flat", "height": 0.0},
            }
        ],
    }
    rw = RealWorldCollisionWorld(rw_scene, sampler)
    _, _, rw_crash = rw.resolve_sphere_contacts(
        np.array([3.85, 0.0, 5.0]), np.array([1.2, 0.0, 0.0]), 0.35, is_aerial=True, already_crashed=False
    )
    assert rw_crash and "rw_b" in rw_crash
    _, v_post, _ = rw.resolve_sphere_contacts(
        np.array([3.85, 0.0, 5.0]), np.array([4.0, 0.0, 0.0]), 0.35, is_aerial=True, already_crashed=True
    )
    assert v_post[0] >= 0.0 and v_post[0] < 0.01

    # Mesh collider: aerial crash at vn = -1.2 m/s, zero bounce if already_crashed
    box = trimesh.creation.box(extents=[2.0, 2.0, 2.0])
    box.apply_translation([5.0, 0.0, 5.0])
    mc = MeshCollider(box, name="wall_mesh", convert_three_to_enu=False)
    _, _, m_crash = mc.resolve_sphere_contact(
        np.array([3.85, 0.0, 5.0]), np.array([1.2, 0.0, 0.0]), 0.35, is_aerial=True, already_crashed=False
    )
    assert m_crash and "wall_mesh" in m_crash
    _, vm_post, _ = mc.resolve_sphere_contact(
        np.array([3.85, 0.0, 5.0]), np.array([4.0, 0.0, 0.0]), 0.35, is_aerial=True, already_crashed=True
    )
    assert vm_post[0] >= 0.0 and vm_post[0] < 0.01


def test_incident_fatal_boundaries_no_ghosting() -> None:
    specs = [
        IncidentSpec(
            id="bird",
            name="Crow",
            type="bird_strike",
            spawn_offset_m=[0.5, 0.0, 0.0],
            velocity_mps=[-2.5, 0.0, 0.0],
            mass_kg=0.1,
            radius_m=0.25,
            target_drone=False,
            randomize=False,
        ),
        IncidentSpec(
            id="drop",
            name="Brick",
            type="dropped_object",
            spawn_offset_m=[0.0, 0.0, 0.3],
            velocity_mps=[0.0, 0.0, -2.5],
            mass_kg=0.2,
            radius_m=0.25,
            target_drone=False,
            randomize=False,
        ),
        IncidentSpec(
            id="mover",
            name="Crane",
            type="moving_obstacle",
            spawn_offset_m=[0.4, 0.0, 0.0],
            velocity_mps=[-1.5, 0.0, 0.0],
            mass_kg=10.0,
            radius_m=0.5,
            target_drone=False,
            randomize=False,
        ),
        IncidentSpec(
            id="bullet",
            name="Pellet",
            type="projectile_bullet",
            spawn_offset_m=[0.2, 0.0, 0.0],
            velocity_mps=[-5.0, 0.0, 0.0],
            mass_kg=0.05,
            radius_m=0.2,
            target_drone=False,
            randomize=False,
        ),
    ]
    for spec, expected_prefix in [
        (specs[0], "bird_strike"),
        (specs[1], "dropped_object_impact"),
        (specs[2], "moving_obstacle_collision"),
        (specs[3], "projectile_impact"),
    ]:
        im = IncidentManager([spec])
        im.reset(seed=1)
        im.trigger(np.array([0.0, 0.0, 5.0]), np.zeros(3), incident_id=spec.id)
        _, _, evs, _ = im.step_physical_hazards(
            dt=0.05,
            prev_drone_pos=np.array([0.0, 0.0, 5.0]),
            drone_pos=np.array([0.0, 0.0, 5.0]),
            drone_vel=np.zeros(3),
            drone_radius=0.35,
            drone_mass=1.65,
            terrain_height_fn=lambda x, y: 0.0,
        )
        imp = [e for e in evs if e["kind"] == "incident_impact"]
        assert len(imp) == 1, f"{spec.id} did not register impact"
        assert imp[0]["fatal"] is True, f"{spec.id} was not fatal: {imp[0]}"
        assert expected_prefix in imp[0]["crash_reason"]


def test_crash_reward_strictly_negative_even_with_survival_terms() -> None:
    crashed_state = {
        "position": [0.0, 0.0, 5.0],
        "goal_position": [0.0, 0.0, 5.0],
        "velocity": [0.0, 0.0, 0.0],
        "quaternion": [1.0, 0.0, 0.0, 0.0],
        "angular_velocity": [0.0, 0.0, 0.0],
        "min_lidar_m": 15.0,
        "dist_goal_m": 0.0,
        "power_w": 10.0,
        "jerk": 0.0,
        "crashed": True,
        "in_water": False,
        "events": [{"kind": "waypoint_reached"}, {"kind": "task_completed"}, {"kind": "incident_cleared"}],
    }
    # Legacy with weak configured crash_penalty still enforces <= -35.0
    tot_leg, _ = compute_reward(
        RewardConfig(preset_name="incident_recovery", crash_penalty=-1.0, goal_reached_bonus=100.0, incident_survival_bonus=50.0),
        prev_dist_goal=3.0,
        state_dict=crashed_state,
    )
    assert tot_leg <= -35.0

    # Tailored single-case with crash_barrier disabled still enforces <= -35.0
    cfg_race = build_reward_config_for_case("racing_slalom").model_copy(
        update={"crash_penalty": -5.0, "component_enabled": {"crash_barrier": False}}
    )
    tot_race, _ = compute_reward(cfg_race, prev_dist_goal=3.0, state_dict=crashed_state)
    assert tot_race <= -35.0

    # Multi-goal crashed step enforces <= -35.0
    cfg_multi = RewardConfig(
        selected_cases=["hover_stabilize", "fault_wind_recovery"],
        case_weights={"hover_stabilize": 10.0, "fault_wind_recovery": 10.0},
        crash_penalty=-2.0,
    )
    tot_m, _, _ = compute_reward_with_objectives(cfg_multi, prev_dist_goal=3.0, state_dict=crashed_state)
    assert tot_m <= -35.0


# ---------------------------------------------------------------------------
# Req #9: Multi-Goal Rewards & Preview API
# ---------------------------------------------------------------------------

def test_multi_goal_reward_weights_and_preview_api() -> None:
    state = {
        "position": [0.0, 0.0, 5.0],
        "goal_position": [5.0, 0.0, 5.0],
        "velocity": [2.0, 0.0, 0.0],
        "quaternion": [1.0, 0.0, 0.0, 0.0],
        "angular_velocity": [0.0, 0.0, 0.0],
        "min_lidar_m": 6.0,
        "dist_goal_m": 5.0,
        "power_w": 120.0,
        "jerk": 0.1,
        "crashed": False,
        "in_water": False,
    }
    cfg_1x = RewardConfig(
        selected_cases=["hover_stabilize", "obstacle_avoidance"],
        case_weights={"hover_stabilize": 1.0, "obstacle_avoidance": 1.0},
    )
    cfg_2x = RewardConfig(
        selected_cases=["hover_stabilize", "obstacle_avoidance"],
        case_weights={"hover_stabilize": 2.0, "obstacle_avoidance": 0.5},
    )
    tot1, comps1, objs1 = compute_reward_with_objectives(cfg_1x, prev_dist_goal=6.0, state_dict=state)
    tot2, comps2, objs2 = compute_reward_with_objectives(cfg_2x, prev_dist_goal=6.0, state_dict=state)
    assert set(objs1.keys()) == {"hover_stabilize", "obstacle_avoidance"}
    assert objs2["hover_stabilize"] == pytest.approx(2.0 * objs1["hover_stabilize"], abs=1e-3)
    assert objs2["obstacle_avoidance"] == pytest.approx(0.5 * objs1["obstacle_avoidance"], abs=1e-3)
    assert comps1["crash"] == 0.0 and comps2["oob"] == 0.0
    assert sum(comps1.values()) == pytest.approx(tot1, abs=1e-3)
    assert sum(comps2.values()) == pytest.approx(tot2, abs=1e-3)

    from backend.main import app

    with TestClient(app) as client:
        resp = client.post(
            "/api/rl/reward-preview",
            json={
                "selected_cases": ["hover_stabilize", "endurance_energy"],
                "case_weights": {"hover_stabilize": 1.5, "endurance_energy": 2.0},
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["selected_cases"] == ["hover_stabilize", "endurance_energy"]
        assert set(body["objective_totals"].keys()) == {"hover_stabilize", "endurance_energy"}
        assert "total_reward" in body and "components" in body and "formula_summary" in body


# ---------------------------------------------------------------------------
# Req #10 & #7: Never reject Start Online RL / config / headless; stopped stays parked
# ---------------------------------------------------------------------------

def test_never_reject_start_config_headless_and_stopped_stays_parked() -> None:
    from backend.main import app

    with TestClient(app) as client:
        mgr = app.state.rl_manager
        orig_cfg = mgr.config.model_copy(deep=True)
        orig_env = app.state.active_env.model_copy(deep=True)
        try:
            # Req #7: Connect WS while stopped -> initial frame stays parked at spawn
            spawn_pos = list(app.state.physics_engine.pos)
            with client.websocket_connect("/ws/sim") as ws:
                f0 = ws.receive_json()
                assert f0["type"] == "sim_frame"
                assert f0["state"]["position"][0] == pytest.approx(spawn_pos[0], abs=1e-3)
                assert f0["state"]["position"][1] == pytest.approx(spawn_pos[1], abs=1e-3)
                assert f0["state"]["position"][2] == pytest.approx(spawn_pos[2], abs=1e-3)

            # PUT /api/rl/config with not_fit model still returns 200
            bad_fit_cfg = mgr.config.model_dump()
            bad_fit_cfg.update({
                "model_selection_mode": "explicit",
                "selected_model_id": "Qwen/Qwen3-1.7B",
                "target_sim_hz": 50,
            })
            r_cfg = client.put("/api/rl/config", json=bad_fit_cfg)
            assert r_cfg.status_code == 200

            # Non-route training still accepts an empty mission when the config needs sanitizing.
            no_wp_env = orig_env.model_copy(update={"waypoints": []})
            app.state.active_env = no_wp_env
            app.state.physics_engine.set_environment(no_wp_env)
            r_start = client.post(
                "/api/rl/start",
                json={
                    "algorithm": "invalid_algo",
                    "learning_rate": 5.0,
                    "gamma": 1.5,
                    "batch_size": 1,
                    "rollout_steps": 2,
                    "max_episode_steps": 5,
                    "num_envs": 200,
                    "target_sim_hz": 999,
                    "execution_target": "remote_ssh",
                    "selected_model_id": "",
                },
            )
            assert r_start.status_code == 200, r_start.text
            sb = r_start.json()
            assert sb["mode"] == "training"
            assert sb["execution_mode"] == "local"
            assert sb["algorithm"] == "ppo"
            assert sb["selected_model_id"] == sb["policy_type"]
            assert app.state.physics_engine.env.waypoints == []
            assert app.state.physics_engine.mission_plan()["path"] == []
            assert sb.get("advisory_warnings")
            client.post("/api/rl/stop")
            no_finish = client.post("/api/rl/start", json={"task": "waypoint_nav"})
            assert no_finish.status_code == 422
            assert "finish waypoint" in no_finish.json()["detail"]

            # POST /api/rl/train-headless never returns 422 on not_fit config
            r_hl = client.post(
                "/api/rl/train-headless",
                json={
                    "total_steps": 32,
                    "eval_episodes": 1,
                    "rl_config": bad_fit_cfg,
                },
            )
            assert r_hl.status_code == 202, r_hl.text
            client.post("/api/rl/stop")
        finally:
            client.post("/api/rl/stop")
            app.state.active_env = orig_env
            app.state.physics_engine.set_environment(orig_env)
            mgr.update_config(orig_cfg)
            mgr.on_env_changed(orig_env)
