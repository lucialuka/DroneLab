"""Regression tests for episode reset semantics, bird/destination boundaries, and deploy-time weight resets."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.catalog import get_default_robot, get_robot_by_id
from backend.gis.presets import get_preset_by_id
from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.engine import PhysicsEngine
from backend.physics.incidents import IncidentManager
from backend.rl.dataset import DatasetPipeline
from backend.rl.policies import build_policy, export_edge_model
from backend.rl.trainer import OnlineRLManager
from backend.schemas.models import (
    EnvironmentSpec,
    IncidentSpec,
    PhysicsParams,
    RLConfig,
    TerrainData,
)


def _flat_env(
    env_id: str,
    *,
    spawn: tuple[float, float, float] = (0.0, 0.0, 5.0),
    waypoints: list[list[float]] | None = None,
    wind: tuple[float, float, float] = (0.0, 0.0, 0.0),
    incidents: list[IncidentSpec] | None = None,
    terrain_height: float = 0.0,
) -> EnvironmentSpec:
    g = 5
    return EnvironmentSpec(
        id=env_id,
        name=env_id,
        bounds_m=[200.0, 200.0, 80.0],
        physics=PhysicsParams(
            wind_mps=list(wind),
            turbulence_intensity=0.0,
            ground_effect_enabled=False,
        ),
        terrain=TerrainData(
            grid_size=g,
            size_m=200.0,
            min_height_m=terrain_height,
            max_height_m=terrain_height,
            heights=[terrain_height] * (g * g),
        ),
        buildings=[],
        trees=[],
        water_zones=[],
        spawn_position=list(spawn),
        waypoints=waypoints if waypoints is not None else [[0.0, 0.0, 5.0], [18.0, 0.0, 5.0]],
        incidents=incidents or [],
    )


def _snapshot_params(module: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _params_equal(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> bool:
    if a.keys() != b.keys():
        return False
    return all(torch.equal(a[k], b[k]) for k in a)


def _mutate_manager_state(mgr: OnlineRLManager) -> None:
    """Dirty policy, critic, optimizer moments, replay, human_bc, and counters."""
    assert mgr.policy is not None and mgr.critic is not None
    assert mgr.actor_opt is not None and mgr.critic_opt is not None

    with torch.no_grad():
        for p in mgr.policy.parameters():
            if p.is_floating_point():
                p.add_(0.25)
        for p in mgr.critic.parameters():
            if p.is_floating_point():
                p.add_(-0.15)

    # Populate Adam state
    obs = torch.zeros((4, mgr.obs_dim), dtype=torch.float32, device=mgr.device)
    act = torch.zeros((4, mgr.action_dim), dtype=torch.float32, device=mgr.device)
    pred, _ = mgr.policy(obs)
    mgr.actor_opt.zero_grad()
    (pred ** 2).mean().backward()
    mgr.actor_opt.step()

    q1, q2 = mgr.critic(obs, act)
    mgr.critic_opt.zero_grad()
    (q1.mean() + q2.mean()).backward()
    mgr.critic_opt.step()

    z_obs = np.zeros(mgr.obs_dim, dtype=np.float32)
    z_act = np.zeros(mgr.action_dim, dtype=np.float32)
    mgr.replay.push(z_obs, z_act, 1.0, z_obs, False)
    mgr.human_bc.push(z_obs, z_act)
    mgr._ppo_obs.append(z_obs)
    mgr._ppo_act.append(z_act)
    mgr._ppo_logp.append(-0.1)
    mgr._ppo_rew.append(1.0)
    mgr._ppo_val.append(0.5)
    mgr._ppo_done.append(0.0)
    mgr.step_count = 17
    mgr.episode = 3
    mgr.episode_step = 9
    mgr.episode_reward = 42.0
    mgr.last_reward = 2.5
    mgr.total_transitions = 17
    mgr.human_transitions = 4
    mgr.policy_loss = 0.33
    mgr.value_loss = 0.44
    mgr.bc_loss = 0.55
    if mgr.engine is not None:
        mgr.engine.pos = np.array([12.0, -4.0, 9.0], dtype=np.float64)


def _assert_fresh_reset(
    mgr: OnlineRLManager,
    fresh_policy: Dict[str, torch.Tensor],
    fresh_critic: Dict[str, torch.Tensor],
    prev_gen: int,
    expected_spawn: list[float],
) -> None:
    assert mgr.policy is not None and mgr.critic is not None
    assert mgr.actor_opt is not None and mgr.critic_opt is not None
    assert _params_equal(_snapshot_params(mgr.policy), fresh_policy)
    assert _params_equal(_snapshot_params(mgr.critic), fresh_critic)
    assert len(mgr.actor_opt.state) == 0
    assert len(mgr.critic_opt.state) == 0
    assert len(mgr.replay) == 0
    assert len(mgr.human_bc) == 0
    assert len(mgr._ppo_obs) == 0
    assert mgr.step_count == 0
    assert mgr.episode == 0
    assert mgr.episode_step == 0
    assert mgr.episode_reward == 0.0
    assert mgr.last_reward == 0.0
    assert mgr.total_transitions == 0
    assert mgr.human_transitions == 0
    assert mgr.policy_loss == 0.0
    assert mgr.value_loss == 0.0
    assert mgr.bc_loss == 0.0
    assert mgr._weight_generation > prev_gen
    if mgr.engine is not None:
        assert mgr.engine.t == pytest.approx(0.0, abs=1e-9)
        assert mgr.engine.pos[0] == pytest.approx(expected_spawn[0], abs=1e-4)
        assert mgr.engine.pos[1] == pytest.approx(expected_spawn[1], abs=1e-4)


def test_no_premature_timeout_reset_in_training_or_preview(tmp_path: Path) -> None:
    robot = get_default_robot()
    env = _flat_env(
        "long_mission",
        spawn=(0.0, 0.0, 5.0),
        waypoints=[[0.0, 0.0, 5.0], [50.0, 0.0, 5.0], [95.0, 0.0, 5.0]],
    )
    eng = PhysicsEngine(robot, env)
    ds = DatasetPipeline(jsonl_path=tmp_path / "train.jsonl", exports_dir=tmp_path / "exp")
    mgr = OnlineRLManager(
        engine=eng,
        dataset=ds,
        config=RLConfig(
            max_episode_steps=20,
            reset_on_timeout=False,
            rollout_steps=32,
            batch_size=8,
            hidden_dims=[32, 32],
            device="cpu",
            seed=42,
        ),
    )
    assert mgr.config.reset_on_timeout is False

    # Training mode must NOT reset past max_episode_steps=20
    mgr.mode = "training"
    for _ in range(65):
        fr = mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
        assert fr["state"]["crashed"] is False
        assert fr["state"]["task_completed"] is False
        assert not any(ev.get("kind") == "episode_timeout" for ev in fr.get("events", []))
    assert mgr.episode == 0
    assert mgr.episode_step == 65

    # Preview mode must also NOT reset past max_episode_steps=20
    mgr.reset_episode()
    mgr.start_preview()
    for _ in range(65):
        fr_p = mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=False)
        assert fr_p["state"]["crashed"] is False
        assert not any(ev.get("kind") == "episode_timeout" for ev in fr_p.get("events", []))
    assert mgr.episode == 0
    assert mgr.episode_step == 65
    mgr.stop()


def test_single_and_multi_waypoint_completion_and_reset_only_on_done(tmp_path: Path) -> None:
    robot = get_default_robot()

    # 1. Single-waypoint mission completes cleanly (previously broken by len(waypoints) > 1)
    env_single = _flat_env("single_wp", spawn=(0.0, 0.0, 5.0), waypoints=[[10.0, 0.0, 5.0]])
    eng_s = PhysicsEngine(robot, env_single)
    assert eng_s.total_waypoints == 1
    assert eng_s.goal_index == 0
    ds = DatasetPipeline(jsonl_path=tmp_path / "single.jsonl", exports_dir=tmp_path / "exp_s")
    mgr = OnlineRLManager(
        engine=eng_s,
        dataset=ds,
        config=RLConfig(max_episode_steps=20, reset_on_timeout=False, hidden_dims=[32, 32], device="cpu", seed=7),
    )
    mgr.mode = "training"
    completed_frame = None
    for _ in range(450):
        fr = mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
        if fr["state"]["task_completed"]:
            completed_frame = fr
            break
    assert completed_frame is not None
    assert completed_frame["state"]["waypoints_completed"] == 1
    assert completed_frame["state"]["total_waypoints"] == 1
    assert any(ev.get("kind") == "task_completed" for ev in completed_frame["events"])
    assert mgr.episode == 1
    assert mgr.episode_step == 0
    assert eng_s.task_completed is False
    mgr.stop()

    # 2. Multi-waypoint mission without spawn-overlapping wp[0] visits wp[0] AND wp[1]
    env_no_spawn_wp = _flat_env(
        "multi_no_spawn",
        spawn=(0.0, 0.0, 5.0),
        waypoints=[[8.0, 0.0, 5.0], [16.0, 0.0, 5.0]],
    )
    eng_m = PhysicsEngine(robot, env_no_spawn_wp)
    assert eng_m.total_waypoints == 2
    assert eng_m.goal_index == 0

    # Reach wp[0]
    eng_m.pos = np.array([7.5, 0.0, 5.0], dtype=np.float64)
    eng_m.vel = np.zeros(3, dtype=np.float64)
    _, sd1 = eng_m.step([0.0] * eng_m.action_dim, dt=FIXED_CONTROL_DT, fixed_step=True)
    assert sd1["waypoints_completed"] == 1
    assert sd1["goal_index"] == 1
    assert sd1["task_completed"] is False

    # Reach wp[1]
    eng_m.pos = np.array([15.5, 0.0, 5.0], dtype=np.float64)
    eng_m.vel = np.zeros(3, dtype=np.float64)
    _, sd2 = eng_m.step([0.0] * eng_m.action_dim, dt=FIXED_CONTROL_DT, fixed_step=True)
    assert sd2["waypoints_completed"] == 2
    assert sd2["task_completed"] is True
    assert any(ev.get("kind") == "task_completed" for ev in sd2["events"])


def test_destination_swept_capture_ground_robot_and_underground_lift() -> None:
    robot = get_default_robot()
    robot_nodrag = robot.model_copy(update={"drag_coeffs": [0.0, 0.0, 0.0]})
    env = _flat_env("swept_wp", spawn=(0.0, 0.0, 5.0), waypoints=[[10.0, 0.0, 5.0]])
    eng = PhysicsEngine(robot_nodrag, env)

    # Anti-tunneling: both start (x=7.0, d=3.0m) and end (x>12.5, d>2.5m) are outside capture_xy=2.35m,
    # so only continuous swept segment-to-gate capture triggers task_completed=True.
    eng.pos = np.array([7.0, 0.0, 5.0], dtype=np.float64)
    eng.vel = np.array([78.0, 0.0, 0.0], dtype=np.float64)
    assert eng._destination_reached(
        np.array([7.0, 4.0, 5.0], dtype=np.float64),
        np.array([13.0, 4.0, 5.0], dtype=np.float64),
        np.array([10.0, 0.0, 5.0], dtype=np.float64),
    ) is False
    _, sd = eng.step([0.0] * eng.action_dim, dt=0.09, fixed_step=True)
    assert eng.pos[0] > 12.5
    assert sd["task_completed"] is True

    # Ground robot captures elevated waypoint using 2D horizontal distance
    rover = get_robot_by_id("clearpath_husky_a200")
    if rover is None:
        rover = robot.model_copy(update={"category": "ugv_rover", "control_mode": "rover_ackermann"})
    env_rover = _flat_env("rover_wp", spawn=(0.0, 0.0, 0.5), waypoints=[[10.0, 0.0, 12.0]])
    eng_r = PhysicsEngine(rover, env_rover)
    eng_r.pos = np.array([9.5, 0.0, eng_r.terrain_height(9.5, 0.0) + eng_r.body_half_height + 0.04])
    eng_r.vel = np.zeros(3, dtype=np.float64)
    _, sd_r = eng_r.step([0.0] * eng_r.action_dim, dt=FIXED_CONTROL_DT, fixed_step=True)
    assert sd_r["task_completed"] is True

    # Underground waypoint for aerial drone is lifted safely above terrain
    env_ug = _flat_env("underground_wp", spawn=(0.0, 0.0, 10.0), waypoints=[[12.0, 0.0, -5.0]], terrain_height=4.0)
    eng_u = PhysicsEngine(robot, env_ug)
    goal = eng_u.current_goal()
    assert goal[2] >= 4.0 + max(1.0, eng_u.body_half_height + 0.5) - 1e-6


def test_bird_strike_swept_relative_deterministic_and_tiered_boundaries() -> None:
    # 1. Swept relative-motion hit detection when BOTH drone and bird move fast (no tunneling)
    bird_spec = IncidentSpec(
        id="fast_bird",
        name="Fast Eagle",
        type="bird_strike",
        enabled=True,
        trigger_mode="manual",
        spawn_offset_m=[2.0, 0.0, 0.0],
        velocity_mps=[-30.0, 0.0, 0.0],
        mass_kg=0.9,
        radius_m=0.4,
        target_drone=False,
        randomize=False,
        duration_s=2.0,
    )
    im1 = IncidentManager([bird_spec])
    im1.reset(seed=1)
    im1.trigger(np.array([0.0, 0.0, 5.0]), np.zeros(3), incident_id="fast_bird")
    dv1, dw1, evs1, _ = im1.step_physical_hazards(
        dt=0.05,
        prev_drone_pos=np.array([-1.0, 0.0, 5.0]),
        drone_pos=np.array([1.5, 0.0, 5.0]),
        drone_vel=np.array([50.0, 0.0, 0.0]),
        drone_radius=0.35,
        drone_mass=1.65,
        terrain_height_fn=lambda x, y: 0.0,
    )
    imp1 = [e for e in evs1 if e["kind"] == "incident_impact"]
    assert len(imp1) == 1
    assert imp1[0]["severity"] == "core_strike"
    assert imp1[0]["fatal"] is True
    assert "bird_strike" in imp1[0]["crash_reason"]

    # 2. Deterministic torque & impulse across completely different RNG seeds
    im2 = IncidentManager([bird_spec])
    im2.reset(seed=99999)
    im2.trigger(np.array([0.0, 0.0, 5.0]), np.zeros(3), incident_id="fast_bird")
    dv2, dw2, evs2, _ = im2.step_physical_hazards(
        dt=0.05,
        prev_drone_pos=np.array([-1.0, 0.0, 5.0]),
        drone_pos=np.array([1.5, 0.0, 5.0]),
        drone_vel=np.array([50.0, 0.0, 0.0]),
        drone_radius=0.35,
        drone_mass=1.65,
        terrain_height_fn=lambda x, y: 0.0,
    )
    np.testing.assert_allclose(dv1, dv2, atol=1e-12)
    np.testing.assert_allclose(dw1, dw2, atol=1e-12)
    assert evs1 == evs2

    # 3. High-speed glancing wingtip bird contact (rel_speed=12 >= 2.0) is ALWAYS fatal under Req #8
    # r_haz=0.4, drone_radius=0.35 -> r_core=0.71, r_outer=0.35+0.4*1.15=0.81 -> y=0.80 hits inside r_outer
    glancing_spec = bird_spec.model_copy(
        update={
            "id": "glance_bird",
            "spawn_offset_m": [0.5, 0.80, 0.0],
            "velocity_mps": [-12.0, 0.0, 0.0],
        }
    )
    im_g = IncidentManager([glancing_spec])
    im_g.reset(seed=10)
    im_g.trigger(np.array([0.0, 0.0, 5.0]), np.zeros(3), incident_id="glance_bird")
    _, _, evs_g, _ = im_g.step_physical_hazards(
        dt=0.05,
        prev_drone_pos=np.array([0.0, 0.0, 5.0]),
        drone_pos=np.array([0.0, 0.0, 5.0]),
        drone_vel=np.zeros(3),
        drone_radius=0.35,
        drone_mass=1.65,
        terrain_height_fn=lambda x, y: 0.0,
    )
    imp_g = [e for e in evs_g if e["kind"] == "incident_impact"]
    assert len(imp_g) == 1
    assert imp_g[0]["severity"] == "glancing_hit"
    assert imp_g[0]["fatal"] is True
    assert "bird_strike" in imp_g[0]["crash_reason"]
    # Bird deflects downward after impact rather than ghosting flat
    assert im_g.active[0].velocity[2] < 0.0

    # 4. Near-miss logged and incident_cleared emitted when bird expires safely
    near_spec = bird_spec.model_copy(
        update={
            "id": "near_bird",
            "spawn_offset_m": [0.0, 1.35, 0.0],
            "velocity_mps": [0.0, 2.0, 0.0],
            "duration_s": 0.5,
        }
    )
    im_n = IncidentManager([near_spec])
    im_n.reset(seed=11)
    im_n.trigger(np.array([0.0, 0.0, 5.0]), np.zeros(3), incident_id="near_bird")
    _, _, evs_nm, _ = im_n.step_physical_hazards(
        dt=0.05,
        prev_drone_pos=np.array([0.0, 0.0, 5.0]),
        drone_pos=np.array([0.0, 0.0, 5.0]),
        drone_vel=np.zeros(3),
        drone_radius=0.35,
        drone_mass=1.65,
        terrain_height_fn=lambda x, y: 0.0,
    )
    assert any(e["kind"] == "incident_near_miss" for e in evs_nm)
    cleared = []
    for _ in range(15):
        _, _, evs_c, _ = im_n.step_physical_hazards(
            dt=0.05,
            prev_drone_pos=np.array([0.0, 0.0, 5.0]),
            drone_pos=np.array([0.0, 0.0, 5.0]),
            drone_vel=np.zeros(3),
            drone_radius=0.35,
            drone_mass=1.65,
            terrain_height_fn=lambda x, y: 0.0,
        )
        cleared.extend([e for e in evs_c if e["kind"] == "incident_cleared"])
    assert len(cleared) == 1


def test_lidar_detects_small_bird_in_ray_gap() -> None:
    robot = get_default_robot()
    # Place bird at 12 m squarely in the 11.25 deg gap between horizontal 32-ray bins (22.5 deg spacing)
    ang = math.radians(11.25)
    bird_spec = IncidentSpec(
        id="gap_bird",
        name="Gap Bird",
        type="bird_strike",
        enabled=True,
        trigger_mode="manual",
        spawn_offset_m=[12.0 * math.cos(ang), 12.0 * math.sin(ang), 0.0],
        velocity_mps=[0.0, 0.0, 0.0],
        mass_kg=0.5,
        radius_m=0.45,
        target_drone=False,
        randomize=False,
        duration_s=5.0,
    )
    env = _flat_env("lidar_gap", spawn=(0.0, 0.0, 8.0), incidents=[bird_spec])
    eng = PhysicsEngine(robot, env)
    eng.trigger_incident(incident_id="gap_bird")
    eng._update_lidar()
    min_r = float(np.min(eng.lidar_ranges))
    expected_surface = 12.0 - 0.45 * 1.35
    assert min_r <= expected_surface + 0.5, f"Bird blind spot! min_lidar={min_r:.2f}, expected~{expected_surface:.2f}"


def test_deploy_resets_weights_optimizers_buffers_and_counters_all_paths(tmp_path: Path) -> None:
    robot = get_default_robot()
    env_a = _flat_env("env_a", spawn=(0.0, 0.0, 5.0), waypoints=[[0.0, 0.0, 5.0], [20.0, 0.0, 5.0]])
    env_b = _flat_env(
        "env_b",
        spawn=(2.0, 1.0, 6.0),
        waypoints=[[2.0, 1.0, 6.0], [25.0, 8.0, 6.0]],
        wind=(3.0, -1.0, 0.0),
    )
    eng = PhysicsEngine(robot, env_a)
    ds = DatasetPipeline(jsonl_path=tmp_path / "reset.jsonl", exports_dir=tmp_path / "exp_reset")
    mgr = OnlineRLManager(
        engine=eng,
        dataset=ds,
        config=RLConfig(
            policy_type="edge_mlp",
            model_selection_mode="explicit",
            selected_model_id="edge_mlp",
            hidden_dims=[32, 32],
            device="cpu",
            seed=42,
        ),
    )
    fresh_mlp_pol = _snapshot_params(mgr.policy)
    fresh_mlp_critic = _snapshot_params(mgr.critic)

    # Reference fresh init specifically for windy env_b (control prior gains derive from env_b wind)
    ref_b_mgr = OnlineRLManager(
        engine=PhysicsEngine(robot, env_b),
        dataset=DatasetPipeline(jsonl_path=tmp_path / "ref_b.jsonl", exports_dir=tmp_path / "exp_ref_b"),
        config=RLConfig(
            policy_type="edge_mlp",
            model_selection_mode="explicit",
            selected_model_id="edge_mlp",
            hidden_dims=[32, 32],
            device="cpu",
            seed=42,
        ),
    )
    fresh_mlp_b_pol = _snapshot_params(ref_b_mgr.policy)
    fresh_mlp_b_critic = _snapshot_params(ref_b_mgr.critic)
    ref_b_mgr.stop()

    # 1. on_env_changed resets weights, optimizers, buffers, counters, and engine (matching fresh env_b init)
    _mutate_manager_state(mgr)
    gen0 = mgr._weight_generation
    eng.set_environment(env_b)
    mgr.on_env_changed(env_b)
    _assert_fresh_reset(mgr, fresh_mlp_b_pol, fresh_mlp_b_critic, gen0, [2.0, 1.0, 6.0])

    # 2. on_robot_changed resets weights, optimizers, buffers, counters, and engine
    _mutate_manager_state(mgr)
    gen1 = mgr._weight_generation
    eng.set_robot(robot)
    mgr.on_robot_changed(robot)
    _assert_fresh_reset(mgr, fresh_mlp_b_pol, fresh_mlp_b_critic, gen1, [2.0, 1.0, 6.0])

    # 3. apply_model_selection re-selecting SAME neural_policy resets weights cleanly
    _mutate_manager_state(mgr)
    gen2 = mgr._weight_generation
    mgr.apply_model_selection(selection_mode="explicit", model_id="edge_mlp", device="cpu", activate=True)
    _assert_fresh_reset(mgr, fresh_mlp_b_pol, fresh_mlp_b_critic, gen2, [2.0, 1.0, 6.0])

    # 4. apply_model_selection switching to decision_model resets cleanly
    mgr.apply_model_selection(selection_mode="explicit", model_id="decision_transformer", device="cpu", activate=True)
    fresh_dt_pol = _snapshot_params(mgr.policy)
    fresh_dt_critic = _snapshot_params(mgr.critic)
    _mutate_manager_state(mgr)
    gen3 = mgr._weight_generation
    mgr.apply_model_selection(selection_mode="explicit", model_id="decision_transformer", device="cpu", activate=True)
    _assert_fresh_reset(mgr, fresh_dt_pol, fresh_dt_critic, gen3, [2.0, 1.0, 6.0])

    # 5. apply_model_selection switching to hf_llm ALSO resets weights & state cleanly
    _mutate_manager_state(mgr)
    gen4 = mgr._weight_generation
    mgr.apply_model_selection(
        selection_mode="explicit",
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        model_family="hf_llm",
        device="cpu",
        activate=True,
    )
    assert mgr.active_model_decision is not None and mgr.active_model_decision.family == "hf_llm"
    assert mgr._weight_generation > gen4
    assert len(mgr.replay) == 0 and len(mgr.human_bc) == 0
    assert len(mgr.actor_opt.state) == 0 and len(mgr.critic_opt.state) == 0
    assert mgr.step_count == 0 and mgr.episode == 0 and mgr.episode_step == 0
    assert eng.t == pytest.approx(0.0, abs=1e-9)

    # 6. update_config with arch_changed resets weights & state cleanly
    _mutate_manager_state(mgr)
    gen5 = mgr._weight_generation
    cfg_new = mgr.config.model_copy(
        update={
            "model_selection_mode": "explicit",
            "selected_model_id": "edge_mlp",
            "policy_type": "edge_mlp",
            "hidden_dims": [32, 32],
        }
    )
    mgr.update_config(cfg_new)
    _assert_fresh_reset(mgr, fresh_mlp_b_pol, fresh_mlp_b_critic, gen5, [2.0, 1.0, 6.0])

    # 7. load_eval_policy preserves artifact weights while resetting critic/optimizers/buffers/counters/engine
    pol_art = build_policy("edge_mlp", eng.obs_dim, eng.action_dim, hidden_dims=[32, 32], use_control_prior=True)
    with torch.no_grad():
        for p in pol_art.parameters():
            if p.is_floating_point():
                p.add_(0.05)
    art_snap = _snapshot_params(pol_art)
    exp = export_edge_model(pol_art, obs_dim=eng.obs_dim, output_dir=tmp_path, filename_prefix="eval_reset_test")
    _mutate_manager_state(mgr)
    gen6 = mgr._weight_generation
    mgr.load_eval_policy(exp["safetensors"])
    assert mgr.eval_policy_active is True
    assert mgr._weight_generation > gen6
    loaded_snap = _snapshot_params(mgr.policy)
    for k, v in art_snap.items():
        if k in loaded_snap:
            torch.testing.assert_close(loaded_snap[k], v, atol=1e-5, rtol=1e-5)
    assert len(mgr.critic_opt.state) == 0
    assert len(mgr.replay) == 0 and len(mgr.human_bc) == 0
    assert mgr.step_count == 0 and mgr.episode == 0 and mgr.episode_step == 0
    assert eng.t == pytest.approx(0.0, abs=1e-9)
    mgr.stop()


def test_http_deploy_endpoints_reset_manager_state() -> None:
    from backend.main import app

    with TestClient(app) as client:
        mgr = app.state.rl_manager
        orig_env = app.state.active_env.model_copy(deep=True)
        orig_cfg = mgr.config.model_copy(deep=True)
        try:
            # PUT /api/environments/active resets weights & counters
            _mutate_manager_state(mgr)
            gen_env = mgr._weight_generation
            r1 = client.put("/api/environments/active", json={"preset_id": "urban_corridor"})
            assert r1.status_code == 200
            assert mgr._weight_generation > gen_env
            assert mgr.step_count == 0 and mgr.episode == 0 and len(mgr.replay) == 0 and len(mgr.human_bc) == 0
            assert len(mgr.actor_opt.state) == 0

            # POST /api/environments/build-course resets weights & counters
            _mutate_manager_state(mgr)
            gen_course = mgr._weight_generation
            r2 = client.post(
                "/api/environments/build-course",
                json={"course_type": "slalom", "num_obstacles": 4, "seed": 123},
            )
            assert r2.status_code == 200
            assert mgr._weight_generation > gen_course
            assert mgr.step_count == 0 and mgr.episode == 0 and len(mgr.replay) == 0 and len(mgr.human_bc) == 0

            # POST /api/models/select resets weights & counters
            _mutate_manager_state(mgr)
            gen_mod = mgr._weight_generation
            r3 = client.post(
                "/api/models/select",
                json={"selection_mode": "explicit", "model_id": "edge_gru", "activate": True},
            )
            assert r3.status_code == 200
            assert mgr._weight_generation > gen_mod
            assert r3.json()["rl_status"]["weight_generation"] == mgr._weight_generation
            assert mgr.step_count == 0 and mgr.episode == 0 and len(mgr.replay) == 0 and len(mgr.human_bc) == 0
            assert len(mgr.actor_opt.state) == 0
        finally:
            app.state.active_env = orig_env
            app.state.physics_engine.set_environment(orig_env)
            mgr.update_config(orig_cfg)
            mgr.on_env_changed(orig_env)
