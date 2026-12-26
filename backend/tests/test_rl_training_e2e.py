"""Milestone M3 / R4 verification tests: task reward presets, headless parallel PPO, artifact export/load, resume fine-tuning, and live eval preview."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import torch

from backend.catalog import get_default_robot
from backend.gis import get_preset_by_id
from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.engine import PhysicsEngine
from backend.rl.dataset import DatasetPipeline
from backend.rl.headless_trainer import HeadlessRLTrainer, RunningMeanStd, evaluate_policy
from backend.rl.policies import build_policy, export_edge_model, load_edge_policy
from backend.rl.reward import compute_reward
from backend.rl.trainer import OnlineRLManager
from backend.schemas.models import (
    BuildingSpec,
    DomainRandomizationConfig,
    EnvironmentSpec,
    PhysicsParams,
    RLConfig,
    RewardConfig,
    TerrainData,
)


def _corridor_env() -> EnvironmentSpec:
    g = 33
    return EnvironmentSpec(
        id="m3_test_corridor",
        name="M3 Test Corridor",
        terrain=TerrainData(
            grid_size=g,
            size_m=120.0,
            min_height_m=0.0,
            max_height_m=0.0,
            heights=[0.0] * (g * g),
        ),
        physics=PhysicsParams(
            wind_mps=[0.8, -0.4, 0.0],
            turbulence_intensity=0.1,
            ground_effect_enabled=True,
        ),
        buildings=[
            BuildingSpec(id="pillar_l", position=[12.0, 5.5, 0.0], size=[3.0, 3.0, 14.0]),
            BuildingSpec(id="pillar_r", position=[12.0, -5.5, 0.0], size=[3.0, 3.0, 14.0]),
        ],
        spawn_position=[0.0, 0.0, 5.0],
        waypoints=[[0.0, 0.0, 5.0], [18.0, 0.0, 6.0], [30.0, 4.0, 6.0]],
    )


def _base_state(**overrides: object) -> Dict[str, object]:
    st: Dict[str, object] = {
        "position": [0.0, 0.0, 5.0],
        "velocity": [0.0, 0.0, 0.0],
        "quaternion": [1.0, 0.0, 0.0, 0.0],
        "angular_velocity": [0.0, 0.0, 0.0],
        "min_lidar_m": 10.0,
        "dist_goal_m": 8.0,
        "power_w": 150.0,
        "jerk": 0.05,
        "crashed": False,
        "in_water": False,
        "wind_mps": [1.0, 0.0, 0.0],
        "failed_motors": [],
        "gps_jammed": False,
        "min_incident_dist_m": 999.0,
        "events": [],
    }
    st.update(overrides)
    return st


def test_reward_presets_and_backward_compatibility() -> None:
    # 1. Default / balanced_flight / waypoint_nav backward compatibility
    st_nav = _base_state(dist_goal_m=7.0, min_lidar_m=8.0, power_w=250.0, jerk=0.2)
    r_def, parts_def = compute_reward(RewardConfig(preset_name="balanced_flight"), prev_dist_goal=8.0, state_dict=st_nav)
    r_wp, _ = compute_reward(RewardConfig(preset_name="waypoint_nav"), prev_dist_goal=8.0, state_dict=st_nav)
    assert r_def == pytest.approx(r_wp, abs=1e-9)
    # 4.0*1.0 + 0.05*0.8 - 0.05*1.0 - 0.1*0.2 = 4.0 + 0.04 - 0.05 - 0.02 = 3.97
    assert r_def == pytest.approx(3.97, abs=1e-5)
    assert parts_def["progress"] == pytest.approx(4.0, abs=1e-4)

    # 2. obstacle_avoidance: clearance shaping below 3.5m + survival + crash penalty
    cfg_oa = RewardConfig(preset_name="obstacle_avoidance", obstacle_clearance_weight=1.2)
    r_clear, p_clear = compute_reward(cfg_oa, prev_dist_goal=8.0, state_dict=_base_state(min_lidar_m=6.0))
    r_close, p_close = compute_reward(cfg_oa, prev_dist_goal=8.0, state_dict=_base_state(min_lidar_m=2.0))
    r_very_close, _ = compute_reward(cfg_oa, prev_dist_goal=8.0, state_dict=_base_state(min_lidar_m=0.5))
    r_crash, p_crash = compute_reward(cfg_oa, prev_dist_goal=8.0, state_dict=_base_state(min_lidar_m=0.2, crashed=True))
    assert p_clear["survival"] > 0.0
    assert r_clear > r_close > r_very_close > r_crash
    assert p_crash["crash"] == cfg_oa.crash_penalty

    # 3. flight_control: steady upright hover near goal > tilted/spinning/fast state + energy/jerk
    cfg_fc = RewardConfig(preset_name="flight_control", stability_weight=0.85, jerk_weight=0.22)
    r_steady, _ = compute_reward(
        cfg_fc,
        prev_dist_goal=1.0,
        state_dict=_base_state(dist_goal_m=1.0, velocity=[0.1, 0.0, 0.0], angular_velocity=[0.0, 0.0, 0.0], jerk=0.01),
    )
    r_unsteady, _ = compute_reward(
        cfg_fc,
        prev_dist_goal=1.0,
        state_dict=_base_state(
            dist_goal_m=1.0,
            velocity=[6.0, 3.0, 0.0],
            quaternion=[0.85, 0.4, 0.3, 0.1],
            angular_velocity=[2.5, -2.0, 1.0],
            jerk=0.8,
            power_w=450.0,
        ),
    )
    assert r_steady > r_unsteady

    # 4. incident_recovery: extra survival weight during active gusts/motor faults + attitude recovery bonus
    cfg_ir = RewardConfig(preset_name="incident_recovery", incident_survival_bonus=15.0)
    r_calm, p_calm = compute_reward(cfg_ir, prev_dist_goal=5.0, state_dict=_base_state(dist_goal_m=5.0))
    r_gust, p_gust = compute_reward(
        cfg_ir,
        prev_dist_goal=5.0,
        state_dict=_base_state(dist_goal_m=5.0, wind_mps=[8.0, 2.0, 0.0], failed_motors=[0]),
    )
    r_tilted, p_tilted = compute_reward(
        cfg_ir,
        prev_dist_goal=5.0,
        state_dict=_base_state(
            dist_goal_m=5.0,
            wind_mps=[8.0, 2.0, 0.0],
            failed_motors=[0],
            quaternion=[0.7, 0.7, 0.0, 0.0],
        ),
    )
    assert p_gust["survival"] > p_calm["survival"]
    assert p_gust["recovery"] > p_tilted["recovery"]
    assert r_gust > r_tilted


def test_running_mean_std_serialization() -> None:
    rms = RunningMeanStd(shape=(6,))
    rng = np.random.default_rng(7)
    x1 = rng.normal(loc=2.5, scale=4.0, size=(32, 6))
    x2 = rng.normal(loc=2.5, scale=4.0, size=(32, 6))
    rms.update(x1)
    rms.update(x2)

    normed = rms.normalize(x1)
    assert normed.dtype == np.float32
    assert abs(float(np.mean(normed))) < 0.35

    d = rms.to_dict()
    rms2 = RunningMeanStd.from_dict(d)
    assert np.allclose(rms.mean, rms2.mean, atol=1e-5)
    assert np.allclose(rms.std, rms2.std, atol=1e-4)

    tensors = rms.to_tensors()
    assert "obs_mean" in tensors and "obs_std" in tensors
    assert tuple(tensors["obs_mean"].shape) == (6,)


@pytest.mark.parametrize("arch", ["edge_mlp", "edge_gru", "lidar_cnn", "hf_backbone_adapter"])
def test_export_and_load_edge_policy_all_formats(arch: str, tmp_path: Path) -> None:
    pol = build_policy(arch, obs_dim=50, action_dim=4, hidden_dims=[64, 64])
    obs_mean = np.linspace(-0.5, 0.5, 50, dtype=np.float32)
    obs_std = np.linspace(0.5, 2.0, 50, dtype=np.float32)

    exported = export_edge_model(
        pol,
        obs_dim=50,
        output_dir=tmp_path,
        filename_prefix=f"m3_{arch}",
        precision="fp32",
        obs_mean=obs_mean,
        obs_std=obs_std,
        metrics={"trained_return": 12.5},
    )
    assert exported["ok"] is True
    onnx_p = Path(exported["onnx"])
    pt_p = Path(exported["torchscript"])
    st_p = Path(exported["safetensors"])
    mf_p = Path(exported["manifest_path"])

    for fp in (onnx_p, pt_p, st_p, mf_p):
        assert fp.exists() and fp.stat().st_size > 0

    manifest_data = json.loads(mf_p.read_text(encoding="utf-8"))
    assert manifest_data["policy_type"] == arch
    assert manifest_data["obs_dim"] == 50
    assert manifest_data["action_dim"] == 4
    assert manifest_data["metrics"]["trained_return"] == 12.5

    x = torch.randn(2, 50)
    with torch.no_grad():
        ref_act = pol.actor_only(x)

    for artifact_p in (st_p, pt_p, mf_p, onnx_p):
        loaded_pol, loaded_rms, loaded_mf = load_edge_policy(artifact_p)
        assert loaded_rms is not None
        assert np.allclose(loaded_rms["mean"], obs_mean, atol=1e-5)
        assert np.allclose(loaded_rms["std"], obs_std, atol=1e-5)
        assert loaded_mf["policy_type"] == arch
        with torch.no_grad():
            loaded_act = loaded_pol.actor_only(x)
        assert torch.allclose(ref_act, loaded_act, atol=1e-5)


def test_headless_ppo_training_improvement_export_and_resume(tmp_path: Path) -> None:
    robot = get_default_robot()
    robot.control_mode = "attitude"
    env = _corridor_env()
    dr_cfg = DomainRandomizationConfig(
        enabled=True,
        seed=42,
        wind_range_mps=[-1.5, 1.5],
        turbulence_range=[0.05, 0.2],
        mass_scale_range=[0.92, 1.08],
        battery_sag_scale_range=[0.9, 1.1],
        initial_soc_range=[0.8, 1.0],
        spawn_jitter_m=0.5,
    )
    cfg = RLConfig(
        task="obstacle_avoidance",
        policy_type="edge_mlp",
        num_envs=4,
        rollout_steps=128,
        batch_size=128,
        hidden_dims=[64, 64],
        max_episode_steps=90,
        learning_rate=6e-4,
        entropy_coef=0.005,
        seed=42,
        domain_randomization=dr_cfg,
    )
    trainer = HeadlessRLTrainer(robot, env, cfg, models_dir=tmp_path / "models")
    result = trainer.train(total_steps=4096, eval_episodes=2, eval_seed=100, export_precision="fp32")

    assert result["ok"] is True
    assert result["total_steps"] >= 4096
    assert result["steps_per_sec"] > 30.0
    assert result["trained_metrics"]["mean_return"] > result["baseline_metrics"]["mean_return"]

    exported = result["exported"]
    ckpt_p = Path(result["checkpoint_path"])
    onnx_p = Path(exported["onnx"])
    pt_p = Path(exported["torchscript"])
    st_p = Path(exported["safetensors"])
    mf_p = Path(exported["manifest_path"])
    for fp in (ckpt_p, onnx_p, pt_p, st_p, mf_p):
        assert fp.exists() and fp.stat().st_size > 0

    # Verify load_edge_policy + resume_checkpoint fine-tuning on shifted wind/env
    loaded_pol, loaded_rms, _ = load_edge_policy(st_p)
    assert loaded_rms is not None
    eval_check = evaluate_policy(
        loaded_pol,
        env,
        robot,
        num_episodes=2,
        seed=100,
        task="obstacle_avoidance",
        obs_rms=loaded_rms,
        max_episode_steps=90,
    )
    assert eval_check["mean_return"] == pytest.approx(result["trained_metrics"]["mean_return"], abs=1e-4)

    env_shifted = env.model_copy(deep=True)
    env_shifted.physics.wind_mps = [2.5, 1.0, 0.0]
    cfg_ft = RLConfig(
        task="obstacle_avoidance",
        policy_type="edge_mlp",
        num_envs=2,
        rollout_steps=64,
        batch_size=64,
        hidden_dims=[64, 64],
        max_episode_steps=80,
        learning_rate=3e-4,
        seed=99,
        resume_checkpoint=str(st_p),
    )
    ft_trainer = HeadlessRLTrainer(robot, env_shifted, cfg_ft, models_dir=tmp_path / "models_ft")
    ft_res = ft_trainer.train(total_steps=256, eval_episodes=2, eval_seed=200)
    assert ft_res["ok"] is True
    assert len(ft_res["history"]) >= 1
    assert Path(ft_res["exported"]["safetensors"]).exists()


def test_online_rl_manager_eval_preview_and_fixed_dt_loop(tmp_path: Path) -> None:
    robot = get_default_robot()
    env = _corridor_env()
    pol = build_policy("edge_mlp", obs_dim=18 + robot.sensors.lidar_rays, action_dim=4, hidden_dims=[64, 64])
    obs_mean = np.zeros(50, dtype=np.float32)
    obs_std = np.ones(50, dtype=np.float32) * 1.5
    exported = export_edge_model(
        pol,
        obs_dim=50,
        output_dir=tmp_path,
        filename_prefix="eval_preview_pol",
        obs_mean=obs_mean,
        obs_std=obs_std,
    )

    eng = PhysicsEngine(robot, env)
    ds = DatasetPipeline(jsonl_path=tmp_path / "preview.jsonl", exports_dir=tmp_path / "exports")
    mgr = OnlineRLManager(engine=eng, dataset=ds, config=RLConfig(device="cpu"))

    load_res = mgr.load_eval_policy(exported["safetensors"])
    assert load_res["ok"] is True
    assert mgr.eval_policy_active is True
    assert mgr.loaded_policy_path == str(Path(exported["safetensors"]).resolve())
    assert mgr._obs_rms is not None

    status = mgr.start_eval_preview()
    assert status["mode"] == "preview"
    assert status["eval_policy_active"] is True

    frame = mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=False)
    assert frame["mode"] == "preview"
    assert frame["control_source"] == "ai_policy"
    assert eng.t == pytest.approx(FIXED_CONTROL_DT, abs=1e-9)
    mgr.stop()

    # Verify async _run_loop accumulator advances exact integer multiples of FIXED_CONTROL_DT
    async def run_brief_loop() -> float:
        eng.reset(seed=42)
        mgr.start_eval_preview()
        await asyncio.sleep(0.14)
        preview_time = eng.t
        mgr.stop()
        return preview_time

    preview_time = asyncio.run(run_brief_loop())
    steps_run = round(preview_time / FIXED_CONTROL_DT)
    assert steps_run >= 2
    assert preview_time == pytest.approx(steps_run * FIXED_CONTROL_DT, abs=1e-6)
    assert eng.t == pytest.approx(0.0, abs=1e-9)
