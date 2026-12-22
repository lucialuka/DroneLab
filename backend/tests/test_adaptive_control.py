"""Tests for Milestone M1: RL-adaptive control engineering, bounds, context derivation,
override nudging, TorchScript/ONNX traceability, and 6-preset non-stall navigation."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import torch
import torch.nn as nn

from backend.catalog import get_default_robot, get_robot_by_id
from backend.control import (
    CONTROL_SETTING_BOUNDS,
    PRIOR_LEARNABLE_CONFIG_FIELDS,
    AdaptiveControlSettingsManager,
    ControlAugmentedActorCritic,
    ControlEngineeringConfig,
    DifferentiableControlPrior,
    clamp_control_config,
    derive_context_control_config,
)
from backend.gis import get_preset_by_id
from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.engine import PhysicsEngine
from backend.rl.headless_trainer import HeadlessRLTrainer
from backend.rl.policies import EdgeGRUPolicy, EdgeMLPPolicy, build_policy
from backend.schemas.models import EnvironmentSpec, PhysicsParams, RLConfig, TerrainData


def _assert_within_bounds(cfg: ControlEngineeringConfig) -> None:
    d = cfg.to_dict()
    for key, (lo, hi) in CONTROL_SETTING_BOUNDS.items():
        val = float(d[key])
        assert math.isfinite(val), f"{key} is non-finite: {val}"
        assert lo - 1e-6 <= val <= hi + 1e-6, f"{key}={val} outside [{lo}, {hi}]"


def _calm_open_env() -> EnvironmentSpec:
    g = 33
    return EnvironmentSpec(
        id="open_arena_calm",
        name="Calm Open Arena",
        terrain=TerrainData(
            grid_size=g,
            size_m=120.0,
            min_height_m=0.0,
            max_height_m=0.0,
            heights=[0.0] * (g * g),
        ),
        physics=PhysicsParams(
            air_density_kgm3=1.225,
            wind_mps=[0.0, 0.0, 0.0],
            turbulence_intensity=0.02,
            ground_effect_enabled=True,
        ),
        buildings=[],
        trees=[],
        spawn_position=[0.0, 0.0, 4.0],
        waypoints=[[0.0, 0.0, 4.0], [20.0, 0.0, 5.0]],
    )


def test_control_setting_bounds_and_clamp_sanitization() -> None:
    # Default config must already satisfy all safety bounds
    default_cfg = ControlEngineeringConfig()
    _assert_within_bounds(default_cfg)
    assert set(CONTROL_SETTING_BOUNDS.keys()) == set(default_cfg.to_dict().keys())

    # Extreme / NaN / Inf values must be sanitized and clamped cleanly
    extreme = ControlEngineeringConfig(
        kp_pos=999.0,
        kp_vel=-5.0,
        kp_att=float("nan"),
        kd_att=float("inf"),
        max_tilt_rad=2.5,
        max_speed_mps=0.1,
        max_vz_mps=50.0,
        cbf_safety_dist_m=0.0,
        agl_floor_gain=99.0,
        residual_scale=3.0,
        prior_kp_pos=-1.0,
        prior_max_speed_mps=100.0,
        k_wind=-2.0,
    )
    clamped = clamp_control_config(extreme)
    _assert_within_bounds(clamped)
    assert clamped.kp_pos == CONTROL_SETTING_BOUNDS["kp_pos"][1]
    assert clamped.kp_vel == CONTROL_SETTING_BOUNDS["kp_vel"][0]
    assert clamped.kp_att == default_cfg.kp_att
    assert clamped.kd_att == default_cfg.kd_att
    assert clamped.max_tilt_rad == CONTROL_SETTING_BOUNDS["max_tilt_rad"][1]
    assert clamped.cbf_safety_dist_m == CONTROL_SETTING_BOUNDS["cbf_safety_dist_m"][0]
    assert clamped.k_wind == CONTROL_SETTING_BOUNDS["k_wind"][0]


def test_derive_context_control_config_distinct_across_drone_env_task() -> None:
    cf = get_robot_by_id("crazyflie_21")
    heavy = get_robot_by_id("agri_octocopter_25kg")
    x500 = get_default_robot()
    assert cf is not None and heavy is not None

    open_env = _calm_open_env()
    urban_env = get_preset_by_id("urban_corridor")
    alpine_env = get_preset_by_id("alpine_canyon")
    assert urban_env is not None and alpine_env is not None

    cfg_agile_nav, sum_a = derive_context_control_config(cf, open_env, task="waypoint_nav")
    cfg_heavy_oa, sum_h = derive_context_control_config(heavy, urban_env, task="obstacle_avoidance")
    cfg_alpine_rec, sum_r = derive_context_control_config(x500, alpine_env, task="incident_recovery")

    for c in (cfg_agile_nav, cfg_heavy_oa, cfg_alpine_rec):
        _assert_within_bounds(c)

    # Agile nano drone in calm waypoint_nav vs heavy octocopter in dense urban obstacle_avoidance
    assert sum_a["drone_class"] == "lightweight_agile"
    assert sum_h["drone_class"] == "heavy_lift"
    assert cfg_agile_nav.kp_att > cfg_heavy_oa.kp_att
    assert cfg_agile_nav.max_tilt_rad > cfg_heavy_oa.max_tilt_rad
    assert cfg_heavy_oa.kd_att > cfg_agile_nav.kd_att
    assert cfg_heavy_oa.cbf_safety_dist_m > cfg_agile_nav.cbf_safety_dist_m
    assert cfg_heavy_oa.min_agl_m > cfg_agile_nav.min_agl_m
    assert cfg_agile_nav.prior_max_speed_mps > cfg_heavy_oa.prior_max_speed_mps

    # Thin-air alpine recovery must boost floor protection and vertical gain/damping
    assert cfg_alpine_rec.agl_floor_gain > cfg_agile_nav.agl_floor_gain
    assert cfg_alpine_rec.kp_z > cfg_agile_nav.kp_z
    assert sum_r["adjustments"]["air_density"] == "thin_air_vertical_thrust_boost"


def test_differentiable_prior_step0_parity_gradients_and_config_roundtrip() -> None:
    cfg = ControlEngineeringConfig(
        prior_kp_pos=0.42,
        kp_vel=1.55,
        kp_z=1.05,
        kd_z=1.65,
        kp_att=5.1,
        kd_att=0.42,
        prior_max_speed_mps=3.6,
        max_vz_mps=3.1,
        max_tilt_rad=0.46,
        cbf_safety_dist_m=4.3,
        agl_floor_gain=2.5,
        k_wind=0.45,
        residual_scale=0.55,
    )
    backbone = EdgeMLPPolicy(obs_dim=50, action_dim=4, hidden_dims=[64, 64])
    pol = ControlAugmentedActorCritic(
        backbone,
        control_mode="ctbr",
        backbone_type="edge_mlp",
        config=cfg,
    )

    # 1. Exact step-0 parity (zero-init backbone actor head + zero-init gain_modulator)
    torch.manual_seed(0)
    obs = torch.randn(12, 50)
    # Include samples covering sub-saturation kp_pos, max_speed saturation, wind, low AGL, close LiDAR, and tilt/vz saturation
    with torch.no_grad():
        obs[0:4, 0:2] = 0.08  # close goal (2.0 m) -> sub-saturation kp_pos
        obs[0:4, 3:6] = 0.0  # calm vel so ax_w/az_w are unclamped
        obs[0:4, 6:9] = 0.0  # small attitude so roll_cmd/pitch_cmd unclamped
        obs[0:4, 9:11] = 0.08  # non-zero angular rate -> activates kd_att gradient
        obs[0:8, 16] = 0.25  # safe 5.0 m AGL so floor_vz == 0
        obs[0:4, 18:] = 0.6  # clear LiDAR
        obs[4:6, 0:2] = 0.6  # far goal (15 m) -> saturates max_speed with unclamped ax_w
        obs[4:6, 3:5] = 0.20  # vel=3.0 m/s so ax_w = kp_vel*(3.6-3.0) is unclamped
        obs[4:6, 5] = 0.0  # calm vz so max_vz saturates cleanly
        obs[4:6, 6:12] = 0.0
        obs[4:6, 18:] = 0.6
        obs[6:8, 0:2] = 0.6
        obs[6:8, 3:5] = -0.35  # large horizontal demand -> saturates max_tilt
        obs[6:8, 5] = 0.15  # positive vz with negative rel_goal_z -> az_w < 0 -> az_tot < G0 -> guaranteed max_tilt saturation
        obs[6:8, 6:12] = 0.0
        obs[6:8, 18:] = 0.6
        obs[8:12, 0:2] = 0.15
        obs[8:12, 3:5] = -0.02  # moderate vel so ax_w/rep_x aren't clamped
        obs[8:12, 6:12] = 0.0
        obs[8:12, 16] = 0.04  # low AGL (0.8m) -> activates agl_floor_gain
        obs[8:12, 18:21] = 0.14  # asymmetric close obstacles (3.5m) -> unclamped k_obs & cbf_dist
        obs[8:12, 21:] = 0.85
        obs[0:4, 2] = 0.05  # sub-saturation vertical rel_goal -> activates kp_z & kd_z
        obs[4:6, 2] = 0.35  # large vertical rel_goal -> saturates max_vz
        obs[6:8, 2] = -0.10  # descent goal -> keeps az_tot < G0 so max_tilt saturates deterministically
        obs[8:12, 2] = 0.0  # neutral rel_goal_z so floor_vz > vz_goal -> activates agl_floor_gain
        obs[8:12, 5] = 0.0  # calm vz so az_w is unclamped
        obs[:, 12:14] = 0.25  # non-zero wind -> activates k_wind

    with torch.no_grad():
        mean, _ = pol.forward(obs)
        prior_out = pol.control_prior(obs)
        assert torch.allclose(mean, prior_out, atol=1e-6)

    # 2. Gradients flow into ALL 13 learnable prior parameters + gain_modulator + backbone final layer
    loss = ((mean.detach() * 0.0 + pol.forward(obs)[0] - 0.1) ** 2).mean()
    loss.backward()

    for pname in (
        "raw_kp_pos",
        "raw_kp_vel",
        "raw_kp_z",
        "raw_kd_z",
        "raw_kp_att",
        "raw_kd_att",
        "raw_k_obs",
        "raw_max_speed",
        "raw_max_vz",
        "raw_max_tilt",
        "raw_cbf_dist",
        "raw_agl_gain",
        "raw_k_wind",
    ):
        p = getattr(pol.control_prior, pname)
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite grad for {pname}"
        assert float(p.grad.abs().item()) > 0.0, f"Zero grad for {pname}"

    mod_final = pol.control_prior.gain_modulator[-1]
    assert isinstance(mod_final, nn.Linear)
    assert mod_final.weight.grad is not None and float(mod_final.weight.grad.abs().sum().item()) > 0.0
    assert pol.backbone.actor_net[-1].weight.grad is not None
    assert float(pol.backbone.actor_net[-1].weight.grad.abs().sum().item()) > 0.0

    # 3. Roundtrip to_control_config() & apply_config_values() preserving optimizer param identity
    gains = pol.control_prior.effective_gains()
    assert len(gains) == 13
    mat = pol.to_control_config()
    for field_name in PRIOR_LEARNABLE_CONFIG_FIELDS:
        assert getattr(mat, field_name) == pytest.approx(getattr(cfg, field_name), abs=1e-4)
    assert mat.residual_scale == pytest.approx(cfg.residual_scale, abs=1e-4)

    opt = torch.optim.Adam(pol.parameters(), lr=1e-3)
    raw_speed_id = id(pol.control_prior.raw_max_speed)
    res_scale_id = id(pol.residual_scale)

    new_cfg = ControlEngineeringConfig(
        prior_kp_pos=0.60,
        prior_max_speed_mps=4.5,
        max_tilt_rad=0.52,
        cbf_safety_dist_m=5.2,
        agl_floor_gain=3.1,
        k_wind=0.70,
        residual_scale=0.80,
    )
    pol.apply_config_values(new_cfg)
    assert id(pol.control_prior.raw_max_speed) == raw_speed_id
    assert id(pol.residual_scale) == res_scale_id
    mat2 = pol.to_control_config()
    assert mat2.prior_max_speed_mps == pytest.approx(4.5, abs=1e-4)
    assert mat2.max_tilt_rad == pytest.approx(0.52, abs=1e-4)
    assert mat2.cbf_safety_dist_m == pytest.approx(5.2, abs=1e-4)
    assert mat2.agl_floor_gain == pytest.approx(3.1, abs=1e-4)
    assert mat2.k_wind == pytest.approx(0.70, abs=1e-4)
    assert mat2.residual_scale == pytest.approx(0.80, abs=1e-4)

    # Optimizer step still works cleanly after in-place parameter update
    opt.zero_grad()
    m2, v2 = pol.forward(obs)
    (m2.pow(2).mean() + v2.pow(2).mean()).backward()
    opt.step()

    # Check _zero_init_backbone_actor_head works with actor_head architectures (EdgeGRUPolicy)
    gru_pol = build_policy("edge_gru", 50, 4, hidden_dims=[32, 32], use_control_prior=True)
    assert isinstance(gru_pol, ControlAugmentedActorCritic)
    with torch.no_grad():
        gm, _ = gru_pol.forward(obs)
        gp = gru_pol.control_prior(obs)
    assert torch.allclose(gm, gp, atol=1e-6)


def test_torchscript_and_onnx_traceability_with_expanded_prior(tmp_path: Path) -> None:
    pol = build_policy("edge_mlp", obs_dim=50, action_dim=4, hidden_dims=[32, 32], use_control_prior=True)
    assert isinstance(pol, ControlAugmentedActorCritic)
    pol.eval()

    class _ActorOnlyWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.inner.actor_only(x)  # type: ignore[operator]

    wrapper = _ActorOnlyWrapper(pol).eval()
    dummy = torch.randn(2, 50)

    traced_prior = torch.jit.trace(pol.control_prior, dummy, check_trace=True)
    traced_full = torch.jit.trace(wrapper, dummy, check_trace=True)
    with torch.no_grad():
        ref_prior = pol.control_prior(dummy)
        ref_full = wrapper(dummy)
        assert torch.allclose(traced_prior(dummy), ref_prior, atol=1e-5)
        assert torch.allclose(traced_full(dummy), ref_full, atol=1e-5)

    onnx_path = tmp_path / "adaptive_prior.onnx"
    torch.onnx.export(
        wrapper,
        dummy[:1],
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        dynamo=False,
    )
    assert onnx_path.exists() and onnx_path.stat().st_size > 0


def test_adaptive_manager_selective_sync_override_nudging_and_reset() -> None:
    robot = get_default_robot()
    env = get_preset_by_id("urban_corridor")
    assert env is not None

    mgr = AdaptiveControlSettingsManager(robot=robot, env=env, task="obstacle_avoidance")
    pol = build_policy(
        "edge_mlp",
        50,
        4,
        hidden_dims=[32, 32],
        use_control_prior=True,
        control_mode=robot.control_mode,
        control_config=mgr.current_config,
    )
    assert isinstance(pol, ControlAugmentedActorCritic)

    # 1. Inject user override nudge (discrete dt=None) -> shifts both prior & non-prior fields
    before = mgr.current_config.to_dict()
    delta_fwd = mgr.apply_user_override_nudge(
        throttle=0.4,
        pitch=0.9,
        roll=0.2,
        yaw=0.5,
        state_dict={"min_lidar_m": 1.8, "agl_m": 2.2},
        rate=0.06,
        dt=None,
        policy=pol,
    )
    assert len(delta_fwd) > 0
    for k, dv in delta_fwd.items():
        assert abs(dv) <= 0.08 + 1e-6, f"Nudge delta {k}={dv} exceeded 0.08 cap"
    _assert_within_bounds(mgr.current_config)
    assert mgr.override_nudge_count == 1
    assert mgr.last_adaptation_source == "user_override_nudge"
    assert mgr.current_config.max_speed_mps > before["max_speed_mps"]
    assert mgr.current_config.kp_yaw > before["kp_yaw"]
    assert mgr.current_config.cbf_safety_dist_m > before["cbf_safety_dist_m"]

    # Policy parameters reflect nudged values in-place
    pol_cfg = pol.to_control_config()
    assert pol_cfg.prior_max_speed_mps == pytest.approx(mgr.current_config.prior_max_speed_mps, abs=1e-4)

    # 2. Field-selective sync_from_policy: mutate prior weights via optimizer/gradient and sync
    nudged_max_speed = mgr.current_config.max_speed_mps
    nudged_kp_yaw = mgr.current_config.kp_yaw
    nudged_cbf_gain = mgr.current_config.cbf_gain
    orig_min_agl = mgr.current_config.min_agl_m

    with torch.no_grad():
        pol.control_prior.raw_kp_vel.add_(0.25)
        pol.control_prior.raw_max_tilt.add_(0.25)
        pol.residual_scale.fill_(0.72)
    synced = mgr.sync_from_policy(pol)
    assert mgr.rl_update_count == 1
    assert mgr.last_adaptation_source == "rl_update"
    # Learnable prior fields updated:
    assert synced.kp_vel == pytest.approx(pol.to_control_config().kp_vel, abs=1e-5)
    assert synced.max_tilt_rad == pytest.approx(pol.to_control_config().max_tilt_rad, abs=1e-5)
    assert synced.residual_scale == pytest.approx(0.72, abs=1e-5)
    # Non-prior nudged & context fields preserved untouched!
    assert synced.max_speed_mps == pytest.approx(nudged_max_speed, abs=1e-7)
    assert synced.kp_yaw == pytest.approx(nudged_kp_yaw, abs=1e-7)
    assert synced.cbf_gain == pytest.approx(nudged_cbf_gain, abs=1e-7)
    assert synced.min_agl_m == pytest.approx(orig_min_agl, abs=1e-7)

    # 3. 30 Hz dt-scaled nudging is smooth and bounded even under sustained input
    delta_30hz = mgr.apply_user_override_nudge(
        throttle=0.0, pitch=1.0, roll=0.0, yaw=0.0, rate=0.04, dt=FIXED_CONTROL_DT, policy=pol
    )
    assert len(delta_30hz) > 0
    assert max(abs(v) for v in delta_30hz.values()) < max(abs(v) for v in delta_fwd.values())

    # 4. Hover/stabilize nudge & negative throttle low-AGL nudge
    d_hover = mgr.apply_user_override_nudge(throttle=0.0, pitch=0.0, roll=0.0, yaw=0.0, rate=0.05, dt=None, policy=pol)
    assert d_hover["kd_att"] > 0.0 and d_hover["kd_z"] > 0.0 and d_hover["prior_kp_pos"] < 0.0

    d_low_agl = mgr.apply_user_override_nudge(
        throttle=-0.8, pitch=0.0, roll=0.0, yaw=0.0, state_dict={"agl_m": 1.2}, rate=0.05, dt=None, policy=pol
    )
    assert d_low_agl["agl_floor_gain"] > 0.0

    # 5. Repeated extreme nudges stay strictly within CONTROL_SETTING_BOUNDS
    for _ in range(250):
        mgr.apply_user_override_nudge(throttle=1.0, pitch=1.0, roll=1.0, yaw=1.0, rate=0.08, dt=None, policy=pol)
    _assert_within_bounds(mgr.current_config)

    # 6. Reset to context restores base_config
    reset_cfg = mgr.reset_to_context(policy=pol)
    assert mgr.last_adaptation_source == "manual_reset"
    assert reset_cfg.to_dict() == pytest.approx(mgr.base_config.to_dict(), abs=1e-6)
    status = mgr.to_status_dict()
    assert status["adaptation_stats"]["rl_update_count"] == 1
    assert status["adaptation_stats"]["override_nudge_count"] > 1


def test_rl_training_shifts_control_prior_and_all_6_presets_reach_waypoint() -> None:
    robot = get_default_robot()
    # 1. Verify PPO updates measurably adapt DifferentiableControlPrior parameters
    env_corr = _calm_open_env()
    cfg = RLConfig(
        task="waypoint_nav",
        policy_type="edge_mlp",
        num_envs=2,
        rollout_steps=64,
        batch_size=64,
        hidden_dims=[32, 32],
        max_episode_steps=90,
        learning_rate=6e-4,
        use_control_prior=True,
        seed=42,
    )
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        trainer = HeadlessRLTrainer(robot, env_corr, cfg, models_dir=Path(td))
        res = trainer.train(total_steps=512, eval_episodes=2, eval_seed=100)
        assert res["ok"] is True
        assert res["trained_metrics"]["collision_rate"] == 0.0
        assert trainer.policy is not None
        adapted_dict = trainer.policy.to_control_config().to_dict()  # type: ignore[attr-defined]
        base_dict = ControlEngineeringConfig().to_dict()
        max_shift = max(abs(adapted_dict[f] - base_dict[f]) for f in PRIOR_LEARNABLE_CONFIG_FIELDS)
        assert max_shift > 1e-4

    # 2. All 6 GIS presets reach at least waypoints[1] cleanly with zero crashes and no 3/4-leg stall
    for preset_id in (
        "alpine_canyon",
        "urban_corridor",
        "industrial_warehouse",
        "coastal_harbor",
        "pine_forest",
        "mojave_test_range",
    ):
        env = get_preset_by_id(preset_id)
        assert env is not None
        ctx_cfg, _ = derive_context_control_config(robot, env, task="obstacle_avoidance")
        eng = PhysicsEngine(robot, env)
        eng.reset(seed=42)
        pol = build_policy(
            "edge_mlp",
            eng.obs_dim,
            eng.action_dim,
            hidden_dims=[64, 64],
            use_control_prior=True,
            control_mode=robot.control_mode,
        )
        assert isinstance(pol, ControlAugmentedActorCritic)
        pol.apply_config_values(ctx_cfg)

        obs = eng.get_obs()
        wp_reached = False
        for _ in range(700):
            with torch.no_grad():
                act = pol.actor_only(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
            obs, sd = eng.step(act, dt=FIXED_CONTROL_DT, fixed_step=True)
            assert not sd["crashed"], f"{preset_id} crashed: {sd['crash_reason']}"
            if any(ev.get("kind") == "waypoint_reached" for ev in sd.get("events", [])):
                wp_reached = True
                break
        assert wp_reached, f"{preset_id} stalled short of waypoints[1] (dist={sd['dist_goal_m']:.2f}m)"
