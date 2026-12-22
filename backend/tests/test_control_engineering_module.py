"""Tests for DroneLab's dynamic-system control engineering module and LoRA pipeline."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.catalog import get_default_robot
from backend.control import (
    CascadedDynamicController,
    ControlAugmentedActorCritic,
    ControlEngineeringConfig,
    DifferentiableControlPrior,
    StructuredControlCommand,
    StructuredDroneState,
    StructuredLLMControlBridge,
    build_lidar_dirs_body,
    is_aerial_control_robot,
)
from backend.gis import get_preset_by_id
from backend.physics.constants import FIXED_CONTROL_DT, G0
from backend.physics.control_mixer import ControlMixer
from backend.physics.engine import PhysicsEngine
from backend.rl.dataset import DatasetPipeline
from backend.rl.headless_trainer import HeadlessRLTrainer, evaluate_policy
from backend.rl.llm_control_trainer import collect_structured_control_sft_dataset
from backend.rl.local_llm_experiment import DEFAULT_LOCAL_1B_MODEL_ID, run_local_1b_experiment
from backend.rl.policies import build_policy, export_edge_model, load_edge_policy
from backend.rl.trainer import OnlineRLManager
from backend.schemas.models import (
    BuildingSpec,
    EnvironmentSpec,
    PhysicsParams,
    RLConfig,
    SimStateSnapshot,
    TerrainData,
)


def _flat_env(wind=(0.0, 0.0, 0.0), spawn=(0.0, 0.0, 5.0), goal=(16.0, 8.0, 6.0), buildings=None) -> EnvironmentSpec:
    g = 33
    return EnvironmentSpec(
        id="ctrl_test_flat",
        name="Control Test Flat",
        terrain=TerrainData(
            grid_size=g,
            size_m=120.0,
            min_height_m=0.0,
            max_height_m=0.0,
            heights=[0.0] * (g * g),
        ),
        physics=PhysicsParams(
            wind_mps=list(wind),
            turbulence_intensity=0.05,
            ground_effect_enabled=True,
        ),
        buildings=buildings or [],
        spawn_position=list(spawn),
        waypoints=[list(spawn), list(goal)],
    )


def _euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def test_engine_exposes_acceleration_matching_finite_diff() -> None:
    robot = get_default_robot()
    eng = PhysicsEngine(robot, _flat_env())
    eng.reset(seed=42)
    prev_v = eng.vel.copy()
    _, sd = eng.step([0.35, 0.0, 0.15, 0.0], dt=FIXED_CONTROL_DT, fixed_step=True)
    assert "acceleration" in sd
    fd_acc = (eng.vel - prev_v) / FIXED_CONTROL_DT
    assert np.allclose(sd["acceleration"], fd_acc, atol=1e-2)
    snap = SimStateSnapshot(**sd)
    assert len(snap.acceleration) == 3
    assert np.allclose(snap.acceleration, fd_acc, atol=1e-2)


def test_control_mixer_ctbr_tilt_comp_and_direct_motor_hover_neutral() -> None:
    robot = get_default_robot()
    assert is_aerial_control_robot(robot) is True

    mixer_ctbr = ControlMixer(robot)
    q_level = _euler_to_quat(0.0, 0.0, 0.0)
    q_tilted = _euler_to_quat(0.42, 0.0, 0.0)
    omega0 = np.zeros(3, dtype=np.float64)
    cmds_level = mixer_ctbr.mix(np.array([0.0, 0.0, 0.0, 0.0]), q_level, omega0, FIXED_CONTROL_DT)
    cmds_tilted = mixer_ctbr.mix(np.array([0.0, 0.0, 0.0, 0.0]), q_tilted, omega0, FIXED_CONTROL_DT)
    assert float(np.mean(cmds_tilted)) > float(np.mean(cmds_level)) + 0.01

    # direct_motor action=0 must center on hover thrust (not drop immediately to the ground)
    robot_dm = robot.model_copy(update={"control_mode": "direct_motor"})
    eng = PhysicsEngine(robot_dm, _flat_env(spawn=(0.0, 0.0, 6.0)))
    z0 = float(eng.pos[2])
    for _ in range(90):
        _, sd = eng.step([0.0, 0.0, 0.0, 0.0], dt=FIXED_CONTROL_DT, fixed_step=True)
        assert not sd["crashed"]
    assert abs(float(eng.pos[2]) - z0) < 1.2


@pytest.mark.parametrize("control_mode", ["ctbr", "attitude"])
def test_cascaded_controller_stability_wind_obstacles_and_low_agl(control_mode: str) -> None:
    robot = get_default_robot().model_copy(update={"control_mode": control_mode})
    # 1. Wind + urban_corridor obstacle avoidance
    env = get_preset_by_id("urban_corridor").model_copy(deep=True)
    env.physics.wind_mps = [3.0, -2.0, 0.5]
    eng = PhysicsEngine(robot, env)
    eng.reset(seed=42)
    ctrl = CascadedDynamicController(control_mode=control_mode)
    last_a = np.zeros(4, dtype=np.float32)
    prev_v = eng.vel.copy()
    min_agl = 999.0
    reached_wp = False
    for _ in range(210):
        sd = eng.get_state_dict()
        agl = float(eng.pos[2]) - eng.terrain_height(float(eng.pos[0]), float(eng.pos[1]))
        st = StructuredDroneState.from_state_dict(
            sd, agl_m=agl, last_action=last_a, control_mode=control_mode, prev_vel=prev_v
        )
        prev_v = eng.vel.copy()
        a = ctrl.compute_action(st)
        last_a = a
        _, sd2 = eng.step(a, dt=FIXED_CONTROL_DT, fixed_step=True)
        assert np.all(np.isfinite(sd2["position"]))
        assert not sd2["crashed"], f"Crashed in {control_mode}: {sd2['crash_reason']}"
        min_agl = min(min_agl, float(eng.pos[2]) - eng.terrain_height(float(eng.pos[0]), float(eng.pos[1])))
        if any(e.get("kind") == "waypoint_reached" for e in sd2.get("events", [])):
            reached_wp = True
    assert min_agl >= 1.2
    assert reached_wp or float(np.linalg.norm(eng.pos - np.array(env.spawn_position))) > 3.0

    # 2. Low-AGL recovery from z=0.8m
    eng_low = PhysicsEngine(robot, _flat_env(spawn=(0.0, 0.0, 0.8), goal=(8.0, 0.0, 5.0)))
    eng_low.reset(seed=7)
    eng_low.pos[2] = 0.8
    eng_low.vel[2] = -1.5
    last_a = np.zeros(4, dtype=np.float32)
    prev_v = eng_low.vel.copy()
    for _ in range(120):
        sd = eng_low.get_state_dict()
        st = StructuredDroneState.from_state_dict(
            sd, agl_m=float(eng_low.pos[2]), last_action=last_a, control_mode=control_mode, prev_vel=prev_v
        )
        prev_v = eng_low.vel.copy()
        a = ctrl.compute_action(st)
        last_a = a
        _, sd2 = eng_low.step(a, dt=FIXED_CONTROL_DT, fixed_step=True)
        assert not sd2["crashed"]
    assert float(eng_low.pos[2]) > 2.0


@pytest.mark.parametrize("control_mode", ["ctbr", "attitude"])
def test_control_augmented_policy_step0_zero_crashes_and_online_manager(control_mode: str, tmp_path: Path) -> None:
    robot = get_default_robot().model_copy(update={"control_mode": control_mode})
    env = get_preset_by_id("urban_corridor")
    eng = PhysicsEngine(robot, env)
    eng.reset(seed=42)

    pol = build_policy(
        "edge_mlp",
        eng.obs_dim,
        eng.action_dim,
        hidden_dims=[64, 64],
        use_control_prior=True,
        control_mode=control_mode,
    )
    assert isinstance(pol, ControlAugmentedActorCritic)

    # Step 0 exact equality with control_prior (zero-initialized residual actor head)
    obs_t = torch.as_tensor(eng.get_obs(), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        mean, _ = pol.forward(obs_t)
        prior = pol.control_prior(obs_t)
    assert torch.allclose(mean, prior, atol=1e-6)

    # 150 steps inside PhysicsEngine with zero RL updates -> 0 crashes
    obs = eng.get_obs()
    for _ in range(150):
        with torch.no_grad():
            a, _, _ = pol.act(torch.as_tensor(obs).unsqueeze(0), deterministic=True)
        obs, sd = eng.step(a.squeeze(0).numpy(), dt=FIXED_CONTROL_DT, fixed_step=True)
        assert not sd["crashed"], f"Step-0 crash in {control_mode}: {sd['crash_reason']}"

    # OnlineRLManager with train_enabled=True and default use_control_prior=True -> 150 steps, 0 crashes
    eng_m = PhysicsEngine(robot, env)
    eng_m.reset(seed=42)
    ds = DatasetPipeline(jsonl_path=tmp_path / "online.jsonl", exports_dir=tmp_path / "exp")
    mgr = OnlineRLManager(
        engine=eng_m,
        dataset=ds,
        config=RLConfig(device="cpu", use_control_prior=True, hidden_dims=[64, 64], rollout_steps=64),
    )
    assert mgr.control_prior_active is True
    assert mgr._obs_rms is not None
    crashes = 0
    for _ in range(150):
        frame = mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
        if frame["state"]["crashed"]:
            crashes += 1
    assert crashes == 0


def test_control_augmented_gradients_flow_to_both_backbone_and_prior() -> None:
    pol = build_policy(
        "edge_mlp",
        50,
        4,
        hidden_dims=[64, 64],
        use_control_prior=True,
        control_mode="ctbr",
    )
    assert isinstance(pol, ControlAugmentedActorCritic)
    x = torch.randn(8, 50)
    mean, val = pol(x)
    loss = ((mean - 0.15) ** 2).mean() + 0.1 * (val ** 2).mean()
    loss.backward()

    # Check gradients into embedded control_prior learnable gains
    prior_grads = {
        name: p.grad for name, p in pol.control_prior.named_parameters() if p.requires_grad
    }
    assert any(g is not None and torch.isfinite(g).all() and float(g.abs().sum().item()) > 0.0 for g in prior_grads.values())

    # Check gradients into neural backbone final actor layer on step 0
    last_w = pol.backbone.actor_net[-1].weight
    assert last_w.grad is not None
    assert torch.isfinite(last_w.grad).all()
    assert float(last_w.grad.abs().sum().item()) > 0.0


@pytest.mark.parametrize("arch", ["edge_mlp", "edge_gru", "lidar_cnn", "hf_backbone_adapter"])
def test_control_augmented_export_load_and_jit_roundtrip(arch: str, tmp_path: Path) -> None:
    pol = build_policy(
        arch,
        50,
        4,
        hidden_dims=[64, 64],
        use_control_prior=True,
        control_mode="ctbr",
    )
    assert isinstance(pol, ControlAugmentedActorCritic)
    obs_mean = np.linspace(-0.2, 0.2, 50, dtype=np.float32)
    obs_std = np.linspace(0.6, 1.8, 50, dtype=np.float32)
    pol.set_obs_normalization(obs_mean, obs_std)

    exported = export_edge_model(
        pol,
        obs_dim=50,
        output_dir=tmp_path,
        filename_prefix=f"ctrl_{arch}",
        precision="fp32",
        obs_mean=obs_mean,
        obs_std=obs_std,
    )
    assert exported["ok"] is True
    assert Path(exported["torchscript"]).exists()
    assert Path(exported["safetensors"]).exists()
    assert Path(exported["manifest_path"]).exists()

    mf = json.loads(Path(exported["manifest_path"]).read_text(encoding="utf-8"))
    assert mf["use_control_prior"] is True
    assert mf["control_mode"] == "ctbr"
    assert mf["policy_type"] == arch

    x = torch.randn(3, 50)
    with torch.no_grad():
        ref_out = pol.actor_only(x)

    for p in (exported["safetensors"], exported["torchscript"], exported["manifest_path"]):
        loaded, loaded_rms, loaded_mf = load_edge_policy(p)
        assert isinstance(loaded, ControlAugmentedActorCritic)
        assert loaded_mf["use_control_prior"] is True
        assert loaded_rms is not None
        with torch.no_grad():
            got = loaded.actor_only(x)
        assert torch.allclose(ref_out, got, atol=1e-5)

    # Verify raw TorchScript trace runs cleanly standalone
    traced = torch.jit.load(exported["torchscript"], map_location="cpu")
    with torch.no_grad():
        traced_out = traced(x)
    assert torch.allclose(ref_out, traced_out, atol=1e-5)


def test_headless_rl_trainer_with_control_prior_and_reload(tmp_path: Path) -> None:
    robot = get_default_robot()  # default ctbr
    env = _flat_env(
        wind=(0.5, -0.3, 0.0),
        spawn=(0.0, 0.0, 5.0),
        goal=(16.0, 0.0, 6.0),
        buildings=[
            BuildingSpec(id="p1", position=[10.0, 4.5, 0.0], size=[2.5, 2.5, 12.0]),
            BuildingSpec(id="p2", position=[10.0, -4.5, 0.0], size=[2.5, 2.5, 12.0]),
        ],
    )
    cfg = RLConfig(
        task="obstacle_avoidance",
        policy_type="edge_mlp",
        num_envs=4,
        rollout_steps=64,
        batch_size=64,
        hidden_dims=[64, 64],
        max_episode_steps=90,
        learning_rate=4e-4,
        use_control_prior=True,
        seed=42,
    )
    trainer = HeadlessRLTrainer(robot, env, cfg, models_dir=tmp_path / "models")
    res = trainer.train(total_steps=512, eval_episodes=2, eval_seed=100)
    assert res["ok"] is True
    assert res["use_control_prior"] is True
    assert res["baseline_metrics"]["collision_rate"] == 0.0
    assert res["trained_metrics"]["collision_rate"] == 0.0

    loaded_pol, loaded_rms, _ = load_edge_policy(res["exported"]["safetensors"])
    assert isinstance(loaded_pol, ControlAugmentedActorCritic)
    eval_re = evaluate_policy(
        loaded_pol, env, robot, num_episodes=2, seed=100, task="obstacle_avoidance", obs_rms=loaded_rms, max_episode_steps=90
    )
    assert eval_re["mean_return"] == pytest.approx(res["trained_metrics"]["mean_return"], abs=1e-4)


def test_structured_llm_bridge_prompt_parsing_and_mock_experiment(tmp_path: Path) -> None:
    robot = get_default_robot()
    env = get_preset_by_id("urban_corridor")
    eng = PhysicsEngine(robot, env)
    eng.reset(seed=42)
    _, sd = eng.step([0.0, 0.0, 0.0, 0.0])
    st = StructuredDroneState.from_state_dict(
        sd,
        agl_m=float(eng.pos[2]),
        last_action=[0.0, 0.0, 0.0, 0.0],
        control_mode="ctbr",
    )
    bridge = StructuredLLMControlBridge(control_mode="ctbr")
    prompt = bridge.format_prompt(st, env_name="urban_corridor", step_idx=10)
    for key in (
        "position_m=",
        "goal_position_m=",
        "rel_goal_m=",
        "velocity_mps=",
        "acceleration_mps2=",
        "attitude_deg=",
        "angular_velocity_radps=",
        "agl_m=",
        "lidar_8sector_m=",
        "last_action=",
    ):
        assert key in prompt

    # Structured JSON parsing + clamping
    cmd, ok, kind, err = bridge.parse_command(
        '```json\n{"mode":"goto_waypoint","vx":12.0,"vy":-1.0,"vz":0.5,"ax_ff":0.2,"ay_ff":0.0,"az_ff":0.1,"yaw_rate":0.3}\n```'
    )
    assert ok is True and kind == "structured" and err == ""
    assert math.hypot(cmd.vx, cmd.vy) <= bridge.config.max_speed_mps + 1e-6

    # Legacy fallback
    cmd_l, ok_l, kind_l, _ = bridge.parse_command('{"throttle": 0.2, "roll": 0.0, "pitch": 0.4, "yaw": 0.0}')
    assert ok_l is True and kind_l == "legacy_direct"
    assert cmd_l.vx > 0.5

    # Invalid / NaN / bool -> safe hover fallback
    for bad in ("", "oops", '{"vx": NaN, "vy": 0, "vz": 0}', '{"vx": true, "vy": 0, "vz": 0}'):
        cmd_b, ok_b, kind_b, _ = bridge.parse_command(bad)
        assert ok_b is False and kind_b == "fallback_hover"
        assert cmd_b.mode == "hover"

    # End-to-end mocked experiment with control bridge
    class _StructuredMockRunner:
        model_id = DEFAULT_LOCAL_1B_MODEL_ID
        architecture = "Qwen2ForCausalLM"
        param_count = 1_543_714_304
        dtype = "torch.bfloat16"
        device = "mps"
        load_time_s = 0.01
        lora_adapter_path = "/tmp/mock_lora"
        hardware_constraints: List[str] = []

        def generate(self, prompt: str, max_new_tokens: int = 96) -> Tuple[str, int, float]:
            return (
                json.dumps(
                    {
                        "mode": "goto_waypoint",
                        "vx": 2.5,
                        "vy": 1.0,
                        "vz": 0.4,
                        "ax_ff": 0.2,
                        "ay_ff": 0.1,
                        "az_ff": 0.0,
                        "yaw_rate": 0.0,
                    }
                ),
                32,
                15.0,
            )

    ds = DatasetPipeline(jsonl_path=tmp_path / "bridge.jsonl", exports_dir=tmp_path / "exp")
    rep = run_local_1b_experiment(
        use_control_bridge=True,
        max_steps=60,
        decision_stride=10,
        run_bc_distill=False,
        dataset_pipeline=ds,
        report_dir=tmp_path / "runs",
        model_runner=_StructuredMockRunner(),
    )
    assert rep["use_control_bridge"] is True
    assert rep["structured_json_rate"] == 1.0
    assert rep["collisions"] == 0
    assert rep["min_agl_m"] >= 1.2
    assert rep["goal_progress_m"] > 0.0


def test_collect_structured_control_sft_dataset_schema_and_scenarios() -> None:
    data = collect_structured_control_sft_dataset(num_examples=24, seed=42)
    assert len(data) == 24
    bridge = StructuredLLMControlBridge()
    scenarios = set()
    for row in data:
        scenarios.add(row["scenario"])
        assert "acceleration_mps2=" in row["prompt"]
        assert "lidar_8sector_m=" in row["prompt"]
        cmd, ok, kind, err = bridge.parse_command(row["target_json"])
        assert ok is True and kind == "structured" and err == ""
        assert cmd.mode in ("hover", "track_velocity", "track_accel", "avoid_obstacle", "goto_waypoint")
    assert len(scenarios) >= 4


def test_control_status_api_endpoint() -> None:
    from backend.main import app

    client = TestClient(app)
    resp = client.get("/api/rl/control-status")
    assert resp.status_code == 200
    body = resp.json()
    assert "control_prior_active" in body
    assert "lora_adapter_ready" in body
    assert "use_control_prior" in body
