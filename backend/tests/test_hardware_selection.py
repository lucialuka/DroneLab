"""Tests for Milestone M3: schemas, hardware-aware selector, trainer adaptive wiring,
episode lifecycle / preview continuity, all-6-preset default OnlineRLManager navigation,
and ModelManager 2B parameter cap rejection."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch

from backend.catalog import get_default_robot, get_robot_by_id
from backend.control import CONTROL_SETTING_BOUNDS, ControlAugmentedActorCritic
from backend.gis import get_preset_by_id
from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.engine import PhysicsEngine
from backend.rl.dataset import DatasetPipeline
from backend.rl.hardware_selector import (
    probe_hardware_capabilities,
    resolve_model_selection,
    select_default_model,
)
from backend.rl.headless_trainer import HeadlessRLTrainer
from backend.rl.model_manager import ModelManager
from backend.rl.policies import build_policy, export_edge_model, load_edge_policy
from backend.rl.trainer import OnlineRLManager
from backend.schemas.models import (
    ControlNudgeRequest,
    EnvironmentSpec,
    ModelSelectRequest,
    MultiModelEvalRequest,
    PhysicsParams,
    RLConfig,
    TerrainData,
)


def _flat_open_env(env_id: str = "m3_open_flat", wind=(0.0, 0.0, 0.0)) -> EnvironmentSpec:
    g = 33
    return EnvironmentSpec(
        id=env_id,
        name="M3 Open Flat",
        terrain=TerrainData(
            grid_size=g,
            size_m=120.0,
            min_height_m=0.0,
            max_height_m=0.0,
            heights=[0.0] * (g * g),
        ),
        physics=PhysicsParams(
            air_density_kgm3=1.225,
            wind_mps=list(wind),
            turbulence_intensity=0.02,
            ground_effect_enabled=True,
        ),
        buildings=[],
        trees=[],
        spawn_position=[0.0, 0.0, 5.0],
        waypoints=[[0.0, 0.0, 5.0], [22.0, 0.0, 6.0]],
    )


def test_hardware_probe_overrides_and_deterministic_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DRONELAB_DEFAULT_MODEL_ID", raising=False)
    monkeypatch.delenv("DRONELAB_NPU_BACKEND", raising=False)

    # 1. Edge NPU override WITHOUT npu_backend or robot MUST resolve to npu_edge / npu / edge_mlp
    hw_npu = probe_hardware_capabilities(
        overrides={
            "npu_available": True,
            "npu_backend": None,
            "mps_available": False,
            "cuda_available": False,
            "total_ram_gb": 8.0,
            "available_ram_gb": 5.0,
        },
        robot=None,
    )
    assert hw_npu.gpu_backend == "none"
    assert hw_npu.accelerator_tier == "npu_edge"
    assert hw_npu.effective_device == "npu"
    dec_npu = select_default_model(hw_npu)
    assert dec_npu.model_id == "edge_mlp"
    assert dec_npu.family == "neural_policy"
    assert dec_npu.within_2b_cap is True

    # Also check robot.edge_target Hailo detection
    robot_hailo = get_default_robot()
    robot_hailo.edge_target.device_name = "Hailo-8 NPU"
    hw_hailo = probe_hardware_capabilities(
        overrides={"mps_available": False, "cuda_available": False, "total_ram_gb": 8.0, "available_ram_gb": 5.0},
        robot=robot_hailo,
    )
    assert hw_hailo.npu_available is True
    assert hw_hailo.npu_backend == "hailo"
    assert hw_hailo.accelerator_tier == "npu_edge"
    assert select_default_model(hw_hailo).model_id == "edge_mlp"

    # 2. Apple M4 16 GB MPS -> decision_transformer (avail >= 5 GB) vs edge_gru (avail < 5 GB)
    hw_m4 = probe_hardware_capabilities(
        overrides={
            "mps_available": True,
            "cuda_available": False,
            "npu_available": True,
            "npu_backend": "apple_ane",
            "total_ram_gb": 16.0,
            "available_ram_gb": 8.5,
        }
    )
    assert hw_m4.gpu_backend == "mps"
    assert hw_m4.accelerator_tier == "unified_mps_16gb"
    assert hw_m4.effective_device == "mps"
    dec_m4 = select_default_model(hw_m4, target_sim_hz=30)
    assert dec_m4.model_id == "decision_transformer"
    assert dec_m4.family == "decision_model"
    assert dec_m4.device == "cpu"
    assert select_default_model(hw_m4, target_sim_hz=5).device == "mps"

    hw_mps_low = probe_hardware_capabilities(
        overrides={
            "mps_available": True,
            "cuda_available": False,
            "npu_available": True,
            "npu_backend": "apple_ane",
            "total_ram_gb": 16.0,
            "available_ram_gb": 3.8,
        }
    )
    assert hw_mps_low.accelerator_tier == "unified_mps_low_mem"
    assert select_default_model(hw_mps_low).model_id == "edge_gru"

    # 3. CUDA high-VRAM -> decision_transformer at 30 Hz, Qwen 1.5B at <= 5 Hz
    hw_cuda = probe_hardware_capabilities(
        overrides={
            "cuda_available": True,
            "cuda_vram_gb": 16.0,
            "mps_available": False,
            "npu_available": False,
            "total_ram_gb": 32.0,
            "available_ram_gb": 20.0,
        }
    )
    assert hw_cuda.gpu_backend == "cuda"
    assert hw_cuda.accelerator_tier == "cuda_high_vram"
    assert hw_cuda.effective_device == "cuda"
    dec_cuda_rt = select_default_model(hw_cuda, target_sim_hz=30)
    assert dec_cuda_rt.model_id == "decision_transformer"
    assert dec_cuda_rt.device == "cuda"
    dec_cuda_slow = select_default_model(hw_cuda, target_sim_hz=5)
    assert dec_cuda_slow.model_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert dec_cuda_slow.family == "hf_llm"

    # 4. Standard CPU & Constrained CPU
    hw_cpu_std = probe_hardware_capabilities(
        overrides={
            "cuda_available": False,
            "mps_available": False,
            "npu_available": False,
            "npu_backend": None,
            "total_ram_gb": 16.0,
            "available_ram_gb": 10.0,
        }
    )
    assert hw_cpu_std.accelerator_tier == "cpu_standard"
    assert hw_cpu_std.effective_device == "cpu"
    assert select_default_model(hw_cpu_std).model_id == "tcn_decision"

    hw_cpu_low = probe_hardware_capabilities(
        overrides={
            "cuda_available": False,
            "mps_available": False,
            "npu_available": False,
            "npu_backend": None,
            "total_ram_gb": 4.0,
            "available_ram_gb": 1.8,
        }
    )
    assert hw_cpu_low.accelerator_tier == "cpu_constrained"
    assert select_default_model(hw_cpu_low).model_id == "edge_mlp"

    # 5. family_hint="hf_llm" across hardware profiles
    assert select_default_model(hw_cuda, family_hint="hf_llm").model_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert select_default_model(hw_m4, family_hint="hf_llm", lora_ready=True).model_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert select_default_model(hw_m4, family_hint="hf_llm", lora_ready=False).model_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert select_default_model(hw_cpu_std, family_hint="hf_llm").model_id == "HuggingFaceTB/SmolLM2-360M-Instruct"
    assert select_default_model(hw_cpu_low, family_hint="hf_llm").model_id == "HuggingFaceTB/SmolLM2-360M-Instruct"

    # 6. DRONELAB_DEFAULT_MODEL_ID system setting override
    monkeypatch.setenv("DRONELAB_DEFAULT_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
    dec_sys = select_default_model(hw_m4, family_hint="hf_llm")
    assert dec_sys.model_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert dec_sys.reason == "system_setting_default"
    # Ignored when it doesn't fit available RAM
    dec_sys_low = select_default_model(hw_cpu_low, family_hint="hf_llm")
    assert dec_sys_low.model_id == "HuggingFaceTB/SmolLM2-360M-Instruct"


def test_resolve_model_selection_explicit_compat_and_schemas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DRONELAB_DEFAULT_MODEL_ID", raising=False)

    # New RLConfig defaults and schemas
    default_cfg = RLConfig()
    assert default_cfg.max_episode_steps == 1500
    assert default_cfg.model_selection_mode == "auto"
    assert default_cfg.selected_model_id is None
    assert default_cfg.adaptive_control_enabled is True
    assert RLConfig(max_episode_steps=90).max_episode_steps == 90

    sel_req = ModelSelectRequest()
    nudge_req = ControlNudgeRequest(pitch=0.5)
    eval_req = MultiModelEvalRequest()
    assert sel_req.selection_mode == "auto"
    assert nudge_req.pitch == 0.5
    assert eval_req.include_hardware_default is True

    hw_m4 = probe_hardware_capabilities(
        overrides={
            "mps_available": True,
            "cuda_available": False,
            "npu_available": True,
            "npu_backend": "apple_ane",
            "total_ram_gb": 16.0,
            "available_ram_gb": 9.0,
        }
    )

    # RLConfig(policy_type="edge_mlp") without model_selection_mode MUST preserve "edge_mlp"
    compat_cfg = RLConfig(policy_type="edge_mlp", max_episode_steps=90)
    dec_compat = resolve_model_selection(rl_config=compat_cfg, hardware=hw_m4)
    assert dec_compat.model_id == "edge_mlp"
    assert dec_compat.reason == "rl_config_explicit_policy_type_preserved"

    # Default RLConfig() without policy_type in model_fields_set uses hardware auto selection
    auto_cfg = RLConfig()
    dec_auto = resolve_model_selection(rl_config=auto_cfg, hardware=hw_m4)
    assert dec_auto.model_id == "decision_transformer"
    assert dec_auto.selection_mode == "auto"

    # force_auto overrides even when policy_type was set
    dec_force = resolve_model_selection(rl_config=compat_cfg, hardware=hw_m4, force_auto=True)
    assert dec_force.model_id == "decision_transformer"

    # Explicit engineer selection
    dec_exp = resolve_model_selection(
        selection_mode="explicit",
        model_id="Qwen/Qwen3-0.6B",
        hardware=hw_m4,
    )
    assert dec_exp.selection_mode == "explicit"
    assert dec_exp.model_id == "Qwen/Qwen3-0.6B"
    assert dec_exp.family == "hf_llm"
    assert dec_exp.within_2b_cap is True

    # >2B explicit rejection
    with pytest.raises(ValueError, match="2B"):
        resolve_model_selection(
            selection_mode="explicit",
            model_id="meta-llama/Llama-3.1-8B-Instruct",
            hardware=hw_m4,
        )


def test_online_rl_manager_adaptive_nudge_sync_load_and_preview_vs_timeout(tmp_path: Path) -> None:
    robot = get_default_robot()
    env_calm = _flat_open_env("m3_calm")
    eng = PhysicsEngine(robot, env_calm)
    ds = DatasetPipeline(jsonl_path=tmp_path / "online.jsonl", exports_dir=tmp_path / "exports")

    mgr = OnlineRLManager(
        engine=eng,
        dataset=ds,
        config=RLConfig(
            algorithm="ppo",
            policy_type="edge_mlp",
            rollout_steps=16,
            batch_size=8,
            hidden_dims=[32, 32],
            max_episode_steps=20,
            reset_on_timeout=True,
            device="cpu",
            seed=42,
        ),
    )
    assert mgr.control_prior_active is True
    base_calm = mgr.adaptive_ctrl.current_config.to_dict()

    # Context switching updates adaptive control settings
    heavy = get_robot_by_id("agri_octocopter_25kg")
    assert heavy is not None
    eng.set_robot(heavy)
    mgr.on_robot_changed(heavy)
    heavy_cfg = mgr.adaptive_ctrl.current_config.to_dict()
    assert heavy_cfg["cbf_safety_dist_m"] > base_calm["cbf_safety_dist_m"]

    env_windy = _flat_open_env("m3_windy", wind=(6.0, 2.0, 0.0))
    eng.set_environment(env_windy)
    mgr.on_env_changed(env_windy)
    windy_cfg = mgr.adaptive_ctrl.current_config.to_dict()
    assert windy_cfg["k_wind"] > base_calm["k_wind"]

    # Switch back to default robot & calm env for fast PPO/nudge test
    eng.set_robot(robot)
    mgr.on_robot_changed(robot)
    eng.set_environment(env_calm)
    mgr.on_env_changed(env_calm)

    # Task update re-derives context
    mgr.update_config(
        RLConfig(
            algorithm="ppo",
            policy_type="edge_mlp",
            task="waypoint_nav",
            rollout_steps=16,
            batch_size=8,
            hidden_dims=[32, 32],
            max_episode_steps=20,
            reset_on_timeout=True,
            device="cpu",
            seed=42,
        )
    )
    assert mgr.adaptive_ctrl.context_key.endswith("|waypoint_nav")

    # 1. Preview mode (train_enabled=False) must NOT reset past max_episode_steps=20
    mgr.start_preview()
    for _ in range(45):
        fr_prev = mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=False)
        assert fr_prev["state"]["crashed"] is False
    assert mgr.episode == 0
    assert mgr.episode_step == 45

    # Reset cleanly and verify bounded manual nudge in step_once
    mgr.reset_episode()
    pre_max_speed = mgr.adaptive_ctrl.current_config.max_speed_mps
    pre_kp_yaw = mgr.adaptive_ctrl.current_config.kp_yaw

    mgr.set_manual_control(active=True, throttle=0.5, pitch=0.9, roll=0.2, yaw=0.7, sticky=True)
    for _ in range(5):
        fr_man = mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
        assert fr_man["control_source"] == "human_override"
    assert mgr.adaptive_ctrl.override_nudge_count == 5
    nudged_max_speed = mgr.adaptive_ctrl.current_config.max_speed_mps
    nudged_kp_yaw = mgr.adaptive_ctrl.current_config.kp_yaw
    assert nudged_max_speed > pre_max_speed
    assert nudged_kp_yaw > pre_kp_yaw
    for key, (lo, hi) in CONTROL_SETTING_BOUNDS.items():
        val = float(mgr.adaptive_ctrl.current_config.to_dict()[key])
        assert lo - 1e-6 <= val <= hi + 1e-6

    # Release manual override and continue AI steps past PPO update & episode_timeout (step 20)
    mgr.set_manual_control(active=False, sticky=False)
    timeout_events = []
    for _ in range(18):
        fr_ai = mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
        for ev in fr_ai.get("events", []):
            if ev.get("kind") == "episode_timeout":
                timeout_events.append(ev)

    assert len(timeout_events) == 1
    assert timeout_events[0]["reason"] == "max_episode_steps"
    assert timeout_events[0]["max_episode_steps"] == 20
    assert mgr.episode == 1
    assert mgr.adaptive_ctrl.rl_update_count >= 1
    # Nudged non-prior fields were NOT reset by subsequent AI steps / PPO sync
    assert mgr.adaptive_ctrl.current_config.max_speed_mps == pytest.approx(nudged_max_speed, abs=1e-6)
    assert mgr.adaptive_ctrl.current_config.kp_yaw == pytest.approx(nudged_kp_yaw, abs=1e-6)

    # Checkpoint saves control_config
    ckpt = mgr.save_checkpoint(tag="m3test")
    assert Path(ckpt).exists()
    loaded_ckpt = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert "control_config" in loaded_ckpt
    assert loaded_ckpt["control_config"]["max_speed_mps"] == pytest.approx(nudged_max_speed, abs=1e-5)

    # load_eval_policy supports decision_transformer & tcn_decision and restores control_config
    for arch in ("decision_transformer", "tcn_decision"):
        pol = build_policy(
            arch,
            obs_dim=eng.obs_dim,
            action_dim=eng.action_dim,
            hidden_dims=[32, 32],
            use_control_prior=True,
            control_config=mgr.adaptive_ctrl.current_config,
        )
        exp = export_edge_model(
            pol,
            obs_dim=eng.obs_dim,
            output_dir=tmp_path,
            filename_prefix=f"m3_load_{arch}",
            control_config=mgr.adaptive_ctrl.current_config,
        )
        load_res = mgr.load_eval_policy(exp["safetensors"])
        assert load_res["ok"] is True
        assert mgr.config.policy_type == arch
        assert mgr.adaptive_ctrl.current_config.max_speed_mps == pytest.approx(nudged_max_speed, abs=1e-4)

    mgr.stop()


def test_headless_trainer_persists_adapted_control_config(tmp_path: Path) -> None:
    robot = get_default_robot()
    env = _flat_open_env("m3_headless_windy", wind=(4.5, 1.0, 0.0))
    cfg = RLConfig(
        task="waypoint_nav",
        policy_type="tcn_decision",
        num_envs=2,
        rollout_steps=32,
        batch_size=32,
        hidden_dims=[32, 32],
        max_episode_steps=90,
        control_config={"max_speed_mps": 7.7},
        seed=42,
    )
    trainer = HeadlessRLTrainer(robot, env, cfg, models_dir=tmp_path / "models")
    res = trainer.train(total_steps=128, eval_episodes=1, eval_seed=100)
    assert res["ok"] is True
    assert res["policy_type"] == "tcn_decision"
    assert res["control_config"]["max_speed_mps"] == pytest.approx(7.7, abs=1e-5)

    ckpt_obj = torch.load(res["checkpoint_path"], map_location="cpu", weights_only=False)
    assert ckpt_obj["control_config"]["max_speed_mps"] == pytest.approx(7.7, abs=1e-5)

    mf = json.loads(Path(res["exported"]["manifest_path"]).read_text(encoding="utf-8"))
    assert mf["control_config"]["max_speed_mps"] == pytest.approx(7.7, abs=1e-5)

    loaded_pol, _, _ = load_edge_policy(res["exported"]["safetensors"])
    assert isinstance(loaded_pol, ControlAugmentedActorCritic)
    assert loaded_pol.control_prior.cfg.max_speed_mps == pytest.approx(7.7, abs=1e-5)


def test_all_6_presets_reach_waypoint1_under_default_online_rl_manager(tmp_path: Path) -> None:
    robot = get_default_robot()
    presets = (
        "alpine_canyon",
        "urban_corridor",
        "industrial_warehouse",
        "coastal_harbor",
        "pine_forest",
        "mojave_test_range",
    )
    for preset_id in presets:
        env = get_preset_by_id(preset_id)
        assert env is not None
        eng = PhysicsEngine(robot, env)
        eng.reset(seed=42)
        ds = DatasetPipeline(
            jsonl_path=tmp_path / f"{preset_id}.jsonl",
            exports_dir=tmp_path / f"exp_{preset_id}",
        )
        mgr = OnlineRLManager(
            engine=eng,
            dataset=ds,
            config=RLConfig(device="cpu", hidden_dims=[64, 64], rollout_steps=128, seed=42),
        )
        assert mgr.config.max_episode_steps == 1500
        wp_reached = False
        final_dist = 999.0
        for _ in range(700):
            frame = mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
            assert not frame["state"]["crashed"], f"{preset_id} crashed: {frame['state']['crash_reason']}"
            final_dist = float(frame["state"]["dist_goal_m"])
            if any(ev.get("kind") == "waypoint_reached" for ev in frame.get("events", [])):
                wp_reached = True
                break
        assert wp_reached, f"{preset_id} stalled before waypoints[1] (dist={final_dist:.2f}m)"


def test_model_manager_start_hf_download_enforces_2b_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mm = ModelManager(default_dir=tmp_path / "models", config_file=tmp_path / "cfg.json")

    res_8b = mm.start_hf_download("meta-llama/Llama-3.1-8B-Instruct")
    assert "error" in res_8b and "job_id" not in res_8b
    assert "2B" in res_8b["error"] or "2,000,000,000" in res_8b["error"]

    res_3b = mm.start_hf_download("Qwen/Qwen2.5-3B-Instruct")
    assert "error" in res_3b and "job_id" not in res_3b

    import huggingface_hub

    class _FakeBigHfApi:
        def model_info(self, repo_id: str):
            st = type("ST", (), {"total": 2_500_000_000})()
            return type("Info", (), {"safetensors": st, "config": None})()

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeBigHfApi)
    res_api = mm.start_hf_download("org/oversized-custom-model")
    assert "error" in res_api and "job_id" not in res_api
