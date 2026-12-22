"""Tests for Milestone M2: <=2B model registry, DecisionTransformerPolicy, TemporalDecisionPolicy, and eval_suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import torch
from safetensors.torch import save_file as safetensors_save_file

from backend.catalog import get_default_robot
from backend.control import ControlAugmentedActorCritic, ControlEngineeringConfig
from backend.gis import get_preset_by_id
from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.engine import PhysicsEngine
from backend.rl.dataset import DatasetPipeline
from backend.rl.eval_suite import run_multi_model_eval_suite
from backend.rl.local_llm_experiment import (
    HFLocalLLMRunner,
    extract_action_from_text,
    run_local_1b_experiment,
)
from backend.rl.model_registry import (
    MAX_MODEL_PARAMS,
    estimate_hf_config_params,
    get_model_entry,
    list_model_catalog,
    validate_hf_repo_param_cap,
    validate_param_cap,
)
from backend.rl.policies import (
    DecisionTransformerPolicy,
    TemporalDecisionPolicy,
    _infer_arch_from_state_dict,
    _infer_obs_dim_from_state_dict,
    build_policy,
    export_edge_model,
    load_edge_policy,
)


def test_model_registry_catalog_and_2b_cap_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert MAX_MODEL_PARAMS == 2_000_000_000

    catalog = list_model_catalog()
    ids = {m.model_id for m in catalog}
    assert {
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "Qwen/Qwen3-1.7B",
        "edge_mlp",
        "edge_gru",
        "lidar_cnn",
        "hf_backbone_adapter",
        "decision_transformer",
        "tcn_decision",
    }.issubset(ids)

    hf_models = list_model_catalog("hf_llm")
    sub_1b = [m for m in hf_models if m.param_count < 1_000_000_000]
    assert len(sub_1b) >= 3
    assert all(m.within_2b_cap and m.param_count <= MAX_MODEL_PARAMS for m in catalog)

    assert get_model_entry("qwen/qwen2.5-0.5b-instruct") is not None
    assert get_model_entry("nonexistent/model") is None

    assert validate_param_cap(2_000_000_000, "exact_2b") == 2_000_000_000
    with pytest.raises(ValueError, match="2B"):
        validate_param_cap(2_000_000_001, "over_2b")

    # Known <=2B HF repo passes without network
    assert validate_hf_repo_param_cap("Qwen/Qwen2.5-0.5B-Instruct", allow_network=False) == 494_032_768
    assert validate_hf_repo_param_cap("HuggingFaceTB/SmolLM2-360M-Instruct", allow_network=False) == 361_821_120

    # Explicit >2B repo name rejected offline
    with pytest.raises(ValueError, match="2B"):
        validate_hf_repo_param_cap("Qwen/Qwen2.5-3B-Instruct", allow_network=False)
    with pytest.raises(ValueError, match="2B"):
        validate_hf_repo_param_cap("meta-llama/Llama-3.1-8B-Instruct", allow_network=False)

    # Local directory config.json > 2B rejected
    big_dir = tmp_path / "big_local_model"
    big_dir.mkdir()
    (big_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "vocab_size": 151936,
                "hidden_size": 3584,
                "intermediate_size": 18944,
                "num_hidden_layers": 28,
                "num_attention_heads": 28,
                "num_key_value_heads": 4,
            }
        ),
        encoding="utf-8",
    )
    est_big = estimate_hf_config_params(json.loads((big_dir / "config.json").read_text()))
    assert est_big is not None and est_big > MAX_MODEL_PARAMS
    with pytest.raises(ValueError, match="2B"):
        validate_hf_repo_param_cap(str(big_dir), allow_network=False)

    # Mocked HfApi().model_info exceeding 2B rejected
    import huggingface_hub

    class _FakeHfApi:
        def model_info(self, repo_id: str):
            st = type("ST", (), {"total": 3_200_000_000})()
            return type("Info", (), {"safetensors": st, "config": None})()

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi)
    with pytest.raises(ValueError, match="2B"):
        validate_hf_repo_param_cap("custom-org/mystery-model", allow_network=True)


@pytest.mark.parametrize("arch,cls", [("decision_transformer", DecisionTransformerPolicy), ("tcn_decision", TemporalDecisionPolicy)])
def test_decision_architectures_2d_3d_trace_onnx_and_step0_parity(arch: str, cls: type, tmp_path: Path) -> None:
    pol_raw = build_policy(arch, obs_dim=50, action_dim=4, hidden_dims=[64, 64], use_control_prior=False)
    assert isinstance(pol_raw, cls)
    assert isinstance(pol_raw.in_proj, torch.nn.Linear)
    assert pol_raw.in_proj.in_features == 50
    assert isinstance(pol_raw.actor_head, torch.nn.Linear)
    assert pol_raw.actor_head.out_features == 4

    # 2D and 3D sequence forward
    x2 = torch.randn(3, 50)
    x3 = torch.randn(3, 6, 50)
    m2, v2 = pol_raw(x2)
    m3, v3 = pol_raw(x3)
    assert m2.shape == (3, 4) and v2.shape == (3, 1)
    assert m3.shape == (3, 4) and v3.shape == (3, 1)
    assert torch.all(m2 >= -1.0) and torch.all(m2 <= 1.0)
    assert torch.all(m3 >= -1.0) and torch.all(m3 <= 1.0)

    # Sequence longer than max_seq_len=64 also runs cleanly
    x_long = torch.randn(2, 80, 50)
    m_long, v_long = pol_raw(x_long)
    assert m_long.shape == (2, 4) and v_long.shape == (2, 1)
    assert torch.isfinite(m_long).all() and torch.isfinite(v_long).all()

    # State-dict architecture & obs_dim inference
    sd = pol_raw.state_dict()
    inf_arch, inf_obs, inf_act, _ = _infer_arch_from_state_dict(sd)
    assert inf_arch == arch
    assert inf_obs == 50 and inf_act == 4
    assert _infer_obs_dim_from_state_dict(sd) == 50

    # Control-prior wrapped policy: step-0 parity + dual gradients + closed-loop 0-crash flight
    custom_cfg = ControlEngineeringConfig(
        min_agl_m=2.1,
        kd_acc=0.12,
        kp_yaw=1.9,
        max_speed_mps=6.8,
        residual_scale=0.55,
    )
    pol_cp = build_policy(
        arch,
        obs_dim=50,
        action_dim=4,
        hidden_dims=[64, 64],
        use_control_prior=True,
        control_mode="ctbr",
        residual_scale=0.55,
        lidar_fov_deg=180.0,
        control_config=custom_cfg,
    )
    assert isinstance(pol_cp, ControlAugmentedActorCritic)

    robot = get_default_robot()
    env = get_preset_by_id("urban_corridor")
    eng = PhysicsEngine(robot, env)
    obs0 = eng.reset(seed=42)
    obs0_t = torch.as_tensor(obs0, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        mean0, _ = pol_cp.forward(obs0_t)
        prior0 = pol_cp.control_prior(obs0_t)
    assert torch.allclose(mean0, prior0, atol=1e-6)

    # Gradients flow into both backbone and control_prior at step 0
    torch.manual_seed(7)
    x_grad = obs0_t.repeat(4, 1) + torch.randn(4, 50) * 0.05
    mean_g, val_g = pol_cp(x_grad)
    loss = ((mean_g - 0.1) ** 2).mean() + 0.1 * (val_g ** 2).mean()
    loss.backward()
    assert pol_cp.backbone.actor_head.weight.grad is not None
    assert float(pol_cp.backbone.actor_head.weight.grad.abs().sum().item()) > 0.0
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum().item()) > 0.0
        for p in pol_cp.control_prior.parameters()
    )

    # Closed-loop 90 steps at step 0 -> 0 crashes
    obs = obs0
    for _ in range(90):
        with torch.no_grad():
            act_t, _, _ = pol_cp.act(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0), deterministic=True)
        obs, sd_step = eng.step(act_t.squeeze(0).numpy(), dt=FIXED_CONTROL_DT, fixed_step=True)
        assert not sd_step["crashed"], f"Step-0 crash for {arch}: {sd_step['crash_reason']}"

    # Strict TorchScript check_trace=True AND ONNX opset 17 export
    pol_cp_cpu = pol_cp.cpu().eval()
    dummy = torch.randn(2, 50)

    class _ActorWrap(torch.nn.Module):
        def __init__(self, p):
            super().__init__()
            self.p = p

        def forward(self, o: torch.Tensor) -> torch.Tensor:
            return self.p.actor_only(o)

    wrap = _ActorWrap(pol_cp_cpu).eval()
    traced = torch.jit.trace(wrap, dummy, check_trace=True)
    with torch.no_grad():
        assert torch.allclose(traced(dummy), wrap(dummy), atol=1e-5)

    exported = export_edge_model(
        pol_cp_cpu,
        obs_dim=50,
        output_dir=tmp_path,
        filename_prefix=f"test_{arch}",
        precision="fp32",
        control_config=custom_cfg,
        lidar_fov_deg=180.0,
    )
    assert exported["ok"] is True
    assert exported["onnx"] is not None and Path(exported["onnx"]).exists()
    assert exported["torchscript"] is not None and Path(exported["torchscript"]).exists()

    mf = json.loads(Path(exported["manifest_path"]).read_text(encoding="utf-8"))
    assert mf["policy_type"] == arch
    assert mf["lidar_fov_deg"] == pytest.approx(180.0)
    assert mf["control_config"]["min_agl_m"] == pytest.approx(2.1)
    assert mf["control_config"]["kd_acc"] == pytest.approx(0.12)
    assert mf["control_config"]["max_speed_mps"] == pytest.approx(6.8)

    for art in (exported["safetensors"], exported["torchscript"], exported["manifest_path"]):
        loaded, _, loaded_mf = load_edge_policy(art)
        assert isinstance(loaded, ControlAugmentedActorCritic)
        assert loaded_mf["lidar_fov_deg"] == pytest.approx(180.0)
        assert loaded.control_prior.cfg.min_agl_m == pytest.approx(2.1)
        assert loaded.control_prior.cfg.max_speed_mps == pytest.approx(6.8)
        with torch.no_grad():
            assert torch.allclose(loaded.actor_only(dummy), pol_cp_cpu.actor_only(dummy), atol=1e-5)


def test_legacy_control_prior_checkpoint_backfill_and_strict_backbone(tmp_path: Path) -> None:
    pol = build_policy("edge_mlp", obs_dim=50, action_dim=4, hidden_dims=[32, 32], use_control_prior=True)
    full_sd = {k: v.detach().clone() for k, v in pol.state_dict().items()}

    # Simulate legacy pre-M1 checkpoint missing newly added control_prior.* keys
    new_prior_prefixes = (
        "control_prior.raw_max_speed",
        "control_prior.raw_max_vz",
        "control_prior.raw_max_tilt",
        "control_prior.raw_cbf_dist",
        "control_prior.raw_agl_gain",
        "control_prior.raw_k_wind",
        "control_prior.gain_modulator.",
        "control_prior.raw_k_obs",
    )
    legacy_sd = {k: v for k, v in full_sd.items() if not k.startswith(new_prior_prefixes)}
    legacy_st = tmp_path / "legacy_model.safetensors"
    safetensors_save_file(legacy_sd, str(legacy_st))
    (tmp_path / "legacy_model.manifest.json").write_text(
        json.dumps(
            {
                "policy_type": "edge_mlp",
                "obs_dim": 50,
                "action_dim": 4,
                "hidden_dims": [32, 32],
                "use_control_prior": True,
                "control_mode": "ctbr",
            }
        ),
        encoding="utf-8",
    )
    loaded, _, _ = load_edge_policy(legacy_st)
    assert isinstance(loaded, ControlAugmentedActorCritic)

    # Same legacy backfill check for .pt checkpoint
    legacy_pt = tmp_path / "legacy_ckpt.pt"
    torch.save(
        {
            "policy_type": "edge_mlp",
            "obs_dim": 50,
            "action_dim": 4,
            "hidden_dims": [32, 32],
            "use_control_prior": True,
            "control_mode": "ctbr",
            "policy_state_dict": legacy_sd,
        },
        str(legacy_pt),
    )
    loaded_pt, _, _ = load_edge_policy(legacy_pt)
    assert isinstance(loaded_pt, ControlAugmentedActorCritic)

    # Legacy shared-trunk EdgeMLP ('state_dict' with trunk.*/actor.*/critic.*) loads accurately
    trunk_net = torch.nn.Sequential(
        torch.nn.Linear(50, 64),
        torch.nn.Tanh(),
        torch.nn.Linear(64, 64),
        torch.nn.Tanh(),
    )
    actor_lin = torch.nn.Linear(64, 4)
    critic_lin = torch.nn.Linear(64, 1)
    shared_sd = {
        "log_std": torch.full((4,), -0.4),
        "trunk.0.weight": trunk_net[0].weight.detach().clone(),
        "trunk.0.bias": trunk_net[0].bias.detach().clone(),
        "trunk.2.weight": trunk_net[2].weight.detach().clone(),
        "trunk.2.bias": trunk_net[2].bias.detach().clone(),
        "actor.weight": actor_lin.weight.detach().clone(),
        "actor.bias": actor_lin.bias.detach().clone(),
        "critic.weight": critic_lin.weight.detach().clone(),
        "critic.bias": critic_lin.bias.detach().clone(),
    }
    shared_pt = tmp_path / "legacy_shared_trunk.pt"
    torch.save(
        {
            "algorithm": "ppo",
            "policy_type": "edge_mlp",
            "obs_dim": 50,
            "action_dim": 4,
            "hidden_dims": [128, 128],  # stale metadata vs [64, 64] weights
            "state_dict": shared_sd,
        },
        str(shared_pt),
    )
    loaded_shared, _, _ = load_edge_policy(shared_pt)
    assert list(loaded_shared.hidden_dims) == [64, 64]
    x_chk = torch.randn(2, 50)
    with torch.no_grad():
        h_ref = trunk_net(x_chk)
        act_ref = torch.tanh(actor_lin(h_ref))
        val_ref = critic_lin(h_ref)
        act_got, val_got = loaded_shared(x_chk)
    assert torch.allclose(act_got, act_ref, atol=1e-6)
    assert torch.allclose(val_got, val_ref, atol=1e-6)

    # Missing backbone key MUST still fail strict load
    broken_sd = {k: v for k, v in full_sd.items() if k != "backbone.actor_net.0.weight"}
    broken_st = tmp_path / "broken_backbone.safetensors"
    safetensors_save_file(broken_sd, str(broken_st))
    (tmp_path / "broken_backbone.manifest.json").write_text(
        json.dumps({"policy_type": "edge_mlp", "obs_dim": 50, "action_dim": 4, "hidden_dims": [32, 32], "use_control_prior": True}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError):
        load_edge_policy(broken_st)


def test_local_llm_sub_1b_think_stripping_control_config_and_2b_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Qwen3 <think>...</think> stripping fallback
    raw = '<think>\nLet me check the altitude and obstacles first.\n</think>\n{"throttle": 0.15, "roll": -0.05, "pitch": 0.25, "yaw": 0.0}'
    act, ok, err = extract_action_from_text(raw)
    assert ok is True and err == ""
    assert np.allclose(act, [0.15, -0.05, 0.25, 0.0], atol=1e-6)

    # 2. Pre-load 2B rejection before touching transformers
    with pytest.raises(ValueError, match="2B"):
        HFLocalLLMRunner(model_id="Qwen/Qwen2.5-7B-Instruct", device_pref="cpu")

    # 3. Post-load 2B rejection if loaded model exceeds cap
    import transformers

    class _FakeTok:
        pad_token_id = 0
        eos_token_id = 0
        chat_template = None

    class _FakeHugeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)
            self.config = type("Cfg", (), {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2"})()

        def to(self, *a, **kw):
            return self

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: _FakeTok())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: _FakeHugeModel())

    import backend.rl.local_llm_experiment as lle

    with monkeypatch.context() as mp:
        mp.setattr(lle, "validate_hf_repo_param_cap", lambda *a, **kw: None)
        mp.setattr(
            lle,
            "validate_param_cap",
            lambda count, mid="": (_ for _ in ()).throw(ValueError("Model exceeds 2B parameter cap")),
        )
        with pytest.raises(ValueError, match="2B"):
            HFLocalLLMRunner(model_id="org/sneaky-over-2b", device_pref="cpu")

    # 4. ControlEngineeringConfig propagation through run_local_1b_experiment
    class _Sub1BMockRunner:
        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        architecture = "Qwen2ForCausalLM"
        param_count = 494_032_768
        dtype = "torch.float16"
        device = "mps"
        load_time_s = 0.02
        lora_adapter_path = None
        hardware_constraints: List[str] = []

        def generate(self, prompt: str, max_new_tokens: int = 64) -> Tuple[str, int, float]:
            return (
                json.dumps(
                    {
                        "mode": "goto_waypoint",
                        "vx": 2.0,
                        "vy": 0.5,
                        "vz": 0.2,
                        "ax_ff": 0.1,
                        "ay_ff": 0.0,
                        "az_ff": 0.0,
                        "yaw_rate": 0.0,
                    }
                ),
                28,
                8.5,
            )

    custom_ctrl = ControlEngineeringConfig(max_speed_mps=7.4, cbf_safety_dist_m=5.1, min_agl_m=2.2)
    ds = DatasetPipeline(jsonl_path=tmp_path / "sub1b.jsonl", exports_dir=tmp_path / "exp")
    rep = run_local_1b_experiment(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        max_steps=20,
        decision_stride=10,
        run_bc_distill=False,
        use_control_bridge=True,
        control_config=custom_ctrl,
        report_dir=tmp_path / "runs",
        dataset_pipeline=ds,
        model_runner=_Sub1BMockRunner(),
    )
    assert rep["within_2b_cap"] is True
    assert rep["param_count"] == 494_032_768
    assert rep["adapted_control_config"]["max_speed_mps"] == pytest.approx(7.4)
    assert rep["adapted_control_config"]["cbf_safety_dist_m"] == pytest.approx(5.1)


def test_multi_model_eval_suite_mixed_families_and_report(tmp_path: Path) -> None:
    class _MockQwen05B:
        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        architecture = "Qwen2ForCausalLM"
        param_count = 494_032_768
        dtype = "torch.float16"
        device = "mps"
        load_time_s = 0.03
        lora_adapter_path = None
        hardware_constraints: List[str] = []

        def generate(self, prompt: str, max_new_tokens: int = 96) -> Tuple[str, int, float]:
            return (
                json.dumps({"mode": "goto_waypoint", "vx": 1.8, "vy": 0.4, "vz": 0.2, "ax_ff": 0.0, "ay_ff": 0.0, "az_ff": 0.0, "yaw_rate": 0.0}),
                26,
                9.2,
            )

    class _MockSmol360M:
        model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"
        architecture = "LlamaForCausalLM"
        param_count = 361_821_120
        dtype = "torch.float32"
        device = "cpu"
        load_time_s = 0.02
        lora_adapter_path = None
        hardware_constraints: List[str] = []

        def generate(self, prompt: str, max_new_tokens: int = 96) -> Tuple[str, int, float]:
            return (
                json.dumps({"mode": "goto_waypoint", "vx": 1.5, "vy": 0.2, "vz": 0.1, "ax_ff": 0.0, "ay_ff": 0.0, "az_ff": 0.0, "yaw_rate": 0.0}),
                24,
                7.1,
            )

    out_json = tmp_path / "runs" / "multi_model_eval.json"
    report = run_multi_model_eval_suite(
        model_ids=[
            "Qwen/Qwen2.5-0.5B-Instruct",
            "HuggingFaceTB/SmolLM2-360M-Instruct",
            "decision_transformer",
            "tcn_decision",
            "edge_gru",
            "edge_mlp",
        ],
        preset_id="urban_corridor",
        max_steps=30,
        decision_stride=10,
        seed=42,
        include_hardware_default=False,
        hf_runners={
            "Qwen/Qwen2.5-0.5B-Instruct": _MockQwen05B(),
            "HuggingFaceTB/SmolLM2-360M-Instruct": _MockSmol360M(),
        },
        output_json=out_json,
    )

    assert out_json.exists()
    assert report["num_models"] == 6
    assert report["summary"]["all_within_2b_cap"] is True
    assert set(report["summary"]["families"]) == {"hf_llm", "decision_model", "neural_policy"}
    for row in report["models"]:
        assert row["within_2b_cap"] is True
        assert row["sim_steps"] > 0
        assert row["collisions"] == 0
        assert "adapted_control_config" in row
        assert "mean_latency_ms" in row
        assert "total_reward" in row


def test_multi_model_eval_suite_includes_hardware_default(tmp_path: Path) -> None:
    from backend.rl.hardware_selector import resolve_model_selection

    expected_default = resolve_model_selection(selection_mode="auto", requested_device="cpu").model_id
    out_json = tmp_path / "runs" / "hw_default_eval.json"
    report = run_multi_model_eval_suite(
        model_ids=["edge_mlp"],
        preset_id="urban_corridor",
        max_steps=15,
        seed=42,
        device="cpu",
        include_hardware_default=True,
        save_to_workspace=False,
        output_json=out_json,
    )
    assert out_json.exists()
    evaluated_ids = [m["model_id"] for m in report["models"]]
    assert "edge_mlp" in evaluated_ids
    assert expected_default in evaluated_ids

