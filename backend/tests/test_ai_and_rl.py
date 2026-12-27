"""Comprehensive unit & integration tests for backend/ai and backend/rl."""

from __future__ import annotations

import asyncio
import base64
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from fastapi.testclient import TestClient

from backend.ai.orchestrator import stream_ai_assist
from backend.ai.providers import AIProviderStore, get_provider_store
from backend.catalog import get_default_robot
from backend.gis import get_default_environment
from backend.physics.engine import PhysicsEngine
from backend.rl.dataset import DatasetPipeline
from backend.rl.model_manager import ModelManager
from backend.rl.policies import build_policy, estimate_edge_profile, export_edge_model
from backend.rl.reward import compute_reward, safe_eval_reward
from backend.rl.trainer import OnlineRLManager
from backend.schemas.models import ExportConfig, RLConfig, RewardConfig


def _make_engine() -> PhysicsEngine:
    return PhysicsEngine(get_default_robot(), get_default_environment())


def _snapshot_params(module: torch.nn.Module) -> List[torch.Tensor]:
    return [p.detach().clone().cpu() for p in module.parameters()]


def _params_changed(before: List[torch.Tensor], module: torch.nn.Module) -> bool:
    after = [p.detach().cpu() for p in module.parameters()]
    return any(not torch.allclose(a, b, atol=1e-8) for a, b in zip(before, after))


# ---------------------------------------------------------------------------
# RL Algorithms & Human Override BC/DAgger
# ---------------------------------------------------------------------------

def test_ppo_real_gradient_update_changes_weights(tmp_path: Path) -> None:
    ds = DatasetPipeline(jsonl_path=tmp_path / "ppo.jsonl", exports_dir=tmp_path / "exports")
    mgr = OnlineRLManager(
        engine=_make_engine(),
        dataset=ds,
        config=RLConfig(algorithm="ppo", rollout_steps=16, batch_size=8, device="cpu", seed=1),
    )
    assert mgr.policy is not None
    before = _snapshot_params(mgr.policy)
    for _ in range(20):
        mgr.step_once(dt=1.0 / 30.0, train_enabled=True)
    assert _params_changed(before, mgr.policy), "PPO update must modify policy weights"
    assert np.isfinite(mgr.policy_loss)
    assert np.isfinite(mgr.value_loss)
    assert mgr.total_transitions == 20


def test_sac_real_gradient_update_changes_weights(tmp_path: Path) -> None:
    ds = DatasetPipeline(jsonl_path=tmp_path / "sac.jsonl", exports_dir=tmp_path / "exports")
    mgr = OnlineRLManager(
        engine=_make_engine(),
        dataset=ds,
        config=RLConfig(algorithm="sac", batch_size=16, device="cpu", seed=2),
    )
    assert mgr.policy is not None and mgr.critic is not None
    before_actor = _snapshot_params(mgr.policy)
    before_critic = _snapshot_params(mgr.critic)
    for _ in range(24):
        mgr.step_once(dt=1.0 / 30.0, train_enabled=True)
    assert _params_changed(before_actor, mgr.policy), "SAC update must modify actor weights"
    assert _params_changed(before_critic, mgr.critic), "SAC update must modify critic weights"
    assert np.isfinite(mgr.policy_loss)
    assert np.isfinite(mgr.value_loss)


def test_td3_and_bc_dagger_updates(tmp_path: Path) -> None:
    ds = DatasetPipeline(jsonl_path=tmp_path / "td3.jsonl", exports_dir=tmp_path / "exports")
    mgr = OnlineRLManager(
        engine=_make_engine(),
        dataset=ds,
        config=RLConfig(algorithm="td3", batch_size=16, device="cpu", seed=3),
    )
    assert mgr.policy is not None and mgr.critic is not None
    before_actor = _snapshot_params(mgr.policy)
    before_critic = _snapshot_params(mgr.critic)
    for _ in range(24):
        mgr.step_once(dt=1.0 / 30.0, train_enabled=True)
    assert _params_changed(before_critic, mgr.critic)
    assert _params_changed(before_actor, mgr.policy)

    # Switch to BC / DAgger with manual demonstrations
    mgr.update_config(RLConfig(algorithm="bc_dagger", batch_size=8, device="cpu"))
    mgr.set_manual_control(active=True, throttle=0.5, pitch=0.3, roll=-0.2, yaw=0.1, sticky=True)
    before_bc = _snapshot_params(mgr.policy)
    for _ in range(10):
        mgr.step_once(dt=1.0 / 30.0, train_enabled=True)
    assert _params_changed(before_bc, mgr.policy)
    assert mgr.bc_loss > 0.0


def test_human_override_tagging_and_live_bc_loss(tmp_path: Path) -> None:
    ds = DatasetPipeline(jsonl_path=tmp_path / "human.jsonl", exports_dir=tmp_path / "exports")
    mgr = OnlineRLManager(
        engine=_make_engine(),
        dataset=ds,
        config=RLConfig(algorithm="ppo", rollout_steps=16, batch_size=8, bc_coef=2.0, device="cpu"),
    )
    mgr.set_manual_control(active=True, throttle=0.6, pitch=0.4, roll=0.0, yaw=-0.2, sticky=False)
    frame = mgr.step_once(dt=1.0 / 30.0, train_enabled=True)
    assert frame["control_source"] == "human_override"
    assert mgr.human_transitions == 1
    assert len(mgr.human_bc) == 1

    # Continue collecting enough steps for a PPO update with BC term active
    for _ in range(18):
        mgr.step_once(dt=1.0 / 30.0, train_enabled=True)
    assert mgr.bc_loss > 0.0, "Human override BC loss must contribute during online RL update"

    queried = ds.query_transitions(source="human_override")
    assert queried["total"] == 19
    assert all(r["control_source"] == "human_override" for r in queried["rows"])


# ---------------------------------------------------------------------------
# Reward Calculator & Safe AST Evaluator
# ---------------------------------------------------------------------------

def test_safe_eval_reward_accepts_math_and_blocks_unsafe() -> None:
    val = safe_eval_reward(
        "max(0.0, min_lidar - 2.0) * 0.5 - 0.1 * abs(tilt_rad) + 0.01 * speed",
        {"min_lidar": 6.0, "tilt_rad": -0.5, "speed": 10.0},
    )
    assert abs(val - (2.0 - 0.05 + 0.1)) < 1e-6

    with pytest.raises(ValueError):
        safe_eval_reward("__import__('os').system('echo hacked')", {})
    with pytest.raises(ValueError):
        safe_eval_reward("open('/etc/passwd').read()", {})
    with pytest.raises(ValueError):
        safe_eval_reward("dist_goal.__class__", {})

    r, parts = compute_reward(
        RewardConfig(custom_expression="0.2 * speed"),
        prev_dist_goal=10.0,
        state_dict={
            "dist_goal_m": 9.0,
            "velocity": [5.0, 0.0, 0.0],
            "quaternion": [1.0, 0.0, 0.0, 0.0],
            "min_lidar_m": 12.0,
            "power_w": 50.0,
            "jerk": 0.1,
            "crashed": False,
            "in_water": False,
        },
    )
    assert np.isfinite(r)
    assert abs(parts["custom"] - 1.0) < 1e-5


# ---------------------------------------------------------------------------
# Stop-Anytime & 5-Format Dataset Export
# ---------------------------------------------------------------------------

def test_stop_anytime_and_dataset_export_all_5_formats(tmp_path: Path) -> None:
    ds = DatasetPipeline(jsonl_path=tmp_path / "export_live.jsonl", exports_dir=tmp_path / "exports")
    mgr = OnlineRLManager(
        engine=_make_engine(),
        dataset=ds,
        config=RLConfig(algorithm="ppo", rollout_steps=64, device="cpu"),
    )
    # Mix AI and human transitions
    for _ in range(6):
        mgr.step_once(dt=1.0 / 30.0, train_enabled=True)
    mgr.set_manual_control(active=True, throttle=0.4, pitch=0.2, roll=0.1, yaw=0.0)
    for _ in range(4):
        mgr.step_once(dt=1.0 / 30.0, train_enabled=True)

    status = mgr.stop()
    assert status["mode"] == "stopped"
    assert status["last_checkpoint"] and Path(status["last_checkpoint"]).exists()
    summary = ds.summary()
    assert summary["total_transitions"] == 10
    assert summary["human_transitions"] == 4
    assert summary["ai_transitions"] == 6

    # 1. JSONL
    res_j = ds.export(ExportConfig(format="jsonl", include_lidar=False, filename_prefix="t_jsonl"))
    pj = Path(res_j["path"])
    assert pj.exists() and pj.stat().st_size > 0
    lines = [json.loads(ln) for ln in pj.read_text().splitlines() if ln.strip()]
    assert len(lines) == 10 and "lidar_ranges" not in lines[0]

    # 2. CSV (with human-only filter + custom mapping)
    res_c = ds.export(
        ExportConfig(
            format="csv",
            include_human_only=True,
            fields=["step", "episode", "reward", "control_source"],
            custom_mapping_json=json.dumps({"reward": "rew_val"}),
            filename_prefix="t_csv",
        )
    )
    pc = Path(res_c["path"])
    assert pc.exists() and pc.stat().st_size > 0
    with pc.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and "rew_val" in rows[0]

    # 3. Parquet
    res_p = ds.export(ExportConfig(format="parquet", filename_prefix="t_pq"))
    pp = Path(res_p["path"])
    assert pp.exists() and pp.stat().st_size > 0
    tbl = pq.read_table(pp)
    assert tbl.num_rows == 10

    # 4. NPZ
    res_n = ds.export(ExportConfig(format="npz", filename_prefix="t_npz"))
    pn = Path(res_n["path"])
    assert pn.exists() and pn.stat().st_size > 0
    npz = np.load(pn, allow_pickle=False)
    assert len(npz["reward"]) == 10 and npz["obs"].shape[0] == 10

    # 5. LeRobot ZIP
    res_z = ds.export(ExportConfig(format="lerobot_zip", filename_prefix="t_lerobot"))
    pz = Path(res_z["path"])
    assert pz.exists() and pz.stat().st_size > 0
    with zipfile.ZipFile(pz, "r") as zf:
        names = set(zf.namelist())
        assert "meta/info.json" in names
        assert "meta/episodes.jsonl" in names
        assert "data/transitions.parquet" in names
        assert "data/transitions.jsonl" in names
        info = json.loads(zf.read("meta/info.json"))
        assert info["total_frames"] == 10


# ---------------------------------------------------------------------------
# Policies & Edge ONNX / TorchScript Export + Local Model Folder Scanning
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", ["edge_mlp", "edge_gru", "lidar_cnn", "hf_backbone_adapter"])
def test_all_policies_forward_and_edge_export(arch: str, tmp_path: Path) -> None:
    pol = build_policy(arch, obs_dim=50, action_dim=4, hidden_dims=[64, 64])
    x = torch.randn(3, 50)
    mean, val = pol(x)
    assert mean.shape == (3, 4) and val.shape == (3, 1)
    assert torch.all(mean >= -1.0) and torch.all(mean <= 1.0)

    prof = estimate_edge_profile(pol, device_name="Jetson Orin Nano", precision="fp16")
    assert prof["param_count"] > 0 and prof["est_latency_ms"] > 0

    exported = export_edge_model(pol, obs_dim=50, output_dir=tmp_path, filename_prefix=f"test_{arch}", precision="fp32")
    out_file = Path(exported["path"])
    assert exported["ok"] is True
    assert exported["format"] in ("onnx", "torchscript")
    assert out_file.exists() and out_file.stat().st_size > 200


def test_local_model_folder_connect_and_scan(tmp_path: Path) -> None:
    default_dir = tmp_path / "default_models"
    custom_dir = tmp_path / "custom_models"
    default_dir.mkdir()
    custom_dir.mkdir()
    (default_dir / "policy_a.onnx").write_bytes(b"fake-onnx-bytes")
    (custom_dir / "backbone_b.safetensors").write_bytes(b"fake-safetensors")
    (custom_dir / "ignore_me.txt").write_text("not a model")

    mm = ModelManager(default_dir=default_dir, config_file=tmp_path / "models_cfg.json")
    conn = mm.connect_folder(str(custom_dir))
    assert conn["ok"] is True
    names = {m["name"] for m in conn["models"]}
    assert "policy_a.onnx" in names
    assert "backbone_b.safetensors" in names
    assert "ignore_me.txt" not in names


# ---------------------------------------------------------------------------
# AI Routing, Secret-Leak Protection & OAuth Removal
# ---------------------------------------------------------------------------

def test_ai_triad_routing_and_zero_secret_leak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_nv = "nvapi-SECRET_TEST_NVIDIA_KEY_9876543210"
    fake_or = "sk-or-v1-SECRET_TEST_OPENROUTER_KEY_123456"
    fake_ant = "sk-ant-SECRET_TEST_ANTHROPIC_KEY_555666777"
    monkeypatch.setenv("NVIDIA_API_KEY", fake_nv)
    monkeypatch.setenv("OPENROUTER_API_KEY", fake_or)
    monkeypatch.setenv("ANTHROPIC_API_KEY", fake_ant)

    store = AIProviderStore(config_path=tmp_path / "providers.json")
    store.update(mode="triad", provider="openai", api_key="sk-TEST_UI_BYOK_SECRET_42424242")
    status = store.get_public_status()
    raw_dump = json.dumps(status)

    for secret in (fake_nv, fake_or, fake_ant, "sk-TEST_UI_BYOK_SECRET_42424242"):
        assert secret not in raw_dump, f"Raw secret leaked into AI status payload: {secret[:8]}"

    assert status["triad"]["nemotron_ultra"]["provider"] == "nvidia"
    assert status["triad"]["nemotron_ultra"]["configured"] is True
    assert status["triad"]["muse_ember"]["provider"] == "openrouter"
    assert status["triad"]["deepseek_flash"]["provider"] == "openrouter"

    # Verify Nemotron falls back to OpenRouter :free when NVIDIA_API_KEY missing
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    routes_fb = store.build_triad_routes()
    assert routes_fb["nemotron_ultra"]["provider"] == "openrouter"
    assert routes_fb["nemotron_ultra"]["fallback"] is True
    assert ":free" in routes_fb["nemotron_ultra"]["model"]

    # Verify error redaction strips keys
    redacted = store.redact(f"Auth error with {fake_nv} and {fake_or}")
    assert fake_nv not in redacted and fake_or not in redacted


def test_ai_orchestrator_sse_fallback_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ensure keys and LucaGate are disabled so fallback stream runs deterministically offline
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("DRONELAB_LUCAGATE_URL", "off")
    store = get_provider_store()
    orig_state = json.loads(json.dumps(store._state))
    store._state = {"mode": "lucagate", "active_provider": "lucagate", "active_model": "", "providers": {}}

    async def collect(provider_override: str | None = None) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        async for chunk in stream_ai_assist(
            task="design_robot",
            prompt="Build a 2.5 kg hexacopter for survey",
            provider_override=provider_override,
        ):
            assert chunk.startswith("data: ")
            events.append(json.loads(chunk[6:].strip()))
        return events

    try:
        evts_default = asyncio.run(collect())
        assert len(evts_default) >= 2
        assert evts_default[-1]["done"] is True
        assert evts_default[-1]["fallback_mode"] is True
        assert evts_default[-1]["patch_type"] == "robot"
        assert evts_default[-1]["patch"]["category"] == "hexarotor"

        evts_triad = asyncio.run(collect(provider_override="triad"))
        assert len(evts_triad) >= 4
        assert evts_triad[-1]["done"] is True
        assert evts_triad[-1]["fallback_mode"] is True
    finally:
        store._state = orig_state


def test_ai_chat_intent_autoroutes_and_honest_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.ai.orchestrator import _infer_task_from_prompt
    from backend.ai.providers import build_fallback_patch

    assert _infer_task_from_prompt("chat", "Design a compact quadrotor for forest obstacle avoidance") == "design_robot"
    assert _infer_task_from_prompt("chat", "Build an urban canyon world with wind shear") == "design_environment"
    assert _infer_task_from_prompt("chat", "Add bird strike and dropped bottle incidents") == "design_incidents"
    assert _infer_task_from_prompt("chat", "Tune reward weights for safety") == "design_reward"
    assert _infer_task_from_prompt("chat", "What is the current battery voltage?") == "chat"

    pt, _, msg = build_fallback_patch("chat", "hello", fallback_reason="HTTP 400 DEGRADED")
    assert pt == "chat"
    assert "no live llm api key" not in msg.lower()
    assert "http 400 degraded" in msg.lower()

    from backend.ai.orchestrator import _validate_patch

    # LLM omitting/emptying actuators must still preserve/populate non-empty actuators + derived_metrics
    pt_r, rob_patch = _validate_patch(
        "design_robot",
        {"name": "Compact Forest Quad", "mass_kg": 1.15, "actuators": []},
        robot=None,
        environment=None,
        prompt="Design a compact quadrotor",
    )
    assert pt_r == "robot"
    assert len(rob_patch["actuators"]) >= 4
    dm = rob_patch["derived_metrics"]
    assert dm is not None and dm["num_control_inputs"] >= 4 and dm["hover_twr"] > 0 and dm["allocation_rank"] > 0


def test_binary_download_headers_attachment(tmp_path: Path) -> None:
    from backend.main import app
    from backend.rl.trainer import get_rl_manager

    mgr = get_rl_manager()
    exp = mgr.dataset.export(ExportConfig(format="parquet", filename_prefix="hdr_check"))
    mod = mgr.export_edge(precision="fp32")
    with TestClient(app) as client:
        r1 = client.get(exp["download_url"])
        assert r1.status_code == 200
        assert "attachment" in r1.headers.get("content-disposition", "").lower()
        assert r1.headers.get("content-type", "").startswith("application/octet-stream")

        r2 = client.get(mod["download_url"])
        assert r2.status_code == 200
        assert "attachment" in r2.headers.get("content-disposition", "").lower()
        assert r2.headers.get("content-type", "").startswith("application/octet-stream")


def test_oauth_removed_and_default_mode_is_lucagate(tmp_path: Path) -> None:
    from backend.main import app

    store = AIProviderStore(config_path=tmp_path / "providers.json")
    assert store.get_mode() == "lucagate"
    assert store.get_active_provider() == "lucagate"

    with TestClient(app) as client:
        assert client.get("/api/ai/oauth/openai_codex/status").status_code == 404
        assert client.post("/api/ai/oauth/openai_codex/start").status_code == 404
        assert client.post("/api/ai/oauth/google_gemini/complete", json={}).status_code == 404
        assert client.post("/api/ai/oauth/google_gemini/disconnect").status_code == 404
        assert client.put("/api/ai/oauth/google_gemini/client", json={}).status_code == 404


# ---------------------------------------------------------------------------
# FastAPI Router Integration (No Double Prefix + Secret Leak Check)
# ---------------------------------------------------------------------------

def test_fastapi_routers_mounted_cleanly() -> None:
    from backend.main import app

    with TestClient(app) as client:
        r_ai = client.get("/api/ai/status")
        assert r_ai.status_code == 200
        ai_json = r_ai.json()
        assert "triad" in ai_json and "providers" in ai_json
        assert "oauth" not in ai_json
        assert ai_json["mode"] in ("lucagate", "byok")

        r_rl = client.get("/api/rl/status")
        assert r_rl.status_code == 200
        assert "mode" in r_rl.json()

        r_ds = client.get("/api/dataset/summary")
        assert r_ds.status_code == 200
        assert "total_transitions" in r_ds.json()

        r_mod = client.get("/api/models/local")
        assert r_mod.status_code == 200
        assert "models" in r_mod.json()

        # Verify health + ai status never echo configured env values
        health = client.get("/api/health").json()
        assert "env_keys" in health
        for info in health["env_keys"].values():
            assert "key" not in info
