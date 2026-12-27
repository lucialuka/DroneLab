"""Comprehensive tests for Requirements #2, #3, #5, and #8:
- Req #2: RL model catalog ranked strictly largest-to-smallest with 1-line descriptions
- Req #3: Pure Remote SSH execution (0% local compute, remote sim+train, frame/dataset import)
- Req #5: Immediate Stop Training (local + headless + remote SSH) & clean simulation reset
- Req #8: Hardware/model realism rejection (HTTP 422) & per-task onboard NPU/GPU compute budget
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
from fastapi.testclient import TestClient

from backend.catalog import get_default_robot, get_robot_by_id
from backend.gis import get_default_environment
from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.engine import PhysicsEngine
from backend.rl.compute_budget import (
    ComputeBudgetEnforcer,
    UnrealisticHardwareConfigError,
    derive_onboard_compute_budget,
    extract_thermal_throttle_multiplier,
    validate_hardware_model_realism,
)
from backend.rl.dataset import DatasetPipeline
from backend.rl.headless_trainer import HeadlessRLTrainer
from backend.rl.model_registry import list_model_catalog
from backend.rl.ssh_runner import SSHRunner, get_ssh_runner
from backend.rl.trainer import OnlineRLManager
from backend.schemas.models import EdgeHardwareTarget, RLConfig, SSHConfig


# ---------------------------------------------------------------------------
# Requirement #2: Largest-to-Smallest Model Ranking & 1-Line Descriptions
# ---------------------------------------------------------------------------

def test_model_registry_strictly_ranked_largest_to_smallest_with_one_line_descriptions() -> None:
    models = list_model_catalog()
    assert len(models) >= 11

    param_counts = [m.param_count for m in models]
    assert param_counts == sorted(param_counts, reverse=True)
    assert [m.size_rank for m in models] == list(range(1, len(models) + 1))

    for m in models:
        d = m.to_dict()
        assert d["size_label"]
        assert d["memory_mb"] > 0
        assert d["flops_per_step"] > 0
        assert d["min_tops_required"] > 0
        assert d["description"] and "\n" not in d["description"]
        assert d["one_line_description"] == d["description"]


def test_api_rl_models_endpoint_sorted_and_annotated() -> None:
    from backend.main import app

    with TestClient(app) as client:
        res = client.get("/api/rl/models")
        assert res.status_code == 200
        body = res.json()
        assert body["sort_order"] == "param_count_desc"
        models = body["models"]
        assert len(models) >= 11
        counts = [m["param_count"] for m in models]
        assert counts == sorted(counts, reverse=True)
        assert all(m.get("one_line_description") and "\n" not in m["one_line_description"] for m in models)
        assert all("compatible" in m for m in models)
        assert all(m.get("fit_level") in ("fit", "barely_fit", "not_fit") for m in models)
        assert all(m.get("fit_label") in ("Fit", "Barely Fit", "Not Fit") for m in models)
        assert all(isinstance(m.get("fit_ratios"), dict) for m in models)
        assert all(isinstance(m.get("warnings"), list) for m in models)
        assert all(m["compatible"] == (m["fit_level"] != "not_fit") for m in models)


# ---------------------------------------------------------------------------
# Requirement #8 + Fix #2: 3-Level HuggingFace Fit (fit / barely_fit / not_fit)
# ---------------------------------------------------------------------------

def test_realism_validator_three_level_fit_and_hard_rejections() -> None:
    # 1. Low-TOPS micro-drone (Crazyflie 0.15 TOPS) + 1.5B LLM -> NOT FIT
    cf = get_robot_by_id("crazyflie_21") or get_default_robot().model_copy(
        update={"mass_kg": 0.03, "edge_target": EdgeHardwareTarget(device_name="GAP8 RISC-V", tops=0.1, vram_mb=512, target_hz=100, precision="int8")}
    )
    res_llm = validate_hardware_model_realism(robot=cf, model_id="Qwen/Qwen2.5-1.5B-Instruct", control_hz=30)
    assert res_llm.valid is False
    assert res_llm.fit_level == "not_fit"
    assert res_llm.fit_label == "Not Fit"
    assert res_llm.bottleneck in ("vram_mb", "tops", "inference_latency_ms")
    assert len(res_llm.violations) >= 2
    assert len(res_llm.compatible_models) >= 1
    assert any(c["model_id"] == "edge_mlp" for c in res_llm.compatible_models)
    assert all(c.get("fit_level") in ("fit", "barely_fit") for c in res_llm.compatible_models)
    assert len(res_llm.suggestions) >= 1
    assert res_llm.fit_ratios["vram_ratio"] > 1.05

    # 2. Crazyflie 0.027kg + 250W RTX 4090 -> NOT FIT on TDP power budget
    res_tdp = validate_hardware_model_realism(
        robot=cf,
        model_id="edge_mlp",
        edge_target_override=EdgeHardwareTarget(device_name="RTX 4090", tops=660.0, vram_mb=24576, target_hz=50, precision="fp16"),
        control_hz=50,
    )
    assert res_tdp.valid is False
    assert res_tdp.fit_level == "not_fit"
    assert any(v["code"] == "tdp_exceeds_power_budget" for v in res_tdp.violations)

    # 3. Default Jetson Orin Nano (40 TOPS, 8GB) + Qwen2.5-1.5B at 50 Hz -> NOT FIT (latency ratio > 15x)
    x500 = get_default_robot()
    res_hz = validate_hardware_model_realism(robot=x500, model_id="Qwen/Qwen2.5-1.5B-Instruct", control_hz=50)
    assert res_hz.valid is False
    assert res_hz.fit_level == "not_fit"
    assert any(v["code"] == "latency_exceeds_control_period" for v in res_hz.violations)

    # 4. Barely Fit tier: Orin Nano + Qwen2.5-1.5B at 10 Hz -> valid=True, barely_fit, warnings populated
    res_barely = validate_hardware_model_realism(robot=x500, model_id="Qwen/Qwen2.5-1.5B-Instruct", control_hz=10)
    assert res_barely.valid is True
    assert res_barely.fit_level == "barely_fit"
    assert res_barely.fit_label == "Barely Fit"
    assert res_barely.warnings
    assert res_barely.to_dict()["rejected"] is False

    # 5. Comfortable Fit pairings PASS cleanly as fit
    res_cf_ok = validate_hardware_model_realism(robot=cf, model_id="edge_mlp", control_hz=50)
    assert res_cf_ok.valid is True and res_cf_ok.fit_level == "fit" and res_cf_ok.fit_label == "Fit"
    res_x500_ok = validate_hardware_model_realism(robot=x500, model_id="decision_transformer", control_hz=30)
    assert res_x500_ok.valid is True and res_x500_ok.fit_level == "fit"
    agx = get_robot_by_id("dji_matrice_350_rtk") or x500.model_copy(
        update={"mass_kg": 6.4, "edge_target": EdgeHardwareTarget(device_name="Jetson AGX Orin", tops=275.0, vram_mb=32768, target_hz=50, precision="fp16")}
    )
    res_agx_ok = validate_hardware_model_realism(robot=agx, model_id="Qwen/Qwen2.5-1.5B-Instruct", control_hz=3)
    assert res_agx_ok.valid is True and res_agx_ok.fit_level == "fit"


def test_http_realism_rejection_422_barely_fit_200_and_compute_budget_endpoint() -> None:
    from backend.main import app

    with TestClient(app) as client:
        # NOT FIT config (RK3588 2GB + Qwen3-1.7B) -> HTTP 422 with structured rejection payload
        bad_val = client.post(
            "/api/rl/validate-config",
            json={
                "model_id": "Qwen/Qwen3-1.7B",
                "control_hz": 50,
                "edge_target": {"device_name": "RK3588", "tops": 6.0, "vram_mb": 2048, "target_hz": 50, "precision": "fp16"},
            },
        )
        assert bad_val.status_code == 422
        body = bad_val.json()
        assert body["valid"] is False
        assert body["rejected"] is True
        assert body["fit_level"] == "not_fit"
        assert body["fit_label"] == "Not Fit"
        assert isinstance(body["fit_ratios"], dict)
        assert body["bottleneck"] is not None
        assert body["violations"]
        assert body["suggestions"]

        # BARELY FIT config -> HTTP 200 and allowed to start training
        barely_val = client.post(
            "/api/rl/validate-config",
            json={"model_id": "Qwen/Qwen2.5-1.5B-Instruct", "control_hz": 10},
        )
        assert barely_val.status_code == 200
        bv = barely_val.json()
        assert bv["valid"] is True
        assert bv["fit_level"] == "barely_fit"
        assert bv["fit_label"] == "Barely Fit"
        assert bv["warnings"]

        # Start training with barely_fit model -> HTTP 200, then immediately stop & restore config
        prev_cfg = client.get("/api/rl/config").json()
        barely_start = client.post(
            "/api/rl/start",
            json={"model_selection_mode": "explicit", "selected_model_id": "Qwen/Qwen2.5-1.5B-Instruct", "target_sim_hz": 10},
        )
        try:
            assert barely_start.status_code == 200, barely_start.text
        finally:
            client.post("/api/rl/stop")
            client.put("/api/rl/config", json=prev_cfg)

        # FIT config -> HTTP 200
        ok_val = client.post("/api/rl/validate-config", json={"model_id": "edge_mlp", "control_hz": 30})
        assert ok_val.status_code == 200
        assert ok_val.json()["valid"] is True
        assert ok_val.json()["fit_level"] == "fit"

        # Req #10: Start training with NOT FIT model never blocks (HTTP 200 + advisory_warnings)
        prev_cfg2 = client.get("/api/rl/config").json()
        soft_start = client.post(
            "/api/rl/start",
            json={"model_selection_mode": "explicit", "selected_model_id": "Qwen/Qwen3-1.7B", "target_sim_hz": 50},
        )
        try:
            assert soft_start.status_code == 200, soft_start.text
            sb = soft_start.json()
            assert sb["mode"] == "training"
            assert sb.get("advisory_warnings")
        finally:
            client.post("/api/rl/stop")
            client.put("/api/rl/config", json=prev_cfg2)

        # Compute budget endpoint returns per-task caps
        cb_res = client.get("/api/rl/compute-budget")
        assert cb_res.status_code == 200
        cb = cb_res.json()
        assert cb["ok"] is True
        assert cb["budget"]["per_task_torch_threads"] >= 1
        assert cb["budget"]["vram_cap_mb"] > 0
        assert cb["budget"]["simulated_inference_latency_ms"] > 0


def test_per_task_compute_budget_enforcer_and_thermal_throttling_hook() -> None:
    robot = get_default_robot()
    budget = derive_onboard_compute_budget(
        robot=robot,
        model_id="decision_transformer",
        control_hz=30,
        parallel_tasks=8,
    )
    # Even with 8 parallel tasks, per-task budget stays capped to 1 onboard Jetson Orin Nano
    assert budget.parallel_tasks == 8
    assert budget.rated_tops == pytest.approx(robot.edge_target.tops)
    assert budget.vram_cap_mb == pytest.approx(robot.edge_target.vram_mb)
    assert budget.per_task_torch_threads <= 4

    enforcer = ComputeBudgetEnforcer(budget)
    base_tops = budget.effective_tops
    base_lat = budget.simulated_inference_latency_ms

    # Thermal throttling hook (e.g. 50% throttle from thermal model)
    m = extract_thermal_throttle_multiplier({"thermal": {"compute_throttle_factor": 0.5}})
    assert m == pytest.approx(0.5)
    enforcer.update_thermal_throttle(m)
    assert enforcer.budget.effective_tops == pytest.approx(base_tops * 0.5, rel=1e-2)
    assert enforcer.budget.simulated_inference_latency_ms == pytest.approx(base_lat * 2.0, rel=1e-2)

    tel = enforcer.measure_and_enforce_step(0.01)
    assert tel["effective_latency_ms"] >= tel["enforced_latency_floor_ms"]
    assert tel["thermal_throttle_multiplier"] == pytest.approx(0.5)
    env_vars = enforcer.to_remote_env_vars()
    assert int(env_vars["TORCH_NUM_THREADS"]) == budget.per_task_torch_threads


# ---------------------------------------------------------------------------
# Requirement #3: Pure Remote SSH Execution (ZERO Local Computation)
# ---------------------------------------------------------------------------

class _FakeSFTP:
    def __init__(self, store: Dict[str, str]) -> None:
        self.store = store

    def open(self, path: str, mode: str = "r"):
        store = self.store
        class _Buf(io.StringIO):
            def close(self_inner):
                store[path] = self_inner.getvalue()
                super().close()
            def __exit__(self_inner, *args):
                self_inner.close()
        return _Buf()

    def stat(self, path: str):
        if path not in self.store:
            raise FileNotFoundError(path)
        return True

    def get(self, rpath: str, lpath: str):
        Path(lpath).write_text(self.store[rpath], encoding="utf-8")

    def close(self) -> None:
        pass


class _FakeSSHClient:
    def __init__(self, store: Dict[str, str], commands: List[str]) -> None:
        self.store = store
        self.commands = commands

    def open_sftp(self):
        return _FakeSFTP(self.store)

    def close(self) -> None:
        pass


def test_pure_remote_ssh_execution_zero_local_compute_and_data_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ssh = get_ssh_runner()
    store: Dict[str, str] = {}
    commands: List[str] = []

    def _fake_connect(cfg, timeout=10.0):
        return _FakeSSHClient(store, commands)

    def _fake_exec(client, cmd: str, timeout: float = 15.0):
        commands.append(cmd)
        if "echo $HOME" in cmd:
            return 0, "/home/ubuntu", ""
        if "remote_train_worker.py" in cmd:
            return 0, "42424", ""
        if "frames.jsonl" in cmd:
            frame = {
                "type": "sim_frame",
                "mode": "training",
                "execution_mode": "remote_ssh",
                "local_compute_pct": 0.0,
                "step": 7,
                "episode": 0,
                "state": {"t": 0.23, "position": [1.0, 2.0, 5.0], "velocity": [0.5, 0.0, 0.0]},
            }
            return 0, json.dumps(frame), ""
        if "dataset_rollout.jsonl" in cmd:
            row = {
                "run_id": "ssh_test",
                "step": 7,
                "episode": 0,
                "episode_step": 7,
                "obs": [0.0] * 8,
                "action": [0.1, 0.0, 0.0, 0.0],
                "reward": 1.25,
                "control_source": "ai_policy",
                "execution_mode": "remote_ssh",
            }
            return 0, json.dumps(row), ""
        if "kill -0" in cmd:
            return 0, "", ""
        return 0, "Linux remote-gpu", ""

    monkeypatch.setattr(ssh, "_connect", _fake_connect)
    monkeypatch.setattr(SSHRunner, "_exec", staticmethod(_fake_exec))

    cfg = SSHConfig(host="10.0.0.5", username="ubuntu", remote_dir="~/runs")
    eng = PhysicsEngine(get_default_robot(), get_default_environment())
    ds = DatasetPipeline(jsonl_path=tmp_path / "ssh_ds.jsonl", exports_dir=tmp_path / "exp")
    mgr = OnlineRLManager(engine=eng, dataset=ds, config=RLConfig(policy_type="edge_mlp", device="cpu"))
    received_frames: List[Dict[str, Any]] = []
    mgr.register_ws_callback(received_frames.append)

    try:
        conn = ssh.connect_remote_mode(cfg)
        assert conn["ok"] is True
        assert conn["remote_mode_active"] is True
        assert conn["local_compute_pct"] == 0.0

        # 1. OnlineRLManager.start() delegates purely to SSH with ZERO local steps
        st = mgr.start()
        assert st["execution_mode"] == "remote_ssh"
        assert st["local_compute_pct"] == 0.0
        assert st["local_step_executions"] == 0
        assert st["local_train_updates"] == 0
        assert "remote_job" in st and st["remote_job"]["pid"] == 42424

        # Verify remote job_spec.json includes per-task onboard compute budget
        spec_key = st["remote_job"]["remote_dir"] + "/job_spec.json"
        assert spec_key in store
        spec_data = json.loads(store[spec_key])
        assert spec_data["compute_budget"]["per_task_torch_threads"] >= 1
        assert spec_data["execution_mode"] == "remote_ssh"

        # 2. Local step_once is strictly blocked while SSH remote mode is active
        with pytest.raises(RuntimeError, match="0% local compute"):
            mgr.step_once()
        assert mgr.local_step_executions == 0

        # 3. HeadlessRLTrainer.train() also delegates strictly to SSH (0% local compute)
        hl = HeadlessRLTrainer(get_default_robot(), get_default_environment(), RLConfig(policy_type="edge_mlp"))
        hl_res = hl.train(total_steps=64, eval_episodes=1)
        assert hl_res["execution_mode"] == "remote_ssh"
        assert hl_res["local_compute_pct"] == 0.0

        # 4. Streamed remote frames & transitions import into local WS callback & DatasetPipeline
        poll_res = ssh.poll_remote_stream()
        assert poll_res["ok"] is True
        assert ssh.latest_frame()["step"] == 7
        assert ssh._imported_transitions >= 1
        assert any(f.get("execution_mode") == "remote_ssh" for f in received_frames)
        assert ds.summary()["total_transitions"] >= 1

        # 5. Stop training immediately kills remote PID & resets local sim state
        stop_res = mgr.stop(reset_simulation=True)
        assert stop_res["stopped"] is True
        assert stop_res["reset"] is True
        assert any("kill -TERM 42424" in c for c in commands)
    finally:
        ssh.disconnect_remote_mode()


# ---------------------------------------------------------------------------
# Requirement #5: Immediate Stop Training & Clean Simulation Reset
# ---------------------------------------------------------------------------

def test_stop_training_immediately_halts_and_resets_simulation(tmp_path: Path) -> None:
    robot = get_default_robot()
    env = get_default_environment()
    eng = PhysicsEngine(robot, env)
    ds = DatasetPipeline(jsonl_path=tmp_path / "stop_ds.jsonl", exports_dir=tmp_path / "exp")
    mgr = OnlineRLManager(engine=eng, dataset=ds, config=RLConfig(policy_type="edge_mlp", device="cpu"))
    ws_frames: List[Dict[str, Any]] = []
    mgr.register_ws_callback(ws_frames.append)

    # Advance simulation away from initial spawn pose
    mgr.mode = "training"
    for _ in range(10):
        mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
    assert eng.t > 0.0
    assert mgr.episode_step == 10

    t0 = time.perf_counter()
    res = mgr.stop(reset_simulation=True)
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.0
    assert res["mode"] == "stopped"
    assert res["stopped"] is True
    assert res["reset"] is True
    assert res["state"]["t"] == pytest.approx(0.0, abs=1e-6)
    assert res["state"]["velocity"] == [0.0, 0.0, 0.0]
    assert res["state"]["position"][0] == pytest.approx(env.spawn_position[0], abs=1e-3)
    assert res["state"]["position"][1] == pytest.approx(env.spawn_position[1], abs=1e-3)
    assert mgr.episode_step == 0
    assert mgr.episode_reward == 0.0
    assert ws_frames and ws_frames[-1]["mode"] == "stopped"


def test_headless_trainer_immediate_cancel_via_stop_event(tmp_path: Path) -> None:
    stop_ev = threading.Event()
    stop_ev.set()
    trainer = HeadlessRLTrainer(
        get_default_robot(),
        get_default_environment(),
        RLConfig(policy_type="edge_mlp", num_envs=2, rollout_steps=16, hidden_dims=[32, 32], device="cpu"),
        models_dir=tmp_path / "models",
    )
    res = trainer.train(total_steps=2048, eval_episodes=1, stop_event=stop_ev)
    assert res["stopped"] is True
    assert res["cancelled"] is True
