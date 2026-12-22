"""Milestone M4 / R5 verification tests: local ~1B experiment, parallel benchmark, and M4 FastAPI routes."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.physics.constants import FIXED_CONTROL_DT
from backend.rl.dataset import DatasetPipeline, validate_dataset_integrity
from backend.rl.local_llm_experiment import (
    DEFAULT_LOCAL_1B_MODEL_ID,
    HFLocalLLMRunner,
    extract_action_from_text,
    format_telemetry_prompt,
    run_local_1b_experiment,
)
from backend.schemas.models import EnvironmentSpec


class _MockLocal1BRunner:
    """Deterministic offline mock mimicking a ~1B causal LM runner."""

    def __init__(self, fail_every_n: int = 0) -> None:
        self.model_id = DEFAULT_LOCAL_1B_MODEL_ID
        self.architecture = "Qwen2ForCausalLM"
        self.param_count = 1_543_714_304
        self.dtype = "torch.float16"
        self.device = "mps"
        self.load_time_s = 0.05
        self.hardware_constraints: List[str] = []
        self._calls = 0
        self._fail_every_n = fail_every_n

    def generate(self, prompt: str, max_new_tokens: int = 64) -> Tuple[str, int, float]:
        self._calls += 1
        if self._fail_every_n > 0 and self._calls % self._fail_every_n == 0:
            return "Sorry, I cannot compute that right now.", 9, 12.5
        payload = {
            "throttle": 0.05,
            "roll": 0.0,
            "pitch": 0.12,
            "yaw": 0.02,
        }
        return json.dumps(payload), 24, 18.4


def test_prompt_formatting_includes_telemetry_lidar_and_hazards() -> None:
    state_dict: Dict[str, Any] = {
        "position": [1.5, -2.0, 6.2],
        "velocity": [2.4, 0.3, -0.1],
        "quaternion": [0.92388, 0.0, 0.0, 0.38268],  # ~45 deg yaw
        "goal_position": [10.0, 4.0, 8.0],
        "dist_goal_m": 10.56,
        "lidar_ranges": [float(i % 8 + 1) * 1.5 for i in range(32)],
        "min_lidar_m": 1.5,
        "gps_jammed": True,
        "failed_motors": [2],
        "in_water": False,
        "crashed": False,
    }
    prompt = format_telemetry_prompt(
        state_dict,
        step_idx=20,
        active_incidents=[{"type": "bird_strike"}],
    )
    assert "step=20" in prompt
    assert "pos_enu_m=[1.50, -2.00, 6.20]" in prompt
    assert "vel_mps=[2.40, 0.30, -0.10]" in prompt
    assert "yaw=45.0" in prompt
    assert "goal_delta_m=[8.50, 6.00, 1.80]" in prompt
    assert "lidar_8sector_m=" in prompt
    assert "min_clearance_m=1.50" in prompt
    assert "gps_jammed" in prompt
    assert "failed_motors:[2]" in prompt
    assert "bird_strike" in prompt
    assert "close_obstacle_1.5m" in prompt


def test_extract_action_from_text_and_hover_fallback() -> None:
    # 1. Clean JSON with clamping
    act1, ok1, err1 = extract_action_from_text('{"throttle": 1.8, "roll": -2.5, "pitch": 0.4, "yaw": -0.25}')
    assert ok1 is True and err1 == ""
    assert np.allclose(act1, [1.0, -1.0, 0.4, -0.25], atol=1e-6)

    # 2. Markdown code fence + prose
    raw2 = (
        "Here is the control command:\n"
        "```json\n"
        '{"throttle": 0.1, "roll": -0.2, "pitch": 0.3, "yaw": 0.0}\n'
        "```\n"
        "Safe flight."
    )
    act2, ok2, _ = extract_action_from_text(raw2)
    assert ok2 is True
    assert np.allclose(act2, [0.1, -0.2, 0.3, 0.0], atol=1e-6)

    # 3. Malformed / missing keys / non-finite / bool -> safe hover [0, 0, 0, 0]
    for bad in (
        "",
        "not json at all",
        '{"throttle": 0.2, "roll": 0.1}',  # missing pitch, yaw
        '{"throttle": true, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}',
        '{"throttle": NaN, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}',
    ):
        act_bad, ok_bad, reason = extract_action_from_text(bad)
        assert ok_bad is False
        assert reason != ""
        assert np.allclose(act_bad, [0.0, 0.0, 0.0, 0.0], atol=1e-6)


def test_local_1b_closed_loop_experiment_offline_mock(tmp_path: Path) -> None:
    ds = DatasetPipeline(jsonl_path=tmp_path / "exp.jsonl", exports_dir=tmp_path / "exports")
    mock_runner = _MockLocal1BRunner(fail_every_n=3)

    report = run_local_1b_experiment(
        model_id=DEFAULT_LOCAL_1B_MODEL_ID,
        preset_id="urban_corridor",
        max_steps=30,
        decision_stride=10,
        run_bc_distill=True,
        seed=42,
        report_dir=tmp_path / "runs",
        dataset_pipeline=ds,
        model_runner=mock_runner,
    )

    required_keys = {
        "model_id",
        "architecture",
        "param_count",
        "dtype",
        "device",
        "load_time_s",
        "rss_before_mb",
        "rss_after_load_mb",
        "rss_peak_mb",
        "mps_allocated_mb",
        "mps_driver_allocated_mb",
        "num_inferences",
        "mean_latency_ms",
        "p50_latency_ms",
        "p95_latency_ms",
        "mean_tokens_per_sec",
        "valid_json_rate",
        "sim_steps",
        "sim_time_s",
        "total_reward",
        "mean_dist_goal_m",
        "final_dist_goal_m",
        "min_clearance_m",
        "collisions",
        "waypoints_reached",
        "bc_distill_loss",
        "hardware_constraints",
        "status",
        "report_path",
    }
    assert required_keys.issubset(report.keys())
    assert report["model_id"] == DEFAULT_LOCAL_1B_MODEL_ID
    assert report["param_count"] == 1_543_714_304
    assert report["num_inferences"] == 3  # steps 0, 10, 20
    assert report["valid_json_rate"] == pytest.approx(2.0 / 3.0, abs=1e-3)
    assert report["sim_steps"] == 30
    assert report["sim_time_s"] == pytest.approx(30 * FIXED_CONTROL_DT, abs=1e-3)
    assert report["bc_distill_loss"] is not None and np.isfinite(report["bc_distill_loss"])
    assert report["rss_peak_mb"] >= report["rss_before_mb"] > 0.0

    report_file = Path(report["report_path"])
    assert report_file.exists()
    saved = json.loads(report_file.read_text(encoding="utf-8"))
    assert saved["model_id"] == DEFAULT_LOCAL_1B_MODEL_ID

    integrity = validate_dataset_integrity(tmp_path / "exp.jsonl")
    assert integrity["valid"] is True
    assert integrity["total_transitions"] == 30


def test_hf_runner_mps_to_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeTokenizer:
        pad_token_id = None
        eos_token_id = 2
        chat_template = None

        def __call__(self, text: str, return_tensors: str = "pt"):
            return {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)}

        def decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
            return '{"throttle": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}'

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)
            self.config = type("Cfg", (), {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2"})()

        def to(self, *args: Any, **kwargs: Any):
            if args and str(args[0]) == "mps":
                raise RuntimeError("Simulated MPS out-of-memory")
            return super().to(*args, **kwargs)

        def generate(self, **kwargs: Any) -> torch.Tensor:
            return torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: _FakeTokenizer())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: _FakeModel())
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    runner = HFLocalLLMRunner(model_id="mock/tiny-1b", device_pref="mps")
    assert runner.device == "cpu"
    assert runner.dtype == "torch.float32"
    assert any("mps_fp16_fallback_to_cpu_fp32" in c for c in runner.hardware_constraints)

    txt, gen_toks, lat_ms = runner.generate("test prompt", max_new_tokens=16)
    assert gen_toks == 2
    assert lat_ms >= 0.0
    act, valid, _ = extract_action_from_text(txt)
    assert valid is True
    assert np.allclose(act, [0.0, 0.0, 0.0, 0.0])


def test_benchmark_parallel_script_equivalence_and_speed() -> None:
    from backend.scripts.benchmark_parallel import benchmark_rollout, verify_bit_exact_equivalence

    equiv = verify_bit_exact_equivalence(preset_id="urban_corridor", seed=777, steps=15)
    assert equiv["passed"] is True

    r1 = benchmark_rollout(1, "serial", steps_per_env=30)
    r2 = benchmark_rollout(2, "multiprocess", steps_per_env=30)
    assert r1["steady_state_steps_per_sec"] > 0
    assert r2["steady_state_steps_per_sec"] > 0


def _poll_job(client: TestClient, job_id: str, timeout_s: float = 45.0) -> Dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        res = client.get(f"/api/rl/jobs/{job_id}")
        assert res.status_code == 200
        body = res.json()
        if body["status"] in ("completed", "failed"):
            return body
        time.sleep(0.1)
    raise AssertionError(f"Job {job_id} timed out after {timeout_s}s")


def test_m4_api_endpoints_build_course_jobs_eval_load_and_integrity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.main import app
    from backend.rl.trainer import get_rl_manager

    with TestClient(app) as client:
        mgr = get_rl_manager()
        orig_env = app.state.active_env.model_copy(deep=True)
        try:
            # 1. Unknown job -> 404
            r404 = client.get("/api/rl/jobs/nonexistent_job_id")
            assert r404.status_code == 404

            # 2. Build procedural course
            for ctype in ("pillars", "slalom", "corridor", "urban_canyon"):
                resp = client.post(
                    "/api/environments/build-course",
                    json={
                        "course_type": ctype,
                        "num_obstacles": 8,
                        "area_size_m": 100.0,
                        "min_height_m": 6.0,
                        "max_height_m": 18.0,
                        "seed": 42,
                        "include_trees": True,
                        "add_waypoints": True,
                    },
                )
                assert resp.status_code == 200
                env_obj = EnvironmentSpec(**resp.json())
                assert len(env_obj.buildings) > 0
                assert len(env_obj.trees) > 0
                assert len(env_obj.waypoints) >= 2
                assert app.state.active_env.id == env_obj.id

            # 3. Headless parallel training job -> evaluate -> load-policy
            tr_resp = client.post(
                "/api/rl/train-headless",
                json={
                    "rl_config": {
                        "task": "obstacle_avoidance",
                        "policy_type": "edge_mlp",
                        "num_envs": 2,
                        "rollout_steps": 32,
                        "batch_size": 32,
                        "max_episode_steps": 60,
                        "hidden_dims": [32, 32],
                        "seed": 42,
                    },
                    "total_steps": 64,
                    "eval_episodes": 1,
                    "export_precision": "fp32",
                },
            )
            assert tr_resp.status_code == 202
            tr_body = tr_resp.json()
            assert tr_body["status"] == "queued"
            tr_job = _poll_job(client, tr_body["job_id"])
            assert tr_job["status"] == "completed", tr_job.get("error")
            tr_res = tr_job["result"]
            assert tr_res is not None
            assert "baseline_metrics" in tr_res and "trained_metrics" in tr_res
            st_path = tr_res["exported"]["safetensors"]
            assert Path(st_path).exists()

            # 4. Evaluate policy
            ev_resp = client.post(
                "/api/rl/evaluate",
                json={"artifact_path": st_path, "num_episodes": 1, "seed": 100, "deterministic": True},
            )
            assert ev_resp.status_code == 200
            ev_json = ev_resp.json()
            assert ev_json["ok"] is True
            assert ev_json["num_episodes"] == 1
            assert "mean_return" in ev_json and len(ev_json["episodes"]) == 1

            # 5. Load policy for live eval preview
            lp_resp = client.post(
                "/api/rl/load-policy",
                json={"artifact_path": st_path, "start_eval_preview": True},
            )
            assert lp_resp.status_code == 200
            lp_json = lp_resp.json()
            assert lp_json["ok"] is True
            assert lp_json["eval_policy_active"] is True
            assert lp_json["mode"] == "preview"

            st_resp = client.get("/api/rl/status")
            assert st_resp.status_code == 200
            assert st_resp.json()["eval_policy_active"] is True
            mgr.stop()

            # 6. Parallel data collection + dataset integrity + summary
            col_resp = client.post(
                "/api/rl/collect-parallel",
                json={
                    "num_envs": 2,
                    "steps_per_env": 15,
                    "task": "obstacle_avoidance",
                    "domain_randomization": {"enabled": True, "seed": 42},
                    "seed": 42,
                    "clear_existing": True,
                },
            )
            assert col_resp.status_code == 202
            col_job = _poll_job(client, col_resp.json()["job_id"])
            assert col_job["status"] == "completed", col_job.get("error")
            assert col_job["result"]["total_collected"] == 30
            assert col_job["result"]["integrity"]["valid"] is True

            int_resp = client.get("/api/dataset/integrity")
            assert int_resp.status_code == 200
            int_json = int_resp.json()
            assert int_json["valid"] is True
            assert int_json["env_ids"] == [0, 1]

            sum_resp = client.get("/api/dataset/summary")
            assert sum_resp.status_code == 200
            sum_json = sum_resp.json()
            assert sum_json["integrity_ok"] is True
            assert sum_json["env_ids"] == [0, 1]

            # 7. Local ~1B experiment route (offline mocked for fast API test)
            import backend.rl.router as rl_router_mod

            monkeypatch.setattr(
                rl_router_mod,
                "run_local_1b_experiment",
                lambda **kw: run_local_1b_experiment(
                    model_id=kw.get("model_id", DEFAULT_LOCAL_1B_MODEL_ID),
                    preset_id=kw.get("preset_id", "urban_corridor"),
                    max_steps=10,
                    decision_stride=5,
                    run_bc_distill=True,
                    seed=42,
                    report_dir=tmp_path / "api_runs",
                    dataset_pipeline=kw.get("dataset_pipeline"),
                    model_runner=_MockLocal1BRunner(),
                    progress_cb=kw.get("progress_cb"),
                ),
            )
            exp_resp = client.post(
                "/api/rl/local-1b-experiment",
                json={
                    "model_id": DEFAULT_LOCAL_1B_MODEL_ID,
                    "preset_id": "urban_corridor",
                    "max_steps": 10,
                    "decision_stride": 5,
                    "run_bc_distill": True,
                    "seed": 42,
                },
            )
            assert exp_resp.status_code == 202
            exp_job = _poll_job(client, exp_resp.json()["job_id"])
            assert exp_job["status"] == "completed", exp_job.get("error")
            assert Path(exp_job["result"]["report_path"]).exists()
        finally:
            mgr.stop()
            app.state.active_env = orig_env
            app.state.physics_engine.set_environment(orig_env)
            if hasattr(mgr, "on_env_changed"):
                mgr.on_env_changed(orig_env)
            mgr.dataset.clear()


@pytest.mark.skipif(
    os.getenv("DRONELAB_RUN_LIVE_1B") != "1",
    reason="Live HF ~1B model test gated by DRONELAB_RUN_LIVE_1B=1",
)
def test_live_local_1b_model_experiment(tmp_path: Path) -> None:
    report = run_local_1b_experiment(
        model_id=DEFAULT_LOCAL_1B_MODEL_ID,
        preset_id="urban_corridor",
        max_steps=30,
        decision_stride=10,
        run_bc_distill=True,
        seed=42,
        report_dir=tmp_path / "live_runs",
    )
    assert report["param_count"] > 500_000_000
    assert report["num_inferences"] >= 1
    assert Path(report["report_path"]).exists()
