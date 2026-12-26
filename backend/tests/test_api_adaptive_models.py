"""API and DRONELAB_PUBLIC_MODE=1 tests for Milestone M4a:
adaptive control status/nudge, model catalog/selection, local-1b auto resolution,
multi-model evaluate-suite job, and eval-reports endpoint.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.rl.model_registry import MAX_MODEL_PARAMS
from backend.rl.trainer import get_rl_manager


def _poll_job(client: TestClient, job_id: str, timeout_s: float = 45.0) -> Dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        res = client.get(f"/api/rl/jobs/{job_id}")
        assert res.status_code == 200
        body = res.json()
        if body["status"] in ("completed", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out after {timeout_s}s")


def test_control_status_and_nudge_private_and_public(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "0")
    import backend.rl.router as router_mod

    fake_runs = tmp_path / "runs"
    fake_runs.mkdir(parents=True, exist_ok=True)
    (fake_runs / "local_1b_control_eval.json").write_text(
        json.dumps({"model_id": "Qwen/Qwen2.5-1.5B-Instruct", "comparison": {}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(router_mod, "RUNS_DIR", fake_runs)

    with TestClient(app) as client:
        mgr = get_rl_manager()
        orig_cfg = mgr.config.model_copy(deep=True)
        try:
            mgr.reset_control_to_context()

            # 1. GET /api/rl/control-status (private mode)
            st = client.get("/api/rl/control-status")
            assert st.status_code == 200
            body = st.json()
            for key in (
                "control_prior_active",
                "use_control_prior",
                "control_mode",
                "lora_adapter_dir",
                "lora_adapter_ready",
                "eval_report_exists",
                "eval_report_path",
                "adaptive_control_enabled",
                "base_control_config",
                "adapted_control_config",
                "control_bounds",
                "adaptation_stats",
            ):
                assert key in body
            assert body["lora_adapter_dir"] is not None
            assert body["eval_report_exists"] is True
            assert body["eval_report_path"] is not None
            base_max_speed = body["base_control_config"]["max_speed_mps"]

            # 2. POST /api/rl/control-nudge (discrete nudge)
            nudge = client.post(
                "/api/rl/control-nudge",
                json={"throttle": 0.4, "pitch": 0.8, "roll": 0.2, "yaw": 0.5, "reset_to_context": False},
            )
            assert nudge.status_code == 200
            nb = nudge.json()
            assert nb["ok"] is True
            assert nb["delta"]
            assert nb["adapted_control_config"]["max_speed_mps"] > base_max_speed
            assert nb["adaptation_stats"]["last_adaptation_source"] == "user_override_nudge"
            assert nb["adaptation_stats"]["override_nudge_count"] >= 1
            for field_name, (lo, hi) in nb["control_bounds"].items():
                val = nb["adapted_control_config"][field_name]
                assert lo - 1e-6 <= val <= hi + 1e-6

            # 3. POST /api/rl/control-nudge (reset_to_context=True)
            rst = client.post("/api/rl/control-nudge", json={"reset_to_context": True})
            assert rst.status_code == 200
            rb = rst.json()
            assert rb["ok"] is True
            assert rb["adapted_control_config"]["max_speed_mps"] == pytest.approx(base_max_speed, abs=1e-6)
            assert rb["adaptation_stats"]["last_adaptation_source"] == "manual_reset"

            # 4. Public mode masks host filesystem paths
            monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "1")
            pub_st = client.get("/api/rl/control-status")
            assert pub_st.status_code == 200
            pub_body = pub_st.json()
            assert pub_body["lora_adapter_dir"] is None
            assert pub_body["eval_report_exists"] is True
            assert pub_body["eval_report_path"] is None
            assert pub_body["adapted_control_config"]["max_speed_mps"] == pytest.approx(base_max_speed, abs=1e-6)
        finally:
            mgr.update_config(orig_cfg)
            mgr.reset_control_to_context()


def test_models_catalog_and_select_private_and_public(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "0")

    with TestClient(app) as client:
        mgr = get_rl_manager()
        orig_cfg = mgr.config.model_copy(deep=True)
        try:
            # 1. GET /api/models/catalog
            cat_res = client.get("/api/models/catalog")
            assert cat_res.status_code == 200
            cat = cat_res.json()
            assert cat["max_param_cap"] == MAX_MODEL_PARAMS
            model_ids = {m["model_id"] for m in cat["models"]}
            assert {"Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct", "decision_transformer", "tcn_decision", "edge_mlp", "edge_gru"}.issubset(model_ids)
            assert "accelerator_tier" in cat["hardware"]
            assert "model_id" in cat["default_selection"]
            assert "model_id" in cat["current_selection"]

            # 2. Explicit selection of non-LLM architecture activates on OnlineRLManager
            sel_tcn = client.post(
                "/api/models/select",
                json={"selection_mode": "explicit", "model_id": "tcn_decision", "activate": True},
            )
            assert sel_tcn.status_code == 200
            sb = sel_tcn.json()
            assert sb["ok"] is True
            assert sb["decision"]["model_id"] == "tcn_decision"
            assert sb["decision"]["family"] == "decision_model"
            assert sb["rl_status"]["policy_type"] == "tcn_decision"
            assert sb["rl_status"]["model_selection_mode"] == "explicit"

            # 3. activate=False does NOT mutate mgr.config.policy_type
            sel_preview = client.post(
                "/api/models/select",
                json={"selection_mode": "explicit", "model_id": "edge_gru", "activate": False},
            )
            assert sel_preview.status_code == 200
            assert sel_preview.json()["decision"]["model_id"] == "edge_gru"
            assert mgr.config.policy_type == "tcn_decision"

            # 4. Auto selection switches to hardware default
            sel_auto = client.post(
                "/api/models/select",
                json={"selection_mode": "auto", "activate": True},
            )
            assert sel_auto.status_code == 200
            assert sel_auto.json()["selection_mode"] == "auto"

            # 5. Reject >2B and unknown/invalid model IDs with HTTP 400
            over_2b = client.post(
                "/api/models/select",
                json={"selection_mode": "explicit", "model_id": "meta-llama/Llama-3.1-8B-Instruct"},
            )
            assert over_2b.status_code == 400
            assert "2B" in over_2b.json()["detail"]

            unknown = client.post(
                "/api/models/select",
                json={"selection_mode": "explicit", "model_id": "nonexistent_arch_xyz"},
            )
            assert unknown.status_code == 400

            bad_auto = client.post(
                "/api/models/select",
                json={"selection_mode": "explicit", "model_id": "auto"},
            )
            assert bad_auto.status_code == 400

            # 6. DRONELAB_PUBLIC_MODE=1 security invariants
            monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "1")
            import huggingface_hub

            def _fail_hf_network(*_args, **_kwargs):
                raise AssertionError("Public catalog must never trigger HF network calls")

            monkeypatch.setattr(huggingface_hub, "HfApi", _fail_hf_network)

            pub_cat = client.get("/api/models/catalog")
            assert pub_cat.status_code == 200
            pub_cat_json = pub_cat.json()
            assert pub_cat_json["hardware"]["public_mode"] is True
            for entry in pub_cat_json["models"]:
                assert "local_path" not in entry
                assert isinstance(entry["local_available"], bool)

            # Built-in neural/decision architectures remain selectable in public mode
            pub_builtin = client.post(
                "/api/models/select",
                json={"selection_mode": "explicit", "model_id": "edge_mlp", "activate": True},
            )
            assert pub_builtin.status_code == 200
            assert pub_builtin.json()["decision"]["model_id"] == "edge_mlp"

            # Local filesystem paths are rejected with 403
            pub_path = client.post(
                "/api/models/select",
                json={"selection_mode": "explicit", "model_id": "/tmp/evil_model.safetensors"},
            )
            assert pub_path.status_code == 403

            # Uncached HF download attempts are rejected with 403
            import backend.rl.router as router_mod

            monkeypatch.setattr(router_mod, "_is_hf_model_locally_available", lambda _rid: False)
            pub_uncached = client.post(
                "/api/models/select",
                json={"selection_mode": "explicit", "model_id": "Qwen/Qwen2.5-0.5B-Instruct"},
            )
            assert pub_uncached.status_code == 403
        finally:
            mgr.update_config(orig_cfg)


def test_local_1b_experiment_auto_selection_cap_control_config_and_public_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import backend.rl.router as router_mod

    monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "0")
    captured: Dict[str, Any] = {}

    def _fake_run_local_1b(**kwargs):
        captured.update(kwargs)
        out_path = tmp_path / "runs" / "local_1b_auto.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_id": kwargs["model_id"],
            "param_count": 494_032_768,
            "within_2b_cap": True,
            "adapted_control_config": kwargs["control_config"].to_dict() if kwargs.get("control_config") else None,
            "report_path": str(out_path),
            "lora_adapter_path": None,
            "status": "completed",
        }
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    monkeypatch.setattr(router_mod, "run_local_1b_experiment", _fake_run_local_1b)

    with TestClient(app) as client:
        mgr = get_rl_manager()
        orig_cfg = mgr.config.model_copy(deep=True)
        try:
            # Nudge a control setting so we verify mgr.adaptive_ctrl.current_config propagates
            mgr.reset_control_to_context()
            mgr.apply_control_override_nudge(pitch=0.9, roll=0.1)
            expected_speed = mgr.adaptive_ctrl.current_config.max_speed_mps

            # 1. model_id=None / selection_mode="auto" resolves via family_hint="hf_llm"
            resp_auto = client.post(
                "/api/rl/local-1b-experiment",
                json={"model_id": None, "selection_mode": "auto", "max_steps": 15, "decision_stride": 5},
            )
            assert resp_auto.status_code == 202
            job = _poll_job(client, resp_auto.json()["job_id"])
            assert job["status"] == "completed", job.get("error")
            assert captured["model_id"] in ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct")
            assert captured["control_config"] is not None
            assert captured["control_config"].max_speed_mps == pytest.approx(expected_speed, abs=1e-6)

            # 2. >2B model_id rejected synchronously with HTTP 400
            resp_big = client.post(
                "/api/rl/local-1b-experiment",
                json={"model_id": "Qwen/Qwen2.5-7B-Instruct", "selection_mode": "explicit"},
            )
            assert resp_big.status_code == 400
            assert "2B" in resp_big.json()["detail"]

            # 3. Public mode blocks uncached HF downloads & custom lora paths with 403
            monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "1")
            monkeypatch.setattr(router_mod, "_is_hf_model_locally_available", lambda _rid: False)
            resp_pub_uncached = client.post(
                "/api/rl/local-1b-experiment",
                json={"model_id": "Qwen/Qwen3-1.7B", "selection_mode": "explicit"},
            )
            assert resp_pub_uncached.status_code == 403

            resp_pub_lora = client.post(
                "/api/rl/local-1b-experiment",
                json={"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "lora_adapter_path": "/tmp/lora"},
            )
            assert resp_pub_lora.status_code == 403
        finally:
            mgr.update_config(orig_cfg)
            mgr.reset_control_to_context()


def test_evaluate_suite_and_eval_reports_private_and_public(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import backend.rl.eval_suite as eval_suite_mod
    import backend.rl.router as router_mod
    from backend.rl.hardware_selector import ModelSelectionDecision, resolve_model_selection

    fake_runs = tmp_path / "runs"
    fake_runs.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(router_mod, "RUNS_DIR", fake_runs)
    monkeypatch.setattr(eval_suite_mod, "RUNS_DIR", fake_runs)
    monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "0")
    # Exercise adding a distinct hardware default independent of the test host's available memory.
    default_model = resolve_model_selection(model_id="edge_gru", requested_device="cpu")
    monkeypatch.setattr(router_mod, "resolve_model_selection", lambda **_kwargs: default_model)

    # Seed local_1b_control_eval.json with host paths to test public-mode masking too
    (fake_runs / "local_1b_control_eval.json").write_text(
        json.dumps(
            {
                "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
                "lora_adapter_dir": "/Users/test/DroneLab_Workspace/models/lora",
                "preset_id": "urban_corridor",
                "max_steps": 30,
                "comparison": {"raw_zeroshot_direct": {"total_reward": 5.0}},
                "report_path": str(fake_runs / "local_1b_control_eval.json"),
                "created_at": 1700000000,
            }
        ),
        encoding="utf-8",
    )

    with TestClient(app) as client:
        # 1. >2B model rejected synchronously with 400
        bad_suite = client.post(
            "/api/rl/evaluate-suite",
            json={"model_ids": ["meta-llama/Llama-3.1-8B-Instruct"], "include_hardware_default": False},
        )
        assert bad_suite.status_code == 400

        # 2. Launch evaluate-suite job across neural + decision models (with include_hardware_default=True)
        suite_resp = client.post(
            "/api/rl/evaluate-suite",
            json={
                "model_ids": ["tcn_decision", "edge_mlp"],
                "include_hardware_default": True,
                "preset_id": "urban_corridor",
                "max_steps": 20,
                "decision_stride": 10,
                "seed": 42,
                "save_to_workspace": True,
            },
        )
        assert suite_resp.status_code == 202
        suite_job = _poll_job(client, suite_resp.json()["job_id"])
        assert suite_job["kind"] == "evaluate_suite"
        assert suite_job["status"] == "completed", suite_job.get("error")
        res = suite_job["result"]
        assert res["num_models"] == 3
        assert res["summary"]["all_within_2b_cap"] is True
        assert (fake_runs / "multi_model_eval.json").exists()

        # 3. GET /api/rl/eval-reports (private mode)
        rep_priv = client.get("/api/rl/eval-reports")
        assert rep_priv.status_code == 200
        rp = rep_priv.json()
        assert rp["count"] == 2
        assert rp["multi_model_eval"]["num_models"] == 3
        assert rp["local_1b_control_eval"]["model_id"] == "Qwen/Qwen2.5-1.5B-Instruct"
        assert all(item["path"] is not None for item in rp["reports"])

        # 4. GET /api/rl/eval-reports & evaluate-suite in public mode mask host paths
        monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "1")
        rep_pub = client.get("/api/rl/eval-reports")
        assert rep_pub.status_code == 200
        rpub = rep_pub.json()
        assert rpub["count"] == 2
        for item in rpub["reports"]:
            assert item["path"] is None
        assert rpub["multi_model_eval"]["report_path"] is None
        assert rpub["local_1b_control_eval"]["report_path"] is None
        assert rpub["local_1b_control_eval"]["lora_adapter_dir"] is None
        assert "/Users/test/" not in rep_pub.text

        pub_suite = client.post(
            "/api/rl/evaluate-suite",
            json={
                "model_ids": ["edge_mlp"],
                "include_hardware_default": False,
                "max_steps": 10,
                "save_to_workspace": False,
            },
        )
        assert pub_suite.status_code == 202
        pub_job = _poll_job(client, pub_suite.json()["job_id"])
        assert pub_job["status"] == "completed"
        assert pub_job["result"]["report_path"] is None

        # Regression: in public mode, hardware-default uncached HF LLM appended via
        # include_hardware_default=True must also be rejected with 403.
        monkeypatch.setattr(
            router_mod,
            "resolve_model_selection",
            lambda **_kw: ModelSelectionDecision(
                selection_mode="auto",
                model_id="Qwen/Qwen2.5-0.5B-Instruct",
                family="hf_llm",
                architecture="Qwen2ForCausalLM",
                device="mps",
                dtype="float16",
                reason="test_hf_default",
                within_2b_cap=True,
                hardware=default_model.hardware,
            ),
        )
        monkeypatch.setattr(router_mod, "_is_hf_model_locally_available", lambda _rid: False)
        pub_hw_hf = client.post(
            "/api/rl/evaluate-suite",
            json={
                "model_ids": None,
                "include_hardware_default": True,
                "max_steps": 10,
                "save_to_workspace": False,
            },
        )
        assert pub_hw_hf.status_code == 403
