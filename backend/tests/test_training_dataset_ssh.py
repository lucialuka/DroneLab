"""Training freeze, dataset metrics, checkpoint export, and pasted SSH keys."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from backend.catalog import get_default_robot
from backend.gis import get_default_environment
from backend.physics.engine import PhysicsEngine
from backend.rl.dataset import DatasetPipeline, episode_completion_pct
from backend.rl.ssh_runner import _load_private_key_from_text, _redact_ssh_error
from backend.rl.trainer import OnlineRLManager
from backend.schemas.models import RLConfig, SSHConfig


def _row(step: int, episode: int, **extra):
    rec = {
        "step": step,
        "episode": episode,
        "episode_step": step,
        "obs": [0.0] * 8,
        "action": [0.2, -0.1, 0.05, 0.0],
        "reward": 1.5,
        "control_source": "ai_policy",
        "dist_goal_m": extra.pop("dist_goal_m", 10.0),
        "min_lidar_m": extra.pop("min_lidar_m", 4.0),
        "power_w": extra.pop("power_w", 180.0),
        "dt_s": 1.0 / 30.0,
    }
    rec.update(extra)
    return rec


def test_summary_does_not_run_full_integrity_and_stays_cheap(tmp_path: Path) -> None:
    ds = DatasetPipeline(jsonl_path=tmp_path / "live.jsonl", exports_dir=tmp_path / "exp", max_memory=8)
    for i in range(24):
        ds.record(_row(i + 1, 0, dist_goal_m=12.0 - i * 0.2, task_completed=False, total_waypoints=2))
    ds.flush()

    called = {"n": 0}
    original = ds.check_integrity

    def wrapped():
        called["n"] += 1
        return original()

    ds.check_integrity = wrapped  # type: ignore[method-assign]
    t0 = time.perf_counter()
    summary = ds.summary()
    elapsed = time.perf_counter() - t0
    assert called["n"] == 0
    assert summary["total_transitions"] == 24
    assert "avg_completion_pct" in summary
    assert elapsed < 0.5


def test_integrity_does_not_block_record_or_flush(tmp_path: Path) -> None:
    ds = DatasetPipeline(jsonl_path=tmp_path / "live.jsonl", exports_dir=tmp_path / "exp", max_memory=4)
    for i in range(20):
        ds.record(_row(i + 1, 0))
    ds.flush()

    started = threading.Event()
    finished = threading.Event()

    def slow_integrity() -> None:
        started.set()
        ds.check_integrity()
        finished.set()

    worker = threading.Thread(target=slow_integrity)
    worker.start()
    assert started.wait(1.0)
    t0 = time.perf_counter()
    ds.record(_row(21, 0, dist_goal_m=3.0))
    ds.flush()
    assert time.perf_counter() - t0 < 0.5
    worker.join(timeout=5.0)
    assert finished.is_set()


def test_episode_metrics_include_completion_and_control(tmp_path: Path) -> None:
    ds = DatasetPipeline(jsonl_path=tmp_path / "live.jsonl", exports_dir=tmp_path / "exp")
    ds.record(
        _row(
            1,
            0,
            dist_goal_m=10.0,
            waypoints_completed=0,
            total_waypoints=2,
            task_completed=False,
        )
    )
    ds.record(
        _row(
            2,
            0,
            dist_goal_m=4.0,
            waypoints_completed=1,
            total_waypoints=2,
            task_completed=False,
            min_lidar_m=0.4,
        )
    )
    ds.record(
        _row(
            3,
            0,
            dist_goal_m=0.4,
            waypoints_completed=2,
            total_waypoints=2,
            task_completed=True,
        )
    )
    eps = ds.list_episodes()
    assert len(eps) == 1
    ep = eps[0]
    assert ep["success"] is True
    assert ep["completion_pct"] == 100.0
    assert ep["steps"] == 3
    assert ep["mean_tracking_error_m"] > 0
    assert ep["mean_control_effort"] > 0
    assert ep["violation_count"] >= 1
    summary = ds.summary()
    assert summary["success_count"] == 1
    assert summary["avg_completion_pct"] == 100.0


def test_partial_episode_completion_is_between_zero_and_hundred() -> None:
    pct = episode_completion_pct(
        {
            "success": False,
            "waypoints_completed": 1,
            "total_waypoints": 4,
            "start_dist_goal_m": 10.0,
            "last_dist_goal_m": 5.0,
        }
    )
    assert 25.0 < pct < 50.0


def test_dataset_summary_endpoint_skips_integrity() -> None:
    from backend.main import app

    with TestClient(app) as client:
        t0 = time.perf_counter()
        res = client.get("/api/dataset/summary")
        elapsed = time.perf_counter() - t0
        assert res.status_code == 200
        body = res.json()
        assert "total_transitions" in body
        assert "training" in body
        assert "checkpoint" in body
        assert "avg_completion_pct" in body
        # Full integrity of a large live session previously took many seconds and froze training.
        assert elapsed < 8.0


def test_stop_training_while_dataset_summary_runs() -> None:
    from backend.main import app

    with TestClient(app) as client:
        start = client.post("/api/rl/start", json={"algorithm": "ppo", "max_episode_steps": 64})
        assert start.status_code == 200
        time.sleep(0.2)
        summary = client.get("/api/dataset/summary")
        assert summary.status_code == 200
        t0 = time.perf_counter()
        stop = client.post("/api/rl/stop")
        elapsed = time.perf_counter() - t0
        assert stop.status_code == 200
        assert stop.json().get("mode") == "stopped"
        assert elapsed < 8.0
        status = client.get("/api/rl/status")
        assert status.json().get("mode") == "stopped"


def test_export_without_checkpoint_is_rejected_when_untrained(monkeypatch) -> None:
    from backend.main import app
    from backend.rl.trainer import get_rl_manager

    mgr = get_rl_manager()
    monkeypatch.setattr(mgr, "checkpoint_status", lambda: {"available": False, "filename": None})
    monkeypatch.setattr(mgr, "step_count", 0)
    with TestClient(app) as client:
        res = client.post("/api/models/export-edge", json={"precision": "fp32"})
        assert res.status_code == 409
        assert "checkpoint" in res.json()["detail"].lower()


def test_export_works_after_checkpoint(tmp_path: Path) -> None:
    eng = PhysicsEngine(get_default_robot(), get_default_environment())
    ds = DatasetPipeline(jsonl_path=tmp_path / "ds.jsonl", exports_dir=tmp_path / "exp")
    mgr = OnlineRLManager(engine=eng, dataset=ds, config=RLConfig())
    mgr.step_count = 12
    ckpt = mgr.save_checkpoint(tag="test")
    assert Path(ckpt).exists()
    status = mgr.checkpoint_status()
    assert status["available"] is True
    exported = mgr.export_edge(precision="fp32")
    assert exported.get("filename") or exported.get("path")


def test_ssh_config_accepts_pasted_private_key() -> None:
    cfg = SSHConfig(
        host="127.0.0.1",
        username="ubuntu",
        private_key="-----BEGIN OPENSSH PRIVATE KEY-----\nabc\n-----END OPENSSH PRIVATE KEY-----",
    )
    dumped = cfg.model_dump()
    assert dumped["private_key"].startswith("-----BEGIN OPENSSH PRIVATE KEY-----")
    assert cfg.key_path is None


def test_pasted_ssh_key_parser_rejects_garbage_without_echoing_secret() -> None:
    secret = "-----BEGIN OPENSSH PRIVATE KEY-----\nSUPERSECRETMATERIAL\n-----END OPENSSH PRIVATE KEY-----"
    try:
        _load_private_key_from_text(secret)
        raised = False
    except ValueError as exc:
        raised = True
        assert "SUPERSECRETMATERIAL" not in str(exc)
        assert "BEGIN" not in str(exc)
    assert raised is True
    redacted = _redact_ssh_error(ValueError(secret))
    assert "SUPERSECRETMATERIAL" not in redacted
