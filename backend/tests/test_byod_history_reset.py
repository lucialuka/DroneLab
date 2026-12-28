"""Tests for BYOD user data co-training, fresh-model reset, 5-slot history, O(1) analytics, and non-blocking training loop."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from fastapi.testclient import TestClient

from backend.catalog import get_default_robot, get_robot_by_id
from backend.gis import get_default_environment, get_preset_by_id
from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.engine import PhysicsEngine
from backend.rl.dataset import DatasetPipeline
from backend.rl.external_data import ExternalDatasetManager, UserSchemaCoTrainer
from backend.rl.headless_trainer import HeadlessRLTrainer
from backend.rl.history import SimulationHistoryStore
from backend.rl.policies import build_policy
from backend.rl.trainer import OnlineRLManager
from backend.schemas.models import RLConfig


def _make_manager(tmp_path: Path, **cfg_kw):
    robot = get_default_robot()
    env = get_default_environment()
    eng = PhysicsEngine(robot, env)
    ds = DatasetPipeline(jsonl_path=tmp_path / "live.jsonl", exports_dir=tmp_path / "exports")
    ext = ExternalDatasetManager(base_dir=tmp_path / "user_datasets", exports_dir=tmp_path / "exports")
    hist = SimulationHistoryStore(root_dir=tmp_path / "history", max_entries=5)
    cfg = RLConfig(device="cpu", hidden_dims=[32, 32], rollout_steps=16, batch_size=8, **cfg_kw)
    mgr = OnlineRLManager(engine=eng, dataset=ds, config=cfg, external_data=ext, history_store=hist)
    return mgr, ext, hist, ds


def test_byod_ingest_all_formats_preserves_raw_schema(tmp_path: Path) -> None:
    ext = ExternalDatasetManager(base_dir=tmp_path / "user_ds", exports_dir=tmp_path / "exports")

    # 1. CSV with custom scalar columns
    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow(["t_s", "x", "y", "z", "vx", "vy", "vz", "throttle", "roll_cmd", "pitch_cmd", "yaw_cmd", "reward"])
    for i in range(20):
        writer.writerow([i * 0.05, i * 0.1, -i * 0.05, 5.0 + i * 0.02, 0.5, -0.2, 0.1, 0.4, 0.05, -0.05, 0.0, 1.2])
    csv_bytes = csv_buf.getvalue().encode("utf-8")
    m_csv = ext.ingest_file("custom_flight.csv", csv_bytes)
    assert m_csv["source_format"] == "csv"
    assert m_csv["row_count"] == 20
    assert m_csv["original_columns"] == [
        "t_s", "x", "y", "z", "vx", "vy", "vz", "throttle", "roll_cmd", "pitch_cmd", "yaw_cmd", "reward"
    ]
    assert set(["x", "y", "z", "vx", "vy", "vz"]).issubset(set(m_csv["obs_keys"]))
    assert set(["throttle", "roll_cmd", "pitch_cmd", "yaw_cmd"]).issubset(set(m_csv["action_keys"]))
    assert m_csv["reward_key"] == "reward"
    assert m_csv["obs_dim"] == 6 and m_csv["action_dim"] == 4
    # Exact raw bytes preserved verbatim
    raw_saved = (tmp_path / "user_ds" / m_csv["id"] / "raw" / "custom_flight.csv").read_bytes()
    assert raw_saved == csv_bytes
    assert len(m_csv["sample_rows"]) == 5
    assert "throttle" in m_csv["sample_rows"][0]

    # 2. JSONL with vector obs/action/next_obs/done/episode
    jl_lines = [
        json.dumps({
            "episode": i // 5,
            "obs": [float(i), 0.2, -0.3, 1.0, 0.5],
            "action": [0.1, -0.2, 0.3],
            "next_obs": [float(i + 1), 0.2, -0.3, 1.0, 0.5],
            "reward": 0.5 * (i % 3),
            "done": (i % 5 == 4),
        })
        for i in range(15)
    ]
    jl_bytes = ("\n".join(jl_lines) + "\n").encode("utf-8")
    m_jl = ext.ingest_file("vec_log.jsonl", jl_bytes)
    assert m_jl["source_format"] == "jsonl"
    assert m_jl["obs_dim"] == 5 and m_jl["action_dim"] == 3
    assert m_jl["has_rewards"] is True and m_jl["has_next_obs"] is True
    assert m_jl["episode_count"] == 3
    assert (tmp_path / "user_ds" / m_jl["id"] / "raw" / "vec_log.jsonl").read_bytes() == jl_bytes

    # 3. Parquet
    pq_buf = io.BytesIO()
    pq_table = pa.table({
        "observation.state": pa.array([[float(i), 1.0, 2.0, 3.0] for i in range(12)], type=pa.list_(pa.float32())),
        "action": pa.array([[0.25, -0.25] for _ in range(12)], type=pa.list_(pa.float32())),
        "reward": pa.array([1.0] * 12, type=pa.float32()),
    })
    pq.write_table(pq_table, pq_buf)
    pq_bytes = pq_buf.getvalue()
    m_pq = ext.ingest_file("lerobot_chunk.parquet", pq_bytes)
    assert m_pq["source_format"] == "parquet"
    assert m_pq["obs_keys"] == ["observation.state"]
    assert m_pq["action_keys"] == ["action"]
    assert m_pq["obs_dim"] == 4 and m_pq["action_dim"] == 2
    assert (tmp_path / "user_ds" / m_pq["id"] / "raw" / "lerobot_chunk.parquet").read_bytes() == pq_bytes

    # 4. NPZ
    npz_buf = io.BytesIO()
    np.savez_compressed(
        npz_buf,
        obs=np.random.randn(16, 7).astype(np.float32),
        actions=np.random.randn(16, 2).astype(np.float32),
        rewards=np.ones((16,), dtype=np.float32),
    )
    npz_bytes = npz_buf.getvalue()
    m_npz = ext.ingest_file("numpy_data.npz", npz_bytes)
    assert m_npz["source_format"] == "npz"
    assert m_npz["obs_dim"] == 7 and m_npz["action_dim"] == 2
    assert m_npz["has_rewards"] is True

    # 5. LeRobot ZIP containing data/*.parquet
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("meta/info.json", json.dumps({"fps": 30}))
        zf.writestr("data/chunk_000.parquet", pq_bytes)
    zip_bytes = zip_buf.getvalue()
    m_zip = ext.ingest_file("lerobot_bundle.zip", zip_bytes)
    assert m_zip["source_format"] == "zip"
    assert m_zip["row_count"] == 12
    assert m_zip["obs_dim"] == 4 and m_zip["action_dim"] == 2

    # 6. Unknown column names fall back cleanly and support remapping via update_config()
    unk_csv = "alpha_1,alpha_2,alpha_3,beta_1,beta_2\n1,2,3,0.1,0.2\n2,3,4,0.2,0.3\n3,4,5,0.3,0.4\n".encode("utf-8")
    m_unk = ext.ingest_file("arbitrary.csv", unk_csv)
    assert m_unk["row_count"] == 3
    assert m_unk["obs_dim"] >= 1 and m_unk["action_dim"] >= 1
    remapped = ext.update_config(m_unk["id"], {
        "obs_keys": ["alpha_1", "alpha_2"],
        "action_keys": ["alpha_3", "beta_1", "beta_2"],
        "training_mode": "hybrid_bc_rl",
        "mix_weight": 0.75,
    })
    assert remapped["obs_dim"] == 2 and remapped["action_dim"] == 3
    assert remapped["training_mode"] == "hybrid_bc_rl"
    assert remapped["mix_weight"] == pytest.approx(0.75)


def test_export_in_user_schema_matches_exact_columns_and_format(tmp_path: Path) -> None:
    ext = ExternalDatasetManager(base_dir=tmp_path / "user_ds", exports_dir=tmp_path / "exports")
    csv_raw = "flight_t,alt_m,vel_x,vel_y,throttle,roll_cmd,reward\n0.0,3.0,1.0,0.0,0.4,0.0,1.0\n0.1,3.2,1.1,0.1,0.5,0.1,1.2\n"
    meta = ext.ingest_file("my_rig.csv", csv_raw.encode("utf-8"))

    sim_rows = [
        {
            "step": 1,
            "episode": 0,
            "sim_time_s": 0.033,
            "position": [1.0, 2.0, 7.5],
            "velocity": [3.5, -0.8, 0.2],
            "obs": [0.1] * 50,
            "action": [0.65, -0.15, 0.05, 0.0],
            "reward": 4.2,
        },
        {
            "step": 2,
            "episode": 0,
            "sim_time_s": 0.066,
            "position": [1.2, 2.0, 7.6],
            "velocity": [3.6, -0.7, 0.1],
            "obs": [0.2] * 50,
            "action": [0.7, -0.1, 0.02, 0.0],
            "reward": 4.5,
        },
    ]
    res = ext.export_in_user_schema(meta["id"], sim_rows)
    assert res["ok"] is True
    assert res["format"] == "csv"
    assert res["rows"] == 2
    assert res["columns"] == ["flight_t", "alt_m", "vel_x", "vel_y", "throttle", "roll_cmd", "reward"]
    with Path(res["path"]).open("r", encoding="utf-8") as f:
        out_rows = list(csv.DictReader(f))
    assert len(out_rows) == 2
    assert float(out_rows[0]["alt_m"]) == pytest.approx(7.5)
    assert float(out_rows[0]["vel_x"]) == pytest.approx(3.5)
    assert float(out_rows[0]["throttle"]) == pytest.approx(0.65)
    assert float(out_rows[0]["reward"]) == pytest.approx(4.2)


def test_user_schema_cotrainer_adapters_reduce_loss_with_ppo_and_sac(tmp_path: Path) -> None:
    torch.manual_seed(0)
    np.random.seed(0)

    # Create a mismatched-dim user dataset (obs_dim=6, action_dim=2 != policy 50, 4)
    rng = np.random.default_rng(12)
    u_obs = rng.normal(0.0, 1.0, size=(64, 6)).astype(np.float32)
    # Deterministic smooth target pattern
    u_act = np.stack([
        0.5 * np.tanh(u_obs[:, 0] + 0.5 * u_obs[:, 1]),
        0.4 * np.tanh(u_obs[:, 2] - 0.5 * u_obs[:, 3]),
    ], axis=1).astype(np.float32)
    u_rew = np.ones((64,), dtype=np.float32) * 1.5
    npz_buf = io.BytesIO()
    np.savez_compressed(npz_buf, obs=u_obs, action=u_act, reward=u_rew)

    # Direct unit check that adapter loss strictly decreases
    ext = ExternalDatasetManager(base_dir=tmp_path / "uds", exports_dir=tmp_path / "exp")
    ds_meta = ext.ingest_file("mismatch.npz", npz_buf.getvalue())
    pol = build_policy("edge_mlp", obs_dim=50, action_dim=4, hidden_dims=[32, 32])
    cotrainer = UserSchemaCoTrainer()
    changed = cotrainer.sync_datasets(ext, 50, 4, torch.device("cpu"))
    assert changed is True
    assert cotrainer.active_count() == 1
    meta_list = cotrainer.export_metadata()
    assert meta_list[0]["uses_adapter"] is True
    assert meta_list[0]["obs_dim"] == 6 and meta_list[0]["action_dim"] == 2

    opt = torch.optim.Adam(list(pol.parameters()) + list(cotrainer.parameters()), lr=5e-3)
    loss0, stats0 = cotrainer.compute_loss(pol, critic=None, batch_size=64, device=torch.device("cpu"))
    assert loss0 is not None and stats0["user_data_samples"] == 64
    initial_loss = float(loss0.item())
    for _ in range(35):
        opt.zero_grad()
        l, _ = cotrainer.compute_loss(pol, critic=None, batch_size=64, device=torch.device("cpu"))
        assert l is not None
        l.backward()
        opt.step()
    loss_end, _ = cotrainer.compute_loss(pol, critic=None, batch_size=64, device=torch.device("cpu"))
    assert float(loss_end.item()) < initial_loss * 0.5

    # PPO co-training via OnlineRLManager
    mgr_ppo, ext_ppo, _, _ = _make_manager(
        tmp_path / "ppo",
        algorithm="ppo",
        user_data_enabled=True,
        user_data_weight=2.0,
        user_data_batch_size=32,
        learning_rate=3e-3,
    )
    ext_ppo.ingest_file("mismatch.npz", npz_buf.getvalue())
    mgr_ppo.mode = "training"
    for _ in range(20):
        fr = mgr_ppo.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
    assert mgr_ppo.active_user_datasets == 1
    assert mgr_ppo.user_data_samples > 0
    assert mgr_ppo.user_data_loss > 0.0
    assert "user_data_loss" in fr and fr["active_user_datasets"] == 1
    mgr_ppo.stop()

    # SAC co-training with offline_rl_cql mode
    mgr_sac, ext_sac, _, _ = _make_manager(
        tmp_path / "sac",
        algorithm="sac",
        user_data_enabled=True,
        user_data_weight=1.5,
        user_data_batch_size=16,
        learning_rate=3e-3,
    )
    m_sac = ext_sac.ingest_file("mismatch_cql.npz", npz_buf.getvalue())
    ext_sac.update_config(m_sac["id"], {"training_mode": "offline_rl_cql"})
    mgr_sac.mode = "training"
    for _ in range(18):
        mgr_sac.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
    assert mgr_sac.active_user_datasets == 1
    assert np.isfinite(mgr_sac.user_data_loss)
    assert mgr_sac.user_data_samples > 0
    mgr_sac.stop()

    # HeadlessRLTrainer accepts optional user_data_manager cleanly
    ht = HeadlessRLTrainer(
        get_default_robot(),
        get_default_environment(),
        config=RLConfig(num_envs=1, rollout_steps=16, batch_size=16, hidden_dims=[32, 32], max_episode_steps=32, user_data_enabled=True),
        models_dir=tmp_path / "hl_models",
        user_data_manager=ext,
    )
    res_hl = ht.train(total_steps=32, eval_episodes=1)
    assert res_hl["ok"] is True
    assert "user_data_loss" in res_hl["history"][0]
    assert res_hl["history"][0]["user_data_loss"] > 0.0
    assert ds_meta["id"] in {m["id"] for m in ext.list_datasets()}


def test_new_simulation_resets_weights_and_preserves_user_datasets(tmp_path: Path) -> None:
    mgr, ext, hist, ds = _make_manager(tmp_path, fresh_model_on_start=True)
    # Upload a user dataset — must survive new simulation / clear_dataset=True!
    csv_raw = "x,y,z,throttle,roll_cmd\n0,0,5,0.5,0.0\n1,0,5,0.6,0.1\n".encode("utf-8")
    uds = ext.ingest_file("keep_me.csv", csv_raw)

    assert mgr.policy is not None
    with torch.no_grad():
        for p in mgr.policy.parameters():
            if p.is_floating_point():
                p.add_(0.75)
    dirty_snap = {k: v.detach().clone() for k, v in mgr.policy.state_dict().items()}
    gen0 = mgr._weight_generation
    run0 = mgr.current_run_id

    for _ in range(5):
        mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
    assert ds.summary()["total_transitions"] == 5

    # start_new_simulation archives old run, resets weights, clears live ds, preserves user dataset
    mgr.start_new_simulation(archive_current=True, clear_dataset=True, reset_robot_pose=True)
    assert mgr._weight_generation > gen0
    assert mgr.current_run_id != run0
    assert mgr.step_count == 0
    assert ds.summary()["total_transitions"] == 0
    assert hist.count() == 1
    assert any(not torch.equal(dirty_snap[k], mgr.policy.state_dict()[k]) for k in dirty_snap)
    assert [d["id"] for d in ext.list_datasets()] == [uds["id"]]

    # Also verify start() from stopped with fresh_model_on_start resets weights and increments generation
    with torch.no_grad():
        for p in mgr.policy.parameters():
            if p.is_floating_point():
                p.add_(-0.5)
    gen1 = mgr._weight_generation
    mgr.step_count = 3
    mgr.start()
    mgr.stop()
    assert mgr._weight_generation > gen1
    assert [d["id"] for d in ext.list_datasets()] == [uds["id"]]


def test_history_strict_5_slot_cap_dedup_and_restore(tmp_path: Path) -> None:
    store = SimulationHistoryStore(root_dir=tmp_path / "hist", max_entries=5)
    robot_a = get_default_robot()
    robot_b = get_robot_by_id("clearpath_husky_a200") or robot_a.model_copy(update={"id": "alt_robot", "name": "Alt Robot"})
    env_a = get_default_environment()
    env_b = get_preset_by_id("urban_corridor") or env_a.model_copy(update={"id": "alt_env", "name": "Alt Env"})

    # Save 7 distinct runs -> strictly 5 newest remain on disk & in index
    for i in range(7):
        store.save_run(
            run_id=f"run_{i}",
            robot=robot_b if i == 5 else robot_a,
            env=env_b if i == 5 else env_a,
            rl_config=RLConfig(algorithm="sac" if i == 5 else "ppo", learning_rate=1e-3 if i == 5 else 3e-4),
            checkpoint_bytes_or_path=f"ckpt-{i}".encode("utf-8"),
            stats={"steps": (i + 1) * 10, "episodes": i, "best_reward": float(i), "avg_reward": float(i) * 0.5, "final_reward": float(i)},
            metrics_curve=[{"step": k, "reward": float(k + i)} for k in range(5)],
            user_datasets=[],
            reason="stop",
        )
        time.sleep(0.005)

    entries = store.list_entries(public=True)
    assert len(entries) == 5
    assert [e["run_id"] for e in entries] == ["run_6", "run_5", "run_4", "run_3", "run_2"]
    on_disk = sorted(p.name for p in (tmp_path / "hist" / "entries").iterdir() if p.is_dir())
    assert len(on_disk) == 5
    assert set(on_disk) == {"run_6", "run_5", "run_4", "run_3", "run_2"}
    assert "checkpoint_path" not in entries[0]

    # Updating existing run_id deduplicates (still 5 entries, updated run moves to front)
    store.save_run(
        run_id="run_3",
        robot=robot_a,
        env=env_a,
        rl_config=RLConfig(algorithm="ppo"),
        checkpoint_bytes_or_path=b"updated-3",
        stats={"steps": 99},
        metrics_curve=[],
        user_datasets=[],
        reason="update",
    )
    entries2 = store.list_entries()
    assert len(entries2) == 5
    assert entries2[0]["run_id"] == "run_3"
    assert entries2[0]["steps"] == 99

    # Delete removes entry & directory
    store.delete_entry("run_2")
    assert len(store.list_entries()) == 4
    assert not (tmp_path / "hist" / "entries" / "run_2").exists()

    # Full OnlineRLManager restore recovers robot, env, RL config, and exact policy weights
    mgr, _, hist, _ = _make_manager(tmp_path / "mgr_restore")
    mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
    with torch.no_grad():
        for p in mgr.policy.parameters():
            if p.is_floating_point():
                p.add_(0.42)
    expected_weights = {k: v.detach().cpu().clone() for k, v in mgr.policy.state_dict().items()}
    saved_meta = mgr.archive_current_run(reason="snapshot")
    assert saved_meta is not None
    saved_id = saved_meta["run_id"]

    # Switch to a different run / weights
    mgr.start_new_simulation(archive_current=False, clear_dataset=True)
    assert any(not torch.equal(expected_weights[k], mgr.policy.state_dict()[k]) for k in expected_weights)

    restored = mgr.restore_from_history(saved_id)
    assert restored["ok"] is True
    assert mgr._preserve_on_next_start is True
    for k, v in expected_weights.items():
        torch.testing.assert_close(mgr.policy.state_dict()[k].cpu(), v)

    # Calling start() consumes _preserve_on_next_start and keeps restored weights!
    gen_before_start = mgr._weight_generation
    mgr.start()
    assert mgr._preserve_on_next_start is False
    assert mgr._weight_generation == gen_before_start
    mgr.stop()


def test_desktop_update_checkpoints_live_run_without_pruning_history(tmp_path, monkeypatch) -> None:
    mgr, _, history, dataset = _make_manager(tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr("backend.rl.trainer.MODELS_DIR", models)
    for index in range(5):
        history.save_run(f"saved_{index}", mgr.engine.robot, mgr.engine.env, mgr.config,
                         checkpoint_bytes_or_path=b"saved weights")
    saved = history.list_entries()
    mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
    mgr.mode = "training"
    assert not dataset.jsonl_path.exists()

    assert asyncio.run(mgr.prepare_desktop_update()) == "training"
    assert mgr.mode == "paused"
    assert dataset.jsonl_path.read_text()
    assert history.list_entries() == saved
    update_checkpoints = list(models.glob("checkpoint_*_update_*.pt"))
    assert len(update_checkpoints) == 1
    payload = torch.load(update_checkpoints[0], map_location="cpu")
    assert payload["step"] == mgr.step_count
    for name, weight in mgr.policy.state_dict().items():
        torch.testing.assert_close(payload["policy_state_dict"][name], weight.cpu())

    def fail_to_flush(*, strict=False):
        assert strict
        raise OSError("disk full")

    mgr.resume_after_desktop_update("training")
    monkeypatch.setattr(dataset, "flush", fail_to_flush)
    with pytest.raises(OSError, match="disk full"):
        asyncio.run(mgr.prepare_desktop_update())
    assert mgr.mode == "training"
    assert list(models.glob("*.pt")) == update_checkpoints


def test_o1_dataset_analytics_chart_points_and_tail_query(tmp_path: Path) -> None:
    ds = DatasetPipeline(jsonl_path=tmp_path / "big.jsonl", exports_dir=tmp_path / "exp", max_memory=15000)
    for i in range(10000):
        ds.record({
            "step": i + 1,
            "episode": i // 500,
            "episode_step": (i % 500) + 1,
            "obs": [0.0, 1.0],
            "action": [0.2, -0.1],
            "reward": 2.0,
            "control_source": "ai_policy",
            "dist_goal_m": 10.0,
            "user_data_loss": 0.123,
        })
    ds.flush()

    t0 = time.perf_counter()
    summary = ds.summary()
    pts = ds.get_chart_points(limit=240)
    tail = ds.query_transitions(limit=5, offset=0, tail=True)
    elapsed = time.perf_counter() - t0

    assert summary["total_transitions"] == 10000
    assert summary["avg_reward"] == pytest.approx(2.0)
    assert len(pts) == 240
    assert pts[-1]["step"] == 10000
    assert pts[-1]["user_data_loss"] == pytest.approx(0.123)
    assert tail["tail"] is True
    assert [r["step"] for r in tail["rows"]] == [9996, 9997, 9998, 9999, 10000]
    assert elapsed < 0.25


def test_non_blocking_async_training_loop_stop(tmp_path: Path) -> None:
    mgr, _, _, _ = _make_manager(tmp_path, algorithm="ppo")

    async def _run() -> None:
        mgr.start()
        await asyncio.sleep(0.18)
        t0 = time.perf_counter()
        status = mgr.stop()
        elapsed = time.perf_counter() - t0
        assert status["mode"] == "stopped"
        assert elapsed < 1.0
        assert mgr.step_count >= 1

    asyncio.run(_run())


def test_http_byod_history_analytics_and_catalog_routes(tmp_path: Path) -> None:
    from backend.main import app
    from backend.rl.trainer import get_rl_manager

    mgr = get_rl_manager()
    orig_ext = mgr.external_data
    orig_hist = mgr.history
    orig_ds = mgr.dataset
    orig_robot = app.state.active_robot if hasattr(app.state, "active_robot") else None
    orig_env = app.state.active_env if hasattr(app.state, "active_env") else None
    orig_cfg = mgr.config.model_copy(deep=True)

    mgr.external_data = ExternalDatasetManager(base_dir=tmp_path / "api_uds", exports_dir=tmp_path / "api_exp")
    mgr.history = SimulationHistoryStore(root_dir=tmp_path / "api_hist", max_entries=5)
    mgr.dataset = DatasetPipeline(jsonl_path=tmp_path / "api_live.jsonl", exports_dir=tmp_path / "api_exp")

    try:
        with TestClient(app) as client:
            # /api/robots/catalog includes families
            r_cat = client.get("/api/robots/catalog")
            assert r_cat.status_code == 200
            cat = r_cat.json()
            assert "families" in cat and isinstance(cat["families"], list)

            # Upload BYOD CSV
            csv_data = b"x,y,z,throttle,roll_cmd,reward\n0,0,5,0.4,0.0,1.0\n1,0,5,0.5,0.1,1.5\n2,0,5,0.6,0.0,2.0\n"
            r_up = client.post(
                "/api/dataset/user/upload",
                files={"file": ("flight_log.csv", csv_data, "text/csv")},
            )
            assert r_up.status_code == 200
            did = r_up.json()["dataset"]["id"]

            r_list = client.get("/api/dataset/user")
            assert r_list.status_code == 200 and r_list.json()["count"] == 1

            r_det = client.get(f"/api/dataset/user/{did}?limit=2")
            assert r_det.status_code == 200 and len(r_det.json()["sample_rows"]) == 2

            r_cfg = client.put(
                f"/api/dataset/user/{did}/config",
                json={"mix_weight": 0.5, "training_mode": "hybrid_bc_rl", "active": True},
            )
            assert r_cfg.status_code == 200
            assert r_cfg.json()["dataset"]["training_mode"] == "hybrid_bc_rl"

            # Record a couple sim transitions and test analytics + tail + export-sim
            mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)
            mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=True)

            r_an = client.get("/api/dataset/analytics")
            assert r_an.status_code == 200
            an = r_an.json()
            for key in ("summary", "training", "checkpoint", "chart_points", "episodes", "user_datasets", "history_count"):
                assert key in an
            assert len(an["chart_points"]) >= 2

            r_tail = client.get("/api/dataset/transitions?limit=1&tail=true")
            assert r_tail.status_code == 200
            assert r_tail.json()["tail"] is True

            r_exp = client.post(f"/api/dataset/user/{did}/export-sim")
            assert r_exp.status_code == 200
            assert r_exp.json()["format"] == "csv"
            r_dl = client.get(r_exp.json()["download_url"])
            assert r_dl.status_code == 200

            # New simulation archives current run into history & resets weights
            r_new = client.post("/api/rl/new-simulation", json={"archive_current": True, "clear_dataset": True})
            assert r_new.status_code == 200
            assert r_new.json()["status"]["step"] == 0

            r_hist = client.get("/api/history")
            assert r_hist.status_code == 200
            hist_entries = r_hist.json()["entries"]
            assert len(hist_entries) == 1
            rid = hist_entries[0]["run_id"]

            r_ckpt = client.get(f"/api/history/{rid}/checkpoint")
            assert r_ckpt.status_code == 200
            assert "attachment" in r_ckpt.headers.get("content-disposition", "").lower()

            r_res = client.post(f"/api/history/{rid}/restore")
            assert r_res.status_code == 200 and r_res.json()["ok"] is True

            r_del_h = client.delete(f"/api/history/{rid}")
            assert r_del_h.status_code == 200

            # SysID route lazy import returns 501 before merge or 200/400 after merge
            r_sys = client.post("/api/rl/sysid/fit", json={"apply_to_robot": False})
            assert r_sys.status_code in (200, 400, 501)

            r_del_u = client.delete(f"/api/dataset/user/{did}")
            assert r_del_u.status_code == 200
    finally:
        mgr.external_data = orig_ext
        mgr.history = orig_hist
        mgr.dataset = orig_ds
        mgr.config = orig_cfg
        if orig_robot is not None:
            app.state.active_robot = orig_robot
        if orig_env is not None:
            app.state.active_env = orig_env
