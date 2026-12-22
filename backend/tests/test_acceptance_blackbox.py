"""Black-box acceptance tests complementing R1-R4 and 500-step preview continuity."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
from fastapi.testclient import TestClient

from backend.catalog import get_default_robot, get_robot_by_id
from backend.control import CONTROL_SETTING_BOUNDS
from backend.gis import get_preset_by_id
from backend.main import app
from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.engine import PhysicsEngine
from backend.rl.dataset import DatasetPipeline
from backend.rl.headless_trainer import HeadlessRLTrainer
from backend.rl.policies import export_edge_model
from backend.rl.trainer import OnlineRLManager, get_rl_manager
from backend.schemas.models import RLConfig


def test_rl_runs_produce_distinct_adapted_control_configs_across_setups(tmp_path: Path) -> None:
    agile_robot = get_robot_by_id("crazyflie_21")
    heavy_robot = get_robot_by_id("agri_octocopter_25kg")
    env_calm = get_preset_by_id("mojave_test_range")
    env_dense = get_preset_by_id("urban_corridor")
    assert agile_robot is not None and heavy_robot is not None
    assert env_calm is not None and env_dense is not None

    cfg_a = RLConfig(
        task="waypoint_nav",
        policy_type="edge_mlp",
        num_envs=2,
        rollout_steps=32,
        batch_size=32,
        hidden_dims=[32, 32],
        max_episode_steps=90,
        seed=42,
    )
    cfg_b = RLConfig(
        task="obstacle_avoidance",
        policy_type="edge_mlp",
        num_envs=2,
        rollout_steps=32,
        batch_size=32,
        hidden_dims=[32, 32],
        max_episode_steps=90,
        seed=42,
    )

    res_a = HeadlessRLTrainer(agile_robot, env_calm, cfg_a, models_dir=tmp_path / "m_a").train(
        total_steps=128, eval_episodes=1, eval_seed=42
    )
    res_b = HeadlessRLTrainer(heavy_robot, env_dense, cfg_b, models_dir=tmp_path / "m_b").train(
        total_steps=128, eval_episodes=1, eval_seed=42
    )

    assert res_a["ok"] is True and res_b["ok"] is True
    ctrl_a = res_a["control_config"]
    ctrl_b = res_b["control_config"]
    for key, (lo, hi) in CONTROL_SETTING_BOUNDS.items():
        assert lo - 1e-6 <= ctrl_a[key] <= hi + 1e-6
        assert lo - 1e-6 <= ctrl_b[key] <= hi + 1e-6

    diffs = [k for k in CONTROL_SETTING_BOUNDS if abs(ctrl_a[k] - ctrl_b[k]) > 1e-3]
    assert len(diffs) >= 5
    assert ctrl_b["cbf_safety_dist_m"] > ctrl_a["cbf_safety_dist_m"]
    assert ctrl_a["max_tilt_rad"] > ctrl_b["max_tilt_rad"]


def test_api_task_switch_updates_control_status_and_catalog_current_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "0")
    with TestClient(app) as client:
        mgr = get_rl_manager()
        orig_cfg = mgr.config.model_copy(deep=True)
        try:
            cfg_dict = orig_cfg.model_dump()
            cfg_dict["task"] = "waypoint_nav"
            r1 = client.put("/api/rl/config", json=cfg_dict)
            assert r1.status_code == 200
            st1 = client.get("/api/rl/control-status").json()

            cfg_dict["task"] = "incident_recovery"
            r2 = client.put("/api/rl/config", json=cfg_dict)
            assert r2.status_code == 200
            st2 = client.get("/api/rl/control-status").json()

            assert st1["adaptation_stats"]["context_key"].endswith("|waypoint_nav")
            assert st2["adaptation_stats"]["context_key"].endswith("|incident_recovery")
            assert st2["adapted_control_config"]["agl_floor_gain"] > st1["adapted_control_config"]["agl_floor_gain"]

            sel = client.post(
                "/api/models/select",
                json={"selection_mode": "explicit", "model_id": "decision_transformer", "activate": True},
            )
            assert sel.status_code == 200
            cat = client.get("/api/models/catalog").json()
            assert cat["current_selection"]["model_id"] == "decision_transformer"
        finally:
            mgr.update_config(orig_cfg)
            mgr.reset_control_to_context()


def test_preview_mode_does_not_reset_at_500_steps(tmp_path: Path) -> None:
    robot = get_default_robot()
    env = get_preset_by_id("urban_corridor")
    assert env is not None
    eng = PhysicsEngine(robot, env)
    ds = DatasetPipeline(jsonl_path=tmp_path / "prev520.jsonl", exports_dir=tmp_path / "exp520")
    mgr = OnlineRLManager(
        engine=eng,
        dataset=ds,
        config=RLConfig(policy_type="edge_mlp", hidden_dims=[32, 32], device="cpu", max_episode_steps=500, seed=42),
    )
    assert mgr.policy is not None
    exp = export_edge_model(
        mgr.policy,
        obs_dim=eng.obs_dim,
        output_dir=tmp_path / "models",
        filename_prefix="prev520",
    )
    mgr.load_eval_policy(exp["safetensors"])
    mgr.start_preview()

    for _ in range(520):
        fr = mgr.step_once(dt=FIXED_CONTROL_DT, train_enabled=False)
        assert fr["state"]["crashed"] is False
        assert not any(ev.get("kind") == "episode_timeout" for ev in fr.get("events", []))

    assert mgr.episode == 0
    assert mgr.episode_step == 520
    mgr.stop()
