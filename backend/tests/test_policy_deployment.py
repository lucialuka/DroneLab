"""Verify that a trained policy carries the simulator interface onto a companion host."""

import json
import subprocess
import sys
import zipfile

import numpy as np
import pytest
import torch

from backend.catalog.robot_catalog import get_default_robot
from backend.gis.presets import get_default_environment
from backend.physics.engine import PhysicsEngine
from backend.rl import trainer as trainer_module
from backend.rl.dataset import DatasetPipeline
from backend.rl.deployment import policy_deployment, verify_policy_target
from backend.rl.policies import load_edge_policy
from backend.rl.trainer import OnlineRLManager
from backend.schemas.models import RLConfig


def test_same_size_vehicle_with_different_commands_is_incompatible():
    robot = get_default_robot()
    engine = PhysicsEngine(robot, get_default_environment())
    trained_target = policy_deployment(robot, engine.obs_dim, engine.action_dim)
    robot.control_mode = "attitude" if robot.control_mode != "attitude" else "ctbr"
    updated_target = policy_deployment(robot, engine.obs_dim, engine.action_dim)
    assert len(trained_target["actions"]) == len(updated_target["actions"])
    assert trained_target["actions"] != updated_target["actions"]
    with pytest.raises(RuntimeError, match="different setup"):
        verify_policy_target(trained_target, updated_target)


def test_training_checkpoint_exports_replayable_onnx_bundle(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(trainer_module, "MODELS_DIR", tmp_path)
    robot = get_default_robot()
    robot.edge_target.deployment_platform = "linux-arm64"
    robot.control_profile["flight_stack"] = "PX4 bench"
    engine = PhysicsEngine(robot, get_default_environment())
    manager = OnlineRLManager(
        engine=engine, dataset=DatasetPipeline(jsonl_path=tmp_path / "rollout.jsonl"),
        config=RLConfig(device="cpu", rollout_steps=16, selected_model_id="edge_mlp",
                        model_selection_mode="explicit", hidden_dims=[16, 16], target_sim_hz=30),
    )
    manager.start()
    for _ in range(20):
        manager.step_once()
    assert manager.local_train_updates > 0
    checkpoint = manager.save_checkpoint("bench")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert payload["deployment_trained"]
    assert payload["deployment"]["target"]["flight_stack"] == "PX4 bench"
    assert len(payload["deployment"]["observations"]) == engine.obs_dim
    assert len(payload["deployment"]["actions"]) == engine.action_dim

    _, _, reopened_manifest = load_edge_policy(checkpoint)
    assert reopened_manifest["deployment"] == payload["deployment"]
    result = manager.export_edge()
    assert result["format"] == "onnx"
    assert result["manifest"]["precision"] == "fp32"
    assert result["deployment_issue"] is None

    dest = tmp_path / "companion"
    with zipfile.ZipFile(tmp_path / result["bundle_filename"]) as bundle:
        assert set(bundle.namelist()) >= {"deployment.json", "policy.onnx", "run_policy.py", "self_test.json"}
        bundle.extractall(dest)
    manifest = json.loads((dest / "deployment.json").read_text())
    start = next(i for i, field in enumerate(manifest["observations"]) if field["name"] == "range_00_m")
    directions = [field["body_direction_flu"] for field in manifest["observations"][start:start + len(engine.lidar_ranges)]]
    np.testing.assert_allclose(directions, engine._lidar_dirs_body)
    completed = subprocess.run([sys.executable, str(dest / "run_policy.py")], check=True, capture_output=True, text=True)
    assert "Replay passed" in completed.stdout
