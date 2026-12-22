"""Regression tests for checkpoint/export roundtrip bugs discovered during Gate 2 probing."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch

from backend.catalog import get_default_robot
from backend.gis import get_default_environment
from backend.physics.engine import PhysicsEngine
from backend.rl.dataset import DatasetPipeline
from backend.rl.policies import build_policy, export_edge_model, load_edge_policy
from backend.rl.trainer import OnlineRLManager
from backend.schemas.models import RLConfig


def test_load_eval_policy_syncs_hidden_dims_for_checkpoint_and_export_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces 24 corrupted workspace checkpoints: load_eval_policy([64, 64]) leaves
    mgr.config.hidden_dims=[128, 128], so save_checkpoint/export_edge write stale metadata
    and load_edge_policy(ckpt) crashes with a state_dict size mismatch.
    """
    import backend.rl.trainer as trainer_mod

    monkeypatch.setattr(trainer_mod, "MODELS_DIR", tmp_path)

    robot = get_default_robot()
    env = get_default_environment()
    eng = PhysicsEngine(robot.model_copy(deep=True), env.model_copy(deep=True))

    pol64 = build_policy(
        "edge_mlp",
        obs_dim=eng.obs_dim,
        action_dim=eng.action_dim,
        hidden_dims=[64, 64],
        use_control_prior=True,
    )
    exported = export_edge_model(
        pol64,
        obs_dim=eng.obs_dim,
        output_dir=tmp_path / "seed_export",
        filename_prefix="m64",
        policy_type="edge_mlp",
        hidden_dims=[64, 64],
    )

    ds = DatasetPipeline(jsonl_path=tmp_path / "ds.jsonl", exports_dir=tmp_path / "ds_exp")
    mgr = OnlineRLManager(engine=eng, dataset=ds, config=RLConfig())  # default hidden_dims=[128, 128]
    mgr.load_eval_policy(exported["safetensors"])

    assert list(mgr.config.hidden_dims) == [64, 64]

    ckpt_path = mgr.save_checkpoint(tag="repro")
    reloaded, _, _ = load_edge_policy(ckpt_path)
    assert reloaded.obs_dim == eng.obs_dim
    assert list(reloaded.hidden_dims) == [64, 64]

    re_exp = mgr.export_edge(precision="fp32")
    assert re_exp["manifest"]["hidden_dims"] == [64, 64]


def test_load_edge_policy_supports_legacy_state_dict_key_and_stale_hidden_dims_metadata(
    tmp_path: Path,
) -> None:
    """Reproduces failures on legacy workspace checkpoints:
    1. Older .pt dicts storing weights under 'state_dict' (e.g. latest_ppo_edge_mlp.pt).
    2. Checkpoints whose 'hidden_dims' metadata disagrees with the actual tensor shapes.
    """
    pol = build_policy("edge_mlp", obs_dim=50, action_dim=4, hidden_dims=[64, 64], use_control_prior=False)

    legacy_pt = tmp_path / "legacy_state_dict_ckpt.pt"
    torch.save(
        {
            "algorithm": "ppo",
            "policy_type": "edge_mlp",
            "obs_dim": 50,
            "action_dim": 4,
            "hidden_dims": [64, 64],
            "step": 100,
            "episode": 1,
            "state_dict": pol.state_dict(),
        },
        str(legacy_pt),
    )
    loaded_legacy, _, _ = load_edge_policy(legacy_pt)
    assert loaded_legacy.obs_dim == 50
    assert list(loaded_legacy.hidden_dims) == [64, 64]

    stale_meta_pt = tmp_path / "stale_hidden_dims_ckpt.pt"
    torch.save(
        {
            "algorithm": "ppo",
            "policy_type": "edge_mlp",
            "obs_dim": 50,
            "action_dim": 4,
            "hidden_dims": [128, 128],  # stale metadata vs [64, 64] weights
            "policy_state_dict": pol.state_dict(),
        },
        str(stale_meta_pt),
    )
    loaded_stale, _, _ = load_edge_policy(stale_meta_pt)
    assert loaded_stale.obs_dim == 50
    assert list(loaded_stale.hidden_dims) == [64, 64]
