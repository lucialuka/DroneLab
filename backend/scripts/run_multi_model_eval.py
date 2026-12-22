"""CLI runner to ensure <1B HF model(s) are cached locally and run multi-model closed-loop evaluation."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import List, Optional

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import MODELS_DIR, RUNS_DIR
from backend.rl.eval_suite import run_multi_model_eval_suite
from backend.rl.hardware_selector import resolve_model_selection
from backend.rl.local_llm_experiment import (
    DEFAULT_LOCAL_1B_MODEL_ID,
    get_mps_memory_mb,
    get_process_rss_mb,
)
from backend.rl.model_registry import MAX_MODEL_PARAMS, validate_hf_repo_param_cap

DEFAULT_SUB1B_MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
]
DEFAULT_NEURAL_AND_DECISION_MODELS = [
    "decision_transformer",
    "tcn_decision",
    "edge_gru",
    "edge_mlp",
]


def _clear_memory() -> None:
    gc.collect()
    if torch.backends.mps.is_available() and hasattr(torch.mps, "empty_cache"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def _is_cached_locally(repo_id: str) -> bool:
    local_dir = MODELS_DIR / repo_id.replace("/", "__")
    if local_dir.is_dir() and (local_dir / "config.json").exists():
        if any(local_dir.glob("*.safetensors")) or any(local_dir.glob("*.bin")):
            return True
    try:
        from huggingface_hub import try_to_load_from_cache

        cached_cfg = try_to_load_from_cache(repo_id=repo_id, filename="config.json")
        if isinstance(cached_cfg, str):
            cfg_p = Path(cached_cfg)
            if cfg_p.exists():
                snap_dir = cfg_p.parent
                if any(snap_dir.glob("*.safetensors")) or any(snap_dir.glob("*.bin")):
                    return True
    except Exception:
        pass
    return False


def ensure_hf_models_cached(repo_ids: List[str], *, download: bool = True) -> None:
    """Validate <=2B parameter cap and ensure target HF models exist in the local HF cache."""
    from huggingface_hub import snapshot_download

    for repo_id in repo_ids:
        est_params = validate_hf_repo_param_cap(repo_id, allow_network=True)
        print(
            f"[precheck] {repo_id}: estimated_params={est_params or 'unknown'} <= cap={MAX_MODEL_PARAMS:,}",
            file=sys.stderr,
            flush=True,
        )
        if _is_cached_locally(repo_id):
            print(f"[cache] {repo_id} already cached locally.", file=sys.stderr, flush=True)
            continue
        if not download:
            raise FileNotFoundError(f"Model {repo_id} is not cached locally and --no-download was specified.")
        print(f"[download] Downloading {repo_id} into local Hugging Face cache...", file=sys.stderr, flush=True)
        snap_path = snapshot_download(
            repo_id=repo_id,
            ignore_patterns=["*.msgpack", "*.h5", "*.ot", "*.onnx", "*.onnx_data", "*.gguf"],
        )
        print(f"[download] Cached {repo_id} at {snap_path}", file=sys.stderr, flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download <1B HF model(s) locally and evaluate <=2B LLMs + neural/decision architectures."
    )
    parser.add_argument(
        "--hf-models",
        default=",".join([*DEFAULT_SUB1B_MODELS, DEFAULT_LOCAL_1B_MODEL_ID]),
        help="Comma-separated <=2B HF repo IDs to include in comparison",
    )
    parser.add_argument(
        "--policy-models",
        default=",".join(DEFAULT_NEURAL_AND_DECISION_MODELS),
        help="Comma-separated neural/decision architectures to compare",
    )
    parser.add_argument("--preset-id", default="urban_corridor", help="Environment preset ID")
    parser.add_argument("--task", default="obstacle_avoidance", help="RL task profile")
    parser.add_argument("--max-steps", type=int, default=90, help="Closed-loop sim steps per model (dt=1/30 s)")
    parser.add_argument("--decision-stride", type=int, default=15, help="LLM query stride in sim steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"], help="Preferred device")
    parser.add_argument(
        "--output-json",
        default=str(RUNS_DIR / "multi_model_eval.json"),
        help="Output evaluation report JSON path",
    )
    parser.add_argument("--no-download", action="store_true", help="Fail instead of downloading uncached HF models")
    args = parser.parse_args(argv)

    hf_models = [m.strip() for m in args.hf_models.split(",") if m.strip()]
    policy_models = [m.strip() for m in args.policy_models.split(",") if m.strip()]
    all_models = hf_models + [m for m in policy_models if m not in hf_models]
    hw_sel = resolve_model_selection(selection_mode="auto", requested_device=args.device, force_auto=True)
    if hw_sel.model_id not in all_models:
        all_models.append(hw_sel.model_id)

    ensure_hf_models_cached(hf_models, download=not args.no_download)
    _clear_memory()

    rss0 = get_process_rss_mb()
    mps0, _ = get_mps_memory_mb()
    print(
        f"[eval] Starting multi-model suite across {len(all_models)} models "
        f"(rss={rss0:.1f} MB, mps_alloc={mps0:.1f} MB)...",
        file=sys.stderr,
        flush=True,
    )

    def _on_progress(pct: float, msg: str) -> None:
        rss_now = get_process_rss_mb()
        mps_now, _ = get_mps_memory_mb()
        _clear_memory()
        print(
            f"[{pct:5.1f}%] {msg} | rss={rss_now:.1f} MB mps={mps_now:.1f} MB",
            file=sys.stderr,
            flush=True,
        )

    report = run_multi_model_eval_suite(
        model_ids=all_models,
        preset_id=args.preset_id,
        task=args.task,
        max_steps=args.max_steps,
        decision_stride=args.decision_stride,
        seed=args.seed,
        device=args.device,
        include_hardware_default=False,
        save_to_workspace=True,
        output_json=Path(args.output_json),
        progress_cb=_on_progress,
    )
    _clear_memory()

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
