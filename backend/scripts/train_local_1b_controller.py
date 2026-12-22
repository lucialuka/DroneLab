"""CLI script to SFT/LoRA pre-train and evaluate a local ~1B UAV flight-control LLM."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import RUNS_DIR
from backend.rl.llm_control_trainer import (
    collect_structured_control_sft_dataset,
    evaluate_llm_controller_comparison,
    train_qwen_lora_controller,
)
from backend.rl.local_llm_experiment import (
    DEFAULT_LOCAL_1B_MODEL_ID,
    DEFAULT_LORA_ADAPTER_DIR,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train local ~1B Qwen LoRA flight-control adapter and run 3-way closed-loop evaluation."
    )
    parser.add_argument("--model-id", default=DEFAULT_LOCAL_1B_MODEL_ID)
    parser.add_argument("--output-dir", default=str(DEFAULT_LORA_ADAPTER_DIR))
    parser.add_argument("--report-path", default=str(RUNS_DIR / "local_1b_control_eval.json"))
    parser.add_argument("--num-examples", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--eval-steps", type=int, default=150)
    parser.add_argument("--decision-stride", type=int, default=15)
    parser.add_argument("--eval-seeds", default="42", help="Comma-separated evaluation seeds")
    parser.add_argument("--preset-id", default="urban_corridor")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args(argv)

    def _log(pct: float, msg: str) -> None:
        print(f"[{pct:5.1f}%] {msg}", file=sys.stderr, flush=True)

    _log(0.0, f"Collecting {args.num_examples} structured control SFT examples...")
    dataset = collect_structured_control_sft_dataset(num_examples=args.num_examples, seed=args.seed)
    _log(10.0, f"Collected {len(dataset)} examples across scenarios.")

    meta = train_qwen_lora_controller(
        model_id=args.model_id,
        output_dir=Path(args.output_dir),
        dataset=dataset,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        progress_cb=_log,
    )

    result = {"training": meta}
    if not args.skip_eval:
        seeds = [int(s.strip()) for s in args.eval_seeds.split(",") if s.strip()]
        _log(0.0, f"Running 3-way closed-loop evaluation on preset={args.preset_id}, seeds={seeds}...")
        eval_report = evaluate_llm_controller_comparison(
            model_id=args.model_id,
            lora_adapter_dir=Path(args.output_dir),
            preset_id=args.preset_id,
            max_steps=args.eval_steps,
            decision_stride=args.decision_stride,
            seeds=seeds,
            device=args.device,
            output_json=Path(args.report_path),
        )
        result["evaluation"] = eval_report

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
