"""CLI runner for the local ~1B open-source LLM closed-loop DroneLab experiment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.rl.local_llm_experiment import DEFAULT_LOCAL_1B_MODEL_ID, run_local_1b_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run closed-loop DroneLab experiment with a local ~1B open-source model."
    )
    parser.add_argument("--model-id", default=DEFAULT_LOCAL_1B_MODEL_ID, help="Hugging Face model ID")
    parser.add_argument("--preset-id", default="urban_corridor", help="Environment preset ID")
    parser.add_argument("--max-steps", type=int, default=120, help="Max closed-loop sim steps (dt=1/30 s)")
    parser.add_argument("--decision-stride", type=int, default=10, help="Query LLM every K sim steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"], help="Preferred runtime device")
    parser.add_argument("--no-bc-distill", action="store_true", help="Disable 1-epoch EdgeMLP BC distillation")
    parser.add_argument("--output-json", default=None, help="Optional custom output JSON report path")
    args = parser.parse_args(argv)

    def _on_progress(pct: float, msg: str) -> None:
        print(f"[{pct:5.1f}%] {msg}", file=sys.stderr)

    report = run_local_1b_experiment(
        model_id=args.model_id,
        preset_id=args.preset_id,
        max_steps=args.max_steps,
        decision_stride=args.decision_stride,
        run_bc_distill=not args.no_bc_distill,
        seed=args.seed,
        device=args.device,
        output_json=Path(args.output_json) if args.output_json else None,
        progress_cb=_on_progress,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
