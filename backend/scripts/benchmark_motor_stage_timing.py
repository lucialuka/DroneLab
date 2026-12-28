"""Compare RK4 rotor timing on held-out NanoBench PWM, voltage and motion capture."""

import argparse
import json
from pathlib import Path

from backend.physics.engine import PhysicsEngine
from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_nanobench import (
    DATASET_URL, DT, LOG_DELAY_S, SUBSTEPS, TEST_FILES, evaluate, lab_environment, read_segments,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="NanoBench datasets/dataset directory")
    parser.add_argument("--profile", type=Path, default=Path("docs/sim2real/nanobench.robotspec.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    robot = RobotSpec.model_validate_json(args.profile.read_text())
    segments = [segment for name in TEST_FILES for segment in read_segments(args.dataset / name)]
    results = {}
    for mode in ("end_speed", "staged_speed"):
        result = evaluate(segments, PhysicsEngine(robot, lab_environment()), (0, 1, 2, 3), LOG_DELAY_S,
                          stage_motor_speeds=mode == "staged_speed")
        if set(result["flights"]) != set(TEST_FILES):
            raise ValueError("A designated test flight had no usable windows")
        results[mode] = result
        print(mode, json.dumps(result["horizons"]), flush=True)
    report = {"dataset": DATASET_URL, "profile": args.profile.name, "physics_step_ms": DT / SUBSTEPS * 1000.0,
              "pwm_alignment_ms": LOG_DELAY_S * 1000.0, "results": results}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
