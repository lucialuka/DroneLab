"""Replay simulated heading and position references with the compiled Bitcraze PID."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from backend.physics.engine import PhysicsEngine
from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_crazyflie_dynamics import reverse_yaw_reaction
from backend.scripts.benchmark_nanobench import CALIBRATION_SPIN, CATALOG_TO_LOG_ORDER, lab_environment
from backend.scripts.benchmark_nanobench_firmware import (
    FIRMWARE_COMMIT, STEP, THRUST_MAX_N, FirmwarePID, simulate,
)


PROFILES = Path(__file__).resolve().parents[2] / "docs/sim2real"
DURATION_S = 8.0
COMMAND_TIMES_S = (0.0, 2.0, 5.0)
COMMAND_HEADINGS_DEG = (0.0, 20.0, -10.0)
SETTLING_S = 1.0
VOLTAGES = (4.0, 3.6, 3.3)
FIGURE_EIGHT_DURATION_S = 12.0
FIGURE_EIGHT_PERIOD_S = 8.0
FIGURE_EIGHT_AMPLITUDES_M = (0.30, 0.15, 0.06)
FIGURE_EIGHT_YAW_AMPLITUDE_DEG = 18.0


def load_profile(path: Path) -> tuple[RobotSpec, str]:
    source = path.read_bytes()
    robot = RobotSpec.model_validate_json(source)
    if len(robot.actuators) != 4:
        raise ValueError("Expected a four-rotor IMRCLab profile")
    motors = [robot.actuators[i] for i in CATALOG_TO_LOG_ORDER]
    if [motor.drag_torque_sign for motor in motors] != CALIBRATION_SPIN.tolist():
        raise ValueError("The IMRCLab profile must use the corrected yaw reaction directions")
    return robot.model_copy(update={"actuators": motors, "derived_metrics": None}), sha256(source).hexdigest()


def score(firmware, robot: RobotSpec, voltage: float) -> dict:
    engine = PhysicsEngine(robot, lab_environment())
    ticks = np.arange(round(DURATION_S / STEP) + 1) * STEP
    command_index = np.searchsorted(COMMAND_TIMES_S, ticks, side="right") - 1
    reference = np.asarray(COMMAND_HEADINGS_DEG)[command_index]
    target = engine.pos.copy()
    controller = FirmwarePID(firmware, engine, voltage, absolute_yaw=True)
    result = simulate(controller, engine, np.broadcast_to(target, (len(ticks), 3)), reference,
                      np.full(len(ticks), voltage))
    error = np.linalg.norm(result.position - target, axis=1)
    scores = {
        "completed": result.failure is None,
        "duration_s": float(ticks[len(result.position) - 1]),
        "failure": result.failure,
        "max_position_error_m": float(error.max()),
        "motor_saturation_fraction": float(np.mean(np.max(result.duty, axis=1) == 1.0)),
    }
    if result.failure is None:
        after_step = (command_index > 0) & (ticks >= np.asarray(COMMAND_TIMES_S)[command_index] + SETTLING_S)
        heading = Rotation.from_quat(result.attitude[:, [1, 2, 3, 0]]).as_euler("xyz", degrees=True)[:, 2]
        delta = (heading[after_step] - reference[after_step] + 180.0) % 360.0 - 180.0
        scores.update(position_rmse_m=float(np.sqrt(np.mean(error ** 2))),
                      settled_heading_rmse_deg=float(np.sqrt(np.mean(delta ** 2))))
    return scores


def score_figure_eight(firmware, robot: RobotSpec, voltage: float) -> dict:
    engine = PhysicsEngine(robot, lab_environment())
    ticks = np.arange(round(FIGURE_EIGHT_DURATION_S / STEP) + 1) * STEP
    age = np.maximum(0.0, ticks - 1.0)
    ramp = 1.0 - np.exp(-age / 0.75)
    phase = 2.0 * np.pi * age / FIGURE_EIGHT_PERIOD_S
    xyz = np.column_stack((np.sin(phase), np.sin(2.0 * phase), np.sin(phase)))
    position = engine.pos + ramp[:, None] * xyz * FIGURE_EIGHT_AMPLITUDES_M
    yaw = FIGURE_EIGHT_YAW_AMPLITUDE_DEG * ramp * np.sin(phase)
    controller = FirmwarePID(firmware, engine, voltage, absolute_yaw=True)
    result = simulate(controller, engine, position, yaw, np.full(len(ticks), voltage))
    scores = {"completed": result.failure is None, "duration_s": float(ticks[len(result.position) - 1]),
              "failure": result.failure}
    if result.failure is None:
        heading = Rotation.from_quat(result.attitude[:, [1, 2, 3, 0]]).as_euler("xyz", degrees=True)[:, 2]
        heading_error = (heading - yaw + 180.0) % 360.0 - 180.0
        scores.update(position_rmse_m=float(np.sqrt(np.mean(np.sum((result.position - position) ** 2, axis=1)))),
                      heading_rmse_deg=float(np.sqrt(np.mean(heading_error ** 2))))
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dynamics", type=Path, default=PROFILES / "crazyflie-dynamics.robotspec.json")
    parser.add_argument("--propulsion", type=Path, default=PROFILES / "crazyflie-rpm.robotspec.json")
    parser.add_argument("--figure-eight", action="store_true", help="Run the 12-second position and heading trajectory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        import cffirmware
    except ImportError:
        parser.error("Build the Bitcraze 2025.12.1 host bindings and add the build directory to PYTHONPATH")
    if not np.isclose(cffirmware.powerDistributionGetMaxThrust(), 4.0 * THRUST_MAX_N):
        parser.error("Use the Bitcraze 2.1+ firmware configuration with battery compensation")

    fitted, fitted_hash = load_profile(args.dynamics)
    propulsion, propulsion_hash = load_profile(args.propulsion)
    models = {"corrected_dynamics": fitted, "reversed_reaction": reverse_yaw_reaction(fitted),
              "propulsion_only": propulsion}
    reference = {
        "figure_eight_duration_s": FIGURE_EIGHT_DURATION_S,
        "figure_eight_period_s": FIGURE_EIGHT_PERIOD_S,
        "position_amplitudes_m": FIGURE_EIGHT_AMPLITUDES_M,
        "yaw_amplitude_deg": FIGURE_EIGHT_YAW_AMPLITUDE_DEG,
    } if args.figure_eight else {
        "command_times_s": COMMAND_TIMES_S,
        "command_headings_deg": COMMAND_HEADINGS_DEG,
        "settled_scoring_delay_s": SETTLING_S,
    }
    report = {
        "firmware_commit": FIRMWARE_COMMIT,
        "profile_hashes": {"dynamics": fitted_hash, "propulsion": propulsion_hash},
        "integration_step_s": STEP,
        **reference,
        "results": {},
    }
    measure = score_figure_eight if args.figure_eight else score
    for name, robot in models.items():
        report["results"][name] = {}
        for voltage in VOLTAGES:
            scores = measure(cffirmware, robot, voltage)
            report["results"][name][str(voltage)] = scores
            print(name, voltage, json.dumps(scores, allow_nan=False), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
