"""Measure recent tilt response calibration on held-out Crazyflie flights."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_crazyflie_aerodynamics import RANDOM_FLIGHTS, combine, covered_windows
from backend.scripts.benchmark_crazyflie_dynamics import Flight, TRIM_HISTORY_S
from backend.scripts.benchmark_crazyflie_force_trim import (
    CALIBRATIONS, TILT_BLOCK_S, TILT_GAIN_BOUNDS, TILT_HISTORY_S, TILT_PRIOR_ARM_M, calibrate_tilt_response,
    recent_thrust_scale, recent_tilt_response, scale_rotor_loads, scale_tilt_arms,
)
from backend.scripts.benchmark_crazyflie_motor_response import FALL_MULTIPLIER, with_motor_response
from backend.scripts.benchmark_crazyflie_rpm import DATASET, PREFIX_FIT_S, REPLAY_HORIZONS_MS, TEST
from backend.scripts.benchmark_crazyflie_sparse_rpm import (
    AERODYNAMICS_PROFILE, ALIGNMENT_REPORT, CALIBRATION_CAPTURE, CATALOG_TO_LOG_ORDER, HORIZONS_S,
    INTEGRATION_HZ, RANDOM_RPM_SCALE, REFERENCE, MotorInputs, forecast_scores,
)


STARTUP_REFERENCE = REFERENCE.with_name("crazyflie-motor-response.robotspec.json")


def startup_with_tilt_response(profile: RobotSpec, response: np.ndarray) -> RobotSpec:
    staged = scale_tilt_arms(profile, response)
    staged.id = "crazyflie_21_imrclab_tilt_response"
    staged.name = "Crazyflie 2.1 (IMRCLab Tilt Response)"
    staged.description = "IMRCLab startup profile with roll and pitch moment arms calibrated before handoff."
    return staged


def compare(
    logs: dict[str, Path], firmware: Path, alignment: Rotation, base: RobotSpec, prior: np.ndarray, *, random: bool,
) -> tuple[dict, np.ndarray | None]:
    results = {}
    startup_response = None
    rise_s = base.actuators[0].motor_time_constant_s
    profile = with_motor_response(base, rise_s, rise_s * FALL_MULTIPLIER)
    for name, log in logs.items():
        flight = Flight.load(log, firmware, command_replay=True)
        rpm_scale = RANDOM_RPM_SCALE if random else (1.0,) * 4
        inputs = MotorInputs.from_flight(flight, profile, rpm_scale)
        # Use the same observation eligibility and forecast windows as the previous motor benchmark.
        available = MotorInputs.from_flight(flight, base, rpm_scale).available.copy()
        if not random:
            available[:, 0] = False
        begin = inputs.initial_calibration_s
        end = begin + PREFIX_FIT_S
        starts = covered_windows(flight, HORIZONS_S[-1], inputs.command_airborne, end)
        if not len(starts):
            raise ValueError(f"{name} has no half-second windows with continuous airborne PWM")
        gains, _ = inputs.gains(available, prior, begin, end)
        results[name] = {
            "fixed_tilt_response": forecast_scores(
                flight, alignment, inputs, profile, starts, gains, available,
                calibrate=CALIBRATIONS["weighted_tilt_and_thrust"],
            ).motion,
            "recent_tilt_response": forecast_scores(
                flight, alignment, inputs, profile, starts, gains, available, calibrate=calibrate_tilt_response,
            ).motion,
        }
        if not random and name == CALIBRATION_CAPTURE:
            speed = inputs.angular_speed(gains)
            scale = recent_thrust_scale(flight, profile, inputs, speed, end - TRIM_HISTORY_S, end)
            startup_response = recent_tilt_response(flight, alignment, scale_rotor_loads(profile, scale), speed, end)
        print(f"{name}: {len(starts)} forecast windows", flush=True)
    return combine(results, REPLAY_HORIZONS_MS), startup_response


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="IMRCLab brushed_flights/data directory")
    parser.add_argument("--firmware-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot-output", type=Path, help="Export a startup profile with tilt response from jana05")
    args = parser.parse_args()
    profile_data = AERODYNAMICS_PROFILE.read_bytes()
    prior_data = REFERENCE.read_bytes()
    alignment_data = ALIGNMENT_REPORT.read_bytes()
    base = RobotSpec.model_validate_json(profile_data)
    propulsion = RobotSpec.model_validate_json(prior_data)
    prior = np.asarray([propulsion.actuators[index].max_rpm for index in CATALOG_TO_LOG_ORDER])
    alignment = Rotation.from_rotvec(json.loads(alignment_data)["body_to_marker_rotation_vector_deg"], degrees=True)
    path_logs = {name: args.data_dir / name for name in TEST}
    random_logs = {name: args.data_dir / name for name in RANDOM_FLIGHTS}
    paths, startup_response = compare(path_logs, args.firmware_dir, alignment, base, prior, random=False)
    random, _ = compare(random_logs, args.firmware_dir, alignment, base, prior, random=True)
    report = {
        "dataset": DATASET,
        "references": {
            "aerodynamics_profile_sha256": sha256(profile_data).hexdigest(),
            "propulsion_prior_sha256": sha256(prior_data).hexdigest(),
            "marker_alignment_report_sha256": sha256(alignment_data).hexdigest(),
        },
        "capture_hashes": {name: sha256(path.read_bytes()).hexdigest() for name, path in (path_logs | random_logs).items()},
        "integration_hz": INTEGRATION_HZ,
        "tilt_history_s": TILT_HISTORY_S,
        "impulse_block_s": TILT_BLOCK_S,
        "neutral_moment_arm_prior_m": TILT_PRIOR_ARM_M,
        "tilt_response_bounds": TILT_GAIN_BOUNDS,
        "controlled_m1_outage": paths,
        "random_flights": {"rpm_scale_firmware_order": RANDOM_RPM_SCALE, **random},
    }
    if args.robot_output and startup_response is not None:
        startup_data = STARTUP_REFERENCE.read_bytes()
        startup = startup_with_tilt_response(RobotSpec.model_validate_json(startup_data), startup_response)
        spec = startup.model_dump_json(indent=2) + "\n"
        args.robot_output.parent.mkdir(parents=True, exist_ok=True)
        args.robot_output.write_text(spec)
        report["export"] = {
            "calibration_capture": CALIBRATION_CAPTURE,
            "roll_and_pitch_moment_gains": startup_response.tolist(),
            "startup_profile_sha256": sha256(startup_data).hexdigest(),
            "robot_sha256": sha256(spec.encode()).hexdigest(),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
