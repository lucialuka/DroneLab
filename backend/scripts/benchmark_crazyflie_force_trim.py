"""Evaluate recent accelerometer and gyro calibration on held-out Crazyflie flights."""

from __future__ import annotations

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_crazyflie_aerodynamics import RANDOM_FLIGHTS, combine, covered_windows
from backend.scripts.benchmark_crazyflie_dynamics import Flight, TRIM_HISTORY_S, apply_trim, trim_per_thrust
from backend.scripts.benchmark_crazyflie_rpm import DATASET, PREFIX_FIT_S, REPLAY_HORIZONS_MS, TEST
from backend.scripts.benchmark_crazyflie_sparse_rpm import (
    AERODYNAMICS_PROFILE, ALIGNMENT_REPORT, CALIBRATION_CAPTURE, CATALOG_TO_LOG_ORDER, HORIZONS_S,
    INTEGRATION_HZ, RANDOM_RPM_SCALE, RECENT_GAIN_S, REFERENCE, ForecastErrors, MotorInputs, forecast_scores,
)


TRIM_DECAY_S = 0.12
THRUST_HISTORY_S = 0.25
THRUST_SCALE_BOUNDS = (0.85, 1.15)


def recent_thrust_scale(
    flight: Flight, profile: RobotSpec, inputs: MotorInputs, angular_speed: np.ndarray, start_s: float, end_s: float,
) -> float:
    """Fit a collective thrust scale to the accelerometer before the forecast handoff."""
    lo, hi = np.searchsorted(inputs.time, [max(start_s, end_s - THRUST_HISTORY_S), end_s])
    airborne = inputs.command_airborne[lo:hi]
    mass = profile.mass_kg + profile.payload_kg
    rotor_coefficients = np.asarray([motor.thrust_coeff_kt for motor in profile.actuators])
    predicted = np.sum(angular_speed[lo:hi][airborne] ** 2 * rotor_coefficients, axis=1) / mass
    measured = flight.motors.acceleration_z_mps2[lo:hi][airborne]
    norm = float(np.dot(predicted, predicted))
    if len(predicted) < 2 or norm <= 0.0:
        return 1.0
    return float(np.clip(np.dot(predicted, measured) / norm, *THRUST_SCALE_BOUNDS))


def calibrate_loads(
    flight: Flight, alignment: Rotation, inputs: MotorInputs, profile: RobotSpec, gains: np.ndarray,
    start_s: float, end_s: float, *, use_thrust: bool, use_weighted_trim: bool, tilt_only: bool = False,
) -> RobotSpec:
    speed = inputs.angular_speed(gains)
    model = profile
    if use_thrust:
        scale = recent_thrust_scale(flight, profile, inputs, speed, start_s, end_s)
        model = profile.model_copy(deep=True)
        for actuator in model.actuators:
            # Scale both static rotor loads while preserving the RPM forecast and torque-to-thrust ratio.
            actuator.thrust_coeff_kt *= scale
            actuator.torque_coeff_kq *= scale
    trim = trim_per_thrust(flight, model, alignment, speed, start_s, end_s,
                          decay_s=TRIM_DECAY_S if use_weighted_trim else None, tilt_only=tilt_only)
    return apply_trim(model, trim, gains)


CALIBRATIONS = {
    "uniform_trim": partial(calibrate_loads, use_thrust=False, use_weighted_trim=False),
    "weighted_trim": partial(calibrate_loads, use_thrust=False, use_weighted_trim=True),
    "accelerometer_thrust": partial(calibrate_loads, use_thrust=True, use_weighted_trim=False),
    "weighted_trim_and_thrust": partial(calibrate_loads, use_thrust=True, use_weighted_trim=True),
    "weighted_tilt_and_thrust": partial(calibrate_loads, use_thrust=True, use_weighted_trim=True, tilt_only=True),
}


def position_components(pose_error: np.ndarray) -> dict[str, float]:
    return {
        "horizontal_m": float(np.sqrt(np.mean(np.sum(pose_error[:, :2] ** 2, axis=1)))),
        "altitude_m": float(np.sqrt(np.mean(pose_error[:, 2] ** 2))),
    }


def compare(
    paths: dict[str, Path], firmware: Path, alignment: Rotation, profile: RobotSpec, prior: np.ndarray, *, random: bool,
    variants: tuple[str, ...] = tuple(CALIBRATIONS),
) -> tuple[dict, RobotSpec | None]:
    records: dict[str, dict[str, ForecastErrors]] = {}
    staged = None
    for name, path in paths.items():
        flight = Flight.load(path, firmware, command_replay=True)
        inputs = MotorInputs.from_flight(flight, profile, RANDOM_RPM_SCALE if random else (1.0,) * 4)
        begin = inputs.initial_calibration_s
        handoff = begin + PREFIX_FIT_S
        starts = covered_windows(flight, HORIZONS_S[-1], inputs.command_airborne, handoff)
        if not len(starts):
            raise ValueError(f"{name} has no half-second windows with continuous airborne PWM")
        available = inputs.available.copy()
        if not random:
            available[:, 0] = False
        gains, _ = inputs.gains(available, prior, begin, handoff)
        records[name] = {
            variant: forecast_scores(flight, alignment, inputs, profile, starts, gains, available, calibrate=CALIBRATIONS[variant])
            for variant in variants
        }
        if not random and name == CALIBRATION_CAPTURE:
            staged = CALIBRATIONS["weighted_trim_and_thrust"](
                flight, alignment, inputs, profile, gains, handoff - TRIM_HISTORY_S, handoff,
            )
        print(f"{name}: {len(starts)} forecast windows", flush=True)

    return {
        "motion": combine({name: {key: outcome.motion for key, outcome in scores.items()}
                           for name, scores in records.items()}, REPLAY_HORIZONS_MS),
        "position_components_at_500ms": {
            key: position_components(np.concatenate([scores[key].position_delta for scores in records.values()]))
            for key in variants
        },
    }, staged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="IMRCLab brushed_flights/data directory")
    parser.add_argument("--firmware-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot-output", type=Path, help="Export the calibration from jana05 with M1 withheld")
    args = parser.parse_args()
    profile_data = AERODYNAMICS_PROFILE.read_bytes()
    prior_data = REFERENCE.read_bytes()
    alignment_data = ALIGNMENT_REPORT.read_bytes()
    profile = RobotSpec.model_validate_json(profile_data)
    propulsion = RobotSpec.model_validate_json(prior_data)
    prior = np.asarray([propulsion.actuators[index].max_rpm for index in CATALOG_TO_LOG_ORDER])
    alignment = Rotation.from_rotvec(json.loads(alignment_data)["body_to_marker_rotation_vector_deg"], degrees=True)
    path_logs = {name: args.data_dir / name for name in TEST}
    random_logs = {name: args.data_dir / name for name in RANDOM_FLIGHTS}
    paths, staged = compare(path_logs, args.firmware_dir, alignment, profile, prior, random=False)
    random, _ = compare(random_logs, args.firmware_dir, alignment, profile, prior, random=True)

    report = {
        "dataset": DATASET,
        "references": {
            "aerodynamics_profile_sha256": sha256(profile_data).hexdigest(),
            "propulsion_prior_sha256": sha256(prior_data).hexdigest(),
            "marker_alignment_report_sha256": sha256(alignment_data).hexdigest(),
        },
        "capture_hashes": {name: sha256(path.read_bytes()).hexdigest() for name, path in (path_logs | random_logs).items()},
        "integration_hz": INTEGRATION_HZ,
        "recent_gain_history_s": RECENT_GAIN_S,
        "recent_trim_history_s": TRIM_HISTORY_S,
        "trim_decay_time_constant_s": TRIM_DECAY_S,
        "thrust_history_s": THRUST_HISTORY_S,
        "thrust_scale_bounds": THRUST_SCALE_BOUNDS,
        "controlled_m1_outage": paths,
        "random_flights": {"rpm_scale_firmware_order": RANDOM_RPM_SCALE, **random},
    }
    if args.robot_output and staged is not None:
        staged.id = "crazyflie_21_imrclab_force_trim"
        staged.name = "Crazyflie 2.1 (IMRCLab Recent Force and Torque)"
        staged.description = "IMRCLab profile with thrust and torque calibrated before the jana05 handoff, with M1 RPM withheld."
        staged.derived_metrics = None
        spec = staged.model_dump_json(indent=2) + "\n"
        args.robot_output.parent.mkdir(parents=True, exist_ok=True)
        args.robot_output.write_text(spec)
        report["export"] = {"calibration_capture": CALIBRATION_CAPTURE, "robot_sha256": sha256(spec.encode()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
