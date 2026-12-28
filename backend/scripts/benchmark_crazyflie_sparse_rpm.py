"""Forecast Crazyflie motion from PWM after calibrating with sparse rotor-speed telemetry."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from backend.physics.engine import PhysicsEngine
from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_crazyflie_aerodynamics import (
    INTEGRATION_HZ, METRICS, RANDOM_FLIGHTS, combine, covered_windows,
)
from backend.scripts.benchmark_crazyflie_dynamics import (
    Flight, RAD_PER_RPM, REFERENCE, TRIM_HISTORY_S, apply_trim, interpolate, replay_window, trim_per_thrust,
)
from backend.scripts.benchmark_crazyflie_high_rate import motor_state
from backend.scripts.benchmark_crazyflie_rpm import (
    DATASET, MIN_AIRBORNE_RPM, PREFIX_FIT_S, PREFIX_WARMUP_S, REPLAY_HORIZONS_MS, TEST,
)
from backend.scripts.benchmark_nanobench import CATALOG_TO_LOG_ORDER, lab_environment


AERODYNAMICS_PROFILE = REFERENCE.with_name("crazyflie-aerodynamics.robotspec.json")
ALIGNMENT_REPORT = REFERENCE.with_name("crazyflie-dynamics.report.json")
RANDOM_RPM_SCALE = (2.0, 1.0, 1.0, 1.0)
RECENT_GAIN_S = 1.0
CALIBRATION_CAPTURE = "jana05"
HORIZONS_S = np.asarray(REPLAY_HORIZONS_MS) / 1000


@dataclass(frozen=True)
class MotorInputs:
    time: np.ndarray
    normalized_speed: np.ndarray
    rpm: np.ndarray
    available: np.ndarray
    command_airborne: np.ndarray
    initial_calibration_s: float

    @classmethod
    def from_flight(cls, flight: Flight, profile: RobotSpec, rpm_scale: tuple[float, ...]) -> MotorInputs:
        capture = flight.motors
        command_airborne = capture.command_airborne
        if command_airborne is None or not np.any(command_airborne):
            raise ValueError("The replay requires airborne PWM samples")
        motors = [profile.actuators[index] for index in CATALOG_TO_LOG_ORDER]
        states = np.column_stack([
            motor_state(capture.t, capture.speed_target[:, index], motor.motor_time_constant_s,
                        fall_tau_s=motor.motor_tau_down_s)
            for index, motor in enumerate(motors)
        ])
        rpm = capture.rpm * rpm_scale
        nominal_rpm = states * [motor.max_rpm for motor in motors]
        # Reject dropout values before scaling. Also exclude samples inconsistent with the logged drive.
        available = ((capture.rpm > MIN_AIRBORNE_RPM) & command_airborne[:, None]
                     & (rpm >= 0.75 * nominal_rpm) & (rpm <= 1.25 * nominal_rpm))
        start = capture.t[command_airborne][0] + PREFIX_WARMUP_S
        return cls(capture.t, states, rpm, available, command_airborne, float(start))

    def gains(self, available: np.ndarray, reference: np.ndarray, start_s: float, end_s: float) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = np.searchsorted(self.time, [start_s, end_s])
        observed = available[lo:hi]
        states = self.normalized_speed[lo:hi]
        counts = observed.sum(axis=0)
        norm = np.sum(states ** 2 * observed, axis=0)
        observed_motors = (counts >= 2) & (norm > 0.0)
        cross = np.sum(states * self.rpm[lo:hi] * observed, axis=0)
        gains = np.divide(cross, norm, where=observed_motors, out=reference.copy())
        if np.any(observed_motors):
            gains[~observed_motors] *= np.median(gains[observed_motors] / reference[observed_motors])
        return gains, counts

    def angular_speed(self, gains: np.ndarray) -> np.ndarray:
        return (self.normalized_speed * gains)[:, CATALOG_TO_LOG_ORDER] * RAD_PER_RPM


def calibrated_profile(
    flight: Flight, alignment: Rotation, inputs: MotorInputs, profile: RobotSpec,
    gains: np.ndarray, start_s: float, end_s: float,
) -> RobotSpec:
    trim = trim_per_thrust(flight, profile, alignment, inputs.angular_speed(gains), start_s, end_s)
    return apply_trim(profile, trim, gains)


@dataclass(frozen=True)
class ForecastErrors:
    motion: np.ndarray
    rotor: dict[str, np.ndarray]
    position_delta: np.ndarray


def forecast_scores(
    flight: Flight, alignment: Rotation, inputs: MotorInputs, profile: RobotSpec,
    starts: np.ndarray, gains: np.ndarray, refresh: np.ndarray | None,
    *, calibrate: Callable[[Flight, Rotation, MotorInputs, RobotSpec, np.ndarray, float, float], RobotSpec] = calibrated_profile,
) -> ForecastErrors:
    dt = 1.0 / INTEGRATION_HZ
    ticks = tuple(np.rint(HORIZONS_S / dt).astype(int))
    midpoints = (np.arange(ticks[-1]) + 0.5) * dt
    engine = PhysicsEngine(profile, lab_environment())
    source = inputs.time
    initial = flight.reference_pose(starts, alignment)
    samples = np.searchsorted(source, starts, side="right") - 1
    errors = np.empty((len(starts), len(ticks), len(METRICS)))
    deltas = np.empty((len(starts), 3))
    rotor_errors = {str(horizon): [] for horizon in REPLAY_HORIZONS_MS}
    for index, (start, sample, pose) in enumerate(zip(starts, samples, initial)):
        estimate = gains
        if refresh is not None:
            estimate, _ = inputs.gains(refresh, gains, start - RECENT_GAIN_S, start)
            engine.robot = calibrate(flight, alignment, inputs, profile, estimate, start - TRIM_HISTORY_S, start)
        normalized = interpolate(start + midpoints, source, inputs.normalized_speed)
        speed = (normalized * estimate)[:, CATALOG_TO_LOG_ORDER] * RAD_PER_RPM
        targets = flight.reference_pose(start + HORIZONS_S, alignment)
        errors[index] = replay_window(engine, pose, flight.velocity[sample], flight.gyro[sample], speed, targets, ticks, dt)
        deltas[index] = engine.pos - targets[-1, :3]

        for horizon, measured in zip(REPLAY_HORIZONS_MS, np.searchsorted(source, start + HORIZONS_S, side="right") - 1):
            # Score M1 only at a valid observation. The forecast never consumes this RPM sample.
            if inputs.available[measured, 0]:
                rotor_errors[str(horizon)].append(
                    inputs.normalized_speed[measured, 0] * estimate[0] - inputs.rpm[measured, 0],
                )
    return ForecastErrors(errors, {horizon: np.asarray(values) for horizon, values in rotor_errors.items()}, deltas)


def rpm_scores(flights: list[dict[str, np.ndarray]]) -> dict:
    result = {}
    for horizon in map(str, REPLAY_HORIZONS_MS):
        samples = np.concatenate([flight[horizon] for flight in flights])
        result[horizon] = {
            "observations": len(samples),
            "rpm_rmse": float(np.sqrt(np.mean(samples ** 2))) if len(samples) else None,
        }
    return result


def evaluate(
    paths: dict[str, Path], firmware_dir: Path, alignment: Rotation, profile: RobotSpec,
    prior: np.ndarray, *, random: bool,
) -> tuple[dict, RobotSpec | None]:
    errors, motor_errors, gains_history, voltage_range = {}, {}, {}, {}
    frozen_gains = np.asarray([profile.actuators[index].max_rpm for index in CATALOG_TO_LOG_ORDER])
    staged = None
    for name, path in paths.items():
        flight = Flight.load(path, firmware_dir, command_replay=True)
        inputs = MotorInputs.from_flight(flight, profile, RANDOM_RPM_SCALE if random else (1.0,) * 4)
        voltage = flight.motors.voltage_v[inputs.command_airborne]
        voltage_range[name] = [float(voltage.min()), float(voltage.max())]
        begin = inputs.initial_calibration_s
        handoff = begin + PREFIX_FIT_S
        starts = covered_windows(flight, HORIZONS_S[-1], inputs.command_airborne, handoff)
        if not len(starts):
            raise ValueError(f"{name} has no half-second windows with continuous airborne PWM")
        sparse = inputs.available.copy()
        if not random:
            sparse[:, 0] = False
        gains, counts = inputs.gains(sparse, prior, begin, handoff)
        prefix = calibrated_profile(flight, alignment, inputs, profile, gains, begin, handoff)
        models = {
            "frozen_studio": (profile, frozen_gains, None),
            "sparse_prefix": (prefix, gains, None),
            "sparse_recent": (profile, gains, sparse),
        }
        if not random:
            complete, _ = inputs.gains(inputs.available, prior, begin, handoff)
            complete_profile = calibrated_profile(flight, alignment, inputs, profile, complete, begin, handoff)
            models["complete_prefix"] = (complete_profile, complete, None)
            models["complete_recent"] = (profile, complete, inputs.available)
        records = {key: forecast_scores(flight, alignment, inputs, body, starts, scales, recent)
                   for key, (body, scales, recent) in models.items()}
        errors[name] = {key: result.motion for key, result in records.items()}
        motor_errors[name] = {key: result.rotor for key, result in records.items()}
        gains_history[name] = {"observations_by_motor": counts.tolist(), "reference_rpm_by_motor": gains.tolist()}
        if not random and name == CALIBRATION_CAPTURE:
            staged = prefix
        print(f"{name}: {len(starts)} forecast windows", flush=True)

    model_names = next(iter(motor_errors.values()))
    return {
        "motion": combine(errors, REPLAY_HORIZONS_MS),
        "motor_1_forecast": {
            key: rpm_scores([flight[key] for flight in motor_errors.values()]) for key in model_names
        },
        "prefix_calibration": gains_history,
        "recorded_voltage_range_v": voltage_range,
    }, staged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="IMRCLab brushed_flights/data directory")
    parser.add_argument("--firmware-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot-output", type=Path, help="Export the profile calibrated on jana05 with M1 withheld")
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
    paths, staged = evaluate(path_logs, args.firmware_dir, alignment, profile, prior, random=False)
    random, _ = evaluate(random_logs, args.firmware_dir, alignment, profile, prior, random=True)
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
        "controlled_m1_outage": paths,
        "random_flights": {"rpm_scale_firmware_order": RANDOM_RPM_SCALE, **random},
    }
    if args.robot_output and staged is not None:
        staged.id = "crazyflie_21_imrclab_sparse_rpm"
        staged.name = "Crazyflie 2.1 (IMRCLab Sparse RPM)"
        staged.description = "Drag-calibrated IMRCLab model fitted on jana05 with motor 1 RPM withheld."
        staged.derived_metrics = None
        spec = staged.model_dump_json(indent=2) + "\n"
        args.robot_output.parent.mkdir(parents=True, exist_ok=True)
        args.robot_output.write_text(spec)
        report["export"] = {"calibration_capture": CALIBRATION_CAPTURE, "robot_sha256": sha256(spec.encode()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
