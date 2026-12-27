"""Fit Crazyflie translational drag and validate it on separate recorded flights."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation, Slerp

from backend.physics.constants import RHO_STD
from backend.physics.engine import PhysicsEngine
from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_crazyflie_dynamics import (
    Flight, RAD_PER_RPM, REFERENCE, apply_trim, fit_dynamics, fit_marker_alignment,
    interpolate, replay_window, rotor_speeds, trim_per_thrust, window_starts,
)
from backend.scripts.benchmark_crazyflie_high_rate import motor_state
from backend.scripts.benchmark_crazyflie_rpm import (
    DATASET, GRAVITY, PREFIX_FIT_S, REPLAY_DT, REPLAY_HORIZONS_MS, TEST, TRAINING,
)
from backend.scripts.benchmark_nanobench import CATALOG_TO_LOG_ORDER, lab_environment


DEPLOYED_PROFILE = REFERENCE.with_name("crazyflie-dynamics.robotspec.json")
RANDOM_FLIGHTS = ("jana20", "jana23", "jana24", "jana25", "jana27", "jana28", "jana29", "jana30", "jana32", "jana33")
INTEGRATION_HZ = 400
FIT_INTERVALS_MS = (200, 300, 500)
METRICS = ("position_m", "attitude_deg", "heading_deg")


def force_system(flight: Flight, robot: RobotSpec, alignment: Rotation) -> tuple[np.ndarray, np.ndarray]:
    """Use three motion-capture positions to integrate acceleration without an initial velocity."""
    source = flight.motors.t
    t = np.arange(max(flight.calibration_end_s, flight.pose_t[0]), min(flight.pose_t[-1], source[-1]), REPLAY_DT)
    attitude = Slerp(flight.pose_t, flight.rotation)(t) * alignment
    air = attitude.inv().apply(interpolate(t, source, flight.velocity))
    speed = interpolate(t, source, flight.motors.rpm[:, CATALOG_TO_LOG_ORDER]) * RAD_PER_RPM
    thrust = np.sum(speed ** 2 * [act.thrust_coeff_kt for act in robot.actuators], axis=1)
    mass = robot.mass_kg + robot.payload_kg
    position = interpolate(t, flight.pose_t, flight.position)
    valid = np.interp(t, source, flight.motors.airborne) > 0.999

    f_body = -0.5 * RHO_STD * np.asarray(robot.drag_coeffs) * robot.frontal_areas_m2 * air * np.abs(air)
    f_body[:, 2] += thrust
    baseline = attitude.apply(f_body) / mass - [0.0, 0.0, GRAVITY]
    flap_force = np.column_stack((-air[:, :2] * thrust[:, None], np.zeros(len(thrust))))
    linear_forces = [attitude.apply(-air * direction) for direction in np.eye(3)]
    features = np.stack([attitude.apply(flap_force), *linear_forces], axis=-1) * (0.01 / mass)

    matrices, residuals = [], []
    for duration_ms in FIT_INTERVALS_MS:
        half = round(duration_ms / (2000 * REPLAY_DT))
        width = 2 * half + 1
        if len(t) < width:
            continue
        time = REPLAY_DT * np.arange(width)
        weights = REPLAY_DT * np.minimum(time, time[-1] - time)
        selected = np.all(np.lib.stride_tricks.sliding_window_view(valid, width), axis=1)[::half]

        def integrate(values: np.ndarray) -> np.ndarray:
            windowed = np.lib.stride_tricks.sliding_window_view(values, width, axis=0)
            return np.einsum("n...k,k->n...", windowed[::half][selected], weights)

        displacement = (position[2 * half:] - 2 * position[half:-half] + position[:-2 * half])[::half]
        matrices.append(integrate(features))
        residuals.append(displacement[selected] - integrate(baseline))
    if not matrices or not sum(len(matrix) for matrix in matrices):
        raise ValueError("The drag fit needs continuous airborne motion-capture and RPM samples")
    matrix = np.concatenate(matrices).reshape(-1, 4)
    residual = np.concatenate(residuals).ravel()
    weight = len(matrix) ** -0.25
    return matrix * weight, residual * weight


def fit_drag(flights: list[Flight], robot: RobotSpec, alignment: Rotation) -> np.ndarray:
    matrix, target = (np.concatenate(parts) for parts in zip(*(force_system(f, robot, alignment) for f in flights)))
    prior = np.r_[np.mean([act.blade_flapping_coeff for act in robot.actuators]), np.zeros(3)] / 0.01
    weights = np.linalg.norm(matrix, axis=0) * 0.15
    fit = lsq_linear(np.vstack((matrix, np.diag(weights))), np.r_[target, weights * prior],
                     bounds=(0.0, [4.5, 2.5, 2.5, 3.0]))
    if not fit.success:
        raise ValueError("The constrained drag fit failed")
    return fit.x * 0.01


def with_drag(robot: RobotSpec, coefficients: np.ndarray) -> RobotSpec:
    if robot.rotor_flapping_moment_s is None:
        raise ValueError("The IMRCLab dynamics profile must specify independent airflow moments")
    calibrated = robot.model_copy(deep=True)
    calibrated.id = "crazyflie_21_imrclab_aerodynamics"
    calibrated.name = "Crazyflie 2.1 (IMRCLab Aerodynamics)"
    calibrated.description = "34.7 g IMRCLab profile with fitted rotor and body drag from flight motion capture."
    calibrated.derived_metrics = None
    calibrated.linear_drag_n_per_mps = tuple(coefficients[1:])
    for actuator in calibrated.actuators:
        actuator.blade_flapping_coeff = float(coefficients[0])
    return calibrated


def covered_windows(flight: Flight, duration_s: float, available: np.ndarray, start_s: float = -np.inf) -> np.ndarray:
    """Keep non-overlapping pose windows bracketed by available telemetry samples."""
    source = flight.motors.t
    pose_t = flight.pose_t
    candidates = pose_t[(pose_t >= max(source[0], start_s)) & (pose_t + duration_s <= min(source[-1], pose_t[-1]))]
    first = np.searchsorted(source, candidates, side="right") - 1
    last = np.searchsorted(source, candidates + duration_s, side="left")
    invalid = np.r_[0, np.cumsum(~available)]
    selected = []
    earliest = start_s
    for start in candidates[invalid[first] == invalid[last + 1]]:
        if start >= earliest:
            selected.append(start)
            earliest = start + duration_s
    return np.asarray(selected)


def measured_rpm_windows(flight: Flight, duration_s: float) -> np.ndarray:
    return covered_windows(flight, duration_s, flight.motors.airborne)


def audit_rpm(flight: Flight, profile: RobotSpec) -> tuple[np.ndarray, dict]:
    """Check the random flights' M1 readings against command speed and body specific force."""
    capture = flight.motors
    motors = [profile.actuators[index] for index in CATALOG_TO_LOG_ORDER]
    predicted = np.column_stack([
        motor_state(capture.t, capture.speed_target[:, i], motor.motor_time_constant_s) * motor.max_rpm
        for i, motor in enumerate(motors)
    ])
    valid = capture.airborne & (predicted.min(axis=1) > 0)
    if not np.any(valid):
        raise ValueError("An RPM audit needs an airborne interval with positive predicted motor speed")
    observed = capture.rpm[valid]
    ratio = np.median(observed / predicted[valid], axis=0)
    relative_m1 = float(ratio[0] / np.median(ratio[1:]))
    kt_over_mass = np.asarray([motor.thrust_coeff_kt for motor in motors]) / (profile.mass_kg + profile.payload_kg)

    def acceleration_error(rpm: np.ndarray) -> float:
        predicted_z = np.sum((rpm * RAD_PER_RPM) ** 2 * kt_over_mass, axis=1)
        return float(np.sqrt(np.mean((predicted_z - capture.acceleration_z_mps2[valid]) ** 2)))

    uncorrected = acceleration_error(observed)
    factors = np.ones(len(motors))
    factors[0] = 2.0
    corrected = acceleration_error(observed * factors)
    if not (0.42 <= relative_m1 <= 0.58 and corrected < uncorrected):
        factors[0] = 1.0
        corrected = uncorrected
    return capture.rpm * factors, {
        "samples": int(np.count_nonzero(valid)),
        "median_rpm_to_command_speed_by_motor": ratio.tolist(),
        "m1_ratio_relative_to_other_motors": relative_m1,
        "rpm_scale_in_firmware_order": factors.tolist(),
        "as_logged_vertical_specific_force_rmse_mps2": uncorrected,
        "audited_vertical_specific_force_rmse_mps2": corrected,
    }


def replay(
    flight: Flight,
    alignment: Rotation,
    starts: np.ndarray,
    motors: np.ndarray,
    models: dict[str, RobotSpec],
    horizons_ms: tuple[int, ...],
) -> dict[str, np.ndarray]:
    dt = 1.0 / INTEGRATION_HZ
    horizons_s = np.asarray(horizons_ms) / 1000.0
    checkpoints = tuple(np.rint(horizons_s / dt).astype(int))
    midpoint = (np.arange(checkpoints[-1]) + 0.5) * dt
    engines = {name: PhysicsEngine(spec, lab_environment()) for name, spec in models.items()}
    errors = {name: np.empty((len(starts), len(horizons_ms), len(METRICS))) for name in models}
    for index, start in enumerate(starts):
        pose = flight.reference_pose(np.array([start]), alignment)[0]
        sample = np.searchsorted(flight.motors.t, start, side="right") - 1
        targets = flight.reference_pose(start + horizons_s, alignment)
        speeds = interpolate(start + midpoint, flight.motors.t, motors)
        for name, engine in engines.items():
            errors[name][index] = replay_window(
                engine, pose, flight.velocity[sample], flight.gyro[sample], speeds, targets, checkpoints, dt,
            )
    return errors


def score(errors: dict[str, np.ndarray], horizons: tuple[int, ...]) -> dict:
    windows = len(next(iter(errors.values())))
    if windows == 0:
        return {"windows": 0, "rmse": {}}
    return {
        "windows": windows,
        "rmse": {
            model: {
                str(horizon): dict(zip(METRICS, values.tolist()))
                for horizon, values in zip(horizons, np.sqrt(np.mean(samples ** 2, axis=0)))
            }
            for model, samples in errors.items()
        },
    }


def combine(flights: dict[str, dict[str, np.ndarray]], horizons: tuple[int, ...]) -> dict:
    models = next(iter(flights.values()))
    pooled = {key: np.concatenate([cases[key] for cases in flights.values()]) for key in models}
    return {"all": score(pooled, horizons), "per_flight": {key: score(value, horizons) for key, value in flights.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="IMRCLab brushed_flights/data directory")
    parser.add_argument("--firmware-dir", type=Path, required=True, help="Bitcraze firmware checkout for the microSD decoder")
    parser.add_argument("--propulsion", type=Path, default=REFERENCE)
    parser.add_argument("--deployed-profile", type=Path, default=DEPLOYED_PROFILE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot-output", type=Path, required=True)
    args = parser.parse_args()
    propulsion_data = args.propulsion.read_bytes()
    deployed_data = args.deployed_profile.read_bytes()
    propulsion = RobotSpec.model_validate_json(propulsion_data)
    deployed = RobotSpec.model_validate_json(deployed_data)
    paths = {name: args.data_dir / name for name in (*TRAINING, *TEST, *RANDOM_FLIGHTS)}
    training = [Flight.load(paths[name], args.firmware_dir) for name in TRAINING]
    alignment = fit_marker_alignment(training)
    baseline = fit_dynamics(training, propulsion, alignment)
    coefficients = fit_drag(training, baseline, alignment)
    candidate = with_drag(baseline, coefficients)
    deployed_candidate = with_drag(deployed, coefficients)

    paths_replay = {}
    for name in TEST:
        flight = Flight.load(paths[name], args.firmware_dir)
        motors, _ = rotor_speeds(flight, propulsion)
        start_trim = flight.calibration_end_s - PREFIX_FIT_S
        models = {
            key: apply_trim(model, trim_per_thrust(flight, model, alignment, motors, start_trim, flight.calibration_end_s))
            for key, model in (("original_dynamics", baseline), ("fitted_drag", candidate))
        }
        paths_replay[name] = replay(flight, alignment, window_starts(flight), motors, models, REPLAY_HORIZONS_MS)
        print(f"{name}: {len(paths_replay[name]['fitted_drag'])} half-second command replay windows", flush=True)

    random_replay = {horizon: {} for horizon in REPLAY_HORIZONS_MS}
    rpm_audit = {}
    for name in RANDOM_FLIGHTS:
        flight = Flight.load(paths[name], args.firmware_dir, measured_rpm_only=True)
        audited_rpm, rpm_audit[name] = audit_rpm(flight, deployed)
        raw_speeds = flight.motors.rpm[:, CATALOG_TO_LOG_ORDER] * RAD_PER_RPM
        audited_speeds = audited_rpm[:, CATALOG_TO_LOG_ORDER] * RAD_PER_RPM
        models = {"audited_original_dynamics": deployed, "audited_fitted_drag": deployed_candidate}
        sizes = []
        for horizon in REPLAY_HORIZONS_MS:
            starts = measured_rpm_windows(flight, horizon / 1000.0)
            raw_errors = replay(flight, alignment, starts, raw_speeds, {"as_logged_original_dynamics": deployed}, (horizon,))
            audited_errors = replay(flight, alignment, starts, audited_speeds, models, (horizon,))
            random_replay[horizon][name] = {**raw_errors, **audited_errors}
            sizes.append(len(starts))
        print(f"{name}: measured RPM windows {sizes}", flush=True)

    report = {
        "dataset": DATASET,
        "training_flights": TRAINING,
        "held_out_path_flights": TEST,
        "independent_random_flights": RANDOM_FLIGHTS,
        "flight_hashes": {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
        "reference_hashes": {"propulsion": sha256(propulsion_data).hexdigest(), "deployed_dynamics": sha256(deployed_data).hexdigest()},
        "fit_intervals_ms": FIT_INTERVALS_MS,
        "integration_hz": INTEGRATION_HZ,
        "blade_flapping_coeff_s_per_m": float(coefficients[0]),
        "linear_drag_n_per_mps": coefficients[1:].tolist(),
        "command_replay": combine(paths_replay, REPLAY_HORIZONS_MS),
        "random_motor_speed_audit": rpm_audit,
        "measured_rpm_replay": {str(horizon): combine(flights, (horizon,)) for horizon, flights in random_replay.items()},
    }
    args.robot_output.parent.mkdir(parents=True, exist_ok=True)
    args.robot_output.write_text(deployed_candidate.model_dump_json(indent=2) + "\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
