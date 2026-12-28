"""Evaluate separate motor spin-up and spin-down time constants on IMRCLab flights."""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from backend.physics.engine import PhysicsEngine
from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_crazyflie_aerodynamics import RANDOM_FLIGHTS, combine, covered_windows
from backend.scripts.benchmark_crazyflie_dynamics import Flight, RAD_PER_RPM, TRIM_HISTORY_S, interpolate
from backend.scripts.benchmark_crazyflie_force_trim import CALIBRATIONS, position_components
from backend.scripts.benchmark_crazyflie_rpm import DATASET, PREFIX_FIT_S, REPLAY_HORIZONS_MS, TEST
from backend.scripts.benchmark_crazyflie_sparse_rpm import (
    AERODYNAMICS_PROFILE, ALIGNMENT_REPORT, CATALOG_TO_LOG_ORDER, HORIZONS_S,
    INTEGRATION_HZ, RANDOM_RPM_SCALE, RECENT_GAIN_S, REFERENCE, ForecastErrors, MotorInputs, forecast_scores,
)
from backend.scripts.benchmark_nanobench import WIND, lab_environment


RISE_S = 0.065
FALL_S = 0.135
FALL_MULTIPLIER = 1.45
STARTUP_PROFILE = REFERENCE.with_name("crazyflie-force-trim.robotspec.json")


def with_motor_response(profile: RobotSpec, rise_s: float, fall_s: float) -> RobotSpec:
    motors = [act.model_copy(update={"motor_time_constant_s": rise_s, "motor_tau_down_s": fall_s})
              for act in profile.actuators]
    return profile.model_copy(update={"actuators": motors, "derived_metrics": None})


def startup_with_slower_spin_down(profile: RobotSpec) -> RobotSpec:
    staged = profile.model_copy(update={"actuators": [
        motor.model_copy(update={"motor_tau_down_s": motor.motor_time_constant_s * FALL_MULTIPLIER})
        for motor in profile.actuators
    ], "derived_metrics": None})
    staged.id = "crazyflie_21_imrclab_motor_response"
    staged.name = "Crazyflie 2.1 (IMRCLab Motor Response)"
    staged.description = "IMRCLab startup trim with separate motor rise and fall time constants."
    return staged


def rpm_summary(errors: list[np.ndarray]) -> dict:
    values = np.concatenate(errors)
    return {"samples": len(values), "rmse": float(np.sqrt(np.mean(values ** 2))) if len(values) else None}


def measured_attitude_errors(
    flight: Flight, alignment: Rotation, profile: RobotSpec, inputs: MotorInputs, available: np.ndarray,
    starts: np.ndarray, gains: np.ndarray,
) -> np.ndarray:
    """Measure translation error when the real attitude is supplied throughout each forecast."""
    dt = 1.0 / INTEGRATION_HZ
    midpoints = (np.arange(round(HORIZONS_S[-1] / dt)) + 0.5) * dt
    engine = PhysicsEngine(profile, lab_environment())
    rate = np.zeros(3)
    errors = np.empty((len(starts), 3))
    for index, start in enumerate(starts):
        recent, _ = inputs.gains(available, gains, start - RECENT_GAIN_S, start)
        engine.robot = CALIBRATIONS["weighted_tilt_and_thrust"](
            flight, alignment, inputs, profile, recent, start - TRIM_HISTORY_S, start,
        )
        sample = np.searchsorted(inputs.time, start, side="right") - 1
        initial, target = flight.reference_pose(np.array([start, start + HORIZONS_S[-1]]), alignment)
        position, velocity = initial[:3].copy(), flight.velocity[sample].copy()
        times = start + midpoints
        rotation = flight.reference_pose(times, alignment)[:, 3:]
        speed = (interpolate(times, inputs.time, inputs.normalized_speed) * recent)[:, CATALOG_TO_LOG_ORDER] * RAD_PER_RPM
        for attitude, rotor in zip(rotation, speed):
            force, _, _ = engine._compute_forces_and_torques(position, velocity, attitude, rate, rotor, WIND)
            velocity_mid = velocity + (0.5 * dt / engine.total_mass) * force
            force_mid, _, _ = engine._compute_forces_and_torques(position, velocity_mid, attitude, rate, rotor, WIND)
            position += dt * velocity_mid
            velocity += (dt / engine.total_mass) * force_mid
        errors[index] = position - target[:3]
    return errors


def compare(
    logs: dict[str, Path], firmware: Path, alignment: Rotation, profiles: dict[str, RobotSpec], prior: np.ndarray,
    *, random: bool, measured_attitude: bool = False,
) -> dict:
    motion: dict[str, dict[str, ForecastErrors]] = {}
    rpm: dict[str, dict[str, list[np.ndarray]]] = {}
    diagnostic_errors = []
    for name, path in logs.items():
        flight = Flight.load(path, firmware, command_replay=True)
        scale = RANDOM_RPM_SCALE if random else (1.0,) * 4
        baseline = MotorInputs.from_flight(flight, profiles["symmetric"], scale)
        begin = baseline.initial_calibration_s
        handoff = begin + PREFIX_FIT_S
        starts = covered_windows(flight, HORIZONS_S[-1], baseline.command_airborne, handoff)
        if not len(starts):
            raise ValueError(f"{name} has no half-second windows with continuous airborne PWM")
        available = baseline.available.copy()
        if not random:
            available[:, 0] = False
        bounds = np.searchsorted(baseline.time, np.column_stack((starts, starts + HORIZONS_S[-1])))

        motion[name], rpm[name] = {}, {}
        for variant, profile in profiles.items():
            inputs = baseline if variant == "symmetric" else MotorInputs.from_flight(flight, profile, scale)
            # A shared validity mask keeps the measurement set fixed when the forecast changes.
            inputs = replace(inputs, available=baseline.available)
            gains, _ = inputs.gains(available, prior, begin, handoff)
            motion[name][variant] = forecast_scores(flight, alignment, inputs, profile, starts, gains, available,
                                                    calibrate=CALIBRATIONS["weighted_tilt_and_thrust"])
            all_rotors = []
            for start, (lo, hi) in zip(starts, bounds):
                recent, _ = inputs.gains(available, gains, start - RECENT_GAIN_S, start)
                residual = inputs.normalized_speed[lo:hi] * recent - inputs.rpm[lo:hi]
                all_rotors.append(residual[baseline.available[lo:hi]])
            rpm[name][variant] = all_rotors
            if measured_attitude and variant == "slower_spin_down":
                diagnostic_errors.append(measured_attitude_errors(flight, alignment, profile, inputs, available, starts, gains))

        print(f"{name}: {len(starts)} forecast windows", flush=True)

    results = {
        "motion": combine({name: {key: scores.motion for key, scores in variants.items()}
                           for name, variants in motion.items()}, REPLAY_HORIZONS_MS),
        "position_components_at_500ms": {
            key: position_components(np.concatenate([scores[key].position_delta for scores in motion.values()]))
            for key in profiles
        },
        "rpm_during_forecast": {
            "pooled": {key: rpm_summary([e for variants in rpm.values() for e in variants[key]]) for key in profiles},
            "per_flight": {name: {key: rpm_summary(errors) for key, errors in variants.items()}
                           for name, variants in rpm.items()},
        },
    }
    if diagnostic_errors:
        delta = np.concatenate(diagnostic_errors)
        results["slower_spin_down_with_measured_attitude"] = {
            "windows": len(delta),
            "position_rmse_m": float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1)))),
            **position_components(delta),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="IMRCLab brushed_flights/data directory")
    parser.add_argument("--firmware-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot-output", type=Path, help="Export the previous startup calibration with slower spin-down")
    parser.add_argument("--measured-attitude-diagnostic", action="store_true",
                        help="Also replay translation with logged attitude at each physics tick")
    args = parser.parse_args()
    base_data = AERODYNAMICS_PROFILE.read_bytes()
    alignment_data = ALIGNMENT_REPORT.read_bytes()
    prior_data = REFERENCE.read_bytes()
    baseline = RobotSpec.model_validate_json(base_data)
    propulsion = RobotSpec.model_validate_json(prior_data)
    prior = np.asarray([propulsion.actuators[index].max_rpm for index in CATALOG_TO_LOG_ORDER])
    alignment = Rotation.from_rotvec(json.loads(alignment_data)["body_to_marker_rotation_vector_deg"], degrees=True)
    rise_s = baseline.actuators[0].motor_time_constant_s
    profiles = {
        "symmetric": baseline,
        "asymmetric": with_motor_response(baseline, RISE_S, FALL_S),
        "slower_spin_down": with_motor_response(baseline, rise_s, rise_s * FALL_MULTIPLIER),
    }
    path_logs = {name: args.data_dir / name for name in TEST}
    random_logs = {name: args.data_dir / name for name in RANDOM_FLIGHTS}
    paths = compare(path_logs, args.firmware_dir, alignment, profiles, prior, random=False,
                    measured_attitude=args.measured_attitude_diagnostic)
    random = compare(random_logs, args.firmware_dir, alignment, profiles, prior, random=True,
                     measured_attitude=args.measured_attitude_diagnostic)
    report = {
        "dataset": DATASET,
        "references": {
            "aerodynamics_profile_sha256": sha256(base_data).hexdigest(),
            "marker_alignment_report_sha256": sha256(alignment_data).hexdigest(),
            "propulsion_prior_sha256": sha256(prior_data).hexdigest(),
        },
        "capture_hashes": {name: sha256(path.read_bytes()).hexdigest() for name, path in (path_logs | random_logs).items()},
        "integration_hz": INTEGRATION_HZ,
        "time_constants_s": {key: {"rise": profile.actuators[0].motor_time_constant_s,
                                     "fall": profile.actuators[0].motor_tau_down_s} for key, profile in profiles.items()},
        "controlled_m1_outage": paths,
        "random_flights": {"rpm_scale_firmware_order": RANDOM_RPM_SCALE, **random},
    }
    if args.robot_output:
        startup_data = STARTUP_PROFILE.read_bytes()
        staged = startup_with_slower_spin_down(RobotSpec.model_validate_json(startup_data))
        spec = staged.model_dump_json(indent=2) + "\n"
        args.robot_output.parent.mkdir(parents=True, exist_ok=True)
        args.robot_output.write_text(spec)
        report["export"] = {"startup_profile_sha256": sha256(startup_data).hexdigest(),
                            "robot_sha256": sha256(spec.encode()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
