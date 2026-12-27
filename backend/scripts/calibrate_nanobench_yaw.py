"""Export a NanoBench profile using the published Crazyflie yaw torque ratio."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from backend.physics.engine import PhysicsEngine
from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_nanobench import (
    DATASET_URL, DT, HORIZONS, LOG_DELAY_S, SUBSTEPS, FlightSegment, _replay_motor_speeds, lab_environment, read_segments,
)
from backend.scripts.calibrate_nanobench_thrust import validate_actuators


PUBLISHED_TORQUE_TO_THRUST_M = 0.004548
PUBLISHED_SOURCE = "https://arxiv.org/html/2404.07837#S4.SS1"


def apply_yaw_ratio(reference: RobotSpec, torque_to_thrust_m: float) -> tuple[RobotSpec, float]:
    """Match differential yaw authority while preserving the balanced-speed moment."""
    validate_actuators(reference)
    actuators = reference.actuators
    if not math.isfinite(torque_to_thrust_m) or torque_to_thrust_m <= 0:
        raise ValueError("The torque-to-thrust ratio must be finite and positive")
    if any(act.drag_torque_sign == 0 or act.thrust_coeff_kt <= 0 or act.max_rpm <= 0 for act in actuators):
        raise ValueError("Yaw calibration requires four nonzero rotor reaction signs and positive thrust capacity")

    # The shared rad/s conversion cancels when the normalized RPM is equal.
    capacities = [act.thrust_coeff_kt * act.max_rpm ** 2 for act in actuators]
    total = math.fsum(capacities)
    original_moment = math.fsum(
        act.drag_torque_sign * act.torque_coeff_kq * act.max_rpm ** 2 for act in actuators
    )
    untrimmed_moment = torque_to_thrust_m * math.fsum(
        act.drag_torque_sign * capacity for act, capacity in zip(actuators, capacities)
    )
    trim_m = (original_moment - untrimmed_moment) / total
    if not math.isfinite(trim_m) or abs(trim_m) >= torque_to_thrust_m:
        raise ValueError("Preserving rotor trim requires positive torque coefficients on all four motors")

    fitted = [act.model_copy(update={
        "torque_coeff_kq": act.thrust_coeff_kt * (torque_to_thrust_m + act.drag_torque_sign * trim_m),
    }) for act in actuators]
    robot = reference.model_copy(update={
        "id": "crazyflie_21_nanobench_yaw",
        "name": "Crazyflie 2.1 (NanoBench Lab) · Yaw Torque Fit",
        "description": "40.85 g NanoBench profile with an independent thrust-to-yaw torque calibration.",
        "actuators": fitted,
        "derived_metrics": None,
    })
    return robot, trim_m


def yaw_replay_errors(engine: PhysicsEngine, segment: FlightSegment) -> np.ndarray:
    """Return squared yaw-heading and body-rate errors with recorded roll and pitch."""
    span = max(HORIZONS)
    selected = []
    next_start = 0
    for index in np.flatnonzero(segment.airborne_windows(span)):
        if index >= next_start:
            selected.append(index)
            next_start = index + span
    if not selected:
        return np.zeros((0, len(HORIZONS), 2))

    start = np.array(selected)
    dt = DT / SUBSTEPS
    times = (np.arange((len(segment.t) - 1) * SUBSTEPS) + 0.5) * dt
    attitudes = Rotation.from_quat(segment.quat[:, [1, 2, 3, 0]])
    logged_yaw = np.unwrap(attitudes.as_euler("xyz")[:, 2])
    roll, pitch, _ = Slerp(segment.t, attitudes)(times).as_euler("xyz").T
    rates = np.column_stack([np.interp(times, segment.t, channel) for channel in segment.vicon_rate.T])
    speeds = _replay_motor_speeds(segment, engine.robot, (0, 1, 2, 3), LOG_DELAY_S)
    yaw_coefficients = np.array([
        act.drag_torque_sign * act.torque_coeff_kq for act in engine.robot.actuators
    ])
    rotor_yaw = np.sum(speeds ** 2 * yaw_coefficients, axis=1) * engine._rotor_density_scale()
    inertia = np.diag(engine._I)
    gyroscopic_yaw = (inertia[1] - inertia[0]) * rates[:, 0] * rates[:, 1]
    torque = (rotor_yaw - gyroscopic_yaw) / inertia[2]

    damping = engine.robot.angular_drag_nm_per_radps
    if damping is None or not np.allclose(engine._I, np.diag(inertia), rtol=0, atol=1e-12):
        raise ValueError("Yaw replay requires a diagonal inertia tensor and explicit angular drag")
    damping_rate = damping[2] / inertia[2]
    decay = math.exp(-0.5 * dt * damping_rate)
    response = -math.expm1(-0.5 * dt * damping_rate) / damping_rate if damping_rate else 0.5 * dt
    projection = np.cos(pitch)
    if np.any(np.abs(projection) < 1e-3):
        raise ValueError("Yaw replay requires attitudes away from vertical pitch")

    rate = segment.vicon_rate[start, 2].copy()
    yaw = logged_yaw[start].copy()
    errors = []
    for tick in range(span * SUBSTEPS):
        ticks = start * SUBSTEPS + tick
        mid_rate = decay * rate + response * torque[ticks]
        yaw += dt * (np.sin(roll[ticks]) * rates[ticks, 1] + np.cos(roll[ticks]) * mid_rate) / projection[ticks]
        rate = decay * mid_rate + response * torque[ticks]
        step, remainder = divmod(tick + 1, SUBSTEPS)
        if remainder == 0 and step in HORIZONS:
            heading_error = (yaw - logged_yaw[start + step] + np.pi) % (2 * np.pi) - np.pi
            errors.append(np.column_stack((np.degrees(heading_error), rate - segment.vicon_rate[start + step, 2])))
    return np.stack(errors, axis=1) ** 2


def yaw_metrics(squared: np.ndarray) -> dict:
    return {
        "windows": len(squared),
        "horizons": {
            str(round(step * DT * 1000)): {"heading_rmse_deg": heading, "yaw_rate_rmse_radps": rate}
            for step, (heading, rate) in zip(HORIZONS, np.sqrt(squared.mean(axis=0)).tolist())
        },
    }


def audit_replay(reference: RobotSpec, fitted: RobotSpec, paths: list[Path]) -> dict:
    digests, segments, results = {}, {}, {}
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.stem in segments or digest in digests.values():
            raise ValueError(f"Duplicate flight: {path.name}")
        digests[path.stem] = digest
        segments[path.stem] = read_segments(path)
    for name, robot in (("reference", reference), ("yaw_calibrated", fitted)):
        engine = PhysicsEngine(robot, lab_environment())
        if any(act.axis != [0.0, 0.0, 1.0] for act in robot.actuators):
            raise ValueError("Yaw replay requires parallel vertical rotors")
        errors = {
            flight: np.concatenate([yaw_replay_errors(engine, segment) for segment in parts])
            for flight, parts in segments.items()
        }
        if any(not len(squared) for squared in errors.values()):
            raise ValueError("Yaw replay needs at least one airborne half-second window per flight")
        results[name] = {
            **yaw_metrics(np.concatenate(list(errors.values()))),
            "per_flight": {flight: yaw_metrics(values) for flight, values in errors.items()},
        }
    return {"dataset": DATASET_URL, "flight_sha256": digests, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, epilog=f"Default ratio from {PUBLISHED_SOURCE}")
    parser.add_argument("reference", type=Path, help="NanoBench RobotSpec JSON with calibrated PWM response")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--torque-to-thrust-m", type=float, default=PUBLISHED_TORQUE_TO_THRUST_M)
    parser.add_argument("--audit-flights", nargs="+", type=Path, help="Also compare yaw-only replay against these CSVs")
    args = parser.parse_args()
    reference = RobotSpec.model_validate_json(args.reference.read_text())
    robot, trim = apply_yaw_ratio(reference, args.torque_to_thrust_m)
    audit = audit_replay(reference, robot, args.audit_flights) if args.audit_flights else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(robot.model_dump_json(indent=2) + "\n")
    if audit is not None:
        args.output.with_suffix(".yaw-replay.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"torque_to_thrust_m": args.torque_to_thrust_m, "preserved_trim_m": trim}))


if __name__ == "__main__":
    main()
