"""Fit or evaluate a reconstruction of the sparse NanoBench motor log."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from backend.physics.engine import PhysicsEngine
from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_nanobench import (
    DATASET_URL,
    DT,
    HORIZONS,
    LOG_DELAY_S,
    SUBSTEPS,
    FlightSegment,
    _replay_motor_speeds,
    evaluate,
    lab_environment,
    read_segments,
)
from backend.scripts.calibrate_nanobench_thrust import validate_actuators
from backend.scripts.nanobench_motor_log import MotorLogCalibration, RotorMoments, split_moments


MOTOR_ORDER = (0, 1, 2, 3)
COMMAND_SHIFTS_S = (0.0, 0.014, 0.028, 0.045, 0.070, 0.090)
FILTER_TIMES_S = (0.045, 0.10, 0.25, 0.55, 1.0)


def _response_weights(steps: int, damping: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integrate constant angular accelerations with diagonal rate damping."""
    time = np.arange(steps)[:, None] * DT
    velocity = np.divide(
        np.exp(-time * damping) - np.exp(-(time + DT) * damping),
        damping, out=np.full((steps, 3), DT), where=damping != 0,
    )
    angle = np.divide(
        DT - velocity, damping,
        out=np.broadcast_to((time + DT / 2) * DT, (steps, 3)).copy(),
        where=damping != 0,
    )
    return velocity, angle


def _fit_inputs(
    recordings: list[tuple[FlightSegment, np.ndarray]], inertia: np.ndarray,
    damping: np.ndarray, time_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    features, observations = [], []
    for segment, moments in recordings:
        fast, slow = split_moments(moments, DT / SUBSTEPS, time_s)
        bands = np.stack((fast, slow), axis=-1).reshape(-1, SUBSTEPS, 3, 2).mean(axis=1)
        accelerations = bands / inertia[None, :, None]
        rotation = Rotation.from_quat(segment.quat[:, [1, 2, 3, 0]])
        rate = segment.vicon_rate
        for steps in HORIZONS:
            valid = segment.airborne_windows(steps)
            if not valid.any():
                continue
            rate_weights, angle_weights = _response_weights(steps, damping)
            windows = np.lib.stride_tricks.sliding_window_view(accelerations, steps, axis=0)[valid]
            angle_design = np.einsum("nafs,sa->naf", windows, angle_weights[::-1])
            rate_design = np.einsum("nafs,sa->naf", windows, rate_weights[::-1])
            observed_angle = (rotation[:-steps].inv() * rotation[steps:]).as_rotvec()
            free_angle = rate[:-steps] * rate_weights.sum(axis=0)
            free_rate = rate[:-steps] * np.exp(-damping * (steps * DT))
            rate_weight = 0.25 * steps * DT
            features.extend((angle_design, rate_weight * rate_design))
            observations.extend(((observed_angle - free_angle)[valid],
                                 rate_weight * (rate[steps:] - free_rate)[valid]))
    if not features:
        raise ValueError("No airborne intervals are available for motor-log calibration")
    return np.concatenate(features), np.concatenate(observations)


def _bounded_gains(design: np.ndarray, target: np.ndarray) -> np.ndarray:
    # Reduce the fit to two dimensions before applying the box constraints.
    orthogonal, triangular = np.linalg.qr(design, mode="reduced")
    fit = lsq_linear(triangular, np.sum(orthogonal * target[:, None], axis=0), bounds=(0.0, 1.0))
    if not fit.success:
        raise ValueError("Could not fit the motor-log moment gains")
    return fit.x


def fit_motor_log(segments: list[FlightSegment], robot: RobotSpec) -> tuple[MotorLogCalibration, list[dict]]:
    validate_actuators(robot)
    rotor_moments = RotorMoments(robot)
    inertia = np.diag(robot.inertia_matrix)
    if robot.angular_drag_nm_per_radps is None:
        raise ValueError("Motor-log calibration requires explicit angular damping")
    damping = np.asarray(robot.angular_drag_nm_per_radps) / inertia
    candidates = []
    for shift_s in COMMAND_SHIFTS_S:
        recordings = [
            (segment, rotor_moments.wrench(_replay_motor_speeds(segment, robot, MOTOR_ORDER, shift_s))[:, 1:])
            for segment in segments
        ]
        for time_s in FILTER_TIMES_S:
            inputs, observed = _fit_inputs(recordings, inertia, damping, time_s)
            lateral = _bounded_gains(inputs[:, :2].reshape(-1, 2), observed[:, :2].ravel())
            yaw = _bounded_gains(inputs[:, 2], observed[:, 2])
            gains = np.stack((lateral, lateral, yaw))
            calibration = MotorLogCalibration(
                shift_s, time_s, tuple(gains[:, 0].tolist()), tuple(gains[:, 1].tolist()),
            )
            residual = np.sum(inputs * gains, axis=-1) - observed
            error = math.degrees(float(np.sqrt(np.mean(residual ** 2))))
            candidates.append((error, calibration))

    candidates.sort(key=lambda candidate: candidate[0])
    return candidates[0][1], [
        {**asdict(calibration), "calibration_rmse_deg": error} for error, calibration in candidates
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    fit = parser.add_mutually_exclusive_group(required=True)
    fit.add_argument("--training", type=Path, nargs="+", help="Fit the reconstruction from these flight CSVs")
    fit.add_argument("--calibration", type=Path, help="Use coefficients from an existing reconstruction report")
    parser.add_argument("--evaluation", type=Path, nargs="+", required=True, help="Evaluate on these separate flights")
    parser.add_argument("--reference-profile", type=Path, help="Also replay raw inputs on this reference profile")
    parser.add_argument("--collective-baseline", action="store_true", help="Evaluate a torque-free motor replay")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    profile = args.profile.read_bytes()
    robot = RobotSpec.model_validate_json(profile)
    validate_actuators(robot)
    seen = set()

    def load(files: list[Path]) -> tuple[list[FlightSegment], dict[str, str]]:
        segments, digests = [], {}
        for path in files:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if path.name in digests or digest in seen:
                parser.error(f"Flight {path} duplicates another input recording")
            seen.add(digest)
            digests[path.name] = digest
            segments.extend(read_segments(path))
        return segments, digests

    if args.training:
        training, training_digests = load(args.training)
        calibration, sweep = fit_motor_log(training, robot)
    else:
        saved = json.loads(args.calibration.read_text())
        calibration = MotorLogCalibration(**saved["calibration"])
        training_digests = saved.get("training_sha256", {})
        seen.update(training_digests.values())
        sweep = saved.get("development_sweep", [])
    segments, evaluation_digests = load(args.evaluation)
    env = lab_environment()
    modes = {
        "raw_motor_log": (robot, None),
        "calibrated_motor_log": (robot, calibration),
    }
    report = {
        "dataset": DATASET_URL,
        "profile": robot.id,
        "profile_sha256": hashlib.sha256(profile).hexdigest(),
        "training_sha256": training_digests,
        "evaluation_sha256": evaluation_digests,
        "calibration": asdict(calibration),
        "development_sweep": sweep,
    }
    if args.reference_profile:
        ref = args.reference_profile.read_bytes()
        reference = RobotSpec.model_validate_json(ref)
        validate_actuators(reference)
        modes["reference_raw_motor_log"] = (reference, None)
        report["reference_profile_sha256"] = hashlib.sha256(ref).hexdigest()
    if args.collective_baseline:
        modes["collective_only"] = (
            robot, MotorLogCalibration(LOG_DELAY_S, calibration.torque_time_s, (0, 0, 0), (0, 0, 0)),
        )

    results = {}
    for name, (model, reconstruction) in modes.items():
        results[name] = evaluate(segments, PhysicsEngine(model, env), MOTOR_ORDER, LOG_DELAY_S,
                                 motor_log_calibration=reconstruction)
        print(name, json.dumps(results[name]["horizons"]), flush=True)
    report["results"] = results
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
