"""Fit a shared propulsion gain from airborne NanoBench telemetry."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

from backend.physics.engine import PhysicsEngine
from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_nanobench import (
    DT,
    LOG_DELAY_S,
    SUBSTEPS,
    WIND,
    FlightSegment,
    _replay_motor_speeds,
    lab_environment,
)


WINDOW_S = 0.5


@dataclass
class VerticalAcceleration:
    propulsive: np.ndarray
    external: np.ndarray
    observed: np.ndarray

    def rmse(self, gain: float) -> float:
        error = gain * self.propulsive + self.external - self.observed
        return float(np.sqrt(np.mean(error ** 2)))


def validate_actuators(robot: RobotSpec) -> None:
    if tuple(act.id for act in robot.actuators) != ("m1", "m2", "m3", "m4") or any(
        act.type != "rotor" or act.pwm_speed_exponent is None for act in robot.actuators
    ):
        raise ValueError("The NanoBench thrust fit requires calibrated rotors in firmware motor order")


def measure_vertical_acceleration(
    data: pd.DataFrame, reference: RobotSpec, start_s: float, duration_s: float,
) -> VerticalAcceleration:
    """Compare 500 ms velocity changes using the recorded orientation and motor commands."""
    if not np.isfinite([start_s, duration_s]).all() or start_s < 0 or duration_s < WINDOW_S:
        raise ValueError("Thrust measurement requires an airborne interval of at least 0.5 s")
    validate_actuators(reference)
    time = data["t"].to_numpy()
    if not len(time) or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("Flight timestamps must be finite and strictly increasing")
    time = time - time[0]
    count = int(np.floor((duration_s + 1e-8) / WINDOW_S))
    boundaries = start_s + np.arange(count + 1) * WINDOW_S
    if boundaries[-1] > time[-1] + 0.5 * DT:
        raise ValueError("The log ends before the requested thrust interval")
    lo = max(0, np.searchsorted(time, boundaries[0], side="right") - 1)
    hi = min(len(time), np.searchsorted(time, boundaries[-1], side="left") + 1)
    time, data = time[lo:hi], data.iloc[lo:hi]
    if len(time) < 2 or np.any(np.diff(time) > 2 * DT + 5e-5):
        raise ValueError("The thrust interval requires telemetry at 100 Hz with at most one skipped sample per gap")

    pos = data[["px", "py", "pz"]].to_numpy()
    vel = data[["vx", "vy", "vz"]].to_numpy()
    quat = data[["qw", "qx", "qy", "qz"]].to_numpy()
    rate = data[["wx_vicon", "wy_vicon", "wz_vicon"]].to_numpy()
    gyro = data[["imu_gyro_x", "imu_gyro_y", "imu_gyro_z"]].to_numpy()
    pwm = data[["motor_motor_m1", "motor_motor_m2", "motor_motor_m3", "motor_motor_m4"]].to_numpy() / 65535.0
    volts = data["pwr_pm_vbat"].to_numpy()
    if (
        not np.isfinite(np.column_stack((pos, vel, quat, rate, pwm, volts))).all()
        or np.any(pos[:, 2] <= 0.38) or np.any(pwm <= 0.15) or np.any(pwm > 1.0)
        or np.any(volts <= 2.0) or not np.allclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-3)
    ):
        raise ValueError("The thrust interval requires valid airborne state, applied PWM, and terminal voltage")
    segment = FlightSegment("thrust_calibration", time, pos, vel, quat, rate, gyro, pwm, volts)

    dt = DT / SUBSTEPS
    steps_per_window = round(WINDOW_S / dt)
    ticks = start_s + (np.arange(count * steps_per_window) + 0.5) * dt
    speeds = _replay_motor_speeds(segment, reference, (0, 1, 2, 3), LOG_DELAY_S, ticks=ticks)
    rotation = Slerp(time, Rotation.from_quat(quat[:, [1, 2, 3, 0]]))
    orientations = rotation(np.minimum(ticks, time[-1])).as_quat()[:, [3, 0, 1, 2]]
    p, v, w = (
        np.column_stack([np.interp(ticks, time, column) for column in values.T])
        for values in (pos, vel, rate)
    )
    engine = PhysicsEngine(reference, lab_environment())
    stopped = np.zeros(len(reference.actuators))
    accelerations = np.empty((len(ticks), 2))
    for i, (p_i, v_i, q_i, w_i, speeds_i) in enumerate(zip(p, v, orientations, w, speeds)):
        external = engine._compute_forces_and_torques(p_i, v_i, q_i, w_i, stopped, WIND)[0][2]
        total = engine._compute_forces_and_torques(p_i, v_i, q_i, w_i, speeds_i, WIND)[0][2]
        accelerations[i] = ((total - external) / engine.total_mass, external / engine.total_mass)
    propulsive, external = accelerations.reshape(count, steps_per_window, 2).mean(axis=1).T
    observed = np.diff(np.interp(boundaries, time, vel[:, 2])) / WINDOW_S
    return VerticalAcceleration(propulsive, external, observed)


def fit_thrust_gain(evidence: VerticalAcceleration) -> float:
    """Fit one gain shared by all four motors."""
    lift = evidence.propulsive
    denominator = float(np.dot(lift, lift))
    if denominator <= 0:
        raise ValueError("The calibration interval contains no measurable propulsion")
    gain = float(np.dot(lift, evidence.observed - evidence.external) / denominator)
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("The interval did not identify a positive thrust gain")
    return gain


def scale_propulsion(reference: RobotSpec, gain: float) -> RobotSpec:
    actuators = [
        act.model_copy(update={
            "thrust_coeff_kt": gain * act.thrust_coeff_kt,
            "torque_coeff_kq": gain * act.torque_coeff_kq,
        })
        for act in reference.actuators
    ]
    return reference.model_copy(update={"actuators": actuators, "derived_metrics": None})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flight", type=Path, help="NanoBench CSV with synchronized state and applied PWM")
    parser.add_argument("reference", type=Path, help="Calibrated NanoBench RobotSpec JSON")
    parser.add_argument("--end-s", type=float, required=True, help="Calibration end relative to the first log row")
    parser.add_argument("--duration", type=float, default=2.0, help="Seconds of telemetry before --end-s")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration < WINDOW_S:
        parser.error("--duration must contain at least one 0.5 s window")

    contents = args.flight.read_bytes()
    data = pd.read_csv(io.BytesIO(contents))
    reference = RobotSpec.model_validate_json(args.reference.read_text())
    duration_s = np.floor(args.duration / WINDOW_S) * WINDOW_S
    start_s = args.end_s - duration_s
    evidence = measure_vertical_acceleration(data, reference, start_s, duration_s)
    gain = fit_thrust_gain(evidence)
    robot = scale_propulsion(reference, gain).model_copy(update={
        "id": f"{reference.id}_thrust",
        "name": f"{reference.name} · Thrust Calibrated",
        "description": "NanoBench profile with propulsion gain fitted to measured airborne state, PWM, and voltage.",
    })
    results = {
        "flight": args.flight.name,
        "sha256": hashlib.sha256(contents).hexdigest(),
        "reference_id": reference.id,
        "calibrated_id": robot.id,
        "start_s": start_s,
        "duration_s": len(evidence.observed) * WINDOW_S,
        "windows": len(evidence.observed),
        "thrust_gain": gain,
        "baseline_vertical_acceleration_rmse_mps2": evidence.rmse(1.0),
        "calibrated_vertical_acceleration_rmse_mps2": evidence.rmse(gain),
    }
    args.output_dir.mkdir(exist_ok=True, parents=True)
    (args.output_dir / "robot.json").write_text(robot.model_dump_json(indent=2) + "\n")
    (args.output_dir / "report.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
