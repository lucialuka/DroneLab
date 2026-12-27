"""Fit an effective brushed motor lag against the IMRCLab RPM deck measurements."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import UnivariateSpline
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation, Slerp

from backend.catalog.robot_catalog import get_robot_by_id
from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_crazyflie_high_rate import motor_state, rms
from backend.scripts.benchmark_nanobench import CATALOG_TO_LOG_ORDER
from backend.scripts.export_crazyflie_motor_capture import MOTORS, read_events


DATASET = "https://github.com/IMRCLab/crazyflie-data-collection/tree/4d777a5aef86ec45fb957f70dddb5b7fec2dfbe5/brushed_flights"
TRAINING = ("jana00", "jana02", "jana04", "jana06", "jana10")
TEST = ("jana01", "jana03", "jana05", "jana11")
DUTY_EXPONENT = 0.8742126
VOLTAGE_EXPONENT = 0.85
REFERENCE_VOLTAGE_V = 4.2
MASS_KG = 0.0347
GRAVITY = 9.81
REPLAY_DT = 0.005
REPLAY_HORIZONS_MS = (100, 250, 500)
PREFIX_WARMUP_S = 1.0
PREFIX_FIT_S = 1.0
MIN_AIRBORNE_RPM = 8000


@dataclass
class MotorCapture:
    t: np.ndarray
    speed_target: np.ndarray
    rpm: np.ndarray
    airborne: np.ndarray
    acceleration_z_mps2: np.ndarray
    mocap: dict
    command_airborne: np.ndarray | None = None
    voltage_v: np.ndarray | None = None

    @classmethod
    def load(cls, path: Path, firmware_dir: Path) -> MotorCapture:
        return cls.from_events(read_events(path, firmware_dir), path.name)

    @classmethod
    def from_events(cls, events: dict, name: str, *, measured_rpm_only: bool = False,
                    command_replay: bool = False) -> MotorCapture:
        event = events["fixedFrequency"]
        t = np.asarray(event["timestamp"], dtype=float) / 1000.0
        duty = np.column_stack([event[f"pwm.{motor}_pwm"] for motor in MOTORS]) / 65535.0
        rpm_keys = [f"rpm.{motor}" for motor in MOTORS]
        rpm = np.column_stack([event.get(key, np.zeros_like(t)) if command_replay else event[key] for key in rpm_keys])
        volts = np.asarray(event["pm.vbatMV"], dtype=float) / 1000.0
        height = np.asarray(event["stateEstimate.z"], dtype=float)
        acceleration_z = np.asarray(event["acc.z"], dtype=float) * GRAVITY
        if len(t) < 2 or np.any(np.diff(t) <= 0.0) or not np.isfinite(t).all():
            raise ValueError(f"{name} requires strictly increasing onboard timestamps")
        if not np.isfinite(np.column_stack((duty, rpm, volts, height, acceleration_z))).all():
            raise ValueError(f"{name} has nonfinite motor, voltage, altitude, or acceleration measurements")
        if np.any((duty < 0) | (duty > 1)) or np.any((volts < 0) | (rpm.min(axis=1) < 0)):
            raise ValueError(f"{name} has out-of-range motor or voltage measurements")
        command_airborne = (height > 0.16) & (duty.min(axis=1) > 0.1) & (volts > 3.0)
        airborne = command_airborne & (rpm.min(axis=1) > MIN_AIRBORNE_RPM)
        if command_replay:
            if not np.any(command_airborne):
                raise ValueError(f"{name} needs airborne PWM and voltage samples")
        elif not np.any(airborne) or (not measured_rpm_only and np.ptp(volts[airborne]) < 0.01):
            raise ValueError(f"{name} needs airborne motor and battery measurements")
        speed_target = (duty ** DUTY_EXPONENT
                        * np.minimum(1.0, volts[:, None] / REFERENCE_VOLTAGE_V) ** VOLTAGE_EXPONENT)
        return cls(t, speed_target, rpm, airborne, acceleration_z, events.get("estPose", {}), command_airborne, volts)

    def predicted_speed_fraction(self, tau_s: float) -> np.ndarray:
        return motor_state(self.t, self.speed_target, tau_s)[self.airborne]


def fit_gain(captures: dict[str, MotorCapture], tau_s: float) -> tuple[np.ndarray, float]:
    targets = np.concatenate([captures[name].predicted_speed_fraction(tau_s) for name in TRAINING])
    rpms = np.concatenate([captures[name].rpm[captures[name].airborne] for name in TRAINING])
    gain = np.sum(targets * rpms, axis=0) / np.sum(targets ** 2, axis=0)
    return gain, rms(targets * gain - rpms)


def rpm_metrics(error: np.ndarray) -> dict:
    collective = error.mean(axis=1, keepdims=True)
    return {"samples": len(error), "rpm_rmse": rms(error), "collective_rpm_rmse": rms(collective),
            "differential_rpm_rmse": rms(error - collective)}


def evaluation(captures: dict[str, MotorCapture], tau_s: float, gain: np.ndarray) -> dict:
    errors = {}
    for name in TEST:
        capture = captures[name]
        errors[name] = gain * capture.predicted_speed_fraction(tau_s) - capture.rpm[capture.airborne]
    return {"all": rpm_metrics(np.concatenate(list(errors.values()))),
            "per_flight": {name: rpm_metrics(error) for name, error in errors.items()}}


def fit_thrust(captures: dict[str, MotorCapture]) -> float:
    squared_speed = np.concatenate([np.sum((captures[name].rpm[captures[name].airborne] * np.pi / 30) ** 2, axis=1)
                                    for name in TRAINING])
    force = MASS_KG * np.concatenate([captures[name].acceleration_z_mps2[captures[name].airborne]
                                     for name in TRAINING])
    return float(np.dot(squared_speed, force) / np.dot(squared_speed, squared_speed))


def translation_errors(capture: MotorCapture, coeff: float, rpm: np.ndarray | None) -> dict[int, np.ndarray]:
    """Replay translation with recorded attitude and velocity initialized from offline mocap."""
    mocap = capture.mocap
    if not mocap:
        raise ValueError("Translational validation requires a motion-capture pose event")
    pose_t = mocap["timestamp"] / 1000.0
    t = np.arange(max(pose_t[0], capture.t[0]), min(pose_t[-1], capture.t[-1]), REPLAY_DT)
    position_splines = [UnivariateSpline(pose_t, mocap[f"locSrv.{axis}"], s=len(pose_t) * 0.0009 ** 2)
                        for axis in "xyz"]
    pos = np.column_stack([curve(t) for curve in position_splines])
    velocity = np.column_stack([curve.derivative()(t) for curve in position_splines])
    if rpm is None:
        acceleration = np.zeros_like(pos)
    else:
        quat = np.column_stack([mocap[f"locSrv.q{axis}"] for axis in "xyzw"])
        attitude = Slerp(pose_t, Rotation.from_quat(quat))(t)
        speed = np.column_stack([np.interp(t, capture.t, motor) for motor in rpm.T]) * np.pi / 30
        local = np.zeros_like(pos)
        local[:, 2] = coeff / MASS_KG * (speed ** 2).sum(axis=1)
        acceleration = attitude.apply(local) - [0.0, 0.0, GRAVITY]

    elapsed = t - t[0]
    dv = cumulative_trapezoid(acceleration, elapsed, axis=0, initial=0.0)
    impulse_position = cumulative_trapezoid(acceleration * elapsed[:, None], elapsed, axis=0, initial=0.0)
    motor_valid = np.interp(t, capture.t, capture.airborne) > 0.999
    errors = {}
    for horizon in REPLAY_HORIZONS_MS:
        steps = round(horizon / (1000 * REPLAY_DT))
        windows = np.lib.stride_tricks.sliding_window_view(motor_valid, steps + 1).all(axis=1)
        candidate = np.arange(0, len(windows), steps)
        start = candidate[windows[candidate]]
        end = start + steps
        delta_v = dv[end] - dv[start]
        displacement = steps * REPLAY_DT * velocity[start] + elapsed[end, None] * delta_v
        displacement -= impulse_position[end] - impulse_position[start]
        errors[horizon] = displacement - (pos[end] - pos[start])
    return errors


def position_metrics(error: np.ndarray) -> dict:
    return {"windows": len(error), "position_rmse_m": rms(np.linalg.norm(error, axis=1)),
            "altitude_rmse_m": rms(error[:, 2])}


def translation_report(captures: dict[str, MotorCapture], coeff: float, models: dict) -> dict:
    errors = {model: {} for model in ("constant_velocity", "measured_rpm", "nanobench_lag", "fitted_lag")}
    for name in TEST:
        capture = captures[name]
        errors["constant_velocity"][name] = translation_errors(capture, coeff, None)
        errors["measured_rpm"][name] = translation_errors(capture, coeff, capture.rpm)
        for tag in ("nanobench_lag", "fitted_lag"):
            model = models[tag]
            rpm = motor_state(capture.t, capture.speed_target, model["tau_s"]) * model["max_rpm_at_reference_voltage"]
            errors[tag][name] = translation_errors(capture, coeff, rpm)

    return {tag: {str(horizon): {"all": position_metrics(np.concatenate([flight[horizon] for flight in flights.values()])),
                                "per_flight": {name: position_metrics(flight[horizon]) for name, flight in flights.items()}}
                  for horizon in REPLAY_HORIZONS_MS} for tag, flights in errors.items()}


def prefix_gain(capture: MotorCapture, states: np.ndarray) -> tuple[dict, np.ndarray]:
    """Fit a rotor speed scale using only the first airborne calibration interval."""
    first_airborne = capture.t[capture.airborne][0]
    start = first_airborne + PREFIX_WARMUP_S
    stop = start + PREFIX_FIT_S
    prefix = capture.airborne & (capture.t >= start) & (capture.t < stop)
    if capture.t[-1] < stop or np.count_nonzero(prefix) < 2:
        raise ValueError("Prefix calibration requires airborne RPM data after the first second")
    states_in_prefix = states[prefix]
    gain = np.sum(states_in_prefix * capture.rpm[prefix], axis=0) / np.sum(states_in_prefix ** 2, axis=0)
    return {"used_samples": int(prefix.sum()), "max_rpm_at_reference_voltage": gain.tolist()}, (
        capture.airborne & (capture.t >= stop)
    )


def prefix_report(captures: dict[str, MotorCapture], coeff: float, model: dict) -> dict:
    errors = {tag: [] for tag in ("global_gain", "prefix_gain", "measured_rpm")}
    positions = {tag: [] for tag in errors}
    per_flight = {}
    for name in TEST:
        capture = captures[name]
        states = motor_state(capture.t, capture.speed_target, model["tau_s"])
        calibration, test_mask = prefix_gain(capture, states)
        later = replace(capture, airborne=test_mask)
        speeds = {"global_gain": states * model["max_rpm_at_reference_voltage"],
                  "prefix_gain": states * calibration["max_rpm_at_reference_voltage"],
                  "measured_rpm": capture.rpm}
        scores = {}
        for tag, rpm in speeds.items():
            error = rpm[test_mask] - capture.rpm[test_mask]
            position_error = translation_errors(later, coeff, rpm)[500]
            errors[tag].append(error)
            positions[tag].append(position_error)
            scores[tag] = {**rpm_metrics(error), **position_metrics(position_error)}
        per_flight[name] = {"calibration": calibration, "test": scores}
    return {"warmup_s": PREFIX_WARMUP_S, "calibration_s": PREFIX_FIT_S, "position_horizon_ms": 500,
            "all": {tag: {**rpm_metrics(np.concatenate(errors[tag])),
                          **position_metrics(np.concatenate(positions[tag]))} for tag in errors},
            "per_flight": per_flight}


def benchmark(data_dir: Path, firmware_dir: Path) -> dict:
    paths = {name: data_dir / name for name in (*TRAINING, *TEST)}
    captures = {name: MotorCapture.load(path, firmware_dir) for name, path in paths.items()}
    selected = minimize_scalar(lambda tau: fit_gain(captures, tau)[1], bounds=(0.001, 0.18),
                               method="bounded", options={"xatol": 0.0002})
    if not selected.success:
        raise ValueError("Motor lag search did not converge")

    models = {}
    for label, tau_s in (("instantaneous", 0.0), ("nanobench_lag", 0.012),
                         ("arpl_lag", 0.0733), ("fitted_lag", float(selected.x))):
        gain, training_rmse = fit_gain(captures, tau_s)
        models[label] = {"tau_s": tau_s, "max_rpm_at_reference_voltage": gain.tolist(),
                         "training_rmse_rpm": training_rmse, "test": evaluation(captures, tau_s, gain)}

    thrust_coeff = fit_thrust(captures)
    return {
        "dataset": DATASET,
        "mass_kg": MASS_KG,
        "training_flights": TRAINING,
        "test_flights": TEST,
        "duty_exponent": DUTY_EXPONENT,
        "voltage_exponent": VOLTAGE_EXPONENT,
        "reference_voltage_v": REFERENCE_VOLTAGE_V,
        "flight_logs": {name: {"sha256": sha256(paths[name].read_bytes()).hexdigest(),
                               "recorded_samples": len(capture.t),
                               "scored_samples": int(capture.airborne.sum()),
                               "median_rate_hz": float(1.0 / np.median(np.diff(capture.t)))}
                        for name, capture in captures.items()},
        "models": models,
        "thrust_coeff_n_per_omega_squared": thrust_coeff,
        "conditional_translation_replay": translation_report(captures, thrust_coeff, models),
        "prefix_calibration": prefix_report(captures, thrust_coeff, models["fitted_lag"]),
    }


def export_profile(report: dict) -> RobotSpec:
    stock = get_robot_by_id("crazyflie_21")
    if stock is None:
        raise ValueError("Crazyflie 2.1 is missing from the robot catalog")
    robot = stock.model_copy(deep=True)
    robot.id = "crazyflie_21_imrclab_propulsion"
    robot.name = "Crazyflie 2.1 (IMRCLab RPM Deck)"
    robot.size_label = "34.7 g RPM Deck"
    robot.description = "34.7 g brushed Crazyflie with propulsion calibrated against IMRCLab RPM deck telemetry."
    robot.mass_kg = MASS_KG
    robot.payload_kg = 0.0
    robot.derived_metrics = None
    model = report["models"]["fitted_lag"]
    gains = report.get("profile_calibration", model)["max_rpm_at_reference_voltage"]
    for motor, catalog_index in enumerate(CATALOG_TO_LOG_ORDER):
        actuator = robot.actuators[catalog_index]
        yaw_ratio = actuator.torque_coeff_kq / actuator.thrust_coeff_kt
        actuator.thrust_coeff_kt = report["thrust_coeff_n_per_omega_squared"]
        actuator.torque_coeff_kq = yaw_ratio * actuator.thrust_coeff_kt
        actuator.max_rpm = gains[motor]
        actuator.motor_time_constant_s = model["tau_s"]
        actuator.motor_tau_down_s = model["tau_s"]
        actuator.pwm_speed_exponent = DUTY_EXPONENT
        actuator.voltage_speed_exponent = VOLTAGE_EXPONENT
    return RobotSpec.model_validate(robot.model_dump())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="IMRCLab brushed_flights/data directory")
    parser.add_argument("--firmware-dir", type=Path, required=True, help="Trusted Bitcraze firmware checkout")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot-output", type=Path, help="Write an importable RobotSpec with the fitted propulsion")
    parser.add_argument("--calibration-capture", type=Path,
                        help="Use the airborne RPM prefix from this capture for the exported robot's rotor gains")
    args = parser.parse_args()
    if args.calibration_capture and not args.robot_output:
        parser.error("--calibration-capture requires --robot-output")
    try:
        result = benchmark(args.data_dir, args.firmware_dir)
        if args.calibration_capture:
            capture = MotorCapture.load(args.calibration_capture, args.firmware_dir)
            tau_s = result["models"]["fitted_lag"]["tau_s"]
            calibration, _ = prefix_gain(capture, motor_state(capture.t, capture.speed_target, tau_s))
            result["profile_calibration"] = {**calibration,
                                             "sha256": sha256(args.calibration_capture.read_bytes()).hexdigest()}
        robot = export_profile(result) if args.robot_output else None
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if robot is not None:
        args.robot_output.parent.mkdir(parents=True, exist_ok=True)
        args.robot_output.write_text(robot.model_dump_json(indent=2) + "\n")


if __name__ == "__main__":
    main()
