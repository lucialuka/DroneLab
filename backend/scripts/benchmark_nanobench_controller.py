"""Measure PWM agreement with recorded NanoBench feedback and controller references."""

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
from backend.scripts.benchmark_nanobench import DATASET_URL, DT, lab_environment
from backend.scripts.benchmark_nanobench_firmware import (
    FIRMWARE_COMMIT,
    MOTOR_NAMES,
    POSITION_STRIDE,
    PWM_MAX,
    STEP,
    FirmwarePID,
    flight,
    hover_thrust_index,
    interpolate_columns,
    tracking_window,
    unwrap_heading,
)
from backend.scripts.nanobench_altitude import fit_altitude_integrals


REFERENCE = Path(__file__).resolve().parents[2] / "docs/sim2real/nanobench.robotspec.json"
AUDIT_DURATION_S = 8.0
HISTORY_S = 2.0
REFERENCES = ("full_pid_vicon", "full_pid_onboard", "recorded_inner_references")
RESTORED_REFERENCE = "restored_altitude_integrals"


@dataclass
class ReplayErrors:
    pwm: np.ndarray
    thrust: np.ndarray


def feedback_columns(data: pd.DataFrame, *, onboard: bool) -> tuple[np.ndarray, np.ndarray]:
    if onboard:
        linear = data[[f"est_stateEstimate_{axis}" for axis in ("x", "y", "z", "vx", "vy", "vz")]].to_numpy()
        rate = data[[f"imu_gyro_{axis}" for axis in "xyz"]].to_numpy()
        quat = data[[f"att_stateEstimate_q{axis}" for axis in "xyzw"]].to_numpy()
    else:
        linear = data[["px", "py", "pz", "vx", "vy", "vz"]].to_numpy()
        rate = data[[f"w{axis}_vicon" for axis in "xyz"]].to_numpy()
        quat = data[["qx", "qy", "qz", "qw"]].to_numpy()
    return np.column_stack((linear, rate)), quat


def pwm_metrics(error: np.ndarray) -> dict[str, float | int]:
    collective = error.mean(axis=1)
    return {
        "samples": len(error),
        "pwm_rmse": float(np.sqrt(np.mean(error ** 2))),
        "collective_pwm_rmse": float(np.sqrt(np.mean(collective ** 2))),
        "differential_pwm_rmse": float(np.sqrt(np.mean((error - collective[:, None]) ** 2))),
        "collective_pwm_bias": float(collective.mean()),
    }


def replay_errors(
    firmware, robot: RobotSpec, data: pd.DataFrame, *, recover_altitude_state: bool = False,
) -> tuple[dict[str, ReplayErrors], float]:
    time = data["t"].to_numpy()
    pwm = data[[f"motor_motor_{motor}" for motor in MOTOR_NAMES]].to_numpy() / PWM_MAX
    target = data[[f"sp_ctrltarget_{axis}" for axis in "xyz"]].to_numpy()
    voltage = data["pwr_pm_vbat"].to_numpy()
    inner = data[["pid_controller_roll", "pid_controller_pitch", "pid_controller_yaw", "pid_controller_cmd_thrust"]].to_numpy()
    vicon, vicon_quat = feedback_columns(data, onboard=False)
    onboard, onboard_quat = feedback_columns(data, onboard=True)
    valid_pwm = (pwm.min(axis=1) > 0.15) & (pwm.max(axis=1) <= 1.0)
    airborne = (
        np.isfinite(np.column_stack((pwm, target, voltage, inner, vicon, vicon_quat, onboard, onboard_quat))).all(axis=1)
        & (vicon[:, 2] > 0.38) & (target[:, 2] > 0.38) & valid_pwm
        & (voltage > 2.0) & (np.linalg.norm(onboard_quat, axis=1) > 0.9)
        & np.isclose(np.linalg.norm(vicon_quat, axis=1), 1.0, rtol=0, atol=1e-3)
    )
    history, start, end = tracking_window(time, airborne, valid_pwm, AUDIT_DURATION_S)
    selected = slice(history, end + 1)
    timestamps = time[selected] - time[start]
    ticks = np.arange(-round(HISTORY_S / STEP), round(AUDIT_DURATION_S / STEP) + 1) * STEP
    ticks = np.clip(ticks, timestamps[0], timestamps[-1])
    commands = interpolate_columns(ticks, timestamps, np.column_stack((
        target[selected], voltage[selected], inner[selected, :2], unwrap_heading(inner[selected, 2]), inner[selected, 3],
    )))
    limit = np.searchsorted(time, time[start] + AUDIT_DURATION_S + 0.05 * DT, side="right")
    evaluation = slice(start, min(end + 1, limit))
    indices = np.rint((time[evaluation] - time[start] + HISTORY_S) / STEP).astype(int)
    errors = {}
    references = (*REFERENCES, RESTORED_REFERENCE) if recover_altitude_state else REFERENCES
    for name in references:
        feedback, quat = (vicon, vicon_quat) if name == "full_pid_vicon" else (onboard, onboard_quat)
        state = interpolate_columns(ticks, timestamps, feedback[selected])
        attitudes = Slerp(timestamps, Rotation.from_quat(quat[selected]))(ticks).as_quat()[:, [3, 0, 1, 2]]
        engine = PhysicsEngine(robot, lab_environment())
        engine.pos, engine.vel, engine.omega = state[0].reshape(3, 3)
        engine.quat = attitudes[0]
        restored = None
        if name == RESTORED_REFERENCE:
            prefix = slice(0, round(HISTORY_S / STEP) + 1, POSITION_STRIDE)
            restored = fit_altitude_integrals(
                commands[prefix, 2], state[prefix, 2], state[prefix, 5], commands[prefix, 7],
                hover_thrust_index(firmware),
            )
        controller = FirmwarePID(firmware, engine, float(commands[0, 3]), absolute_yaw=True)
        if restored is not None:
            controller.restore_altitude_integrals(restored)
        use_inner = name == "recorded_inner_references"
        if use_inner:
            controller.setpoint.mode.x = controller.setpoint.mode.y = controller.setpoint.mode.z = firmware.modeDisable
        predicted = []
        thrust = []
        for observed, attitude, command in zip(state, attitudes, commands):
            engine.pos, engine.vel, engine.omega = observed.reshape(3, 3)
            engine.quat = attitude
            if use_inner:
                controller.setpoint.attitude.roll, controller.setpoint.attitude.pitch = command[4:6].tolist()
                controller.setpoint.thrust = float(command[7])
            predicted.append(controller.step(engine, command[:3], float(command[6]), float(command[3])))
            thrust.append(controller.control.thrust)
        errors[name] = ReplayErrors(
            pwm=np.asarray(predicted)[indices] - pwm[evaluation],
            thrust=np.asarray(thrust)[indices] - inner[evaluation, 3],
        )
    return errors, float(time[start] - time[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flights", nargs="+", type=Path, help="Paths of the NanoBench PID trefoil CSVs")
    parser.add_argument("--robot", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-heading", action="store_true", help="Also run six-second closed-loop heading replays")
    parser.add_argument("--recover-altitude-state", action="store_true",
                        help="Audit a variant initialized from pre-handoff thrust and altitude telemetry")
    args = parser.parse_args()
    try:
        import cffirmware
    except ImportError as exc:
        parser.error(f"Build the pinned firmware's Python bindings and add its build to PYTHONPATH: {exc}")
    if args.recover_altitude_state and not hasattr(cffirmware, "positionControllerRestoreAltitudeIntegrals"):
        parser.error("Build the host firmware bindings with the NanoBench altitude-state patch")

    robot = RobotSpec.model_validate_json(args.robot.read_text())
    flights, digests = {}, {}
    all_errors: dict[str, list[ReplayErrors]] = {}
    for path in args.flights:
        contents = path.read_bytes()
        digest = hashlib.sha256(contents).hexdigest()
        if path.stem in flights or digest in digests.values():
            parser.error(f"Duplicate flight: {path.name}")
        digests[path.stem] = digest
        data = pd.read_csv(io.BytesIO(contents))
        errors, start = replay_errors(cffirmware, robot, data, recover_altitude_state=args.recover_altitude_state)
        for name, error in errors.items():
            all_errors.setdefault(name, []).append(error)
        result = {
            "flight_start_s": start,
            "pwm": {name: pwm_metrics(error.pwm) for name, error in errors.items()},
            "thrust_rmse_index": {name: float(np.sqrt(np.mean(error.thrust ** 2))) for name, error in errors.items()},
        }
        if args.compare_heading:
            result["heading_tracking"] = {
                name: flight(cffirmware, robot, data, HISTORY_S, 6.0, calibrate_thrust=True, absolute_yaw=absolute)
                for name, absolute in (("yaw_rate", False), ("absolute_heading", True))
            }
        flights[path.stem] = result
        print(path.stem, json.dumps(result["pwm"]), flush=True)

    report = {
        "dataset": DATASET_URL,
        "firmware_commit": FIRMWARE_COMMIT,
        "firmware_hover_thrust_index": hover_thrust_index(cffirmware),
        "controller_step_s": STEP,
        "controller_history_s": HISTORY_S,
        "pwm_audit_duration_s": AUDIT_DURATION_S,
        "flight_sha256": digests,
        "aggregate_pwm": {
            name: pwm_metrics(np.concatenate([error.pwm for error in collected]))
            for name, collected in all_errors.items()
        },
        "aggregate_thrust_rmse_index": {
            name: float(np.sqrt(np.mean(np.concatenate([error.thrust for error in collected]) ** 2)))
            for name, collected in all_errors.items()
        },
        "flights": flights,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
