"""Test Bitcraze's compiled Crazyflie PID against DroneLab's NanoBench dynamics."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

from backend.physics.engine import PhysicsEngine
from backend.physics.propulsion import motor_target_speed
from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_nanobench import DATASET_URL, DT, WIND, lab_environment
from backend.scripts.calibrate_nanobench_thrust import (
    fit_thrust_gain,
    measure_vertical_acceleration,
    scale_propulsion,
    validate_actuators,
)
from backend.scripts.nanobench_altitude import POSITION_STEP_S, AltitudeIntegrals, fit_altitude_integrals
from backend.scripts.nanobench_battery import BatteryFit, BatteryForecast, BrushedMotorLoad, anchor_rows


FIRMWARE_COMMIT = "252b41341a078c29662ff7bd580985befce42a6c"
FLIGHTS = ("B9_trefoil_slow_rep3", "B9_trefoil_medium_rep4", "B9_trefoil_fast_rep2")
STEP = 0.002
PWM_MAX = 65535
VOLTAGE_FILTER_GAIN = 1.0 - 0.99 ** 2  # Two 1 kHz filter updates per step.
THRUST_MAX_N = 0.12
THRUST_MIN_N = 0.012817578393224994
# Default 2.1+ thrust-compensation curve in platform_defaults_cf2.h.
THRUST_CURVE = (-0.02476537915958403, 0.06523793527519485, -0.026792504967750107, 0.006776789303971145)
VOLTAGE_TABLE = np.linspace(0.0, 5.0, 10001)
THRUST_TABLE = np.polynomial.polynomial.polyval(VOLTAGE_TABLE, THRUST_CURVE)
MOTOR_NAMES = ("m1", "m2", "m3", "m4")
POSITION_STRIDE = round(POSITION_STEP_S / STEP)


@dataclass
class Simulation:
    position: np.ndarray
    attitude: np.ndarray
    duty: np.ndarray
    voltage: np.ndarray
    failure: dict | None


class FirmwarePID:
    def __init__(self, firmware, engine: PhysicsEngine, initial_voltage: float, *, absolute_yaw: bool = False) -> None:
        self.firmware = firmware
        self.control = firmware.control_t()
        self.sensors = firmware.sensorData_t()
        self.setpoint = firmware.setpoint_t()
        self.state = firmware.state_t()
        self.uncapped = firmware.motors_thrust_uncapped_t()
        self.pwm = firmware.motors_thrust_pwm_t()
        self.filtered_voltage = initial_voltage
        self.tick = 0

        firmware.controllerPidInit()
        self.update_state(engine)
        # A stopped command resets controller state before entering position mode.
        firmware.controllerPid(self.control, self.setpoint, self.sensors, self.state, 0)
        self.setpoint.mode.x = self.setpoint.mode.y = self.setpoint.mode.z = firmware.modeAbs
        self.setpoint.mode.yaw = firmware.modeAbs if absolute_yaw else firmware.modeVelocity

    def restore_altitude_integrals(self, integrals: AltitudeIntegrals) -> None:
        restore = getattr(self.firmware, "positionControllerRestoreAltitudeIntegrals", None)
        if restore is None:
            raise ValueError("Build the host firmware bindings with the NanoBench altitude-state patch")
        restore(integrals.position_integral_m_s, integrals.velocity_integral_m)

    def update_state(self, engine: PhysicsEngine) -> None:
        self.state.position.x, self.state.position.y, self.state.position.z = engine.pos.tolist()
        self.state.velocity.x, self.state.velocity.y, self.state.velocity.z = engine.vel.tolist()
        qw, qx, qy, qz = engine.quat.tolist()
        roll, pitch, yaw = Rotation.from_quat([qx, qy, qz, qw]).as_euler("xyz", degrees=True).tolist()
        self.state.attitude.roll, self.state.attitude.pitch, self.state.attitude.yaw = roll, -pitch, yaw
        self.state.attitudeQuaternion.x, self.state.attitudeQuaternion.y = qx, qy
        self.state.attitudeQuaternion.z, self.state.attitudeQuaternion.w = qz, qw
        self.sensors.gyro.x, self.sensors.gyro.y, self.sensors.gyro.z = np.degrees(engine.omega).tolist()

    def step(self, engine: PhysicsEngine, target: np.ndarray, yaw_reference: float, voltage: float) -> np.ndarray:
        self.update_state(engine)
        self.setpoint.position.x, self.setpoint.position.y, self.setpoint.position.z = target.tolist()
        firmware = self.firmware
        if self.setpoint.mode.yaw == firmware.modeAbs:
            self.setpoint.attitude.yaw = yaw_reference
        else:
            self.setpoint.attitudeRate.yaw = yaw_reference
        firmware.controllerPid(self.control, self.setpoint, self.sensors, self.state, 2 * self.tick)
        self.tick += 1
        firmware.powerDistribution(self.control, self.uncapped)

        self.filtered_voltage += VOLTAGE_FILTER_GAIN * (voltage - self.filtered_voltage)
        motors = self.uncapped.motors
        thrust = np.array([getattr(motors, motor) for motor in MOTOR_NAMES]) * (THRUST_MAX_N / PWM_MAX)
        compensated = PWM_MAX * np.interp(thrust, THRUST_TABLE, VOLTAGE_TABLE) / self.filtered_voltage
        compensated[thrust < THRUST_MIN_N] = 0.0
        for motor, duty in zip(MOTOR_NAMES, compensated):
            setattr(motors, motor, int(duty))
        firmware.powerDistributionCap(self.uncapped, self.pwm)
        return np.array([getattr(self.pwm.motors, motor) for motor in MOTOR_NAMES]) / PWM_MAX


def simulate(controller: FirmwarePID, engine: PhysicsEngine,
             targets: np.ndarray, yaw_references: np.ndarray, supply: np.ndarray | BatteryForecast) -> Simulation:
    model = engine.robot
    decay_up = np.exp(-STEP / np.array([a.motor_time_constant_s for a in model.actuators]))
    decay_down = np.exp(-STEP / np.array([a.motor_tau_down_s or 1.45 * a.motor_time_constant_s for a in model.actuators]))
    position, attitude, duty = [engine.pos.copy()], [engine.quat.copy()], []
    forecast = supply if isinstance(supply, BatteryForecast) else None
    voltage = [forecast.voltage_v if forecast is not None else float(supply[0])]
    failure = None
    for i in range(len(targets) - 1):
        volts = voltage[-1]
        pwm = controller.step(engine, targets[i], float(yaw_references[i]), volts)
        speed = np.array([
            motor_target_speed(act, float(command), volts,
                               model.battery.nominal_voltage_v, model.battery.max_voltage_v, raw_pwm=True)
            for act, command in zip(model.actuators, pwm)
        ])
        decay = np.where(speed >= engine.motor_omegas, decay_up, decay_down)
        engine.motor_omegas[:] = speed + decay * (engine.motor_omegas - speed)
        engine._integrate_rigid_body(STEP, WIND)
        duty.append(pwm)
        if engine.crashed or engine.pos[2] <= engine.body_half_height:
            failure = {
                "time_s": (i + 1) * STEP,
                "reason": engine.crash_reason if engine.crashed else "reached_floor",
                "position_m": engine.pos.tolist(),
                "target_m": targets[i].tolist(),
                "voltage_v": volts,
            }
            break
        position.append(engine.pos.copy())
        attitude.append(engine.quat.copy())
        voltage.append(forecast.advance(pwm, STEP) if forecast is not None else float(supply[i + 1]))
    return Simulation(np.array(position), np.array(attitude), np.array(duty), np.array(voltage), failure)


def position_rmse(predicted: np.ndarray, observed: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((predicted - observed) ** 2, axis=1))))


def angle_error_deg(predicted: np.ndarray, observed: np.ndarray) -> np.ndarray:
    dot = np.abs(np.sum(predicted * observed, axis=1))
    return np.degrees(2 * np.arccos(np.clip(dot, 0, 1)))


def hover_thrust_index(firmware) -> float:
    """Read the compiled position controller's collective feed-forward term."""
    firmware.controllerPidInit()
    control, setpoint = firmware.control_t(), firmware.setpoint_t()
    sensors, state = firmware.sensorData_t(), firmware.state_t()
    firmware.controllerPid(control, setpoint, sensors, state, 0)
    setpoint.mode.x = setpoint.mode.y = setpoint.mode.z = firmware.modeAbs
    firmware.controllerPid(control, setpoint, sensors, state, 0)
    return float(control.thrust)


def hover(firmware, model: RobotSpec, voltage: float) -> dict:
    engine = PhysicsEngine(model, lab_environment())
    target = engine.pos.copy()
    engine.quat = Rotation.from_euler("xyz", [8, -6, 20], degrees=True).as_quat()[[3, 0, 1, 2]]
    engine.motor_omegas[:] = math.sqrt(engine.total_mass * engine.env.physics.gravity_mps2
                                       / sum(act.thrust_coeff_kt for act in model.actuators))
    samples = round(6 / STEP) + 1
    controller = FirmwarePID(firmware, engine, voltage)
    result = simulate(controller, engine, np.tile(target, (samples, 1)), np.zeros(samples), np.full(samples, voltage))
    return {
        "failure": result.failure,
        "final_position_error_m": float(np.linalg.norm(result.position[-1] - target)),
        "maximum_position_error_m": float(np.linalg.norm(result.position - target, axis=1).max()),
        "final_tilt_deg": float(np.degrees(2 * np.arcsin(np.linalg.norm(result.attitude[-1, 1:3])))),
        "saturated_sample_fraction": float((np.max(result.duty, axis=1) == 1.0).mean()),
    }


def interpolate_columns(ticks: np.ndarray, time: np.ndarray, signal: np.ndarray) -> np.ndarray:
    return np.column_stack([np.interp(ticks, time, values) for values in signal.T])


def unwrap_heading(heading: np.ndarray) -> np.ndarray:
    return np.degrees(np.unwrap(np.radians(heading)))


def tracking_window(
    time: np.ndarray, airborne: np.ndarray, valid_initial_pwm: np.ndarray, duration_s: float,
) -> tuple[int, int, int]:
    """Return the history start, handoff, and inclusive final log row."""
    if not np.isfinite(time).all() or np.any(np.diff(time) <= 0.0):
        raise ValueError("Flight timestamps must be finite and strictly increasing")
    indices = np.flatnonzero(airborne)
    time_steps = np.diff(time[indices])
    regular = np.isclose(time_steps, DT, rtol=0, atol=5e-5)
    dropped_frame = np.isclose(time_steps, 2 * DT, rtol=0, atol=5e-5)
    missing_count = np.r_[0, np.cumsum(np.isclose(np.diff(time), 2 * DT, rtol=0, atol=5e-5))]
    for accepted, gap_limit in ((regular, 0), (regular | dropped_frame, 1)):
        breaks = (np.diff(indices) != 1) | ~accepted
        spans = np.split(indices, np.flatnonzero(breaks) + 1)
        for span in sorted(spans, key=len, reverse=True):
            if not len(span):
                continue
            starts = span[
                (time[span] - time[span[0]] >= 2.0 - 0.5 * DT)
                & (time[span[-1]] - time[span] >= duration_s)
                & valid_initial_pwm[span]
            ]
            history = np.maximum(span[0], np.searchsorted(time, time[starts] - 2.0, side="right") - 1)
            stops = np.searchsorted(time, time[starts] + duration_s)
            usable = np.flatnonzero(missing_count[stops] - missing_count[history] <= gap_limit)
            if len(usable):
                i = usable[0]
                return int(history[i]), int(starts[i]), int(stops[i])
    raise ValueError(f"Flight requires {2.0 + duration_s:g} airborne seconds and valid initial PWM")


def flight(
    firmware, model: RobotSpec, data: pd.DataFrame, warmup: float, duration_s: float,
    *, calibrate_thrust: bool = False, absolute_yaw: bool = False,
    voltage_source: str | BatteryFit = "recorded",
    recover_altitude_state: bool = False,
) -> dict:
    t = data["t"].to_numpy()
    pwm = data[[f"motor_motor_{motor}" for motor in MOTOR_NAMES]].to_numpy() / PWM_MAX
    position = data[["px", "py", "pz"]].to_numpy()
    desired = data[[f"sp_ctrltarget_{axis}" for axis in "xyz"]].to_numpy()
    attitude = data[["qw", "qx", "qy", "qz"]].to_numpy()
    velocity = data[["vx", "vy", "vz"]].to_numpy()
    rate = data[[f"w{axis}_vicon" for axis in "xyz"]].to_numpy()
    voltage = data["pwr_pm_vbat"].to_numpy()
    yaw = data["pid_controller_yaw" if absolute_yaw else "sp_ctrltarget_yaw"].to_numpy()
    valid = (
        np.isfinite(np.column_stack((t, pwm, position, desired, attitude, velocity, rate, voltage, yaw))).all(axis=1)
        & np.isclose(np.linalg.norm(attitude, axis=1), 1.0, rtol=0, atol=1e-3)
        & (position[:, 2] > 0.38) & (desired[:, 2] > 0.38)
        & (pwm.min(axis=1) > 0.15) & (voltage > 2.0)
    )
    history_start, start, end = tracking_window(t, valid, pwm.max(axis=1) <= 1.0, duration_s)
    selection = slice(start, end + 1)
    timestamps = t[selection] - t[start]
    seconds = np.arange(round(duration_s / STEP) + 1) * STEP
    desired_sim = interpolate_columns(seconds, timestamps, desired[selection])
    history = slice(history_start, start + 1)
    prefix_time, prefix_voltage = t[history], voltage[history]
    if isinstance(voltage_source, BatteryFit):
        supply = BatteryForecast(BrushedMotorLoad(model), voltage_source, prefix_time, pwm[history], prefix_voltage)
    elif voltage_source == "constant":
        supply = np.full(len(seconds), prefix_voltage[anchor_rows(prefix_time)].mean())
    elif voltage_source == "recorded":
        supply = np.interp(seconds, timestamps, voltage[selection])
    else:
        raise ValueError(f"Unknown voltage source {voltage_source}")
    yaw_log = unwrap_heading(yaw[history_start:end + 1]) if absolute_yaw else yaw[history_start:end + 1]
    yaw_sim = np.interp(seconds, timestamps, yaw_log[start - history_start:])

    calibration = {}
    if calibrate_thrust:
        prefix = data.iloc[history]
        prefix_start = max(0.0, float(t[start] - t[history_start]) - 2.0)
        evidence = measure_vertical_acceleration(prefix, model, prefix_start, 2.0)
        gain = fit_thrust_gain(evidence)
        calibration = {
            "thrust_gain": gain,
            "calibration_start_s": float(t[history_start] - t[0]) + prefix_start,
            "calibration_windows": len(evidence.observed),
            "calibration_baseline_vertical_rmse_mps2": evidence.rmse(1.0),
            "calibration_fitted_vertical_rmse_mps2": evidence.rmse(gain),
        }
        model = scale_propulsion(model, gain)
    engine = PhysicsEngine(model, lab_environment())
    warm_samples = round(warmup / STEP)
    if recover_altitude_state and not warm_samples:
        raise ValueError("Altitude recovery requires pre-handoff controller warmup")
    if warm_samples:
        past = slice(history_start, start + 1)
        past_t = t[past] - t[start]
        warm_t = np.maximum(np.arange(-warm_samples, 0) * STEP, past_t[0])
        measured = interpolate_columns(
            warm_t, past_t, np.column_stack((position[past], velocity[past], rate[past], desired[past],
                                            yaw_log[:start - history_start + 1], voltage[past])),
        )
        integrals = None
        if recover_altitude_state:
            z_feedback = data[["est_stateEstimate_z", "est_stateEstimate_vz", "pid_controller_cmd_thrust"]].iloc[past]
            z_observations = np.column_stack((desired[past, 2], z_feedback.to_numpy()))
            position_ticks = np.r_[warm_t, 0.0][::POSITION_STRIDE]
            z_samples = interpolate_columns(position_ticks, past_t, z_observations)
            integrals = fit_altitude_integrals(*z_samples.T, hover_thrust=hover_thrust_index(firmware))
            measured[:, [2, 5]] = interpolate_columns(warm_t, past_t, z_observations[:, 1:3])
            calibration["altitude_integrals"] = asdict(integrals)
        warm_quat = Slerp(past_t, Rotation.from_quat(attitude[past][:, [1, 2, 3, 0]]))
        orientations = warm_quat(warm_t).as_quat()[:, [3, 0, 1, 2]]
        engine.pos, engine.vel, engine.omega = measured[0, :9].reshape(3, 3)
        engine.quat = orientations[0]
        controller = FirmwarePID(firmware, engine, float(measured[0, 13]), absolute_yaw=absolute_yaw)
        if integrals is not None:
            controller.restore_altitude_integrals(integrals)
        for state, quat in zip(measured, orientations):
            engine.pos, engine.vel, engine.omega = state[:9].reshape(3, 3)
            engine.quat = quat
            controller.step(engine, state[9:12], float(state[12]), float(state[13]))
    engine.pos = position[start].copy()
    engine.vel = velocity[start].copy()
    engine.quat = attitude[start] / np.linalg.norm(attitude[start])
    engine.omega = rate[start].copy()
    if not warm_samples:
        controller = FirmwarePID(firmware, engine, float(voltage[start]), absolute_yaw=absolute_yaw)
    handoff_thrust = float(controller.control.thrust)
    engine.motor_omegas[:] = [
        motor_target_speed(act, float(command), float(voltage[start]),
                           model.battery.nominal_voltage_v, model.battery.max_voltage_v, raw_pwm=True)
        for act, command in zip(model.actuators, pwm[start])
    ]
    outcome = simulate(controller, engine, desired_sim, yaw_sim, supply)
    sample_ticks = np.rint(timestamps / STEP).astype(int)
    retained = sample_ticks < len(outcome.position)
    sim_pos = outcome.position[sample_ticks[retained]]
    sim_att = outcome.attitude[sample_ticks[retained]]
    observed_attitude = attitude[selection] / np.linalg.norm(attitude[selection], axis=1, keepdims=True)
    supply_range = outcome.voltage if isinstance(supply, BatteryForecast) else supply
    return {
        **calibration,
        "flight_start_s": float(t[start] - t[0]),
        "duration_s": duration_s,
        "pid_handoff_thrust": handoff_thrust,
        "failure": outcome.failure,
        "compared_samples": int(retained.sum()),
        "voltage_range_v": [float(supply_range.min()), float(supply_range.max())],
        "voltage_gap_rmse_v": float(np.sqrt(np.mean(
            (outcome.voltage[sample_ticks[retained]] - voltage[selection][retained]) ** 2
        ))),
        "observed_tracking_rmse_m": position_rmse(position[selection][retained], desired[selection][retained]),
        "simulated_tracking_rmse_m": position_rmse(sim_pos, desired[selection][retained]),
        "position_gap_rmse_m": position_rmse(sim_pos, position[selection][retained]),
        "position_gap_rmse_by_axis_m": np.sqrt(np.mean((sim_pos - position[selection][retained]) ** 2, axis=0)).tolist(),
        "attitude_gap_rmse_deg": float(np.sqrt(np.mean(angle_error_deg(sim_att, observed_attitude[retained]) ** 2))),
        "saturated_sample_fraction": float((np.max(outcome.duty, axis=1) == 1.0).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid_flights", type=Path, help="NanoBench benchmarks/task3_stateEst/pid_trefoil directory")
    parser.add_argument("profiles", type=Path, nargs="+", help="Reference and refined NanoBench RobotSpec files")
    parser.add_argument("--flights", nargs="+", default=FLIGHTS, help="Flight CSV names without the extension")
    parser.add_argument("--warmup", type=float, default=2.0, help="Seconds of measured feedback before handoff (0 to 2)")
    parser.add_argument("--duration", type=float, default=12.0, help="Tracking seconds after handoff")
    parser.add_argument("--calibrate-thrust", action="store_true", help="Fit each flight's thrust gain before handoff")
    parser.add_argument("--absolute-yaw", action="store_true", help="Replay the logged PID heading reference in degrees")
    parser.add_argument("--battery-forecast", type=Path,
                        help="Battery benchmark report with fitted coefficients for causal voltage prediction")
    parser.add_argument("--recover-altitude-state", action="store_true",
                        help="Restore the native altitude PI integrals from pre-handoff telemetry")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 <= args.warmup <= 2.0:
        parser.error("--warmup must be between 0 and 2 seconds")
    if args.recover_altitude_state and not round(args.warmup / STEP):
        parser.error("--recover-altitude-state requires a positive controller warmup")
    if not math.isfinite(args.duration) or args.duration < DT:
        parser.error("--duration must be at least one 100 Hz log interval")
    duration_s = round(args.duration / DT) * DT
    try:
        import cffirmware
    except ImportError as exc:
        parser.error(f"Build the pinned firmware's Python bindings and put its build directory on PYTHONPATH: {exc}")
    if not np.isclose(cffirmware.powerDistributionGetMaxThrust(), 4 * THRUST_MAX_N):
        parser.error("Build the bindings with the default CF2.1+ thrust compensation configuration")
    if args.recover_altitude_state and not hasattr(cffirmware, "positionControllerRestoreAltitudeIntegrals"):
        parser.error("Build the host firmware bindings with the NanoBench altitude-state patch")
    voltage_source: str | BatteryFit = "recorded"
    if args.battery_forecast:
        try:
            voltage_source = BatteryFit(**json.loads(args.battery_forecast.read_text())["coefficients"])
        except (OSError, TypeError, ValueError, KeyError) as exc:
            parser.error(f"Unable to load battery fit from {args.battery_forecast} ({exc})")

    data, digests, files_by_digest = {}, {}, {}
    for name in args.flights:
        contents = (args.pid_flights / f"{name}.csv").read_bytes()
        digest = hashlib.sha256(contents).hexdigest()
        if digest in files_by_digest:
            parser.error(f"{name}.csv duplicates {files_by_digest[digest]}.csv")
        files_by_digest[digest] = name
        digests[name] = digest
        data[name] = pd.read_csv(io.BytesIO(contents))
    results = {}
    for profile in args.profiles:
        model = RobotSpec.model_validate_json(profile.read_text())
        try:
            validate_actuators(model)
        except ValueError as exc:
            parser.error(f"{profile}: {exc}")
        hover_results, flight_results = {}, {}
        for voltage in (3.7, 3.2):
            hover_results[str(voltage)] = hover(cffirmware, model, voltage)
            print(model.id, f"hover at {voltage} V", json.dumps(hover_results[str(voltage)]), flush=True)
        for name, trace in data.items():
            flight_results[name] = flight(
                cffirmware, model, trace, args.warmup, duration_s, calibrate_thrust=args.calibrate_thrust,
                absolute_yaw=args.absolute_yaw, voltage_source=voltage_source,
                recover_altitude_state=args.recover_altitude_state,
            )
            print(model.id, name, json.dumps(flight_results[name]), flush=True)
        results[model.id] = {"hover": hover_results, "flights": flight_results}
    report = {
        "firmware_commit": FIRMWARE_COMMIT, "dataset": DATASET_URL,
        "firmware_hover_thrust_index": hover_thrust_index(cffirmware),
        "plant_step_s": STEP, "controller_warmup_s": round(args.warmup / STEP) * STEP,
        "per_flight_thrust_calibration": args.calibrate_thrust,
        "yaw_reference": "logged_pid_heading_deg" if args.absolute_yaw else "logged_target_yaw_rate_degps",
        "voltage_source": "motor_load_forecast" if isinstance(voltage_source, BatteryFit) else "recorded",
        "recover_altitude_state": args.recover_altitude_state,
        "flight_sha256": digests,
        "results": results,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
