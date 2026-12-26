"""Test Bitcraze's compiled Crazyflie PID against DroneLab's NanoBench dynamics."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

from backend.physics.engine import PhysicsEngine
from backend.physics.propulsion import motor_target_speed
from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_nanobench import DATASET_URL, DT, WIND, lab_environment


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


@dataclass
class Simulation:
    position: np.ndarray
    attitude: np.ndarray
    duty: np.ndarray
    failure: dict | None


class FirmwarePID:
    def __init__(self, firmware, engine: PhysicsEngine, initial_voltage: float) -> None:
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
        self.setpoint.mode.yaw = firmware.modeVelocity

    def update_state(self, engine: PhysicsEngine) -> None:
        self.state.position.x, self.state.position.y, self.state.position.z = engine.pos.tolist()
        self.state.velocity.x, self.state.velocity.y, self.state.velocity.z = engine.vel.tolist()
        qw, qx, qy, qz = engine.quat.tolist()
        roll, pitch, yaw = Rotation.from_quat([qx, qy, qz, qw]).as_euler("xyz", degrees=True).tolist()
        self.state.attitude.roll, self.state.attitude.pitch, self.state.attitude.yaw = roll, -pitch, yaw
        self.state.attitudeQuaternion.x, self.state.attitudeQuaternion.y = qx, qy
        self.state.attitudeQuaternion.z, self.state.attitudeQuaternion.w = qz, qw
        self.sensors.gyro.x, self.sensors.gyro.y, self.sensors.gyro.z = np.degrees(engine.omega).tolist()

    def step(self, engine: PhysicsEngine, target: np.ndarray, yaw_rate: float, voltage: float) -> np.ndarray:
        self.update_state(engine)
        self.setpoint.position.x, self.setpoint.position.y, self.setpoint.position.z = target.tolist()
        self.setpoint.attitudeRate.yaw = yaw_rate
        firmware = self.firmware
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
             targets: np.ndarray, yaw_rates: np.ndarray, voltage: np.ndarray) -> Simulation:
    model = engine.robot
    decay_up = np.exp(-STEP / np.array([a.motor_time_constant_s for a in model.actuators]))
    decay_down = np.exp(-STEP / np.array([a.motor_tau_down_s or 1.45 * a.motor_time_constant_s for a in model.actuators]))
    position, attitude, duty = [engine.pos.copy()], [engine.quat.copy()], []
    failure = None
    for i in range(len(voltage) - 1):
        pwm = controller.step(engine, targets[i], float(yaw_rates[i]), float(voltage[i]))
        speed = np.array([
            motor_target_speed(act, float(command), float(voltage[i]),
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
                "voltage_v": float(voltage[i]),
            }
            break
        position.append(engine.pos.copy())
        attitude.append(engine.quat.copy())
    return Simulation(np.array(position), np.array(attitude), np.array(duty), failure)


def position_rmse(predicted: np.ndarray, observed: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((predicted - observed) ** 2, axis=1))))


def angle_error_deg(predicted: np.ndarray, observed: np.ndarray) -> np.ndarray:
    dot = np.abs(np.sum(predicted * observed, axis=1))
    return np.degrees(2 * np.arccos(np.clip(dot, 0, 1)))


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


def flight(firmware, model: RobotSpec, data: pd.DataFrame, warmup: float) -> dict:
    t = data["t"].to_numpy()
    pwm = data[[f"motor_motor_{motor}" for motor in MOTOR_NAMES]].to_numpy() / PWM_MAX
    position = data[["px", "py", "pz"]].to_numpy()
    desired = data[[f"sp_ctrltarget_{axis}" for axis in "xyz"]].to_numpy()
    attitude = data[["qw", "qx", "qy", "qz"]].to_numpy()
    velocity = data[["vx", "vy", "vz"]].to_numpy()
    rate = data[[f"w{axis}_vicon" for axis in "xyz"]].to_numpy()
    voltage = data["pwr_pm_vbat"].to_numpy()
    yaw_rate = data["sp_ctrltarget_yaw"].to_numpy()
    valid = (
        np.isfinite(np.column_stack((t, pwm, position, desired, attitude, velocity, rate, voltage, yaw_rate))).all(axis=1)
        & np.isclose(np.linalg.norm(attitude, axis=1), 1.0, rtol=0, atol=1e-3)
        & (position[:, 2] > 0.38) & (desired[:, 2] > 0.38)
        & (pwm.min(axis=1) > 0.15) & (voltage > 2.0)
    )
    valid_indices = np.flatnonzero(valid)
    missing = (np.diff(valid_indices) != 1) | ~np.isclose(np.diff(t[valid_indices]), DT, rtol=0, atol=5e-5)
    airborne = max(np.split(valid_indices, np.flatnonzero(missing) + 1), key=len)
    offset, duration = round(2.0 / DT), 12.0
    duration_samples = round(duration / DT)
    possible_starts = airborne[offset:len(airborne) - duration_samples]
    possible_starts = possible_starts[pwm[possible_starts].max(axis=1) <= 1.0]
    if not len(possible_starts):
        raise ValueError("Flight requires 14 seconds of contiguous airborne samples and valid initial PWM")
    start = possible_starts[0]
    stop = start + duration_samples + 1
    selection = slice(start, stop)
    timestamps = t[selection] - t[start]
    seconds = np.arange(round(duration / STEP) + 1) * STEP
    desired_sim = interpolate_columns(seconds, timestamps, desired[selection])
    voltage_sim = np.interp(seconds, timestamps, voltage[selection])
    yaw_sim = np.interp(seconds, timestamps, yaw_rate[selection])

    engine = PhysicsEngine(model, lab_environment())
    warm_samples = round(warmup / STEP)
    if warm_samples:
        past = slice(start - offset, start + 1)
        past_t = t[past] - t[start]
        warm_t = np.maximum(np.arange(-warm_samples, 0) * STEP, past_t[0])
        measured = interpolate_columns(
            warm_t, past_t, np.column_stack((position[past], velocity[past], rate[past], desired[past],
                                            yaw_rate[past], voltage[past])),
        )
        warm_quat = Slerp(past_t, Rotation.from_quat(attitude[past][:, [1, 2, 3, 0]]))
        orientations = warm_quat(warm_t).as_quat()[:, [3, 0, 1, 2]]
        engine.pos, engine.vel, engine.omega = measured[0, :9].reshape(3, 3)
        engine.quat = orientations[0]
        controller = FirmwarePID(firmware, engine, float(measured[0, 13]))
        for state, quat in zip(measured, orientations):
            engine.pos, engine.vel, engine.omega = state[:9].reshape(3, 3)
            engine.quat = quat
            controller.step(engine, state[9:12], float(state[12]), float(state[13]))
    engine.pos = position[start].copy()
    engine.vel = velocity[start].copy()
    engine.quat = attitude[start] / np.linalg.norm(attitude[start])
    engine.omega = rate[start].copy()
    if not warm_samples:
        controller = FirmwarePID(firmware, engine, float(voltage_sim[0]))
    handoff_thrust = float(controller.control.thrust)
    engine.motor_omegas[:] = [
        motor_target_speed(act, float(command), float(voltage[start]),
                           model.battery.nominal_voltage_v, model.battery.max_voltage_v, raw_pwm=True)
        for act, command in zip(model.actuators, pwm[start])
    ]
    outcome = simulate(controller, engine, desired_sim, yaw_sim, voltage_sim)
    sample_ticks = np.minimum(np.rint(timestamps / STEP).astype(int), len(seconds) - 1)
    retained = sample_ticks < len(outcome.position)
    sim_pos = outcome.position[sample_ticks[retained]]
    sim_att = outcome.attitude[sample_ticks[retained]]
    observed_attitude = attitude[selection] / np.linalg.norm(attitude[selection], axis=1, keepdims=True)
    return {
        "flight_start_s": float(t[start] - t[0]),
        "duration_s": duration,
        "pid_handoff_thrust": handoff_thrust,
        "failure": outcome.failure,
        "compared_samples": int(retained.sum()),
        "voltage_range_v": [float(voltage_sim.min()), float(voltage_sim.max())],
        "observed_tracking_rmse_m": position_rmse(position[selection][retained], desired[selection][retained]),
        "simulated_tracking_rmse_m": position_rmse(sim_pos, desired[selection][retained]),
        "position_gap_rmse_m": position_rmse(sim_pos, position[selection][retained]),
        "attitude_gap_rmse_deg": float(np.sqrt(np.mean(angle_error_deg(sim_att, observed_attitude[retained]) ** 2))),
        "saturated_sample_fraction": float((np.max(outcome.duty, axis=1) == 1.0).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid_flights", type=Path, help="NanoBench benchmarks/task3_stateEst/pid_trefoil directory")
    parser.add_argument("profiles", type=Path, nargs="+", help="Reference and refined NanoBench RobotSpec files")
    parser.add_argument("--warmup", type=float, default=2.0, help="Seconds of measured feedback before handoff (0 to 2)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 <= args.warmup <= 2.0:
        parser.error("--warmup must be between 0 and 2 seconds")
    try:
        import cffirmware
    except ImportError as exc:
        parser.error(f"Build the pinned firmware's Python bindings and put its build directory on PYTHONPATH: {exc}")
    if not np.isclose(cffirmware.powerDistributionGetMaxThrust(), 4 * THRUST_MAX_N):
        parser.error("Build the bindings with the default CF2.1+ thrust compensation configuration")

    data = {name: pd.read_csv(args.pid_flights / f"{name}.csv") for name in FLIGHTS}
    results = {}
    for profile in args.profiles:
        model = RobotSpec.model_validate_json(profile.read_text())
        if (len(model.actuators) != 4 or tuple(a.id for a in model.actuators) != MOTOR_NAMES
                or not all(a.type == "rotor" and a.pwm_speed_exponent is not None for a in model.actuators)):
            parser.error(f"{profile} needs a calibrated NanoBench profile in firmware motor order")
        hover_results, flight_results = {}, {}
        for voltage in (3.7, 3.2):
            hover_results[str(voltage)] = hover(cffirmware, model, voltage)
            print(model.id, f"hover at {voltage} V", json.dumps(hover_results[str(voltage)]), flush=True)
        for name, trace in data.items():
            flight_results[name] = flight(cffirmware, model, trace, args.warmup)
            print(model.id, name, json.dumps(flight_results[name]), flush=True)
        results[model.id] = {"hover": hover_results, "flights": flight_results}
    report = {
        "firmware_commit": FIRMWARE_COMMIT, "dataset": DATASET_URL,
        "plant_step_s": STEP, "controller_warmup_s": round(args.warmup / STEP) * STEP,
        "results": results,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
