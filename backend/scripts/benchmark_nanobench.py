"""Calibrate and replay Crazyflie NanoBench flights from applied PWM and voltage."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation

from backend.catalog import get_robot_by_id
from backend.physics.constants import RHO_STD
from backend.physics.engine import PhysicsEngine
from backend.physics.propulsion import motor_target_speed
from backend.schemas.models import EnvironmentSpec, PhysicsParams, RobotSpec
from backend.scripts.nanobench_motor_log import MotorLogCalibration, RotorMoments


DATASET_REVISION = "934a1ab92c458cad99c9278a5cb63bf68af6e56c"
DATASET_URL = f"https://github.com/syediu/nanobench/tree/{DATASET_REVISION}"
TRAIN_FILE = "A1b_multisine_sysid_rep1.csv"
TEST_FILES = (
    "B2_circle_fast_rep1.csv", "B5_helix_medium_rep1.csv", "B7_oval_medium_rep1.csv",
    "B10_lissajous_fast_rep1.csv", "B11_random_waypoints_rep1.csv", "C4_battery_drain_rep1.csv",
)
DT = 0.01
SUBSTEPS = 2
HORIZONS = (10, 25, 50)
MASS_KG = 0.04085
WIND = np.zeros(3)
PWM_EXPONENT = 0.85
MOTOR_LAG_S = 0.012
LOG_DELAY_S = 0.028
DAMPING_RATE_PER_S = 42.0
CALIBRATION_SPIN = np.array([-1, 1, -1, 1])
# Bitcraze's M1 is front right. DroneLab's catalog starts at front left.
CATALOG_TO_LOG_ORDER = (3, 2, 1, 0)


@dataclass
class FlightSegment:
    name: str
    t: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    quat: np.ndarray
    vicon_rate: np.ndarray
    gyro: np.ndarray
    pwm: np.ndarray
    voltage: np.ndarray

    def airborne_windows(self, steps: int) -> np.ndarray:
        airborne = (self.pos[:, 2] > 0.38) & (np.min(self.pwm, axis=1) > 0.15)
        return np.lib.stride_tricks.sliding_window_view(airborne, steps + 1).all(axis=1)


def read_segments(path: Path) -> list[FlightSegment]:
    columns = (
        "t", "px", "py", "pz", "vx", "vy", "vz", "qw", "qx", "qy", "qz",
        "wx_vicon", "wy_vicon", "wz_vicon", "imu_gyro_x", "imu_gyro_y", "imu_gyro_z",
        "motor_motor_m1", "motor_motor_m2", "motor_motor_m3", "motor_motor_m4", "pwr_pm_vbat",
    )
    data = pd.read_csv(path, usecols=columns)[list(columns)].to_numpy(dtype=np.float64)
    valid = (
        np.all(np.isfinite(data), axis=1)
        & np.all((data[:, 17:21] >= 0) & (data[:, 17:21] <= 65535), axis=1)
        & (data[:, 21] > 0)
        & np.isclose(np.linalg.norm(data[:, 7:11], axis=1), 1.0, rtol=0, atol=1e-3)
    )
    retained = np.flatnonzero(valid)
    data = data[retained]
    gaps = np.flatnonzero(
        (np.diff(retained) != 1) | ~np.isclose(np.diff(data[:, 0]), DT, rtol=0, atol=5e-5),
    ) + 1
    segments = [
        FlightSegment(
            path.name, a[:, 0] - a[0, 0], a[:, 1:4], a[:, 4:7], a[:, 7:11],
            a[:, 11:14], a[:, 14:17], a[:, 17:21] / 65535.0, a[:, 21],
        )
        for a in np.split(data, gaps) if len(a) > max(HORIZONS)
    ]
    if not segments:
        raise ValueError(f"{path.name} needs a contiguous 100 Hz flight segment")
    return segments


def lab_environment() -> EnvironmentSpec:
    return EnvironmentSpec(
        id="nanobench_lab",
        name="NanoBench motion-capture lab",
        description="Still-air simulation for the instrumented brushed Crazyflie 2.1.",
        physics=PhysicsParams(
            wind_mps=WIND.tolist(), turbulence_intensity=0, humidity_pct=0,
            ground_effect_enabled=False, vortex_ring_enabled=False,
        ),
    )


def _mean_over_window(signal: np.ndarray, steps: int) -> np.ndarray:
    areas = 0.5 * (signal[1:] + signal[:-1])
    integral = np.concatenate((np.zeros_like(signal[:1]), np.cumsum(areas, axis=0)))
    return (integral[steps:] - integral[:-steps]) / steps


def _fit_least_squares(matrix: np.ndarray, target: np.ndarray, lower: np.ndarray) -> np.ndarray:
    scales = np.linalg.norm(matrix, axis=0)
    if np.any(scales == 0):
        raise ValueError("Calibration requires flight samples with actuator and state variation")
    normalized = matrix / scales
    result, _, rank, _ = np.linalg.lstsq(normalized, target, rcond=None)
    if rank != len(scales):
        raise ValueError("Calibration flight does not excite all model terms")
    if np.any(result < lower):
        fit = lsq_linear(normalized, target, bounds=(lower, np.inf), method="bvls")
        if not fit.success:
            raise ValueError("Could not solve the bounded flight calibration")
        result = fit.x
    return result / scales


def fit_profile(segments: list[FlightSegment], stock: RobotSpec, env: EnvironmentSpec) -> RobotSpec:
    reference = PhysicsEngine(stock, env)
    rho = reference._effective_rho
    density_scale = rho / RHO_STD
    quadratic_drag = 0.5 * rho * np.asarray(stock.frontal_areas_m2) * np.asarray(stock.drag_coeffs)
    positions = np.array([stock.actuators[i].position for i in CATALOG_TO_LOG_ORDER])
    torque_mixer = np.column_stack((positions[:, 1], -positions[:, 0], CALIBRATION_SPIN))
    force_design, velocities, angular_design, rates = [], [], [], []
    steps = 5
    angular_steps = 8
    for segment in segments:
        rotation = Rotation.from_quat(segment.quat[:, [1, 2, 3, 0]])
        local_velocity = rotation.inv().apply(segment.vel)
        duty = segment.pwm * np.minimum(1.0, segment.voltage[:, None] / stock.battery.max_voltage_v)
        target = duty ** PWM_EXPONENT
        command_time = segment.t + 0.5 * DT - LOG_DELAY_S
        target = np.stack([np.interp(command_time, segment.t, motor) for motor in target.T], axis=1)
        decay = np.exp(-DT / MOTOR_LAG_S)
        filtered, _ = lfilter([1 - decay], [1, -decay], target, axis=0, zi=decay * target[:1])
        squared = density_scale * np.concatenate((target[:1], filtered[:-1])) ** 2
        collective = squared.sum(axis=1)

        thrust = np.zeros_like(local_velocity)
        thrust[:, 2] = collective
        flap = np.zeros_like(local_velocity)
        flap[:, :2] = -collective[:, None] * local_velocity[:, :2]
        axial = np.zeros_like(local_velocity)
        axial[:, 2] = -local_velocity[:, 2]
        world_drag = rotation.apply(-quadratic_drag * local_velocity * np.abs(local_velocity))
        mask = segment.airborne_windows(steps)
        design = np.stack([_mean_over_window(rotation.apply(term), steps) for term in (thrust, flap, axial)], axis=-1)
        dv = (segment.vel[steps:] - segment.vel[:-steps]) / (steps * DT)
        force_design.append(design[mask])
        velocities.append((MASS_KG * (dv + [0.0, 0.0, env.physics.gravity_mps2]) -
                           _mean_over_window(world_drag, steps))[mask])

        torque = np.einsum("ni,ij->nj", squared, torque_mixer)
        angular = np.stack((torque, -segment.gyro, np.broadcast_to(collective[:, None], torque.shape)), axis=-1)
        mask = segment.airborne_windows(angular_steps)
        angular_design.append(_mean_over_window(angular, angular_steps)[mask])
        rates.append(((segment.gyro[angular_steps:] - segment.gyro[:-angular_steps]) / (DT * angular_steps))[mask])

    if not force_design or not any(len(design) for design in force_design):
        raise ValueError("No contiguous airborne samples in the training flight")
    force = _fit_least_squares(
        np.concatenate(force_design).reshape(-1, 3), np.concatenate(velocities).ravel(), np.zeros(3),
    )
    max_thrust = force[0]
    angular_matrix = np.concatenate(angular_design)
    angular_target = np.concatenate(rates)
    angular_fit = np.stack([
        _fit_least_squares(angular_matrix[:, i, :], angular_target[:, i], np.array([0, 0, -np.inf]))
        for i in range(3)
    ])
    if max_thrust <= 0 or np.min(angular_fit[:, 0]) <= 0 or force[1] / max_thrust > 0.5:
        raise ValueError("Flight does not identify a supported positive-thrust rotor model")

    # Recover effective roll and pitch inertia from the thrust moment arm.
    # Yaw inertia and torque gain are confounded, so use the payload-scaled catalog inertia.
    inertia = np.array([
        max_thrust / angular_fit[0, 0], max_thrust / angular_fit[1, 0],
        stock.inertia_matrix[2][2] * MASS_KG / stock.mass_kg,
    ])
    damping = inertia * np.maximum(angular_fit[:, 1], DAMPING_RATE_PER_S)
    trim = angular_fit[:, 2] * inertia / max_thrust
    yaw_gain = angular_fit[2, 0] * inertia[2]
    yaw_trim = float(np.clip(trim[2] * max_thrust, -0.9 * yaw_gain, 0.9 * yaw_gain))
    acts = []
    for i, catalog_i in enumerate(CATALOG_TO_LOG_ORDER):
        act = stock.actuators[catalog_i].model_copy(deep=True)
        act.id = f"m{i + 1}"
        act.name = f"Rotor {i + 1}"
        # Preserve the calibrated NanoBench profile convention for archived replay comparisons.
        act.reaction_torque_direction = None
        act.spin_direction = int(CALIBRATION_SPIN[i])
        act.pwm_speed_exponent = PWM_EXPONENT
        act.motor_time_constant_s = MOTOR_LAG_S
        act.motor_tau_down_s = MOTOR_LAG_S
        speed_squared = (act.max_rpm * (np.pi / 30.0)) ** 2
        act.thrust_coeff_kt = float(max_thrust / speed_squared)
        act.torque_coeff_kq = float((yaw_gain + act.spin_direction * yaw_trim) / speed_squared)
        act.blade_flapping_coeff = float(force[1] / max_thrust)
        acts.append(act)
    return stock.model_copy(update={
        "id": "crazyflie_21_nanobench",
        "name": "Crazyflie 2.1 (NanoBench Lab)",
        "description": "40.85 g instrumented Crazyflie with voltage-aware propulsion and fitted body dynamics.",
        "mass_kg": MASS_KG,
        "payload_kg": 0.0,
        "inertia_matrix": np.diag(inertia).tolist(),
        "com_offset_m": [float(trim[1]), -float(trim[0]), 0.0],
        "linear_drag_n_per_mps": (0.0, 0.0, float(force[2])),
        "angular_drag_nm_per_radps": tuple(damping.tolist()),
        "actuators": acts,
        "in_warehouse": False,
        "derived_metrics": None,
    })


def _replay_motor_speeds(
    segment: FlightSegment, robot: RobotSpec, motor_order: tuple[int, ...], log_delay_s: float,
    *, ticks: np.ndarray | None = None,
) -> np.ndarray:
    dt = DT / SUBSTEPS
    if ticks is None:
        ticks = (np.arange((len(segment.t) - 1) * SUBSTEPS) + 0.5) * dt
    volts = np.interp(ticks, segment.t, segment.voltage)
    pwm = np.stack([np.interp(ticks - log_delay_s, segment.t, segment.pwm[:, i]) for i in motor_order], axis=1)
    response = np.empty_like(pwm)
    for i, act in enumerate(robot.actuators):
        targets = [
            motor_target_speed(
                act, float(command), float(voltage), robot.battery.nominal_voltage_v,
                robot.battery.max_voltage_v, raw_pwm=True,
            )
            for command, voltage in zip(pwm[:, i], volts)
        ]
        decay_up = np.exp(-dt / act.motor_time_constant_s)
        decay_down = np.exp(-dt / (act.motor_tau_down_s or 1.45 * act.motor_time_constant_s))
        speed = targets[0]
        for j, target in enumerate(targets):
            decay = decay_up if target >= speed else decay_down
            speed = target + decay * (speed - target)
            response[j, i] = speed
    return response


def evaluate(
    segments: list[FlightSegment], engine: PhysicsEngine | None,
    motor_order: tuple[int, ...] = CATALOG_TO_LOG_ORDER, log_delay_s: float = 0.0,
    *, motor_log_calibration: MotorLogCalibration | None = None, stage_motor_speeds: bool = False,
) -> dict:
    if stage_motor_speeds and (engine is None or motor_log_calibration is not None):
        raise ValueError("Stage timing requires an actuator profile and unreconstructed PWM replay")
    moments = None
    if motor_log_calibration is not None:
        if engine is None:
            raise ValueError("Motor-log reconstruction requires a dynamics profile")
        moments = RotorMoments(engine.robot)
        log_delay_s = motor_log_calibration.command_shift_s
    by_flight: dict[str, list[np.ndarray]] = {}
    for segment in segments:
        # Advance by a full window to keep the sampled intervals disjoint.
        starts = []
        next_start = 0
        for i in np.flatnonzero(segment.airborne_windows(max(HORIZONS))):
            if i >= next_start:
                starts.append(i)
                next_start = i + max(HORIZONS)
        if not starts:
            continue
        if engine is not None:
            speeds = _replay_motor_speeds(segment, engine.robot, motor_order, log_delay_s)
            if moments is not None:
                speeds = moments.reconstruct(speeds, DT / SUBSTEPS, motor_log_calibration)
            if stage_motor_speeds:
                starts_at = np.vstack([speeds[0], speeds[:-1]])
                up = np.array([act.motor_time_constant_s for act in engine.robot.actuators])
                down = np.array([act.motor_tau_down_s or 1.45 * act.motor_time_constant_s for act in engine.robot.actuators])
                tau = np.where(speeds >= starts_at, up, down)
                half_decay = np.exp(-0.5 * (DT / SUBSTEPS) / tau)
                midpoint = starts_at + (speeds - starts_at) / (1.0 + half_decay)
        errors = np.zeros((len(starts), len(HORIZONS), 4))
        for row, start in enumerate(starts):
            pos, vel = segment.pos[start], segment.vel[start]
            q, omega = segment.quat[start], segment.vicon_rate[start]
            if engine is not None:
                engine.pos, engine.vel, engine.quat, engine.omega = pos.copy(), vel.copy(), q.copy(), omega.copy()
                engine.crashed = False
            previous = 0
            for col, steps in enumerate(HORIZONS):
                stop = start + steps
                if engine is None:
                    p = pos + steps * DT * vel
                    v, w = vel, omega
                    rotation = Rotation.from_quat(q[[1, 2, 3, 0]]) * Rotation.from_rotvec(steps * DT * omega)
                    attitude = rotation.as_quat()[[3, 0, 1, 2]]
                else:
                    for k in range((start + previous) * SUBSTEPS, stop * SUBSTEPS):
                        engine.motor_omegas[:] = speeds[k]
                        if stage_motor_speeds:
                            engine._integrate_rigid_body(DT / SUBSTEPS, WIND, starts_at[k], midpoint[k])
                        else:
                            engine._integrate_rigid_body(DT / SUBSTEPS, WIND)
                    if engine.crashed:
                        raise ValueError(f"{engine.robot.id} became numerically unstable in {segment.name}")
                    p, v, attitude, w = engine.pos, engine.vel, engine.quat, engine.omega
                previous = steps
                cosine = abs(float(np.dot(attitude, segment.quat[stop])))
                angle = np.degrees(2 * np.arccos(np.clip(cosine, 0, 1)))
                errors[row, col] = (
                    np.sum((p - segment.pos[stop]) ** 2),
                    np.sum((v - segment.vel[stop]) ** 2),
                    angle ** 2,
                    np.sum((w - segment.vicon_rate[stop]) ** 2),
                )
        by_flight.setdefault(segment.name, []).append(errors)
    if not by_flight:
        raise ValueError("No uninterrupted 500 ms airborne windows in the evaluation flights")

    def metrics(errors: np.ndarray) -> dict:
        names = ("position_rmse_m", "velocity_rmse_mps", "attitude_rmse_deg", "body_rate_rmse_radps")
        return {
            "windows": len(errors),
            "horizons": {
                str(round(1000 * horizon * DT)): dict(zip(names, values.tolist()))
                for horizon, values in zip(HORIZONS, np.sqrt(errors.mean(axis=0)))
            },
        }

    arrays = {name: np.concatenate(groups) for name, groups in by_flight.items()}
    return {**metrics(np.concatenate(list(arrays.values()))),
            "flights": {name: metrics(errors) for name, errors in arrays.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to NanoBench's datasets/dataset directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    stock = get_robot_by_id("crazyflie_21")
    if stock is None:
        raise RuntimeError("Crazyflie 2.1 is missing from the catalog")
    env = lab_environment()
    fitted = fit_profile(read_segments(args.dataset / TRAIN_FILE), stock, env)
    test = [segment for name in TEST_FILES for segment in read_segments(args.dataset / name)]
    power_only = stock.model_copy(deep=True)
    power_only.mass_kg = MASS_KG
    power_only.payload_kg = 0.0
    power_only.derived_metrics = None
    for act in power_only.actuators:
        act.pwm_speed_exponent = PWM_EXPONENT

    variants = (
        ("constant_velocity_and_rate", None, CATALOG_TO_LOG_ORDER, 0.0),
        ("catalog", PhysicsEngine(stock, env), CATALOG_TO_LOG_ORDER, 0.0),
        ("measured_mass_and_voltage_response", PhysicsEngine(power_only, env), CATALOG_TO_LOG_ORDER, 0.0),
        ("calibrated", PhysicsEngine(fitted, env), (0, 1, 2, 3), LOG_DELAY_S),
    )
    results = {}
    for name, engine, order, offset in variants:
        result = evaluate(test, engine, order, offset)
        if set(result["flights"]) != set(TEST_FILES):
            raise ValueError("One or more designated evaluation flights lack usable replay windows")
        results[name] = result
        print(name, json.dumps(result["horizons"]), flush=True)
    report = {
        "dataset": DATASET_URL,
        "training_flight": TRAIN_FILE,
        "development_flight": "A1b_multisine_sysid_rep2.csv",
        "evaluation_flights": TEST_FILES,
        "log_timing_offset_ms": LOG_DELAY_S * 1000,
        "fitted_parameters": {
            "mass_kg": fitted.mass_kg,
            "inertia_matrix_kgm2": fitted.inertia_matrix,
            "center_of_mass_m": fitted.com_offset_m,
            "pwm_speed_exponent": PWM_EXPONENT,
            "motor_lag_s": MOTOR_LAG_S,
            "thrust_coeff_kt": fitted.actuators[0].thrust_coeff_kt,
            "blade_flapping_coeff": fitted.actuators[0].blade_flapping_coeff,
            "linear_drag_n_per_mps": fitted.linear_drag_n_per_mps,
            "angular_drag_nm_per_radps": fitted.angular_drag_nm_per_radps,
        },
        "results": results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output_dir / "robot.json").write_text(fitted.model_dump_json(indent=2) + "\n")
    (args.output_dir / "environment.json").write_text(env.model_dump_json(indent=2) + "\n")


if __name__ == "__main__":
    main()
