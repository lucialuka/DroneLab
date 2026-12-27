"""Compare full-state NanoDrone rollouts with and without fitted angular dynamics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from backend.physics.constants import RHO_STD
from backend.physics.engine import PhysicsEngine
from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_nanodrone import DATASET_URL, DT, HORIZON_STEPS, Flight, lab_environment, read_flights
from backend.scripts.refine_nanobench import ReplayBatch, _quat_step, _rotate, _state_errors


REFERENCE = Path(__file__).resolve().parents[2] / "docs/sim2real/nanodrone.robotspec.json"
HORIZONS = np.asarray(HORIZON_STEPS)
SUBSTEP = DT / 2
LOG_TO_CATALOG = (3, 2, 1, 0)
YAW_REACTION = np.array([-1, 1, -1, 1])
METRICS = ("position_m", "velocity_mps", "attitude_deg", "body_rate_radps")
# Parameter order is trim (mm), damping (0.1 mN m s), yaw Kq (1e-10),
# additional roll/pitch airflow moment per thrust (ms), and roll/pitch inertia scales.
INITIAL = np.array([0., 0., 2., 2., 1., 0.773, 0., 0., 1., 1.])
LOWER = np.array([-2.5, -2.5, 0., 0., 0., 0.05, -1.5, -1.5, 0.6, 0.6])
UPPER = np.array([2.5, 2.5, 15., 15., 15., 4., 2.5, 2.5, 2.4, 2.4])
PRIOR = np.array([0.04, 0.04, 0.01, 0.01, 0.01, 0.06, 0.025, 0.025, 0.10, 0.10])
LOSS_SCALES = np.repeat([[0.01, 0.09, 0.04, 1.15], [0.03, 0.2, 0.1, 1.25], [0.07, 0.45, 0.22, 1.4]], 3, axis=1)


def build_batch(flights: list[Flight], window_limit: int | None = None) -> ReplayBatch:
    initial, observed, speeds = [], [], []
    span = HORIZON_STEPS[-1]
    # Sample the rotor speeds at the centers of the 5 ms integration steps.
    times = np.arange(2 * span) * 0.5 + 0.25
    left = times.astype(int)
    fraction = (times - left)[None, :, None]
    for flight in flights:
        states = np.column_stack((flight.pos, flight.vel, flight.quat, flight.omega))
        if window_limit is None:
            starts = np.arange(0, len(states) - span, span)
        else:
            count = min(window_limit, (len(states) - 1) // (span // 2))
            starts = np.linspace(0, len(states) - span - 1, count, dtype=int)
        initial.append(states[starts])
        observed.append(states[starts[:, None] + HORIZONS])
        indices = starts[:, None] + left
        first, second = flight.motors[indices], flight.motors[indices + 1]
        speeds.append(first + (second - first) * fraction)
    return ReplayBatch(np.concatenate(initial), np.concatenate(observed), np.concatenate(speeds).transpose(1, 0, 2))


class AttitudeReplay:
    """Still-air midpoint replay with the NanoDrone rotor positions and yaw signs."""

    def __init__(self, batch: ReplayBatch, engine: PhysicsEngine) -> None:
        robot = engine.robot
        actuators = [robot.actuators[index] for index in LOG_TO_CATALOG]
        self.batch = batch
        self.mass = engine.total_mass
        self.gravity = np.array([0, 0, engine.env.physics.gravity_mps2])
        self.inertia = np.diag(robot.inertia_matrix)
        self.arm = np.array([act.position for act in actuators])
        self.flap = actuators[0].blade_flapping_coeff
        self.flap_moment = 0.08 * max(0.05, actuators[0].prop_diameter_m) * self.flap
        self.linear_drag = np.asarray(robot.linear_drag_n_per_mps)
        rho = engine._effective_rho
        self.quadratic_drag = 0.5 * rho * np.asarray(robot.drag_coeffs) * np.asarray(robot.frontal_areas_m2)
        motor_sq = batch.rotor_speeds ** 2
        self.thrust = motor_sq * np.array([act.thrust_coeff_kt for act in actuators]) * rho / RHO_STD
        self.total_thrust = self.thrust.sum(axis=-1)
        self.yaw_basis = np.sum(motor_sq * YAW_REACTION, axis=-1)
        self.density_scale = rho / RHO_STD
        self.rotor_momentum = np.sum(
            batch.rotor_speeds * YAW_REACTION * np.array([act.rotor_inertia_kgm2 for act in actuators]), axis=-1,
        )

    def errors(self, params: np.ndarray, *, constant_rate: bool = False) -> np.ndarray:
        trim = np.array([params[0], params[1], 0.0]) * 1e-3
        damping = params[2:5] * 1e-4
        yaw_kq = params[5] * 1e-10
        flow_moment = self.flap_moment + params[6:8] * 1e-3
        inertia = self.inertia * np.array([params[8], params[9], 1.0])
        arm = self.arm - trim
        torque = np.stack((
            np.sum(self.thrust * arm[:, 1], axis=-1),
            -np.sum(self.thrust * arm[:, 0], axis=-1),
            self.yaw_basis * yaw_kq * self.density_scale,
        ), axis=-1)
        pos, vel, quat, omega = np.split(self.batch.initial.copy(), [3, 6, 10], axis=1)

        def accelerations(v: np.ndarray, q: np.ndarray, w: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
            air = _rotate(q * [1, -1, -1, -1], v)
            force = -air * (self.linear_drag + self.quadratic_drag * np.abs(air))
            thrust = self.total_thrust[step]
            force[:, :2] -= self.flap * thrust[:, None] * air[:, :2]
            force[:, 2] += thrust
            linear = _rotate(q, force) / self.mass - self.gravity
            if constant_rate:
                return linear, np.zeros_like(w)
            momentum = self.rotor_momentum[step]
            moment = torque[step] - damping * w - np.cross(w, inertia * w)
            moment[:, 0] += thrust * flow_moment[0] * air[:, 1] - momentum * w[:, 1]
            moment[:, 1] -= thrust * flow_moment[1] * air[:, 0] - momentum * w[:, 0]
            return linear, moment / inertia

        errors = []
        recording_ticks = set(2 * HORIZONS)
        for step in range(len(self.batch.rotor_speeds)):
            linear, angular = accelerations(vel, quat, omega, step)
            mid_vel = vel + 0.5 * SUBSTEP * linear
            mid_omega = omega + 0.5 * SUBSTEP * angular
            mid_quat = _quat_step(quat, omega, 0.5 * SUBSTEP)
            linear, angular = accelerations(mid_vel, mid_quat, mid_omega, step)
            pos += SUBSTEP * mid_vel
            vel += SUBSTEP * linear
            quat = _quat_step(quat, mid_omega, SUBSTEP)
            omega += SUBSTEP * angular
            if step + 1 in recording_ticks:
                errors.append(_state_errors(pos, vel, quat, omega, self.batch.observed[:, len(errors)]))
        return np.stack(errors, axis=1)


def fit(replay: AttitudeReplay, parameter_count: int) -> np.ndarray:
    active = slice(parameter_count)

    def residual(candidate: np.ndarray) -> np.ndarray:
        params = INITIAL.copy()
        params[active] = candidate
        error = replay.errors(params) / LOSS_SCALES
        prior = (params - INITIAL) * PRIOR * np.sqrt(len(error))
        return np.concatenate((error.ravel(), prior))

    result = least_squares(
        residual, INITIAL[active], bounds=(LOWER[active], UPPER[active]),
        loss="soft_l1", max_nfev=22, ftol=0.0006,
    )
    params = INITIAL.copy()
    params[active] = result.x
    return params


def squared_errors(errors: np.ndarray) -> np.ndarray:
    squared = np.sum(errors.reshape(-1, len(HORIZONS), 4, 3) ** 2, axis=-1)
    # The quaternion residual is 2 * sin(angle / 2) times its axis.
    half_sin = np.minimum(1.0, 0.5 * np.sqrt(squared[:, :, 2]))
    squared[:, :, 2] = np.degrees(2 * np.arcsin(half_sin)) ** 2
    return squared


def report_metrics(squared: np.ndarray) -> dict:
    return {
        "windows": len(squared),
        "rmse": {
            str(round(step * DT * 1000)): dict(zip(METRICS, row.tolist()))
            for step, row in zip(HORIZONS, np.sqrt(squared.mean(axis=0)))
        },
    }


def gyro_consistency(flight: Flight) -> np.ndarray:
    """Compare integration of every logged gyro sample with logged attitude."""
    observed = Rotation.from_quat(flight.quat[:, [1, 2, 3, 0]])
    starts = np.arange(0, len(flight.quat) - HORIZONS[-1], HORIZONS[-1])
    predicted = observed[starts]
    squared = []
    for step in range(1, HORIZONS[-1] + 1):
        rate = 0.5 * (flight.omega[starts + step - 1] + flight.omega[starts + step])
        predicted = predicted * Rotation.from_rotvec(rate * DT)
        if step in HORIZON_STEPS:
            angle = (observed[starts + step].inv() * predicted).magnitude()
            squared.append(np.degrees(angle) ** 2)
    return np.column_stack(squared)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="The NanoDrone v1.0 data.zip benchmark release")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train_split = read_flights(args.archive, "train")
    training = [flight for flight in train_split if not flight.name.endswith("_run4.csv")]
    development = [flight for flight in train_split if flight.name.endswith("_run4.csv")]
    engine = PhysicsEngine(RobotSpec.model_validate_json(REFERENCE.read_text()), lab_environment())
    training_replay = AttitudeReplay(build_batch(training, window_limit=48), engine)
    development_replay = AttitudeReplay(build_batch(development, window_limit=100), engine)
    variants = {"constant_rate": INITIAL.copy()}
    for name, count in (("trim_and_damping", 6), ("airflow_moment", 8), ("effective_inertia", 10)):
        variants[name] = fit(training_replay, count)

    test = read_flights(args.archive, "test")
    test_replays = {flight.name: AttitudeReplay(build_batch([flight]), engine) for flight in test}
    results = {}
    for name, params in variants.items():
        constant_rate = name == "constant_rate"
        development_errors = squared_errors(development_replay.errors(params, constant_rate=constant_rate))
        errors = {
            flight: squared_errors(replay.errors(params, constant_rate=constant_rate))
            for flight, replay in test_replays.items()
        }
        results[name] = {
            "trim_offset_m": (params[:2] * 1e-3).tolist(),
            "angular_drag_nm_per_radps": (params[2:5] * 1e-4).tolist(),
            "yaw_kq_nm_per_radps_squared": float(params[5] * 1e-10),
            "additional_airflow_moment_s": (params[6:8] * 1e-3).tolist(),
            "roll_pitch_inertia_scale": params[8:10].tolist(),
            "development": report_metrics(development_errors),
            "test": report_metrics(np.concatenate(list(errors.values()))),
            "test_flights": {flight: report_metrics(values) for flight, values in errors.items()},
        }
    gyro = np.concatenate([gyro_consistency(flight) for flight in test])
    report = {
        "dataset": DATASET_URL,
        "training_flights": [flight.name for flight in training],
        "development_flights": [flight.name for flight in development],
        "test_flights": list(test_replays),
        "integrated_logged_gyro_rmse_deg": {
            str(round(step * DT * 1000)): float(value)
            for step, value in zip(HORIZONS, np.sqrt(gyro.mean(axis=0)))
        },
        "models": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
