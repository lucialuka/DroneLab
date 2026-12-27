"""Refine NanoBench attitude dynamics against multi-step flight replay."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from backend.physics.constants import RHO_STD
from backend.physics.engine import PhysicsEngine
from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_nanobench import (
    DATASET_URL,
    DT,
    HORIZONS,
    LOG_DELAY_S,
    SUBSTEPS,
    _replay_motor_speeds,
    evaluate,
    lab_environment,
    read_segments,
)


TRAINING = (
    "A1b_multisine_sysid_rep1", "A1b_multisine_sysid_rep2", "B2_circle_slow_rep1",
    "B3_figure8_medium_rep1", "B5_helix_fast_rep1", "C4_battery_drain_rep1",
)
DEVELOPMENT = (
    "B2_circle_medium_rep1", "B3_figure8_slow_rep1", "B5_helix_slow_rep1", "B7_oval_medium_rep3",
)
EVALUATION = (
    "B8_star_slow_rep1", "B8_star_fast_rep2", "B9_trefoil_medium_rep6", "B9_trefoil_fast_rep7",
    "B12_staircase_climb_rep1", "B6_linear_ramp_rep2",
)
LOG_ORDER = (0, 1, 2, 3)
LOSS_SCALES = np.repeat([[0.007, 0.08, 0.05, 0.65], [0.03, 0.22, 0.13, 0.85], [0.10, 0.55, 0.24, 0.95]], 3, axis=1)
PARAMETER_LIMITS = np.array([2.0, 2.0, 0.4, 0.4, 0.8, 0.8, 0.8])
PARAMETER_PRIOR = np.array([0.10, 0.10, 0.85, 0.85, 0.12, 0.12, 0.10])
SUBSTEP = DT / SUBSTEPS


@dataclass
class ReplayBatch:
    initial: np.ndarray
    observed: np.ndarray
    rotor_speeds: np.ndarray


def build_batch(dataset: Path, names: tuple[str, ...], reference: RobotSpec) -> ReplayBatch:
    """Take up to 26 evenly spaced airborne windows per training or development flight."""
    initial, observed, speeds = [], [], []
    steps = max(HORIZONS)
    for name in names:
        flight = []
        for segment in read_segments(dataset / f"{name}.csv"):
            available = np.flatnonzero(segment.airborne_windows(steps))
            if len(available):
                flight.append((segment, available[::steps // 2]))
        count = sum(len(indices) for _, indices in flight)
        if not count:
            raise ValueError(f"{name} contains no {steps * DT:.2f} s airborne windows")
        selected = np.linspace(0, count - 1, min(count, 26), dtype=int)
        for segment, available in flight:
            starts = available[selected[selected < len(available)]]
            selected = selected[selected >= len(available)] - len(available)
            if not len(starts):
                continue
            state = np.column_stack((segment.pos, segment.vel, segment.quat, segment.vicon_rate))
            rotor_speeds = _replay_motor_speeds(segment, reference, LOG_ORDER, LOG_DELAY_S)
            initial.append(state[starts])
            observed.append(state[starts[:, None] + np.array(HORIZONS)])
            speeds.append(rotor_speeds[SUBSTEPS * starts[:, None] + np.arange(SUBSTEPS * steps)])
    return ReplayBatch(np.concatenate(initial), np.concatenate(observed), np.concatenate(speeds).transpose(1, 0, 2))


def apply_parameters(reference: RobotSpec, params: np.ndarray) -> RobotSpec:
    """Map millimeter trim offsets and logarithmic scales to an importable profile."""
    com = np.asarray(reference.com_offset_m) + np.array([params[0], params[1], 0.0]) * 0.001
    inertia = np.diag(reference.inertia_matrix) * np.exp([params[2], params[3], 0.0])
    damping = np.asarray(reference.angular_drag_nm_per_radps) * np.exp(params[4:7])
    return reference.model_copy(update={
        "com_offset_m": com.tolist(),
        "inertia_matrix": np.diag(inertia).tolist(),
        "angular_drag_nm_per_radps": tuple(damping.tolist()),
    })


def _rotate(quat: np.ndarray, vector: np.ndarray) -> np.ndarray:
    cross = 2.0 * np.cross(quat[:, 1:], vector)
    return vector + quat[:, :1] * cross + np.cross(quat[:, 1:], cross)


def _quat_step(quat: np.ndarray, rate: np.ndarray, dt: float) -> np.ndarray:
    qv = quat[:, 1:]
    derivative = np.column_stack((-np.sum(qv * rate, axis=1), quat[:, :1] * rate + np.cross(qv, rate)))
    new = quat + 0.5 * dt * derivative
    return new / np.linalg.norm(new, axis=1, keepdims=True)


def _state_errors(
    pos: np.ndarray, vel: np.ndarray, quat: np.ndarray, omega: np.ndarray, truth: np.ndarray,
) -> np.ndarray:
    target = truth[:, 6:10]
    # Vector part of q_target^-1 * q, signed to be invariant to q and -q.
    dq = target[:, :1] * quat[:, 1:] - quat[:, :1] * target[:, 1:] - np.cross(target[:, 1:], quat[:, 1:])
    sign = np.where(np.sum(target * quat, axis=1, keepdims=True) >= 0, 1.0, -1.0)
    return np.column_stack((pos - truth[:, :3], vel - truth[:, 3:6], 2 * sign * dq, omega - truth[:, 10:13]))


class BatchReplay:
    """Batched midpoint rollout for the still-air, parallel-rotor NanoBench calibration."""

    def __init__(self, batch: ReplayBatch, engine: PhysicsEngine) -> None:
        model = engine.robot
        if (
            len(model.actuators) != 4
            or not all(a.type == "rotor" and a.axis == [0.0, 0.0, 1.0] and a.coaxial_efficiency == 1.0
                       for a in model.actuators)
            or not np.allclose(model.inertia_matrix, np.diag(np.diag(model.inertia_matrix)))
            or model.angular_drag_nm_per_radps is None
        ):
            raise ValueError("Refinement requires the calibrated NanoBench quadrotor profile")

        self.batch = batch
        self.reference = model
        self.mass = engine.total_mass
        self.gravity = np.array([0.0, 0.0, engine.env.physics.gravity_mps2])
        self.arm = np.asarray([act.position for act in model.actuators])
        self.linear_drag = np.asarray(model.linear_drag_n_per_mps or [0.0, 0.0, 0.0])
        rho = engine._effective_rho
        self.quadratic_drag = 0.5 * rho * np.asarray(model.drag_coeffs) * np.asarray(model.frontal_areas_m2)
        motor_sq = batch.rotor_speeds ** 2 * rho / RHO_STD
        self.thrust = motor_sq * np.asarray([act.thrust_coeff_kt for act in model.actuators])
        self.total_thrust = self.thrust.sum(axis=-1)
        flap = np.array([act.blade_flapping_coeff for act in model.actuators])
        self.flapping = self.thrust @ flap
        if model.rotor_flapping_moment_s is None:
            moment = self.thrust @ (flap * 0.08 * np.maximum(0.05, [a.prop_diameter_m for a in model.actuators]))
            self.flap_moment = np.repeat(moment[..., None], 2, axis=-1)
        else:
            self.flap_moment = self.total_thrust[..., None] * np.asarray(model.rotor_flapping_moment_s)
        self.yaw = motor_sq @ np.array([a.drag_torque_sign * a.torque_coeff_kq for a in model.actuators])
        self.rotor_momentum = batch.rotor_speeds @ np.array([a.spin_direction * a.rotor_inertia_kgm2 for a in model.actuators])

    def __call__(self, params: np.ndarray) -> np.ndarray:
        robot = apply_parameters(self.reference, params)
        inertia = np.diag(robot.inertia_matrix)
        damping = np.asarray(robot.angular_drag_nm_per_radps)
        arm = self.arm - robot.com_offset_m
        torque = np.stack((self.thrust @ arm[:, 1], self.thrust @ -arm[:, 0], self.yaw), axis=-1)
        pos, vel, quat, omega = np.split(self.batch.initial.copy(), [3, 6, 10], axis=1)

        def accelerations(v: np.ndarray, q: np.ndarray, w: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
            air = _rotate(q * [1, -1, -1, -1], v)
            force = -air * (self.linear_drag + self.quadratic_drag * np.abs(air))
            force[:, :2] -= self.flapping[step, :, None] * air[:, :2]
            force[:, 2] += self.total_thrust[step]
            moment = torque[step] - damping * w - np.cross(w, inertia * w)
            moment[:, 0] += self.flap_moment[step, :, 0] * air[:, 1] - self.rotor_momentum[step] * w[:, 1]
            moment[:, 1] -= self.flap_moment[step, :, 1] * air[:, 0] - self.rotor_momentum[step] * w[:, 0]
            return _rotate(q, force) / self.mass - self.gravity, moment / inertia

        errors = []
        recording_ticks = {horizon * SUBSTEPS for horizon in HORIZONS}
        for i in range(len(self.batch.rotor_speeds)):
            a, dw = accelerations(vel, quat, omega, i)
            mid_vel = vel + 0.5 * SUBSTEP * a
            mid_omega = omega + 0.5 * SUBSTEP * dw
            mid_quat = _quat_step(quat, omega, 0.5 * SUBSTEP)
            a, dw = accelerations(mid_vel, mid_quat, mid_omega, i)
            pos += SUBSTEP * mid_vel
            vel += SUBSTEP * a
            quat = _quat_step(quat, mid_omega, SUBSTEP)
            omega += SUBSTEP * dw
            if i + 1 in recording_ticks:
                errors.append(_state_errors(pos, vel, quat, omega, self.batch.observed[:, len(errors)]))
        return np.stack(errors, axis=1)


def _fit(replay: BatchReplay, active: np.ndarray) -> np.ndarray:
    def residual(params: np.ndarray) -> np.ndarray:
        full = np.zeros_like(PARAMETER_LIMITS)
        full[active] = params
        errors = replay(full) / LOSS_SCALES
        prior = np.sqrt(len(errors)) * PARAMETER_PRIOR * full
        return np.concatenate((errors.ravel(), prior))

    bounds = PARAMETER_LIMITS[active]
    result = least_squares(
        residual, np.zeros_like(bounds), bounds=(-bounds, bounds),
        loss="soft_l1", max_nfev=20, ftol=5e-4,
    )
    if not result.success:
        raise ValueError(f"Rollout refinement could not converge: {result.message}")
    fitted = np.zeros_like(PARAMETER_LIMITS)
    fitted[active] = result.x
    return fitted


def _rms(errors: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.sum(errors.reshape(-1, len(HORIZONS), 4, 3) ** 2, axis=-1), axis=0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to NanoBench's datasets/dataset directory")
    parser.add_argument("reference", type=Path, help="Initial calibrated NanoBench RobotSpec JSON")
    parser.add_argument("--preserve-angular-damping", action="store_true",
                        help="Export the fitted trim and inertia with the reference angular damping")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reference = RobotSpec.model_validate_json(args.reference.read_text())
    env = lab_environment()
    engine = PhysicsEngine(reference, env)
    training = BatchReplay(build_batch(args.dataset, TRAINING, reference), engine)
    development = BatchReplay(build_batch(args.dataset, DEVELOPMENT, reference), engine)
    base = _rms(development(np.zeros_like(PARAMETER_LIMITS)))
    params_by_fit = {
        "trim_and_damping": _fit(training, np.array([0, 1, 4, 5, 6])),
        "trim_damping_and_inertia": _fit(training, np.arange(len(PARAMETER_LIMITS))),
    }
    scores = {name: float(np.mean(_rms(development(params)) / base)) for name, params in params_by_fit.items()}
    chosen = min(scores, key=scores.__getitem__)
    if scores[chosen] >= 1:
        raise ValueError("No candidate improved on the development flights")
    print("Development selection", chosen, scores, flush=True)
    parameters = params_by_fit[chosen].copy()
    profile_id = "refined"
    profile_name = "Rollout Calibrated"
    description = "40.85 g NanoBench lab airframe with trim and angular response fitted to flight rollouts."
    if args.preserve_angular_damping:
        parameters[4:7] = 0.0
        profile_id = "trim_inertia"
        profile_name = "Trim and Inertia"
        description = "40.85 g NanoBench lab airframe with fitted trim and inertia and reference angular damping."
    development_score = float(np.mean(_rms(development(parameters)) / base))
    if development_score >= 1:
        raise ValueError("The export configuration did not improve on the development flights")
    robot = apply_parameters(reference, parameters).model_copy(update={
        "id": f"crazyflie_21_nanobench_{profile_id}",
        "name": f"Crazyflie 2.1 (NanoBench {profile_name})",
        "description": description,
        "derived_metrics": None,
    })
    tests = [segment for name in EVALUATION for segment in read_segments(args.dataset / f"{name}.csv")]
    results = {}
    for name, spec in (("reference", reference), ("refined", robot)):
        outcome = evaluate(tests, PhysicsEngine(spec, env), LOG_ORDER, LOG_DELAY_S)
        if set(outcome["flights"]) != {f"{item}.csv" for item in EVALUATION}:
            raise ValueError("A held-out evaluation flight lacked usable replay windows")
        results[name] = outcome
        print(name, outcome["windows"], outcome["horizons"], flush=True)
    report = {
        "dataset": DATASET_URL,
        "training_flights": TRAINING,
        "development_flights": DEVELOPMENT,
        "evaluation_flights": EVALUATION,
        "selected_fit": chosen,
        "development_normalized_rms": scores,
        "applied_parameters": parameters.tolist(),
        "applied_development_normalized_rms": development_score,
        "fit_parameters": {name: params.tolist() for name, params in params_by_fit.items()},
        "results": results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output_dir / "robot.json").write_text(robot.model_dump_json(indent=2) + "\n")
    (args.output_dir / "environment.json").write_text(env.model_dump_json(indent=2) + "\n")


if __name__ == "__main__":
    main()
