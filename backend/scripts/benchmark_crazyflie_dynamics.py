"""Fit and replay brushed Crazyflie attitude and translation from IMRCLab motor captures."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares, lsq_linear
from scipy.spatial.transform import Rotation, Slerp

from backend.physics.engine import PhysicsEngine
from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_crazyflie_high_rate import motor_state
from backend.scripts.benchmark_crazyflie_rpm import (
    DATASET,
    PREFIX_FIT_S,
    PREFIX_WARMUP_S,
    REPLAY_DT,
    REPLAY_HORIZONS_MS,
    TEST,
    TRAINING,
    MotorCapture,
    prefix_gain,
)
from backend.scripts.benchmark_nanobench import CALIBRATION_SPIN, CATALOG_TO_LOG_ORDER, WIND, lab_environment
from backend.scripts.export_crazyflie_motor_capture import GYRO_AXES, read_events


REFERENCE = Path(__file__).resolve().parents[2] / "docs/sim2real/crazyflie-rpm.robotspec.json"
HORIZONS = np.array(REPLAY_HORIZONS_MS) / 1000.0
STEPS = np.rint(HORIZONS / REPLAY_DT).astype(int)
TRIM_HISTORY_S = 0.4
FIT_SMOOTH_S = 0.04
RAD_PER_RPM = np.pi / 30.0


def interpolate(times: np.ndarray, source_times: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.column_stack([np.interp(times, source_times, channel) for channel in values.T])


@dataclass
class Flight:
    motors: MotorCapture
    gyro: np.ndarray
    velocity: np.ndarray
    pose_t: np.ndarray
    position: np.ndarray
    rotation: Rotation

    @classmethod
    def load(cls, path: Path, firmware_dir: Path, *, measured_rpm_only: bool = False,
             command_replay: bool = False) -> Flight:
        events = read_events(path, firmware_dir)
        motors = MotorCapture.from_events(events, path.name, measured_rpm_only=measured_rpm_only,
                                          command_replay=command_replay)
        raw = events["fixedFrequency"]
        pose = motors.mocap
        if not pose:
            raise ValueError(f"{path.name} has no motion-capture poses")
        pose_t = np.asarray(pose["timestamp"], dtype=float) / 1000.0
        position = np.column_stack([pose[f"locSrv.{axis}"] for axis in "xyz"])
        quaternions = np.column_stack([pose[f"locSrv.q{axis}"] for axis in "xyzw"])
        gyro = np.radians(np.column_stack([raw[f"gyro.{axis}"] for axis in GYRO_AXES]))
        velocity = np.column_stack([raw[f"stateEstimate.v{axis}"] for axis in "xyz"])
        if len(pose_t) < 2 or np.any(np.diff(pose_t) <= 0) or not all(
            np.isfinite(array).all() for array in (pose_t, position, quaternions, gyro, velocity)
        ):
            raise ValueError(f"{path.name} has invalid onboard state or motion-capture samples")
        return cls(motors, gyro, velocity, pose_t, position, Rotation.from_quat(quaternions))

    @property
    def first_airborne_s(self) -> float:
        return float(self.motors.t[self.motors.airborne][0])

    @property
    def calibration_end_s(self) -> float:
        return self.first_airborne_s + PREFIX_WARMUP_S + PREFIX_FIT_S

    def reference_pose(self, times: np.ndarray, body_to_marker: Rotation) -> np.ndarray:
        positions = interpolate(times, self.pose_t, self.position)
        rotations = Slerp(self.pose_t, self.rotation)(times) * body_to_marker
        return np.column_stack((positions, rotations.as_quat()[:, [3, 0, 1, 2]]))

    def gyro_rotation(self) -> Slerp:
        """Integrate body rates for alignment and to check motion-capture consistency."""
        t = self.motors.t
        increments = 0.5 * (self.gyro[1:] + self.gyro[:-1]) * np.diff(t)[:, None]
        cumulative = Rotation.from_rotvec(np.vstack((np.zeros(3), increments)))
        stride = 1
        while stride < len(cumulative):
            cumulative[stride:] = cumulative[:-stride] * cumulative[stride:]
            stride *= 2
        return Slerp(t, cumulative)


def fit_marker_alignment(flights: list[Flight]) -> Rotation:
    differences = []
    for flight in flights:
        start = max(flight.pose_t[0], flight.first_airborne_s)
        end = min(flight.pose_t[-1], flight.motors.t[-1])
        times = np.arange(start, end - 0.25, 0.25)
        marker = Slerp(flight.pose_t, flight.rotation)
        gyro = flight.gyro_rotation()
        motion_marker = (marker(times).inv() * marker(times + 0.25)).as_rotvec()
        motion_gyro = (gyro(times).inv() * gyro(times + 0.25)).as_rotvec()
        differences.append((motion_marker, motion_gyro))

    def error(angles: np.ndarray) -> np.ndarray:
        transform = Rotation.from_rotvec(angles)
        return np.concatenate([(transform.apply(gyro) - marker).ravel() for marker, gyro in differences])

    result = least_squares(error, np.zeros(3), bounds=(-0.15, 0.15),
                           loss="soft_l1", f_scale=np.deg2rad(0.5))
    return Rotation.from_rotvec(result.x)


def rotor_speeds(flight: Flight, profile: RobotSpec) -> tuple[np.ndarray, np.ndarray]:
    """Use one second of RPM for calibration, then advance motors from the command and voltage."""
    actuators = [profile.actuators[index] for index in CATALOG_TO_LOG_ORDER]
    t = flight.motors.t
    states = np.column_stack([
        motor_state(t, flight.motors.speed_target[:, i], actuator.motor_time_constant_s)
        for i, actuator in enumerate(actuators)
    ])
    calibration, _ = prefix_gain(flight.motors, states)
    gain = np.asarray(calibration["max_rpm_at_reference_voltage"])
    return (states * gain)[:, CATALOG_TO_LOG_ORDER] * RAD_PER_RPM, gain


def rotor_coefficients(profile: RobotSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    positions = np.asarray([act.position for act in profile.actuators]) - profile.com_offset_m
    spin = np.array([act.spin_direction for act in profile.actuators])
    reaction = np.array([act.drag_torque_sign for act in profile.actuators])
    kt = np.array([act.thrust_coeff_kt for act in profile.actuators])
    kq = np.array([act.torque_coeff_kq for act in profile.actuators])
    return positions, spin, reaction, kt, kq


def fit_dynamics(flights: list[Flight], profile: RobotSpec, alignment: Rotation) -> RobotSpec:
    """Fit body moments on the training logs with one nuisance trim per recording."""
    position, spin, reaction, kt, kq = rotor_coefficients(profile)
    arm = position[:, [1, 0]] * [1.0, -1.0]
    inertia = np.diag(profile.inertia_matrix)
    # A small-rotor prior limits the influence of gyro precession on the fit.
    rotor_inertia = 3.0e-8
    training = []

    for flight in flights:
        motor = flight.motors
        t = np.arange(max(flight.pose_t[0], flight.first_airborne_s), min(flight.pose_t[-1], motor.t[-1]), REPLAY_DT)
        attitude = Slerp(flight.pose_t, flight.rotation)(t) * alignment
        rate = interpolate(t, motor.t, flight.gyro)
        air = attitude.inv().apply(interpolate(t, motor.t, flight.velocity))
        speed = interpolate(t, motor.t, motor.rpm[:, CATALOG_TO_LOG_ORDER]) * RAD_PER_RPM
        thrust = speed ** 2 * kt
        total = thrust.sum(axis=1)
        arm_moment = np.einsum("ni,ij->nj", thrust, arm)
        crossflow = total[:, None] * air[:, [1, 0]] * [1, -1]
        yaw = (thrust * reaction).sum(axis=1)
        rotor_momentum = np.column_stack((np.zeros_like(arm_moment), np.sum(speed * spin, axis=1) * rotor_inertia))
        coupling = np.cross(rate, rate * inertia + rotor_momentum)
        sigma = FIT_SMOOTH_S / REPLAY_DT
        rate_change = gaussian_filter1d(rate, sigma, order=1, axis=0) / REPLAY_DT
        selected = (t >= flight.calibration_end_s) & (np.interp(t, motor.t, motor.airborne) > 0.999)
        if np.count_nonzero(selected) < STEPS[-1]:
            raise ValueError("Insufficient airborne training data after the calibration interval")

        def filtered(values: np.ndarray) -> np.ndarray:
            return gaussian_filter1d(values, sigma, axis=0)[selected]

        training.append((filtered(total), filtered(rate), filtered(arm_moment), filtered(crossflow),
                         filtered(yaw), filtered(coupling), rate_change[selected]))

    def solve(axis: int, prior: np.ndarray, bounds: tuple) -> np.ndarray:
        systems = []
        targets = []
        for total, rate, arm_moment, airflow, yaw, coupling, rate_change in training:
            if axis < 2:
                terms = np.column_stack((rate_change[:, axis] * 1e-5, -airflow[:, axis] * 1e-3, rate[:, axis] * 1e-4))
                target = arm_moment[:, axis] - coupling[:, axis]
            else:
                terms = np.column_stack((yaw * 1e-3, -rate[:, axis] * 1e-4))
                target = inertia[2] * rate_change[:, 2] + coupling[:, 2]
            # Project out each recording's constant moment per unit thrust.
            scale = len(total) ** -0.25
            normal = np.dot(total, total)
            systems.append((terms - total[:, None] * (total @ terms) / normal) * scale)
            targets.append((target - total * np.dot(total, target) / normal) * scale)
        system = np.concatenate(systems)
        target = np.concatenate(targets)
        prior_weight = np.linalg.norm(system, axis=0) * 0.12
        result = lsq_linear(np.vstack((system, np.diag(prior_weight))),
                            np.r_[target, prior * prior_weight], bounds=bounds)
        if not result.success:
            raise ValueError("The constrained torque fit failed")
        return result.x

    lateral = np.stack([solve(axis, np.array([1.9, 1.1, 0.2]), ([1.2, 0., 0.], [2.8, 4., 1.5]))
                        for axis in range(2)])
    yaw_ratio, yaw_damping = solve(2, np.array([1000 * np.mean(kq / kt), 0.25]), ([1.0, 0.], [8., 1.5]))
    result = profile.model_copy(deep=True)
    result.id = "crazyflie_21_imrclab_dynamics"
    result.name = "Crazyflie 2.1 (IMRCLab Dynamics)"
    result.description = "34.7 g brushed Crazyflie with motor and body dynamics calibrated from IMRCLab flight logs."
    result.derived_metrics = None
    result.inertia_matrix = np.diag([*(lateral[:, 0] * 1e-5), inertia[2]]).tolist()
    result.rotor_flapping_moment_s = tuple(lateral[:, 1] * 1e-3)
    result.angular_drag_nm_per_radps = tuple(np.r_[lateral[:, 2], yaw_damping] * 1e-4)
    for motor in result.actuators:
        motor.torque_coeff_kq = motor.thrust_coeff_kt * yaw_ratio * 1e-3
        motor.rotor_inertia_kgm2 = rotor_inertia
    return result


@dataclass(frozen=True)
class TorqueHistory:
    time: np.ndarray
    rate: np.ndarray
    inertia: np.ndarray
    thrust: np.ndarray
    rotor_moment: np.ndarray
    net_moment: np.ndarray


def torque_history(flight: Flight, profile: RobotSpec, alignment: Rotation, speed: np.ndarray,
                   start: float, end: float) -> TorqueHistory:
    """Evaluate body moments using the pose and onboard samples observed by the handoff."""
    t = flight.motors.t
    pose_count = np.searchsorted(flight.pose_t, end, side="right")
    if pose_count < 2:
        raise ValueError("The torque trim window needs motion-capture samples before the handoff")
    first = np.searchsorted(t, max(start, flight.pose_t[0]))
    stop = np.searchsorted(t, flight.pose_t[pose_count - 1], side="right")
    if stop - first < 2:
        raise ValueError("The torque trim window has insufficient onboard samples")
    segment = slice(first, stop)
    pose = Slerp(flight.pose_t[:pose_count], flight.rotation[:pose_count])(t[segment]) * alignment
    rate = flight.gyro[segment]
    air = pose.inv().apply(flight.velocity[segment])
    inertia = np.diag(profile.inertia_matrix)
    arm, spin, reaction, kt, kq = rotor_coefficients(profile)
    rotor = speed[segment]
    thrust = rotor ** 2 * kt
    total = thrust.sum(axis=1)
    rotor_moment = np.column_stack((np.sum(thrust * arm[:, 1], axis=1), -np.sum(thrust * arm[:, 0], axis=1),
                                    np.sum(rotor ** 2 * kq * reaction, axis=1)))
    moment = rotor_moment.copy()
    if profile.rotor_flapping_moment_s is None:
        coeffs = [0.08 * act.blade_flapping_coeff * max(0.05, act.prop_diameter_m) for act in profile.actuators]
        flapping_moment = np.sum(thrust * coeffs, axis=1)[:, None]
    else:
        flapping_moment = total[:, None] * profile.rotor_flapping_moment_s
    moment[:, :2] += flapping_moment * air[:, [1, 0]] * [1, -1]
    rotor_inertia = np.array([act.rotor_inertia_kgm2 for act in profile.actuators])
    momentum = np.sum(rotor * spin * rotor_inertia, axis=1)
    moment -= np.cross(rate, rate * inertia + np.column_stack((np.zeros_like(air[:, :2]), momentum)))
    moment -= rate * profile.angular_drag_nm_per_radps
    return TorqueHistory(t[segment], rate, inertia, total, rotor_moment, moment)


def trim_per_thrust(flight: Flight, profile: RobotSpec, alignment: Rotation, speed: np.ndarray,
                    start: float, end: float, *, decay_s: float | None = None, tilt_only: bool = False) -> np.ndarray:
    """Estimate a constant moment per thrust with optional recency weighting through the handoff."""
    history = torque_history(flight, profile, alignment, speed, start, end)
    times, rate, total, moment = history.time, history.rate, history.thrust, history.net_moment
    dt = np.diff(times)[:, None]
    rate_change = rate[-1] - rate[0]
    if decay_s is not None:
        if not np.isfinite(decay_s) or decay_s <= 0.0:
            raise ValueError("Torque-trim weighting needs a positive, finite decay time")
        midpoints = times[:-1] + 0.5 * dt[:, 0]
        weight = np.exp((midpoints - times[-1]) / decay_s)[:, None]
        if tilt_only:
            weight = np.column_stack((weight, weight, np.ones(len(midpoints))))
        rate_change = np.sum(weight * np.diff(rate, axis=0), axis=0)
        dt = dt * weight
    impulse = np.sum(dt * (moment[1:] + moment[:-1]) * 0.5, axis=0)
    thrust_impulse = np.sum(dt * (total[1:] + total[:-1])[:, None] * 0.5, axis=0)
    if np.any(thrust_impulse <= 0.0):
        raise ValueError("The torque trim window has no applied thrust")
    trim = (rate_change * history.inertia - impulse) / thrust_impulse
    return np.clip(trim, [-0.004, -0.004, -0.001], [0.004, 0.004, 0.001])


def apply_trim(profile: RobotSpec, trim: np.ndarray, gains: np.ndarray | None = None) -> RobotSpec:
    calibrated = profile.model_copy(deep=True)
    calibrated.com_offset_m = (np.asarray(profile.com_offset_m) + [trim[1], -trim[0], 0.0]).tolist()
    for log_index, catalog_index in enumerate(CATALOG_TO_LOG_ORDER):
        motor = calibrated.actuators[catalog_index]
        motor.torque_coeff_kq += motor.drag_torque_sign * motor.thrust_coeff_kt * float(trim[2])
        if gains is not None:
            motor.max_rpm = float(gains[log_index])
    return calibrated


def reverse_yaw_reaction(profile: RobotSpec) -> RobotSpec:
    actuators = [act.model_copy(update={"reaction_torque_direction": -act.drag_torque_sign}) for act in profile.actuators]
    return profile.model_copy(update={"actuators": actuators})


def attitude_errors(target: Rotation, estimate: Rotation) -> np.ndarray:
    rotation_error = np.degrees((target.inv() * estimate).magnitude())
    target_front = target.apply([1.0, 0.0, 0.0])
    estimate_front = estimate.apply([1.0, 0.0, 0.0])
    target_heading = np.arctan2(target_front[..., 1], target_front[..., 0])
    estimate_heading = np.arctan2(estimate_front[..., 1], estimate_front[..., 0])
    heading_delta = estimate_heading - target_heading
    heading_error = np.degrees(np.arctan2(np.sin(heading_delta), np.cos(heading_delta)))
    return np.stack((rotation_error, heading_error), axis=-1)


def replay_window(
    engine: PhysicsEngine,
    pose: np.ndarray,
    velocity: np.ndarray,
    rate: np.ndarray,
    inputs: np.ndarray,
    targets: np.ndarray,
    checkpoints: tuple[int, ...],
    dt: float,
) -> np.ndarray:
    engine.pos, engine.vel = pose[:3].copy(), velocity.copy()
    engine.quat, engine.omega = pose[3:].copy(), rate.copy()
    engine.crashed = False
    target_attitude = Rotation.from_quat(targets[:, [4, 5, 6, 3]])
    errors = []
    for step, rotor in enumerate(inputs, start=1):
        engine.motor_omegas[:] = rotor
        engine._integrate_rigid_body(dt, WIND)
        if engine.crashed:
            raise RuntimeError(f"Numerical instability in {engine.robot.id}")
        if step in checkpoints:
            index = len(errors)
            attitude = Rotation.from_quat(engine.quat[[1, 2, 3, 0]])
            angle, heading = attitude_errors(target_attitude[index], attitude)
            errors.append([np.linalg.norm(engine.pos - targets[index, :3]), angle, heading])
    return np.asarray(errors)


def window_starts(flight: Flight) -> np.ndarray:
    """Use actual received pose timestamps to initialize non-overlapping half-second windows."""
    pose_t = flight.pose_t
    end = min(pose_t[-1], flight.motors.t[-1])
    next_time = flight.calibration_end_s
    starts = []
    before_invalid = np.r_[0, np.cumsum(~flight.motors.airborne)]
    for time in pose_t[pose_t >= next_time]:
        if time < next_time or time + HORIZONS[-1] > end:
            continue
        first, last = np.searchsorted(flight.motors.t, [time, time + HORIZONS[-1]])
        if before_invalid[last + 1] == before_invalid[first]:
            starts.append(time)
            next_time = time + HORIZONS[-1]
    if not starts:
        raise ValueError("No half-second validation windows contain continuous airborne telemetry")
    return np.asarray(starts)


def flight_errors(flight: Flight, baseline: RobotSpec, fitted: RobotSpec, legacy: RobotSpec,
                  alignment: Rotation, integration_hz: int) -> tuple[dict, np.ndarray]:
    t = flight.motors.t
    speed, _ = rotor_speeds(flight, baseline)
    measured = flight.motors.rpm[:, CATALOG_TO_LOG_ORDER] * RAD_PER_RPM
    starts = window_starts(flight)
    prefix_end = min(flight.calibration_end_s, flight.pose_t[-1])
    default_flapping = fitted.model_copy(update={"rotor_flapping_moment_s": None})
    prefix_models = {
        "legacy_prefix_trim": legacy,
        "corrected_sign_only_prefix_trim": reverse_yaw_reaction(legacy),
        "prefix_trim_default_flapping": default_flapping,
        "prefix_trim": fitted,
    }
    prefix_trims = {name: trim_per_thrust(flight, model, alignment, speed, prefix_end - PREFIX_FIT_S, prefix_end)
                    for name, model in prefix_models.items()}
    recent_trim_models = {
        "legacy_recent_trim": legacy,
        "recent_trim": fitted,
        "measured_rpm_recent_trim": fitted,
    }
    dt = 1.0 / integration_hz
    ticks = tuple(np.rint(HORIZONS * integration_hz).astype(int))
    initial_pose = flight.reference_pose(starts, alignment)
    samples = np.searchsorted(t, starts, side="right") - 1
    gyro_rotation = flight.gyro_rotation()
    models = {"propulsion_only": baseline, **recent_trim_models}
    models.update({name: apply_trim(model, prefix_trims[name]) for name, model in prefix_models.items()})
    engines = {name: PhysicsEngine(model, lab_environment()) for name, model in models.items()}
    errors = {name: [] for name in (*engines, "constant_velocity_and_rate", "integrated_gyro")}
    for time, pose, index in zip(starts, initial_pose, samples):
        sample_times = time + (np.arange(ticks[-1]) + 0.5) * dt
        targets = flight.reference_pose(time + HORIZONS, alignment)
        initial_attitude = Rotation.from_quat(pose[[4, 5, 6, 3]])
        target_attitude = Rotation.from_quat(targets[:, [4, 5, 6, 3]])
        v0, w0 = flight.velocity[index], flight.gyro[index]
        constant_pos = pose[:3] + HORIZONS[:, None] * v0
        constant_attitude = initial_attitude * Rotation.from_rotvec(HORIZONS[:, None] * w0)
        gyro_attitude = initial_attitude * (gyro_rotation(time).inv() * gyro_rotation(time + HORIZONS))
        errors["constant_velocity_and_rate"].append(np.column_stack((
            np.linalg.norm(constant_pos - targets[:, :3], axis=1),
            attitude_errors(target_attitude, constant_attitude),
        )))
        errors["integrated_gyro"].append(attitude_errors(target_attitude, gyro_attitude))

        for name, engine in engines.items():
            use_measured = name == "measured_rpm_recent_trim"
            motors = measured if use_measured else speed
            if name in recent_trim_models:
                model = recent_trim_models[name]
                trim = trim_per_thrust(flight, model, alignment, motors, time - TRIM_HISTORY_S, time)
                engine.robot = apply_trim(model, trim)
            inputs = interpolate(sample_times, t, motors)
            errors[name].append(replay_window(engine, pose, v0, w0, inputs, targets, ticks, dt))
    return {name: np.asarray(values) for name, values in errors.items()}, prefix_trims["prefix_trim"]


def summary(errors: np.ndarray) -> dict:
    result = {}
    for index, horizon in enumerate(REPLAY_HORIZONS_MS):
        per_axis = np.sqrt(np.mean(errors[:, index, :] ** 2, axis=0))
        labels = ("position_m", "attitude_deg", "heading_deg")
        names = labels[-len(per_axis):]
        result[str(horizon)] = dict(zip(names, per_axis.tolist()))
    return {"windows": len(errors), "rmse": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="IMRCLab brushed_flights/data directory")
    parser.add_argument("--firmware-dir", type=Path, required=True, help="Bitcraze firmware checkout for the microSD decoder")
    parser.add_argument("--profile", type=Path, default=REFERENCE, help="IMRCLab propulsion RobotSpec")
    parser.add_argument("--integration-hz", type=int, choices=(200, 400), default=400)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot-output", type=Path, help="Output path for the profile with capture-specific trim")
    parser.add_argument("--calibration-capture", type=Path, help="Captured RPM and gyro used to set the profile's rotor gains and trim")
    args = parser.parse_args()

    if bool(args.robot_output) != bool(args.calibration_capture):
        parser.error("--robot-output and --calibration-capture must be used together")
    baseline = RobotSpec.model_validate_json(args.profile.read_text())
    inertia = np.asarray(baseline.inertia_matrix)
    if len(baseline.actuators) != 4 or any(
        act.type != "rotor" or act.axis != [0.0, 0.0, 1.0] or act.coaxial_efficiency != 1.0
        for act in baseline.actuators
    ) or not np.allclose(inertia, np.diag(np.diag(inertia))):
        parser.error("the replay requires four upright rotors and a diagonal inertia matrix")
    if [baseline.actuators[i].drag_torque_sign for i in CATALOG_TO_LOG_ORDER] != CALIBRATION_SPIN.tolist():
        parser.error("the profile's yaw reaction signs must agree with Crazyflie firmware motor order")
    paths = {name: args.data_dir / name for name in (*TRAINING, *TEST)}
    flights = {name: Flight.load(path, args.firmware_dir) for name, path in paths.items()}
    train = [flights[name] for name in TRAINING]
    alignment = fit_marker_alignment(train)
    fitted = fit_dynamics(train, baseline, alignment)
    legacy = fit_dynamics(train, reverse_yaw_reaction(baseline), alignment)
    scores = {}
    trims = {}
    for name in TEST:
        scores[name], trim = flight_errors(flights[name], baseline, fitted, legacy, alignment, args.integration_hz)
        trims[name] = trim.tolist()
        print(f"{name}: {len(scores[name]['propulsion_only'])} replay windows", flush=True)
    result = {
        "dataset": DATASET,
        "training_flights": TRAINING,
        "held_out_flights": TEST,
        "flight_hashes": {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
        "profile_hash": sha256(args.profile.read_bytes()).hexdigest(),
        "body_to_marker_rotation_vector_deg": alignment.as_rotvec(degrees=True).tolist(),
        "fitted_inertia_kg_m2": np.diag(fitted.inertia_matrix).tolist(),
        "rotor_flapping_moment_s": fitted.rotor_flapping_moment_s,
        "angular_drag_nm_per_radps": fitted.angular_drag_nm_per_radps,
        "yaw_torque_per_thrust_m": fitted.actuators[0].torque_coeff_kq / fitted.actuators[0].thrust_coeff_kt,
        "legacy_yaw_torque_per_thrust_m": legacy.actuators[0].torque_coeff_kq / legacy.actuators[0].thrust_coeff_kt,
        "yaw_reaction_signs_m1_through_m4": CALIBRATION_SPIN.tolist(),
        "rotor_inertia_prior_kg_m2": fitted.actuators[0].rotor_inertia_kgm2,
        "integration_hz": args.integration_hz,
        "prefix_trim_per_flight_m": trims,
        "trim_history_s": TRIM_HISTORY_S,
        "all": {case: summary(np.concatenate([scores[name][case] for name in TEST])) for case in scores[TEST[0]]},
        "per_flight": {name: {case: summary(errors) for case, errors in cases.items()} for name, cases in scores.items()},
    }

    if args.calibration_capture:
        capture = Flight.load(args.calibration_capture, args.firmware_dir)
        speed, gains = rotor_speeds(capture, baseline)
        end = capture.calibration_end_s
        trim = trim_per_thrust(capture, fitted, alignment, speed, end - PREFIX_FIT_S, end)
        calibrated = apply_trim(fitted, trim, gains)
        args.robot_output.parent.mkdir(parents=True, exist_ok=True)
        args.robot_output.write_text(calibrated.model_dump_json(indent=2) + "\n")
        result["profile_calibration_capture"] = {
            "filename": args.calibration_capture.name,
            "sha256": sha256(args.calibration_capture.read_bytes()).hexdigest(),
            "moment_per_thrust_m": trim.tolist(),
            "max_rpm_at_reference_voltage": gains.tolist(),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
