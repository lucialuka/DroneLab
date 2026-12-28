"""Estimate thrust lag and replay motor telemetry from the ARPL Crazyflie 2.1 logs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares, minimize_scalar

from backend.scripts.export_crazyflie_motor_capture import GYRO_AXES, MOTORS, read_capture
from backend.scripts.refine_nanobench import _quat_step


DATASET = "https://github.com/arplaboratory/data-driven-system-identification/tree/2d267dd07b4262f579ee223d20b26a6dc9d17147/logs_crazyflie"
MASS_KG = 0.027
THRUST_TRAIN = (35.0, 50.0)
THRUST_TEST = (50.0, 65.0)
ROTATION_TRAIN = {"log15": (55.0, 72.5), "log16": (32.0, 38.0)}
ROTATION_TEST = {"log15": (72.5, 90.0), "log16": (45.0, 49.0)}
HORIZONS_S = (0.1, 0.25, 0.5)
PHASES = (0.0, 0.25, 0.5, 0.75)
# Bitcraze motor order in the forward-left-up frame. Column Z is the yaw reaction sign.
ROTOR_GEOMETRY = np.array([[-0.028, -0.028, -1], [-0.028, 0.028, 1],
                          [0.028, 0.028, -1], [0.028, -0.028, 1]])


@dataclass
class Capture:
    t: np.ndarray
    duty: np.ndarray
    rate: np.ndarray
    specific_force_z: np.ndarray

    @classmethod
    def load(cls, path: Path, firmware_dir: Path) -> Capture:
        event = read_capture(path, firmware_dir)
        t = np.asarray(event["timestamp"], dtype=float) / 1000.0
        duty = np.column_stack([event[f"motor.{motor}"] for motor in MOTORS]) / 65536.0
        rate = np.radians(np.column_stack([event[f"gyro.{axis}"] for axis in GYRO_AXES]))
        force = np.array(event["acc.z"]) * 9.81
        if len(t) < 2 or np.any(np.diff(t) <= 0.0) or not np.isfinite(t).all():
            raise ValueError(f"{path.name} requires strictly increasing onboard timestamps")
        if not np.isfinite(np.column_stack((duty, rate, force))).all() or np.any((duty < 0) | (duty >= 1)):
            raise ValueError(f"{path.name} has invalid PWM or IMU measurements")
        return cls(t, duty, rate, force)


def motor_state(t: np.ndarray, duty: np.ndarray, tau_s: float, *, fall_tau_s: float | None = None) -> np.ndarray:
    """Integrate the first-order model on the onboard clock with held PWM."""
    if tau_s == 0.0:
        return duty
    state = np.empty_like(duty)
    state[0] = duty[0]
    intervals = np.diff(t)
    rise = np.exp(-intervals / tau_s)
    fall = np.exp(-intervals / fall_tau_s) if fall_tau_s and fall_tau_s > 0.0 and fall_tau_s != tau_s else None
    for index, alpha in enumerate(rise):
        command = duty[index]
        if fall is not None:
            alpha = np.where(np.abs(command) < np.abs(state[index]), fall[index], alpha)
        state[index + 1] = command + alpha * (state[index] - command)
    return state


def rms(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(error ** 2)))


def in_interval(t: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    return (t >= bounds[0]) & (t < bounds[1])


def thrust_fit(capture: Capture, tau_s: float) -> tuple[np.ndarray, float]:
    end = int(np.searchsorted(capture.t, THRUST_TRAIN[1]))
    mask = in_interval(capture.t[:end], THRUST_TRAIN)
    state = motor_state(capture.t[:end], capture.duty[:end], tau_s)[mask]
    basis = np.column_stack((np.full(len(state), 4.0), state.sum(axis=1), (state ** 2).sum(axis=1)))
    target = MASS_KG * capture.specific_force_z[:end][mask]
    coeff, _, rank, _ = np.linalg.lstsq(basis, target, rcond=None)
    if rank < basis.shape[1]:
        raise ValueError("Collective calibration needs a varying command throughout the training interval")
    return coeff, rms((basis @ coeff - target) / MASS_KG)


def rotor_loads(capture: Capture, tau_s: float, coeff: np.ndarray, duty: np.ndarray) -> np.ndarray:
    thrust = np.polynomial.polynomial.polyval(motor_state(capture.t, duty, tau_s), coeff)
    return np.column_stack((thrust @ ROTOR_GEOMETRY, thrust.sum(axis=1)))


def window_indices(t: np.ndarray, bounds: tuple[float, float], horizon: float,
                   stride: float) -> tuple[np.ndarray, np.ndarray]:
    starts = np.searchsorted(t, np.arange(bounds[0], bounds[1] - horizon + 1e-9, stride))
    starts = starts[starts < len(t)]
    ends = np.searchsorted(t, t[starts] + horizon)
    keep = (ends < len(t)) & (t[np.minimum(ends, len(t) - 1)] <= bounds[1])
    if not np.any(keep):
        raise ValueError(f"Capture has no complete windows in {bounds}")
    return starts[keep], ends[keep]


@dataclass
class AngularModel:
    inertia: np.ndarray
    drag: np.ndarray
    trim: np.ndarray
    yaw_ratio: float

    @classmethod
    def from_fit(cls, params: np.ndarray) -> AngularModel:
        ix, iy, yaw = params[:3]
        inertia = np.array([ix, iy, 1.832 * (ix + iy) / 2.0]) * 1e-5
        return cls(inertia, params[3:6] * 1e-5, params[6:] * 1e-3, float(yaw * 1e-3))

    def moments(self, loads: np.ndarray) -> np.ndarray:
        return loads[:, :3] * [1.0, 1.0, self.yaw_ratio] + loads[:, 3:4] * self.trim


def fit_angular(captures: dict[str, Capture], loads: dict[str, np.ndarray]) -> AngularModel:
    batches = []
    for name, bounds in ROTATION_TRAIN.items():
        capture = captures[name]
        rate_products = capture.rate[:, [1, 2, 0]] * capture.rate[:, [2, 0, 1]]
        regressors = np.column_stack((loads[name], capture.rate, rate_products))
        integrated = cumulative_trapezoid(regressors, capture.t, axis=0, initial=0.0)
        # Each flight excites a different axis group. The other axes still constrain the fit.
        weights = np.array([1.0, 1.0, 0.22] if name == "log15" else [0.22, 0.22, 1.0])
        for horizon in (0.04, 0.12, 0.25):
            start, end = window_indices(capture.t, bounds, horizon, 0.035)
            batches.append((integrated[end] - integrated[start], capture.rate[end] - capture.rate[start], weights))

    def residual(params: np.ndarray) -> np.ndarray:
        model = AngularModel.from_fit(params)
        coupling = model.inertia[[1, 2, 0]] - model.inertia[[2, 0, 1]]
        errors = []
        for integrated, measured_change, weights in batches:
            torque_impulse = model.moments(integrated) - integrated[:, 4:7] * model.drag
            predicted_change = (torque_impulse + integrated[:, 7:] * coupling) / model.inertia
            errors.append(((predicted_change - measured_change) * weights).ravel())
        return np.concatenate(errors)

    result = least_squares(
        residual, [1.4, 1.4, 4.548, 0.1, 0.1, 0.1, 0, 0, 0],
        bounds=([0.6, 0.6, 0.1, 0, 0, 0, -3, -3, -1], [4, 4, 12, 12, 12, 12, 3, 3, 1]),
        loss="soft_l1", f_scale=0.4,
    )
    if not result.success:
        raise ValueError("Angular calibration did not converge")
    return AngularModel.from_fit(result.x)


def replay_window_errors(capture: Capture, torque: np.ndarray, model: AngularModel,
                         bounds: tuple[float, float], horizon: float) -> tuple[np.ndarray, np.ndarray]:
    start, end = window_indices(capture.t, bounds, horizon, horizon)
    t, rate = capture.t, capture.rate
    index = start
    simulated_rate = rate[start].copy()
    simulated_attitude = np.tile([1.0, 0.0, 0.0, 0.0], (len(start), 1))
    gyro_attitude = simulated_attitude.copy()
    constant_rate_attitude = simulated_attitude.copy()

    def angular_acceleration(moment: np.ndarray, omega: np.ndarray) -> np.ndarray:
        return (moment - model.drag * omega - np.cross(omega, model.inertia * omega)) / model.inertia

    for _ in range(np.max(end - start)):
        following = np.minimum(index + 1, end)
        dt = (t[following] - t[index])[:, None]
        mid_rate = simulated_rate + 0.5 * dt * angular_acceleration(torque[index], simulated_rate)
        mid_torque = 0.5 * (torque[index] + torque[following])
        simulated_attitude = _quat_step(simulated_attitude, mid_rate, dt)
        simulated_rate += dt * angular_acceleration(mid_torque, mid_rate)
        gyro_attitude = _quat_step(gyro_attitude, 0.5 * (rate[index] + rate[following]), dt)
        constant_rate_attitude = _quat_step(constant_rate_attitude, rate[start], dt)
        index = following

    def errors(attitude: np.ndarray, predicted_rate: np.ndarray) -> np.ndarray:
        cosine = np.abs(np.sum(attitude * gyro_attitude, axis=1)).clip(0.0, 1.0)
        angle = np.degrees(2.0 * np.arccos(cosine))
        return np.column_stack((angle, np.linalg.norm(predicted_rate - rate[end], axis=1)))

    return errors(simulated_attitude, simulated_rate), errors(constant_rate_attitude, rate[start])


def replay_metrics(captures: dict[str, Capture], loads: dict[str, np.ndarray], model: AngularModel) -> dict:
    torque = {name: model.moments(values) for name, values in loads.items()}

    def score(errors: np.ndarray) -> dict:
        return {"windows": len(errors), "relative_attitude_rmse_deg": rms(errors[:, 0]),
                "body_rate_rmse_radps": rms(errors[:, 1])}

    report = {}
    for horizon in HORIZONS_S:
        per_flight = {name: replay_window_errors(captures[name], torque[name], model, bounds, horizon)
                      for name, bounds in ROTATION_TEST.items()}
        report[str(round(horizon * 1000))] = {
            "all": score(np.concatenate([values[0] for values in per_flight.values()])),
            "constant_rate": score(np.concatenate([values[1] for values in per_flight.values()])),
            "per_flight": {name: score(values[0]) for name, values in per_flight.items()},
        }
    return report


def downsample_commands(capture: Capture, hz: int, phase: float, *, mean: bool) -> np.ndarray:
    """Reapply coarse motor logs on the original clock so IMU scoring stays identical."""
    t, duty = capture.t, capture.duty
    start = t[0] - phase / hz
    edges = start + np.arange(int((t[-1] - start) * hz) + 2) / hz
    indices = np.minimum(np.searchsorted(t, edges[:-1]), len(t) - 1)
    commands = duty[indices].copy()
    if mean:
        # Integrate the zero-order-held commands across each bin, including part of the edge ticks.
        clipped = edges.clip(t[0], t[-1])
        most_recent = np.searchsorted(t, clipped, side="right") - 1
        integral = np.vstack((np.zeros(4), np.cumsum(duty[:-1] * np.diff(t)[:, None], axis=0)))
        edge_integral = integral[most_recent] + (clipped - t[most_recent])[:, None] * duty[most_recent]
        widths = np.diff(clipped)
        valid = widths > 0
        commands[valid] = np.diff(edge_integral, axis=0)[valid] / widths[valid, None]
    sample_to_bin = np.searchsorted(edges, t, side="right") - 1
    return commands[sample_to_bin]


def benchmark(paths: dict[str, Path], firmware_dir: Path) -> dict:
    captures = {name: Capture.load(path, firmware_dir) for name, path in paths.items()}
    collective = captures["log10"]
    selected = minimize_scalar(lambda tau: thrust_fit(collective, tau)[1], bounds=(0.001, 0.18),
                               method="bounded", options={"xatol": 0.0002})
    if not selected.success:
        raise ValueError("Thrust lag search did not converge")
    curves = {}
    for label, tau in (("instantaneous", 0.0), ("nanobench_lag", 0.012),
                       ("published_lag", 0.072), ("fitted_lag", float(selected.x))):
        coeff, train_error = thrust_fit(collective, tau)
        predicted = rotor_loads(collective, tau, coeff, collective.duty)[:, 3] / MASS_KG
        test = in_interval(collective.t, THRUST_TEST)
        error = predicted - collective.specific_force_z
        curves[label] = {
            "tau_s": tau, "per_rotor_thrust_coefficients_n": coeff.tolist(),
            "training_rmse_mps2": train_error, "test_rmse_mps2": rms(error[test]),
            "test_powered_rmse_mps2": rms(error[test & np.any(collective.duty > 0.0, axis=1)]),
        }

    rotation = {}
    angular_models = {}
    for label in ("nanobench_lag", "fitted_lag"):
        tau = curves[label]["tau_s"]
        coeff = np.asarray(curves[label]["per_rotor_thrust_coefficients_n"])
        loads = {name: rotor_loads(captures[name], tau, coeff, captures[name].duty) for name in ROTATION_TEST}
        model = fit_angular(captures, loads)
        angular_models[label] = model
        rotation[label] = {"inertia_kgm2": model.inertia.tolist(), "angular_drag_nm_per_radps": model.drag.tolist(),
                           "trim_m": model.trim.tolist(), "yaw_ratio_m": model.yaw_ratio,
                           "native_pwm": replay_metrics(captures, loads, model)}

    tau = curves["fitted_lag"]["tau_s"]
    coeff = np.asarray(curves["fitted_lag"]["per_rotor_thrust_coefficients_n"])
    model = angular_models["fitted_lag"]
    decimation = {}
    for hz in (27, 50, 100):
        for mean in (False, True):
            trials = {}
            for phase in PHASES:
                loads = {name: rotor_loads(captures[name], tau, coeff,
                                           downsample_commands(captures[name], hz, phase, mean=mean))
                         for name in ROTATION_TEST}
                metrics = replay_metrics(captures, loads, model)
                trials[str(phase)] = {horizon: values["all"] for horizon, values in metrics.items()}
            decimation[f"{hz}_hz_{'interval_mean' if mean else 'snapshot'}"] = trials

    return {
        "dataset": DATASET,
        "mass_kg": MASS_KG,
        "captures": {name: {"sha256": sha256(paths[name].read_bytes()).hexdigest(), "samples": len(capture.t),
                            "median_rate_hz": float(1 / np.median(np.diff(capture.t))),
                            "maximum_gap_ms": float(1000 * np.diff(capture.t).max())}
                     for name, capture in captures.items()},
        "training_intervals_s": {"log10": THRUST_TRAIN, **ROTATION_TRAIN},
        "test_intervals_s": {"log10": THRUST_TEST, **ROTATION_TEST},
        "thrust": curves,
        "angular_replay": rotation,
        "decimated_pwm": decimation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path, help="Directory containing log10, log15, and log16")
    parser.add_argument("--firmware-dir", type=Path, required=True, help="Trusted Bitcraze firmware checkout")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = {name: args.log_dir / name for name in ("log10", "log15", "log16")}
    try:
        result = benchmark(paths, args.firmware_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
