"""Fit separate duty and terminal-voltage exponents to NanoBench flight logs."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation, Slerp

from backend.physics.engine import PhysicsEngine
from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_nanobench import (
    DATASET_URL, DT, LOG_DELAY_S, SUBSTEPS, FlightSegment, lab_environment, read_segments,
)
from backend.scripts.calibrate_nanobench_thrust import WINDOW_S, scale_propulsion, validate_actuators


REFERENCE = Path(__file__).resolve().parents[2] / "docs/sim2real/nanobench.robotspec.json"
STEP = DT / SUBSTEPS
WINDOW_STEPS = round(WINDOW_S / DT)
WINDOW_TICKS = WINDOW_STEPS * SUBSTEPS
LOW_VOLTAGE_V = 3.4
VARIANTS = {
    "reference": (), "gain_only": (0,), "duty_only": (0, 1), "voltage_only": (0, 2), "independent": (0, 1, 2),
}
PROFILE_LABELS = {
    "gain_only": "Shared Thrust Fit", "duty_only": "Duty-Cycle Fit", "voltage_only": "Voltage Fit",
    "independent": "Duty and Voltage Fit",
}


@dataclass
class VerticalReplay:
    duty: np.ndarray
    voltage_fraction: np.ndarray
    thrust_projection: np.ndarray
    external: np.ndarray
    observed: np.ndarray
    window_ticks: np.ndarray
    window_voltage_v: np.ndarray


class PropulsionReplay:
    """Evaluate the vertical force with the attitude and airflow measured in flight."""

    def __init__(self, engine: PhysicsEngine) -> None:
        self.engine = engine
        robot = engine.robot
        validate_actuators(robot)
        duty = robot.actuators[0].pwm_speed_exponent
        voltage = robot.actuators[0].voltage_speed_exponent or duty
        for act in robot.actuators:
            if (
                act.axis != [0.0, 0.0, 1.0] or act.pwm_speed_exponent != duty
                or (act.voltage_speed_exponent or duty) != voltage
                or act.motor_tau_down_s != act.motor_time_constant_s
            ):
                raise ValueError("The batch fit requires parallel rotors, common PWM exponents, and symmetric motor lag")
        self.reference = np.array([1.0, duty, voltage])
        self.pivot = np.array([0.82, 3.5 / robot.battery.max_voltage_v])
        self.decay = np.exp(-STEP / np.array([act.motor_time_constant_s for act in robot.actuators]))
        self.rated_thrust_per_mass = np.array([
            act.coaxial_efficiency * act.thrust_coeff_kt * (act.max_rpm * np.pi / 30) ** 2
            for act in robot.actuators
        ]) * engine._rotor_density_scale() / engine.total_mass
        self.flapping = np.array([act.blade_flapping_coeff for act in robot.actuators])

    def prepare(self, segment: FlightSegment) -> VerticalReplay | None:
        starts = []
        next_start = 0
        for index in np.flatnonzero(segment.airborne_windows(WINDOW_STEPS)):
            if index >= next_start:
                starts.append(index)
                next_start = index + WINDOW_STEPS
        if not starts:
            return None

        engine = self.engine
        robot = engine.robot
        ticks = (np.arange((len(segment.t) - 1) * SUBSTEPS) + 0.5) * STEP
        duty = np.column_stack([
            np.interp(ticks - LOG_DELAY_S, segment.t, motor) for motor in segment.pwm.T
        ])
        voltage = np.interp(ticks, segment.t, segment.voltage)
        attitudes = Slerp(segment.t, Rotation.from_quat(segment.quat[:, [1, 2, 3, 0]]))(ticks)
        velocity = np.column_stack([np.interp(ticks, segment.t, axis) for axis in segment.vel.T])
        airflow = attitudes.inv().apply(velocity)
        world_z = attitudes.as_matrix()[:, 2, :]
        quadratic = 0.5 * engine._effective_rho * np.array(robot.drag_coeffs) * np.array(robot.frontal_areas_m2)
        linear = np.array(robot.linear_drag_n_per_mps or (0.0, 0.0, 0.0))
        drag = -airflow * (linear + quadratic * np.abs(airflow))
        external = np.sum(world_z * drag, axis=1) / engine.total_mass - engine.env.physics.gravity_mps2
        lateral = np.sum(world_z[:, :2] * airflow[:, :2], axis=1)
        thrust_projection = (world_z[:, 2:] - lateral[:, None] * self.flapping) * self.rated_thrust_per_mass
        indices = np.array(starts)
        window_ticks = indices[:, None] * SUBSTEPS + np.arange(WINDOW_TICKS)
        observed = (segment.vel[indices + WINDOW_STEPS, 2] - segment.vel[indices, 2]) / WINDOW_S
        return VerticalReplay(
            duty, np.clip(voltage / robot.battery.max_voltage_v, 0, 1), thrust_projection,
            external[window_ticks].mean(axis=1), observed, window_ticks, voltage[window_ticks].mean(axis=1),
        )

    def rated_gain(self, params: np.ndarray) -> float:
        return float(params[0] * np.prod(self.pivot ** (2 * (self.reference[1:] - params[1:]))))

    def errors(self, replay: VerticalReplay, params: np.ndarray) -> np.ndarray:
        _, duty, voltage = params
        targets = replay.duty ** duty * replay.voltage_fraction[:, None] ** voltage
        filtered = np.column_stack([
            lfilter([1 - decay], [1, -decay], target, zi=[decay * target[0]])[0]
            for decay, target in zip(self.decay, targets.T)
        ])
        propulsion = np.sum(replay.thrust_projection * filtered ** 2, axis=1)
        return self.rated_gain(params) * propulsion[replay.window_ticks].mean(axis=1) + replay.external - replay.observed

    def load(self, paths: list[Path]) -> dict[str, list[VerticalReplay]]:
        traces = {}
        for path in paths:
            prepared = [self.prepare(segment) for segment in read_segments(path)]
            traces[path.stem] = [replay for replay in prepared if replay is not None]
            if not traces[path.stem]:
                raise ValueError(f"{path.name} contains no uninterrupted airborne half-second windows")
        return traces


def fit(replay: PropulsionReplay, traces: dict[str, list[VerticalReplay]], active: tuple[int, ...]) -> np.ndarray:
    if not active:
        return replay.reference.copy()
    indices = list(active)
    lower, upper = np.array([0.78, 0.45, 0.35]), np.array([1.30, 1.35, 1.40])
    flight_weights = {name: np.sqrt(100 / sum(len(t.observed) for t in group)) for name, group in traces.items()}

    def residual(candidate: np.ndarray) -> np.ndarray:
        params = replay.reference.copy()
        params[indices] = candidate
        return np.concatenate([
            flight_weights[name] * replay.errors(trace, params)
            for name, group in traces.items() for trace in group
        ])

    result = least_squares(
        residual, replay.reference[indices], bounds=(lower[indices], upper[indices]),
        loss="soft_l1", f_scale=0.3, ftol=1e-7,
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("NanoBench propulsion fit did not converge")
    params = replay.reference.copy()
    params[indices] = result.x
    return params


def score(replay: PropulsionReplay, traces: dict[str, list[VerticalReplay]], params: np.ndarray) -> dict:
    flights = {}
    for name, group in traces.items():
        error = np.concatenate([replay.errors(trace, params) for trace in group])
        voltage = np.concatenate([trace.window_voltage_v for trace in group])
        low = error[voltage < LOW_VOLTAGE_V]
        flights[name] = {
            "windows": len(error), "rmse_mps2": float(np.sqrt(np.mean(error ** 2))),
            "bias_mps2": float(error.mean()), "voltage_range_v": [float(voltage.min()), float(voltage.max())],
            "low_voltage_windows": len(low), "low_voltage_rmse_mps2": float(np.sqrt(np.mean(low ** 2))) if len(low) else None,
        }
    return flights


def aggregate(flights: dict) -> dict:
    values = list(flights.values())
    windows = sum(flight["windows"] for flight in values)
    low_windows = sum(flight["low_voltage_windows"] for flight in values)
    return {
        "flights": len(values), "windows": windows,
        "window_rmse_mps2": float(np.sqrt(sum(v["windows"] * v["rmse_mps2"] ** 2 for v in values) / windows)),
        "flight_balanced_rmse_mps2": float(np.sqrt(np.mean([v["rmse_mps2"] ** 2 for v in values]))),
        "low_voltage_windows": low_windows,
        "low_voltage_rmse_mps2": (float(np.sqrt(sum(
            v["low_voltage_windows"] * v["low_voltage_rmse_mps2"] ** 2 for v in values if v["low_voltage_windows"]
        ) / low_windows)) if low_windows else None),
    }


def export_profile(reference: RobotSpec, replay: PropulsionReplay, params: np.ndarray, variant: str) -> RobotSpec:
    model = scale_propulsion(reference, replay.rated_gain(params))
    for act in model.actuators:
        act.pwm_speed_exponent = float(params[1])
        act.voltage_speed_exponent = float(params[2])
    return model.model_copy(update={
        "id": f"crazyflie_21_nanobench_{variant}",
        "name": f"Crazyflie 2.1 (NanoBench Lab) · {PROFILE_LABELS[variant]}",
        "description": "40.85 g NanoBench lab profile with propulsion estimated from synchronized flight logs.",
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, nargs="+", required=True)
    parser.add_argument("--test", type=Path, nargs="+", required=True)
    parser.add_argument("--confirmation", type=Path, nargs="+", default=[])
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--profile-variant", choices=PROFILE_LABELS, default="duty_only")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    digests = {}
    for path in args.training + args.test + args.confirmation:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.stem in digests or digest in digests.values():
            parser.error(f"Duplicate flight: {path.name}")
        digests[path.stem] = digest
    families = {path.stem: path.stem.split("_", 1)[0] for path in args.training}
    if len(set(families.values())) < 2:
        parser.error("Group validation requires at least two training trajectory families")

    reference = RobotSpec.model_validate_json(args.reference.read_text())
    replay = PropulsionReplay(PhysicsEngine(reference, lab_environment()))
    training = replay.load(args.training)
    fits = {name: fit(replay, training, active) for name, active in VARIANTS.items()}
    cohorts = {"training": training, "test": replay.load(args.test)}
    if args.confirmation:
        cohorts["confirmation"] = replay.load(args.confirmation)

    results = {}
    for name, params in fits.items():
        folds, group_errors = {}, {}
        for family in sorted(set(families.values())):
            fit_group = {key: trace for key, trace in training.items() if families[key] != family}
            holdout = {key: trace for key, trace in training.items() if families[key] == family}
            fold = fit(replay, fit_group, VARIANTS[name])
            group_errors.update(score(replay, holdout, fold))
            folds[family] = fold.tolist()
        scores = {label: score(replay, traces, params) for label, traces in cohorts.items()}
        scores["cross_validation"] = group_errors
        results[name] = {
            "gain_at_pivot": float(params[0]), "duty_exponent": float(params[1]),
            "voltage_exponent": float(params[2]), "rated_thrust_gain": replay.rated_gain(params),
            "fold_parameters": folds,
            "cohorts": {label: {**aggregate(values), "per_flight": values} for label, values in scores.items()},
        }
        print(name, json.dumps({label: aggregate(values) for label, values in scores.items()}), flush=True)

    report = {
        "dataset": DATASET_URL, "window_s": WINDOW_S, "low_voltage_threshold_v": LOW_VOLTAGE_V,
        "flight_sha256": digests, "exported_variant": args.profile_variant, "variants": results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    robot = export_profile(reference, replay, fits[args.profile_variant], args.profile_variant)
    (args.output_dir / "robot.json").write_text(robot.model_dump_json(indent=2) + "\n")


if __name__ == "__main__":
    main()
