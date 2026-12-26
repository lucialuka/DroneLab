"""Fit DroneLab's translational dynamics to the NanoDrone v1.0 flight benchmark."""

from __future__ import annotations

import argparse
import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from backend.catalog.robot_catalog import get_robot_by_id
from backend.physics.constants import RHO_STD
from backend.physics.engine import PhysicsEngine
from backend.schemas.models import EnvironmentSpec, PhysicsParams, RobotSpec


DT = 0.01
FIT_STEPS = 10
HORIZON_STEPS = (10, 25, 50)
MASS_KG = 0.045
INERTIA_KGM2 = [2.3951e-5, 2.3951e-5, 3.2347e-5]
WIND = np.zeros(3)
DATASET_URL = "https://github.com/idsia-robotics/nanodrone-sysid-benchmark/releases/tag/v1.0"


@dataclass
class Flight:
    name: str
    pos: np.ndarray
    vel: np.ndarray
    quat: np.ndarray
    omega: np.ndarray
    motors: np.ndarray


def read_flights(archive: Path, split: str) -> list[Flight]:
    columns = (
        "t", "x", "y", "z", "vx", "vy", "vz", "qw", "qx", "qy", "qz", "wx", "wy", "wz",
        "m1_rads", "m2_rads", "m3_rads", "m4_rads",
    )
    flights = []
    with ZipFile(archive) as source:
        for name in sorted(source.namelist()):
            if not name.startswith(f"{split}/") or not name.endswith(".csv"):
                continue
            with source.open(name) as file, io.TextIOWrapper(file, encoding="utf-8") as decoded:
                header = next(csv.reader(decoded))
                try:
                    indices = [header.index(column) for column in columns]
                    values = np.loadtxt(decoded, delimiter=",", usecols=indices, ndmin=2)
                except ValueError as exc:
                    raise ValueError(f"Invalid flight columns or samples in {name}") from exc

            if (
                len(values) <= max(HORIZON_STEPS)
                or not np.all(np.isfinite(values))
                or not np.allclose(np.diff(values[:, 0]), DT, rtol=0, atol=1e-6)
                or not np.all(np.abs(np.linalg.norm(values[:, 7:11], axis=1) - 1.0) < 1e-3)
                or np.any(values[:, 14:18] < 0)
            ):
                raise ValueError(f"Expected a finite, synchronized 100 Hz flight in {name}")
            quat = values[:, 7:11].copy()
            quat /= np.linalg.norm(quat, axis=1, keepdims=True)
            # Make adjacent quaternions continuous for interpolation during replay.
            flips = np.where(np.sum(quat[:-1] * quat[1:], axis=1) < 0, -1.0, 1.0)
            quat[1:] *= np.cumprod(flips)[:, None]
            flights.append(Flight(name, values[:, 1:4], values[:, 4:7], quat, values[:, 11:14], values[:, 14:18]))
    if not flights:
        raise ValueError(f"The benchmark ZIP contains no {split} flights")
    return flights


def lab_environment() -> EnvironmentSpec:
    return EnvironmentSpec(
        id="nanodrone_lab",
        name="NanoDrone benchmark lab",
        description="Still-air motion capture replay with measured attitude and rotor speed.",
        physics=PhysicsParams(
            wind_mps=WIND.tolist(),
            turbulence_intensity=0,
            humidity_pct=0,
            ground_effect_enabled=False,
            vortex_ring_enabled=False,
        ),
    )


def _flight_mean(values: np.ndarray) -> np.ndarray:
    """Trapezoidal mean over each fitting window within one flight."""
    impulses = 0.5 * (values[:-1] + values[1:])
    integral = np.concatenate((np.zeros_like(values[:1]), np.cumsum(impulses, axis=0)))
    return (integral[FIT_STEPS:] - integral[:-FIT_STEPS]) / FIT_STEPS


def fit_forces(flights: list[Flight], engine: PhysicsEngine, *, fit_drag: bool) -> np.ndarray:
    """Fit shared rotor thrust, lateral flapping, and axial drag to logged velocity changes."""
    rho = engine._effective_rho
    density_scale = rho / RHO_STD
    body_drag = 0.5 * rho * np.asarray(engine.robot.drag_coeffs) * np.asarray(engine.robot.frontal_areas_m2)
    nominal_flap = engine.robot.actuators[0].blade_flapping_coeff
    gravity = np.array([0.0, 0.0, engine.env.physics.gravity_mps2])
    predictors = []
    targets = []
    for flight in flights:
        world_from_body = Rotation.from_quat(flight.quat[:, [1, 2, 3, 0]])
        body_vel = world_from_body.inv().apply(flight.vel)
        thrust = np.zeros_like(body_vel)
        thrust[:, 2] = density_scale * np.sum(flight.motors ** 2, axis=1)
        flap = np.zeros_like(body_vel)
        flap[:, :2] = -thrust[:, 2:] * body_vel[:, :2]
        axial_drag = np.zeros_like(body_vel)
        axial_drag[:, 2] = -body_vel[:, 2]
        quadratic = world_from_body.apply(-body_drag * body_vel * np.abs(body_vel))
        basis = (thrust, flap, axial_drag) if fit_drag else (thrust + nominal_flap * flap,)
        predictors.append(np.stack([_flight_mean(world_from_body.apply(col)) for col in basis], axis=-1))
        dv = (flight.vel[FIT_STEPS:] - flight.vel[:-FIT_STEPS]) / (DT * FIT_STEPS)
        targets.append(engine.total_mass * (dv + gravity) - _flight_mean(quadratic))

    matrix = np.concatenate(predictors).reshape(-1, len(basis))
    target = np.concatenate(targets).ravel()
    scale = np.linalg.norm(matrix, axis=0)
    if np.any(scale == 0):
        raise ValueError("Training flights need variation in thrust and body-frame velocity")
    normalized = matrix / scale
    fitted, _, rank, _ = np.linalg.lstsq(normalized, target, rcond=None)
    if rank != len(scale):
        raise ValueError("Training flights need variation in thrust and body-frame velocity")
    if np.any(fitted < 0):
        constrained = lsq_linear(normalized, target, bounds=(0.0, np.inf), method="bvls")
        if not constrained.success:
            raise ValueError("Could not fit non-negative aerodynamic coefficients")
        fitted = constrained.x
    coeffs = fitted / scale
    if coeffs[0] <= 0 or not np.all(np.isfinite(coeffs)):
        raise ValueError("Could not fit positive thrust from the training flights")
    return coeffs


def _profile(measured: RobotSpec, coeffs: np.ndarray) -> RobotSpec:
    robot = measured.model_copy(deep=True)
    kt = float(coeffs[0])
    if len(coeffs) == 3:
        flap = float(coeffs[1] / kt)
        if flap > 0.5:
            raise ValueError("Fitted flapping coefficient exceeds the physics model's range")
        robot.linear_drag_n_per_mps = (0.0, 0.0, float(coeffs[2]))
        for act in robot.actuators:
            act.blade_flapping_coeff = flap
    for act in robot.actuators:
        act.thrust_coeff_kt = kt
    return robot


def replay_errors(flight: Flight, engine: PhysicsEngine | None) -> np.ndarray:
    """Return window × horizon × (position, velocity) squared vector errors."""
    largest = max(HORIZON_STEPS)
    starts = range(0, len(flight.pos) - largest, largest)
    if engine is None:
        start = np.array(starts)
        steps = np.array(HORIZON_STEPS)
        end = start[:, None] + steps
        pos = flight.pos[start, None] + (DT * steps)[None, :, None] * flight.vel[start, None]
        vel = flight.vel[start, None]
        return np.stack((
            np.sum((pos - flight.pos[end]) ** 2, axis=-1),
            np.sum((vel - flight.vel[end]) ** 2, axis=-1),
        ), axis=-1)

    quat_mid = flight.quat[:-1] + flight.quat[1:]
    quat_mid /= np.linalg.norm(quat_mid, axis=1, keepdims=True)
    omega_mid = 0.5 * (flight.omega[:-1] + flight.omega[1:])
    motors_mid = 0.5 * (flight.motors[:-1] + flight.motors[1:])
    mass = engine.total_mass

    errors = np.zeros((len(starts), len(HORIZON_STEPS), 2))
    for window, start in enumerate(starts):
        pos = flight.pos[start].copy()
        vel = flight.vel[start].copy()
        horizon = 0
        for i in range(start, start + largest):
            force, _, _ = engine._compute_forces_and_torques(
                pos, vel, flight.quat[i], flight.omega[i], flight.motors[i], WIND,
            )
            mid_pos = pos + 0.5 * DT * vel
            mid_vel = vel + 0.5 * DT * force / mass
            mid_force, _, _ = engine._compute_forces_and_torques(
                mid_pos, mid_vel, quat_mid[i], omega_mid[i], motors_mid[i], WIND,
            )
            pos += DT * mid_vel
            vel += DT * mid_force / mass
            if i + 1 - start == HORIZON_STEPS[horizon]:
                errors[window, horizon, 0] = np.sum((pos - flight.pos[i + 1]) ** 2)
                errors[window, horizon, 1] = np.sum((vel - flight.vel[i + 1]) ** 2)
                horizon += 1
    return errors


def _metrics(errors: np.ndarray) -> dict:
    rmse = np.sqrt(np.mean(errors, axis=0))
    return {
        "windows": len(errors),
        "horizons": {
            str(round(i * DT * 1000)): {"position_rmse_m": p, "velocity_rmse_mps": v}
            for i, (p, v) in zip(HORIZON_STEPS, rmse)
        },
    }


def _evaluate(flights: list[Flight], engine: PhysicsEngine | None) -> dict:
    errors = {flight.name: replay_errors(flight, engine) for flight in flights}
    return {
        **_metrics(np.concatenate(list(errors.values()))),
        "flights": {name: _metrics(values) for name, values in errors.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="The NanoDrone v1.0 data.zip benchmark release")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    train = read_flights(args.archive, "train")
    stock = get_robot_by_id("crazyflie_21_brushless")
    if stock is None:
        raise RuntimeError("Crazyflie Brushless is missing from the catalog")
    env = lab_environment()
    measured = stock.model_copy(update={
        "mass_kg": MASS_KG,
        "payload_kg": 0.0,
        "inertia_matrix": np.diag(INERTIA_KGM2).tolist(),
        "derived_metrics": None,
    })
    nominal_engine = PhysicsEngine(measured, env)
    thrust_only = _profile(measured, fit_forces(train, nominal_engine, fit_drag=False))
    thrust_and_drag = _profile(measured, fit_forces(train, nominal_engine, fit_drag=True))
    profile = thrust_and_drag.model_copy(update={
        "id": "crazyflie_21_brushless_nanodrone",
        "name": "Crazyflie Brushless (NanoDrone Lab)",
        "description": "45 g NanoDrone v1.0 configuration with thrust and drag fitted from flight logs.",
    })

    test = read_flights(args.archive, "test")
    profiles = {
        "catalog": stock, "measured_mass": measured, "thrust_only": thrust_only, "thrust_and_drag": profile,
    }
    report = {
        "dataset": DATASET_URL,
        "mode": "translation replay with logged attitude and measured rotor speeds",
        "sample_rate_hz": round(1 / DT),
        "fit_interval_ms": round(FIT_STEPS * DT * 1000),
        "train_flights": {flight.name: len(flight.pos) for flight in train},
        "test_flights": {flight.name: len(flight.pos) for flight in test},
        "parameters": {
            "mass_kg": profile.mass_kg,
            "inertia_kgm2": INERTIA_KGM2,
            "thrust_coeff_kt": profile.actuators[0].thrust_coeff_kt,
            "blade_flapping_coeff": profile.actuators[0].blade_flapping_coeff,
            "linear_drag_n_per_mps": profile.linear_drag_n_per_mps,
        },
        "results": {"constant_velocity": _evaluate(test, None)},
    }
    for name, robot in profiles.items():
        report["results"][name] = _evaluate(test, PhysicsEngine(robot, env))
        print(name, json.dumps(report["results"][name]["horizons"]), flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output_dir / "robot.json").write_text(profile.model_dump_json(indent=2) + "\n")
    (args.output_dir / "environment.json").write_text(env.model_dump_json(indent=2) + "\n")


if __name__ == "__main__":
    main()
