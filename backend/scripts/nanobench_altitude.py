"""Recover the Crazyflie CF2.1 altitude PI integrators from a telemetry prefix."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


POSITION_STEP_S = 0.01
POSITION_KP = 2.0
POSITION_KI = 0.5
VELOCITY_KP = 25.0
VELOCITY_KI = 15.0
VELOCITY_LIMIT_MPS = 1.1
THRUST_SCALE = 1000.0
THRUST_MIN = 20000.0
THRUST_MAX = 65535.0
VELOCITY_OUTPUT_LIMIT = 32767.0 / THRUST_SCALE


@dataclass(frozen=True)
class AltitudeIntegrals:
    position_integral_m_s: float
    velocity_integral_m: float
    prefix_thrust_rmse: float


def fit_altitude_integrals(
    target: np.ndarray, altitude: np.ndarray, vertical_speed: np.ndarray,
    measured_thrust: np.ndarray, hover_thrust: float,
) -> AltitudeIntegrals:
    """Estimate the state before the first sample on the firmware's 100 Hz clock."""
    position_error = target - altitude
    if not np.isfinite(position_error).all() or not np.isfinite(vertical_speed).all():
        raise ValueError("Altitude recovery needs finite pre-handoff position and velocity")
    valid = np.isfinite(measured_thrust) & (measured_thrust >= THRUST_MIN) & (measured_thrust <= THRUST_MAX)
    unclipped = valid & (measured_thrust > THRUST_MIN) & (measured_thrust < THRUST_MAX)
    if np.count_nonzero(unclipped) < 3:
        raise ValueError("Altitude recovery needs at least three unsaturated pre-handoff thrust samples")

    nominal_velocity = POSITION_KP * position_error + POSITION_KI * POSITION_STEP_S * np.cumsum(position_error)
    thrust = measured_thrust[valid] / THRUST_SCALE
    base = hover_thrust / THRUST_SCALE

    def residual(offsets: np.ndarray) -> np.ndarray:
        position_bias, thrust_bias = offsets
        demand = np.clip(nominal_velocity + position_bias, -VELOCITY_LIMIT_MPS, VELOCITY_LIMIT_MPS)
        velocity_error = demand - vertical_speed
        correction = (VELOCITY_KP * velocity_error
                      + VELOCITY_KI * POSITION_STEP_S * np.cumsum(velocity_error) + thrust_bias)
        predicted = base + np.clip(correction, -VELOCITY_OUTPUT_LIMIT, VELOCITY_OUTPUT_LIMIT)
        predicted = np.clip(predicted[valid], THRUST_MIN / THRUST_SCALE, THRUST_MAX / THRUST_SCALE)
        # Weakly constrain the two offsets when the prefix contains limited excitation.
        return np.r_[predicted - thrust, 7.0 * position_bias, 0.28 * thrust_bias]

    fit = least_squares(residual, np.zeros(2), bounds=([-0.5, -25.0], [0.5, 25.0]),
                        loss="soft_l1", f_scale=2.0)
    if not fit.success:
        raise ValueError("Could not recover the altitude controller integrals")
    position_bias, thrust_bias = fit.x.tolist()
    return AltitudeIntegrals(
        position_integral_m_s=position_bias / POSITION_KI,
        velocity_integral_m=thrust_bias / VELOCITY_KI,
        prefix_thrust_rmse=float(THRUST_SCALE * np.sqrt(np.mean(fit.fun[:-2] ** 2))),
    )
