"""Reconstruct rotor speeds from sparse NanoBench motor telemetry for replay."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from backend.physics.control_mixer import compute_allocation_matrix
from backend.schemas.models import RobotSpec


@dataclass(frozen=True)
class MotorLogCalibration:
    command_shift_s: float
    torque_time_s: float
    fast_gains: tuple[float, float, float]
    slow_gains: tuple[float, float, float]

    def __post_init__(self) -> None:
        if not math.isfinite(self.command_shift_s) or self.command_shift_s < 0:
            raise ValueError("The command shift must be finite and causal")
        if not math.isfinite(self.torque_time_s) or self.torque_time_s <= 0:
            raise ValueError("The moment filter time constant must be finite and positive")
        for gains in (self.fast_gains, self.slow_gains):
            if len(gains) != 3 or not all(0.0 <= gain <= 1.0 for gain in gains):
                raise ValueError("Moment gains must contain three values between zero and one")


def split_moments(moments: np.ndarray, dt: float, time_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Split the moments using a causal low-pass filter and its residual."""
    decay = math.exp(-dt / time_s)
    slow = lfilter([1.0 - decay], [1.0, -decay], moments, axis=0, zi=decay * moments[:1])[0]
    return moments - slow, slow


class RotorMoments:
    def __init__(self, robot: RobotSpec) -> None:
        if len(robot.actuators) != 4 or any(
            act.type != "rotor" or act.coaxial_efficiency != 1.0 or not np.allclose(act.axis, [0, 0, 1])
            for act in robot.actuators
        ):
            raise ValueError("Motor-log reconstruction requires four parallel, non-coaxial rotors")
        allocation, rank = compute_allocation_matrix(robot)
        if rank != 4:
            raise ValueError("Motor-log reconstruction requires independent collective and moment control")
        self.allocation = allocation[2:]
        self.inverse = np.linalg.inv(self.allocation)
        self.rated_speeds = np.array([act.max_rpm for act in robot.actuators]) * math.tau / 60.0

    def wrench(self, rotor_speeds: np.ndarray) -> np.ndarray:
        squared = (rotor_speeds / self.rated_speeds) ** 2
        return np.einsum("ni,ji->nj", squared, self.allocation)

    def reconstruct(self, rotor_speeds: np.ndarray, dt: float, calibration: MotorLogCalibration) -> np.ndarray:
        observed = np.clip((rotor_speeds / self.rated_speeds) ** 2, 0.0, 1.0)
        wrench = np.einsum("ni,ji->nj", observed, self.allocation)
        fast, slow = split_moments(wrench[:, 1:], dt, calibration.torque_time_s)
        wrench[:, 1:] = fast * calibration.fast_gains + slow * calibration.slow_gains
        proposed = np.einsum("ni,ji->nj", wrench, self.inverse)

        # Both ends of the blend produce the same collective. Limit the
        # correction to the portion that each rotor can produce.
        change = proposed - observed
        headroom = np.where(change > 0, 1.0 - observed, observed)
        limits = np.divide(headroom, np.abs(change), out=np.full_like(change, np.inf), where=change != 0)
        blend = np.minimum(1.0, limits.min(axis=1, keepdims=True))
        return self.rated_speeds * np.sqrt(np.clip(observed + blend * change, 0.0, 1.0))
