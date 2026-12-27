"""Propulsion-load voltage forecast for the NanoBench brushed Crazyflie."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from backend.schemas.models import RobotSpec


ANCHOR_S = 0.4
MIN_VOLTAGE_V = 2.5
STAND_URL = (
    "https://www.bitcraze.io/documentation/repository/crazyflie-firmware"
    "/master/functional-areas/pwm-to-thrust/#old-measurements-2015"
)
# Fit P = P_idle + c * sum(thrust**1.5) to the four-rotor Bitcraze stand
# measurements, with P_idle fixed to the measured zero-PWM input power.
IDLE_POWER_W = 0.9624
POWER_PER_THRUST_1_5 = 73.330780


def anchor_rows(time: np.ndarray) -> slice:
    """Take the trailing voltage observations, ending at the handoff sample."""
    return slice(np.searchsorted(time, time[-1] - ANCHOR_S, side="right"), None)


@dataclass(frozen=True)
class BatteryFit:
    sag_v_per_a: float
    discharge_v_per_as: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) and value >= 0 for value in (self.sag_v_per_a, self.discharge_v_per_as)):
            raise ValueError("The voltage coefficients must be finite and nonnegative")


class BrushedMotorLoad:
    def __init__(self, model: RobotSpec) -> None:
        if model.battery.cells_s != 1 or len(model.actuators) != 4 or any(
            motor.type != "rotor" or motor.pwm_speed_exponent is None for motor in model.actuators
        ):
            raise ValueError("The voltage forecast requires a single-cell NanoBench motor profile")
        self.full_voltage_v = model.battery.max_voltage_v
        rated_thrust = np.array([
            motor.thrust_coeff_kt * (motor.max_rpm * math.tau / 60.0) ** 2
            for motor in model.actuators
        ])
        self.rated_input_power_w = POWER_PER_THRUST_1_5 * rated_thrust ** 1.5
        self.duty_exponents = 3 * np.array([motor.pwm_speed_exponent for motor in model.actuators])
        self.voltage_exponents = 3 * np.array([
            motor.voltage_speed_exponent or motor.pwm_speed_exponent for motor in model.actuators
        ])

    def current_a(self, duty: np.ndarray, voltage: np.ndarray | float) -> np.ndarray:
        voltage = np.asarray(voltage)
        voltage_fraction = np.minimum(voltage / self.full_voltage_v, 1.0)
        power = self.rated_input_power_w * duty ** self.duty_exponents * (
            voltage_fraction[..., None] ** self.voltage_exponents
        )
        return (IDLE_POWER_W + power.sum(axis=-1)) / voltage

    def electrical_history(
        self, time: np.ndarray, duty: np.ndarray, voltage: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        current = self.current_a(duty, voltage)
        charge = np.r_[0.0, np.cumsum(current[1:] * np.diff(time))]
        return current, charge


class BatteryForecast:
    """Predict voltage from commanded motor load after a short measured prefix."""

    def __init__(
        self, load: BrushedMotorLoad, fit: BatteryFit, time: np.ndarray,
        duty: np.ndarray, voltage: np.ndarray,
    ) -> None:
        self.load = load
        self.fit = fit
        rows = anchor_rows(time)
        current, charge = load.electrical_history(time[rows], duty[rows], voltage[rows])
        self.charge_as = 0.0
        self.reference_v = float(np.mean(
            voltage[rows] + fit.sag_v_per_a * current
            + fit.discharge_v_per_as * (charge - charge[-1])
        ))
        self.voltage_v = self.loaded_voltage(float(current[-1]))

    def loaded_voltage(self, current_a: float) -> float:
        loaded = (self.reference_v - self.fit.sag_v_per_a * current_a
                  - self.fit.discharge_v_per_as * self.charge_as)
        return max(MIN_VOLTAGE_V, min(self.load.full_voltage_v, loaded))

    def advance(self, duty: np.ndarray, dt: float) -> float:
        current = float(self.load.current_a(duty, self.voltage_v))
        self.charge_as += current * dt
        self.voltage_v = self.loaded_voltage(current)
        return self.voltage_v
