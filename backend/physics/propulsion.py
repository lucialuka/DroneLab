"""Motor speed targets for normalized speed requests and measured PWM."""

from __future__ import annotations

import math

from backend.schemas.models import ActuatorSpec


def motor_target_speed(
    motor: ActuatorSpec,
    command: float,
    voltage_v: float,
    nominal_voltage_v: float,
    full_voltage_v: float,
    *,
    raw_pwm: bool = False,
    thermal_speed_limit: float = 1.0,
) -> float:
    """Return the signed angular speed target in rad/s."""
    fraction = abs(command)
    duty_exponent = motor.pwm_speed_exponent
    voltage_exponent = motor.voltage_speed_exponent or duty_exponent
    if voltage_exponent is None:
        voltage_limit = min(1.0, max(0.65, voltage_v / max(1.0, nominal_voltage_v)))
    else:
        voltage_limit = min(1.0, max(0.0, voltage_v / max(1.0, full_voltage_v))) ** voltage_exponent
        if raw_pwm:
            fraction = fraction ** (duty_exponent or 1.0) * voltage_limit
    speed = motor.max_rpm * (2.0 * math.pi / 60.0) * min(fraction, voltage_limit * thermal_speed_limit)
    return math.copysign(speed, command)
