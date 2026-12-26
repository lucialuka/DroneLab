"""Canonical fixed physics and control constants for DroneLab (R1/R3/R4 single source of truth)."""

from __future__ import annotations

G0: float = 9.80665                 # Standard gravity (m/s^2)
RHO_STD: float = 1.225              # ISA sea-level air density (kg/m^3)
FIXED_CONTROL_HZ: int = 30          # Control / RL policy step rate
FIXED_CONTROL_DT: float = 1.0 / 30.0
FIXED_PHYSICS_HZ: int = 240         # Inner RK4 physics rate
FIXED_SUBSTEP_DT: float = 1.0 / 240.0
SUBSTEPS_PER_CONTROL_STEP: int = 8  # 240 / 30
DRYDEN_TAU_S: float = 1.8           # Dryden turbulence correlation time (s)
MIN_ROBOT_MASS_KG: float = 0.001    # Numerical floor below catalog nano airframes
MIN_MOTOR_TAU_S: float = 0.005      # Minimum BLDC time constant (s)
MAX_LIN_VEL_MPS: float = 80.0       # Numerical safety velocity bound
MAX_ANG_VEL_RADS: float = 25.0      # Numerical safety angular rate bound

# Atmospheric, thermal, and electro-thermal physical constants
T_KELVIN_OFFSET: float = 273.15
ISA_SEA_LEVEL_TEMP_C: float = 15.0
ISA_SEA_LEVEL_PRESSURE_HPA: float = 1013.25
ISA_LAPSE_RATE_C_PER_M: float = 0.0065
R_DRY_AIR: float = 287.058          # Specific gas constant for dry air (J/(kg*K))
R_WATER_VAPOR: float = 461.495      # Specific gas constant for water vapor (J/(kg*K))
STEFAN_BOLTZMANN: float = 5.670374419e-8  # W/(m^2*K^4)
SOLAR_CONSTANT_WM2: float = 1361.0  # Top-of-atmosphere solar irradiance (W/m^2)
COPPER_TEMP_COEFF_PER_C: float = 0.00393  # Copper winding resistance temp coeff (1/C at 20C)
DEFAULT_AMBIENT_TEMP_C: float = 20.0

__all__ = [
    "G0",
    "RHO_STD",
    "FIXED_CONTROL_HZ",
    "FIXED_CONTROL_DT",
    "FIXED_PHYSICS_HZ",
    "FIXED_SUBSTEP_DT",
    "SUBSTEPS_PER_CONTROL_STEP",
    "DRYDEN_TAU_S",
    "MIN_ROBOT_MASS_KG",
    "MIN_MOTOR_TAU_S",
    "MAX_LIN_VEL_MPS",
    "MAX_ANG_VEL_RADS",
    "T_KELVIN_OFFSET",
    "ISA_SEA_LEVEL_TEMP_C",
    "ISA_SEA_LEVEL_PRESSURE_HPA",
    "ISA_LAPSE_RATE_C_PER_M",
    "R_DRY_AIR",
    "R_WATER_VAPOR",
    "STEFAN_BOLTZMANN",
    "SOLAR_CONSTANT_WM2",
    "COPPER_TEMP_COEFF_PER_C",
    "DEFAULT_AMBIENT_TEMP_C",
]
