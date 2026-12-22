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
MIN_MOTOR_TAU_S: float = 0.005      # Minimum BLDC time constant (s)
MAX_LIN_VEL_MPS: float = 80.0       # Numerical safety velocity bound
MAX_ANG_VEL_RADS: float = 25.0      # Numerical safety angular rate bound

__all__ = [
    "G0",
    "RHO_STD",
    "FIXED_CONTROL_HZ",
    "FIXED_CONTROL_DT",
    "FIXED_PHYSICS_HZ",
    "FIXED_SUBSTEP_DT",
    "SUBSTEPS_PER_CONTROL_STEP",
    "DRYDEN_TAU_S",
    "MIN_MOTOR_TAU_S",
    "MAX_LIN_VEL_MPS",
    "MAX_ANG_VEL_RADS",
]
