"""High-fidelity Sim2Real Battery Management System (Req #7).

Models LiPo, LiHV, Li-ion NMC/NCA, LiFePO4, and Solid-State packs with:
- Series (S) / parallel (P) topology, capacity (mAh), C-rating, SoH aging
- Chemistry-specific non-linear OCV(SoC) curves
- Temperature-, SoC-, and SoH-dependent internal resistance R_int(T, SoC, SoH)
- Dynamic voltage sag via Thevenin 1-RC polarization + exact quadratic power-load current solve
- Peukert capacity effect at high C-rates + cold capacity derating
- Full power draw breakdown (propulsion + ESC losses + avionics + compute TDP + sensors)
- Battery mass & inertia contribution
- Failsafe state machine: nominal -> low_warning -> critical_rtl -> forced_land -> cutoff
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.physics.constants import T_KELVIN_OFFSET
from backend.schemas.battery_thermal import (
    BatteryChemistry,
    BatteryConfig,
    BatteryFailsafeState,
    BatteryTelemetry,
    normalize_battery_chemistry,
)
from backend.schemas.models import BatterySpec, RobotSpec


@dataclass(frozen=True)
class ChemistryProfile:
    name: BatteryChemistry
    label: str
    nominal_cell_v: float
    max_cell_v: float
    cutoff_cell_v: float
    low_warn_cell_v: float
    rtl_cell_v: float
    forced_land_cell_v: float
    energy_density_wh_per_kg: float
    peukert_k: float
    default_c_rating: float
    base_ir_ohm_at_1ah: float  # single-cell DC IR at 25C, 50% SoC, 1Ah reference
    ea_over_r_k: float  # Arrhenius thermal activation constant (K)
    entropic_dv_dt: float  # V/K entropic coefficient (typical mid-SoC)
    specific_heat_j_per_kg_k: float
    cold_knee_c: float
    hot_limit_c: float
    runaway_c: float
    # 11-point OCV curve at SoC = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 1.0]
    ocv_table: Tuple[float, ...]


_SOC_BREAKPOINTS: Tuple[float, ...] = (
    0.00,
    0.05,
    0.10,
    0.20,
    0.35,
    0.50,
    0.65,
    0.80,
    0.90,
    0.95,
    1.00,
)

CHEMISTRY_PROFILES: Dict[BatteryChemistry, ChemistryProfile] = {
    "LiPo": ChemistryProfile(
        name="LiPo",
        label="Lithium Polymer (LiPo)",
        nominal_cell_v=3.70,
        max_cell_v=4.20,
        cutoff_cell_v=3.00,
        low_warn_cell_v=3.55,
        rtl_cell_v=3.42,
        forced_land_cell_v=3.25,
        energy_density_wh_per_kg=165.0,
        peukert_k=1.05,
        default_c_rating=50.0,
        base_ir_ohm_at_1ah=0.018,
        ea_over_r_k=2450.0,
        entropic_dv_dt=-0.00028,
        specific_heat_j_per_kg_k=950.0,
        cold_knee_c=10.0,
        hot_limit_c=58.0,
        runaway_c=68.0,
        ocv_table=(3.00, 3.50, 3.64, 3.73, 3.79, 3.84, 3.91, 4.02, 4.11, 4.16, 4.20),
    ),
    "LiHV": ChemistryProfile(
        name="LiHV",
        label="High-Voltage LiPo (LiHV)",
        nominal_cell_v=3.80,
        max_cell_v=4.35,
        cutoff_cell_v=3.05,
        low_warn_cell_v=3.60,
        rtl_cell_v=3.45,
        forced_land_cell_v=3.28,
        energy_density_wh_per_kg=185.0,
        peukert_k=1.04,
        default_c_rating=60.0,
        base_ir_ohm_at_1ah=0.016,
        ea_over_r_k=2400.0,
        entropic_dv_dt=-0.00026,
        specific_heat_j_per_kg_k=950.0,
        cold_knee_c=10.0,
        hot_limit_c=58.0,
        runaway_c=68.0,
        ocv_table=(3.05, 3.54, 3.68, 3.78, 3.85, 3.92, 4.01, 4.13, 4.23, 4.29, 4.35),
    ),
    "LiIon_NMC": ChemistryProfile(
        name="LiIon_NMC",
        label="Li-ion NMC (21700/18650)",
        nominal_cell_v=3.65,
        max_cell_v=4.20,
        cutoff_cell_v=2.80,
        low_warn_cell_v=3.35,
        rtl_cell_v=3.18,
        forced_land_cell_v=3.00,
        energy_density_wh_per_kg=240.0,
        peukert_k=1.08,
        default_c_rating=10.0,
        base_ir_ohm_at_1ah=0.048,
        ea_over_r_k=2700.0,
        entropic_dv_dt=-0.00032,
        specific_heat_j_per_kg_k=980.0,
        cold_knee_c=10.0,
        hot_limit_c=55.0,
        runaway_c=65.0,
        ocv_table=(2.80, 3.22, 3.40, 3.52, 3.62, 3.71, 3.82, 3.95, 4.08, 4.14, 4.20),
    ),
    "LiIon_NCA": ChemistryProfile(
        name="LiIon_NCA",
        label="Li-ion NCA High-Energy",
        nominal_cell_v=3.60,
        max_cell_v=4.20,
        cutoff_cell_v=2.75,
        low_warn_cell_v=3.32,
        rtl_cell_v=3.15,
        forced_land_cell_v=2.95,
        energy_density_wh_per_kg=255.0,
        peukert_k=1.07,
        default_c_rating=8.0,
        base_ir_ohm_at_1ah=0.052,
        ea_over_r_k=2750.0,
        entropic_dv_dt=-0.00030,
        specific_heat_j_per_kg_k=980.0,
        cold_knee_c=10.0,
        hot_limit_c=55.0,
        runaway_c=64.0,
        ocv_table=(2.75, 3.18, 3.36, 3.49, 3.60, 3.70, 3.82, 3.96, 4.09, 4.15, 4.20),
    ),
    "LiFePO4": ChemistryProfile(
        name="LiFePO4",
        label="Lithium Iron Phosphate (LiFePO4)",
        nominal_cell_v=3.25,
        max_cell_v=3.65,
        cutoff_cell_v=2.50,
        low_warn_cell_v=3.08,
        rtl_cell_v=2.95,
        forced_land_cell_v=2.75,
        energy_density_wh_per_kg=135.0,
        peukert_k=1.03,
        default_c_rating=20.0,
        base_ir_ohm_at_1ah=0.028,
        ea_over_r_k=2300.0,
        entropic_dv_dt=-0.00018,
        specific_heat_j_per_kg_k=1050.0,
        cold_knee_c=8.0,
        hot_limit_c=65.0,
        runaway_c=80.0,
        ocv_table=(2.50, 2.98, 3.16, 3.23, 3.27, 3.29, 3.31, 3.33, 3.36, 3.44, 3.65),
    ),
    "SolidState": ChemistryProfile(
        name="SolidState",
        label="Solid-State Lithium Metal (SSB)",
        nominal_cell_v=3.85,
        max_cell_v=4.30,
        cutoff_cell_v=3.00,
        low_warn_cell_v=3.58,
        rtl_cell_v=3.42,
        forced_land_cell_v=3.24,
        energy_density_wh_per_kg=350.0,
        peukert_k=1.02,
        default_c_rating=15.0,
        base_ir_ohm_at_1ah=0.024,
        ea_over_r_k=1800.0,
        entropic_dv_dt=-0.00020,
        specific_heat_j_per_kg_k=900.0,
        cold_knee_c=5.0,
        hot_limit_c=72.0,
        runaway_c=95.0,
        ocv_table=(3.00, 3.45, 3.62, 3.74, 3.84, 3.92, 4.00, 4.10, 4.20, 4.25, 4.30),
    ),
}


def get_chemistry_catalog() -> List[Dict[str, Any]]:
    """Return metadata for all supported battery chemistries (for UI & MCP)."""
    out: List[Dict[str, Any]] = []
    for prof in CHEMISTRY_PROFILES.values():
        out.append(
            {
                "id": prof.name,
                "label": prof.label,
                "nominal_cell_v": prof.nominal_cell_v,
                "max_cell_v": prof.max_cell_v,
                "cutoff_cell_v": prof.cutoff_cell_v,
                "energy_density_wh_per_kg": prof.energy_density_wh_per_kg,
                "peukert_k": prof.peukert_k,
                "default_c_rating": prof.default_c_rating,
                "cold_knee_c": prof.cold_knee_c,
                "hot_limit_c": prof.hot_limit_c,
                "runaway_c": prof.runaway_c,
            }
        )
    return out


def cell_ocv(chemistry: BatteryChemistry, soc: float) -> float:
    """Piecewise-smooth non-linear open-circuit voltage OCV(SoC) for one cell."""
    prof = CHEMISTRY_PROFILES[chemistry]
    s = float(np.clip(soc, 0.0, 1.0))
    return float(np.interp(s, _SOC_BREAKPOINTS, prof.ocv_table))


def estimate_battery_mass_kg(cfg: BatteryConfig) -> float:
    """Physics-based battery pack mass estimate from energy (Wh) and chemistry energy density."""
    if cfg.battery_mass_kg is not None:
        return float(cfg.battery_mass_kg)
    prof = CHEMISTRY_PROFILES[cfg.chemistry]
    nom_v = cfg.nominal_voltage_v or (cfg.cells_s * prof.nominal_cell_v)
    energy_wh = nom_v * (cfg.capacity_mah / 1000.0)
    # 1.12x factor accounts for BMS PCB, wiring harness, shrink-wrap/enclosure
    return round(max(0.015, (energy_wh / prof.energy_density_wh_per_kg) * 1.12), 4)


def estimate_battery_inertia_kgm2(mass_kg: float, pack_dims_m: Tuple[float, float, float] = (0.14, 0.05, 0.045)) -> np.ndarray:
    """Estimate 3x3 inertia tensor of a rectangular battery pack about its center."""
    lx, ly, lz = pack_dims_m
    ixx = mass_kg * (ly * ly + lz * lz) / 12.0
    iyy = mass_kg * (lx * lx + lz * lz) / 12.0
    izz = mass_kg * (lx * lx + ly * ly) / 12.0
    return np.diag([ixx, iyy, izz]).astype(np.float64)


def config_from_battery_spec(spec: BatterySpec, robot: Optional[RobotSpec] = None) -> BatteryConfig:
    """Convert legacy RobotSpec.battery (BatterySpec) into a full BatteryConfig."""
    chem = normalize_battery_chemistry(spec.chemistry)
    sensor_w = 0.0
    if robot is not None:
        if robot.sensors.lidar_enabled:
            sensor_w += 2.5
        if robot.sensors.camera_enabled:
            sensor_w += 1.5
        if robot.sensors.optical_flow:
            sensor_w += 0.5
    else:
        sensor_w = 2.0

    return BatteryConfig(
        chemistry=chem,
        cells_s=max(1, int(spec.cells_s)),
        cells_p=int(np.clip(spec.cells_p or 1, 1, 16)),
        capacity_mah=max(50.0, float(spec.capacity_mah)),
        c_rating=max(1.0, float(spec.c_rating)),
        burst_c_rating=max(2.0, float(spec.c_rating) * 1.5),
        internal_resistance_ohm=max(1e-4, float(spec.internal_resistance_ohm)),
        avionics_power_w=max(0.0, float(spec.avionics_power_w)),
        compute_power_w=max(0.0, float(spec.compute_power_w)),
        sensor_power_w=sensor_w,
        nominal_voltage_v=float(spec.nominal_voltage_v),
        max_voltage_v=float(spec.max_voltage_v),
        cutoff_voltage_v=float(spec.cutoff_voltage_v),
        include_mass_in_dynamics=False,
        soh=np.clip((spec.soh_pct if spec.soh_pct is not None else 100) / 100, 0.5, 1.0),
        initial_soc=np.clip(spec.initial_soc if spec.initial_soc is not None else 1.0, 0.0, 1.0),
        peukert_exponent=np.clip(spec.peukert_exponent, 1.0, 1.35) if spec.peukert_exponent is not None else None,
        low_warning_soc=np.clip((spec.low_soc_warning_pct or 25) / 100, 0.05, 0.60),
        critical_rtl_soc=np.clip((spec.rtl_soc_pct or 15) / 100, 0.02, 0.45),
        forced_land_soc=np.clip((spec.critical_soc_pct or 8) / 100, 0.01, 0.30),
        battery_mass_kg=np.clip(spec.battery_mass_kg, 0.006, 100) if spec.battery_mass_kg is not None else None,
        max_temp_c=np.clip(spec.thermal_max_c or 60, 35, 90),
        cold_derate_temp_c=np.clip(spec.thermal_min_c if spec.thermal_min_c is not None else 10, -20, 25),
    )


class BatteryManagementSystem:
    """Stateful Sim2Real Battery Management System for DroneLab PhysicsEngine."""

    def __init__(self, config: Optional[BatteryConfig] = None, ambient_temp_c: float = 20.0) -> None:
        self.config: BatteryConfig = config or BatteryConfig()
        self._baseline_mass_kg: float = estimate_battery_mass_kg(self.config)
        self.soc: float = float(self.config.initial_soc)
        self.temp_c: float = float(
            self.config.initial_temp_c if self.config.initial_temp_c is not None else ambient_temp_c
        )
        self.v_rc: float = 0.0  # Thevenin 1-RC polarization voltage drop (V)
        self.current_a: float = 0.0
        self.power_w: float = float(self.config.avionics_power_w + self.config.compute_power_w)
        self.propulsion_power_w: float = 0.0
        self.esc_loss_w: float = 0.0
        self.compute_power_w: float = float(self.config.compute_power_w)
        self.consumed_mah: float = 0.0
        self.consumed_wh: float = 0.0
        self.ocv_v: float = self.compute_ocv_v(self.soc)
        self.terminal_voltage_v: float = self.ocv_v
        self.internal_resistance_ohm: float = self.compute_internal_resistance(self.temp_c, self.soc)
        self.failsafe_state: BatteryFailsafeState = "nominal"
        self.failsafe_reason: str = ""
        self._last_telemetry: BatteryTelemetry = self._build_telemetry()

    @classmethod
    def from_robot(cls, robot: RobotSpec, ambient_temp_c: float = 20.0) -> "BatteryManagementSystem":
        cfg = config_from_battery_spec(robot.battery, robot=robot)
        return cls(config=cfg, ambient_temp_c=ambient_temp_c)

    @property
    def profile(self) -> ChemistryProfile:
        return CHEMISTRY_PROFILES[self.config.chemistry]

    @property
    def nominal_voltage_v(self) -> float:
        if self.config.nominal_voltage_v is not None:
            return float(self.config.nominal_voltage_v)
        return float(self.config.cells_s * self.profile.nominal_cell_v)

    @property
    def max_voltage_v(self) -> float:
        if self.config.max_voltage_v is not None:
            return float(self.config.max_voltage_v)
        return float(self.config.cells_s * self.profile.max_cell_v)

    @property
    def cutoff_voltage_v(self) -> float:
        if self.config.cutoff_voltage_v is not None:
            return float(self.config.cutoff_voltage_v)
        cell_cut = self.config.cutoff_cell_v if self.config.cutoff_cell_v is not None else self.profile.cutoff_cell_v
        return float(self.config.cells_s * cell_cut)

    @property
    def battery_mass_kg(self) -> float:
        return estimate_battery_mass_kg(self.config)

    @property
    def mass_delta_kg(self) -> float:
        """Additional mass contributed to PhysicsEngine when user swaps to a custom pack."""
        if not self.config.include_mass_in_dynamics:
            return 0.0
        return float(self.battery_mass_kg - self._baseline_mass_kg)

    def reset(self, ambient_temp_c: float = 20.0, initial_soc: Optional[float] = None) -> None:
        self.soc = float(
            np.clip(initial_soc if initial_soc is not None else self.config.initial_soc, 0.0, 1.0)
        )
        self.temp_c = float(
            self.config.initial_temp_c if self.config.initial_temp_c is not None else ambient_temp_c
        )
        self.v_rc = 0.0
        self.current_a = 0.0
        self.propulsion_power_w = 0.0
        self.esc_loss_w = 0.0
        self.compute_power_w = float(self.config.compute_power_w)
        self.power_w = float(self.config.avionics_power_w + self.compute_power_w)
        self.consumed_mah = 0.0
        self.consumed_wh = 0.0
        self.ocv_v = self.compute_ocv_v(self.soc)
        self.terminal_voltage_v = self.ocv_v
        self.internal_resistance_ohm = self.compute_internal_resistance(self.temp_c, self.soc)
        self.failsafe_state = "nominal"
        self.failsafe_reason = ""
        self._evaluate_failsafe()
        self._last_telemetry = self._build_telemetry()

    def set_config(self, config: BatteryConfig, ambient_temp_c: float = 20.0, keep_baseline: bool = True) -> None:
        if not keep_baseline:
            self._baseline_mass_kg = estimate_battery_mass_kg(config)
        self.config = config
        self.reset(ambient_temp_c=ambient_temp_c)

    def compute_ocv_v(self, soc: float) -> float:
        """Pack open-circuit voltage V_ocv(SoC) respecting chemistry curve and pack topology."""
        prof = self.profile
        c_ocv = cell_ocv(self.config.chemistry, soc)
        pack_ocv = c_ocv * self.config.cells_s
        # If explicit max_voltage_v differs slightly from chemistry default (e.g. custom pack), map smoothly
        default_max = self.config.cells_s * prof.max_cell_v
        if self.config.max_voltage_v is not None and abs(self.config.max_voltage_v - default_max) > 0.05:
            scale = self.config.max_voltage_v / max(1.0, default_max)
            pack_ocv *= float(np.clip(scale, 0.85, 1.15))
        return float(pack_ocv)

    def cold_capacity_factor(self, temp_c: float) -> float:
        """Usable capacity multiplier due to cold temperature (< 15C)."""
        knee = float(self.config.cold_derate_temp_c)
        if temp_c >= knee + 5.0:
            return 1.0
        # Smooth drop below knee+5C: ~0.88 at 0C, ~0.72 at -10C, ~0.55 at -20C
        dt_cold = (knee + 5.0) - temp_c
        factor = math.exp(-0.0145 * dt_cold - 0.00018 * dt_cold * dt_cold)
        return float(np.clip(factor, 0.35, 1.0))

    def hot_current_limit_factor(self, temp_c: float) -> float:
        """Thermal current limit derating when pack exceeds hot limit (55-65C)."""
        hot_start = float(min(self.config.max_temp_c - 5.0, self.profile.hot_limit_c - 3.0))
        runaway = float(self.config.thermal_runaway_temp_c)
        if temp_c <= hot_start:
            return 1.0
        if temp_c >= runaway:
            return 0.15
        frac = (temp_c - hot_start) / max(1.0, runaway - hot_start)
        return float(np.clip(1.0 - 0.85 * frac, 0.15, 1.0))

    def compute_internal_resistance(self, temp_c: float, soc: float) -> float:
        """Temperature-, SoC-, and SoH-dependent pack DC internal resistance (Ohm)."""
        prof = self.profile
        if self.config.internal_resistance_ohm is not None:
            r_ref = float(self.config.internal_resistance_ohm)
        else:
            # Derive single-cell IR from capacity & C-rating, then scale by S / P
            cell_ah = max(0.05, (self.config.capacity_mah / 1000.0) / max(1, self.config.cells_p))
            c_factor = math.sqrt(prof.default_c_rating / max(1.0, self.config.c_rating))
            r_cell = (prof.base_ir_ohm_at_1ah / max(0.2, cell_ah ** 0.72)) * float(np.clip(c_factor, 0.5, 2.5))
            r_ref = r_cell * (self.config.cells_s / max(1, self.config.cells_p))

        # 1. Arrhenius temperature multiplier (reference 25C = 298.15K)
        t_k = max(215.0, float(temp_c) + T_KELVIN_OFFSET)
        t_ref_k = 25.0 + T_KELVIN_OFFSET
        exponent = prof.ea_over_r_k * (1.0 / t_k - 1.0 / t_ref_k)
        f_temp = float(np.clip(math.exp(np.clip(exponent, -1.2, 2.2)), 0.78, 7.5))

        # 2. SoC U-curve multiplier (lowest at 50-80%, rises sharply below 20%)
        s = float(np.clip(soc, 0.0, 1.0))
        if s < 0.25:
            f_soc = 1.0 + 1.35 * ((0.25 - s) / 0.25) ** 2
        elif s > 0.92:
            f_soc = 1.0 + 0.12 * ((s - 0.92) / 0.08)
        else:
            f_soc = 1.0

        # 3. SoH & cycle aging multiplier
        f_soh = 1.0 + 1.8 * (1.0 - float(self.config.soh)) + 0.00035 * float(self.config.cycle_count)

        return float(max(1e-4, r_ref * f_temp * f_soc * f_soh * float(self.config.sag_scale)))

    def _compute_sag_ratio(self) -> float:
        """Peak rotor speed ceiling multiplier from terminal voltage vs nominal pack voltage."""
        if self.failsafe_state == "cutoff":
            return 0.0
        return float(np.clip(self.terminal_voltage_v / max(1.0, self.nominal_voltage_v), 0.55, 1.0))

    def _evaluate_failsafe(self) -> None:
        """Determine BMS failsafe state from SoC, loaded cell voltage, and pack temperature."""
        prof = self.profile
        cell_v = self.terminal_voltage_v / max(1, self.config.cells_s)
        low_v = self.config.low_warning_cell_v if self.config.low_warning_cell_v is not None else prof.low_warn_cell_v
        rtl_v = self.config.critical_rtl_cell_v if self.config.critical_rtl_cell_v is not None else prof.rtl_cell_v
        land_v = self.config.forced_land_cell_v if self.config.forced_land_cell_v is not None else prof.forced_land_cell_v
        cut_v = self.config.cutoff_cell_v if self.config.cutoff_cell_v is not None else prof.cutoff_cell_v

        if self.soc <= 0.005:
            self.failsafe_state = "cutoff"
            self.failsafe_reason = "battery_depleted"
        elif cell_v < cut_v * 0.85:
            self.failsafe_state = "cutoff"
            self.failsafe_reason = f"voltage_brownout ({cell_v:.2f}V/cell)"
        elif self.temp_c >= self.config.thermal_runaway_temp_c:
            self.failsafe_state = "cutoff"
            self.failsafe_reason = f"thermal_runaway_protection ({self.temp_c:.1f}C)"
        elif self.soc <= self.config.forced_land_soc or cell_v <= land_v:
            self.failsafe_state = "forced_land"
            self.failsafe_reason = (
                f"critical_soc ({self.soc * 100:.1f}%)"
                if self.soc <= self.config.forced_land_soc
                else f"critical_voltage ({cell_v:.2f}V/cell)"
            )
        elif self.soc <= self.config.critical_rtl_soc or cell_v <= rtl_v or self.temp_c >= self.config.max_temp_c:
            self.failsafe_state = "critical_rtl"
            if self.temp_c >= self.config.max_temp_c:
                self.failsafe_reason = f"battery_overtemp ({self.temp_c:.1f}C)"
            elif self.soc <= self.config.critical_rtl_soc:
                self.failsafe_reason = f"low_soc_rtl ({self.soc * 100:.1f}%)"
            else:
                self.failsafe_reason = f"low_voltage_rtl ({cell_v:.2f}V/cell)"
        elif self.soc <= self.config.low_warning_soc or cell_v <= low_v:
            self.failsafe_state = "low_warning"
            self.failsafe_reason = (
                f"low_soc_warning ({self.soc * 100:.1f}%)"
                if self.soc <= self.config.low_warning_soc
                else f"voltage_sag_warning ({cell_v:.2f}V/cell)"
            )
        else:
            self.failsafe_state = "nominal"
            self.failsafe_reason = ""

    def step(
        self,
        dt: float,
        propulsion_power_w: float,
        compute_power_w: Optional[float] = None,
        battery_temp_c: Optional[float] = None,
        sensor_power_w: Optional[float] = None,
    ) -> BatteryTelemetry:
        """Advance BMS electrical & SoC state by dt seconds."""
        dt = max(1e-5, float(dt))
        if battery_temp_c is not None and math.isfinite(battery_temp_c):
            self.temp_c = float(battery_temp_c)

        prop_w = max(0.0, float(propulsion_power_w))
        esc_eff = float(np.clip(self.config.esc_efficiency, 0.70, 0.995))
        esc_loss_w = prop_w * (1.0 / esc_eff - 1.0)
        av_w = float(self.config.avionics_power_w)
        comp_w = float(self.config.compute_power_w if compute_power_w is None else max(0.0, compute_power_w))
        sens_w = float(self.config.sensor_power_w if sensor_power_w is None else max(0.0, sensor_power_w))

        self.propulsion_power_w = prop_w
        self.esc_loss_w = esc_loss_w
        self.compute_power_w = comp_w
        total_power_w = prop_w + esc_loss_w + av_w + comp_w + sens_w
        self.power_w = total_power_w

        # Open-circuit voltage and dynamic R_int(T, SoC, SoH)
        self.ocv_v = self.compute_ocv_v(self.soc)
        r_int = self.compute_internal_resistance(self.temp_c, self.soc)
        self.internal_resistance_ohm = r_int

        # Exact quadratic solve for load current I from P = (V_eff - I * R_int) * I
        v_eff = max(0.5, self.ocv_v - self.v_rc)
        disc = v_eff * v_eff - 4.0 * r_int * total_power_w
        if disc >= 0.0 and r_int > 1e-6:
            current_a = (v_eff - math.sqrt(disc)) / (2.0 * r_int)
        elif r_int <= 1e-6:
            current_a = total_power_w / max(1.0, v_eff)
        else:
            # Requested power exceeds maximum transferable pack power -> voltage collapse / brownout
            current_a = v_eff / (2.0 * r_int)

        current_a = max(0.0, float(current_a))
        self.current_a = current_a

        # Advance 1-RC polarization branch (R1 = 0.25 * R_int, tau1 = 8.0s)
        r_rc = 0.25 * r_int
        tau_rc = 8.0
        alpha_rc = 1.0 - math.exp(-dt / tau_rc)
        self.v_rc = float(self.v_rc + alpha_rc * (current_a * r_rc - self.v_rc))

        # Loaded terminal voltage
        self.terminal_voltage_v = float(max(0.5, self.ocv_v - current_a * r_int - self.v_rc))

        # Peukert capacity effect & cold/SoH usable capacity
        nom_ah = max(0.05, self.config.capacity_mah / 1000.0)
        cold_f = self.cold_capacity_factor(self.temp_c)
        usable_ah = max(0.02, nom_ah * float(self.config.soh) * cold_f)
        c_rate = current_a / nom_ah
        peukert_k = (
            float(self.config.peukert_exponent)
            if self.config.peukert_exponent is not None
            else self.profile.peukert_k
        )
        i_eff = current_a * (c_rate ** (peukert_k - 1.0)) if c_rate > 1.0 else current_a

        d_ah = i_eff * (dt / 3600.0)
        self.consumed_mah += current_a * (dt / 3600.0) * 1000.0
        self.consumed_wh += total_power_w * (dt / 3600.0)
        self.soc = float(np.clip(self.soc - d_ah / usable_ah, 0.0, 1.0))

        self._evaluate_failsafe()
        self._last_telemetry = self._build_telemetry()
        return self._last_telemetry

    def _build_telemetry(self) -> BatteryTelemetry:
        nom_ah = max(0.05, self.config.capacity_mah / 1000.0)
        cold_f = self.cold_capacity_factor(self.temp_c)
        hot_f = self.hot_current_limit_factor(self.temp_c)
        usable_mah = self.config.capacity_mah * float(self.config.soh) * cold_f
        rem_wh = max(0.0, self.nominal_voltage_v * (usable_mah / 1000.0) * self.soc)
        est_rem_s = (rem_wh / max(1.0, self.power_w)) * 3600.0 if self.power_w > 0.5 else 36000.0
        c_rate = self.current_a / nom_ah
        max_cont_a = nom_ah * float(self.config.c_rating) * hot_f * (0.65 + 0.35 * cold_f)
        cell_v = self.terminal_voltage_v / max(1, self.config.cells_s)
        sag_v = max(0.0, self.ocv_v - self.terminal_voltage_v)
        sag_ratio = self._compute_sag_ratio()

        return BatteryTelemetry(
            chemistry=self.config.chemistry,
            cells_s=self.config.cells_s,
            cells_p=self.config.cells_p,
            soc=round(self.soc, 5),
            soc_pct=round(self.soc * 100.0, 2),
            soh=round(float(self.config.soh), 4),
            ocv_v=round(self.ocv_v, 3),
            terminal_voltage_v=round(self.terminal_voltage_v, 3),
            cell_voltage_v=round(cell_v, 3),
            nominal_voltage_v=round(self.nominal_voltage_v, 3),
            voltage_sag_v=round(sag_v, 3),
            sag_ratio=round(sag_ratio, 4),
            current_a=round(self.current_a, 3),
            c_rate=round(c_rate, 3),
            power_w=round(self.power_w, 2),
            propulsion_power_w=round(self.propulsion_power_w, 2),
            esc_loss_w=round(self.esc_loss_w, 2),
            avionics_power_w=round(float(self.config.avionics_power_w), 2),
            compute_power_w=round(self.compute_power_w, 2),
            sensor_power_w=round(float(self.config.sensor_power_w), 2),
            internal_resistance_ohm=round(self.internal_resistance_ohm, 5),
            usable_capacity_mah=round(usable_mah, 1),
            remaining_wh=round(rem_wh, 2),
            consumed_mah=round(self.consumed_mah, 2),
            consumed_wh=round(self.consumed_wh, 3),
            est_remaining_time_s=round(min(36000.0, est_rem_s), 1),
            temp_c=round(self.temp_c, 2),
            cold_derating_factor=round(cold_f, 4),
            hot_current_limit_factor=round(hot_f, 4),
            max_discharge_current_a=round(max_cont_a, 2),
            overcurrent=bool(self.current_a > max_cont_a),
            battery_mass_kg=round(self.battery_mass_kg, 4),
            failsafe_state=self.failsafe_state,
            failsafe_reason=self.failsafe_reason,
            rtl_recommended=self.failsafe_state in ("critical_rtl", "forced_land", "cutoff"),
            forced_land_active=self.failsafe_state in ("forced_land", "cutoff"),
            brownout_cutoff=self.failsafe_state == "cutoff",
        )

    def get_telemetry(self) -> BatteryTelemetry:
        return self._last_telemetry

    def to_dict(self) -> Dict[str, Any]:
        return self._last_telemetry.model_dump()


__all__ = [
    "CHEMISTRY_PROFILES",
    "BatteryManagementSystem",
    "ChemistryProfile",
    "cell_ocv",
    "config_from_battery_spec",
    "estimate_battery_inertia_kgm2",
    "estimate_battery_mass_kg",
    "get_chemistry_catalog",
]
