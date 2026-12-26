"""Pydantic v2 schemas for DroneLab Battery Management System (Req #7)
and Multi-Node Drone/Robot Thermal Model + Global Earth Thermal Environment (Req #9).

Kept separate from backend/schemas/models.py to avoid merge conflicts; integration
will re-export these symbols from backend/schemas/models.py and backend/schemas/__init__.py.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


BatteryChemistry = Literal[
    "LiPo",
    "LiHV",
    "LiIon_NMC",
    "LiIon_NCA",
    "LiFePO4",
    "SolidState",
]

BatteryFailsafeState = Literal[
    "nominal",
    "low_warning",
    "critical_rtl",
    "forced_land",
    "cutoff",
]

ThermalFailsafeState = Literal[
    "nominal",
    "warm",
    "throttling",
    "derating",
    "critical_shutdown",
]

CoolingMode = Literal[
    "passive_heatsink",
    "active_fan",
    "propwash_ducted",
    "liquid_coldplate",
]

QuantizationType = Literal["fp32", "fp16", "bf16", "int8", "int4"]

EarthThermalSource = Literal[
    "open_meteo_live",
    "physics_climate_fallback",
    "cache",
]

SeasonType = Literal["winter", "spring", "summer", "autumn"]
ThermalRiskLevel = Literal["none", "moderate", "high", "severe"]


_CHEMISTRY_ALIASES: Dict[str, BatteryChemistry] = {
    "lipo": "LiPo",
    "li-po": "LiPo",
    "li_po": "LiPo",
    "lithium_polymer": "LiPo",
    "lihv": "LiHV",
    "li-hv": "LiHV",
    "li_hv": "LiHV",
    "liion": "LiIon_NMC",
    "li-ion": "LiIon_NMC",
    "li_ion": "LiIon_NMC",
    "nmc": "LiIon_NMC",
    "liion_nmc": "LiIon_NMC",
    "li-ion_nmc": "LiIon_NMC",
    "li-ion nmc": "LiIon_NMC",
    "nca": "LiIon_NCA",
    "liion_nca": "LiIon_NCA",
    "li-ion_nca": "LiIon_NCA",
    "li-ion nca": "LiIon_NCA",
    "lifepo4": "LiFePO4",
    "lfp": "LiFePO4",
    "life": "LiFePO4",
    "solidstate": "SolidState",
    "solid-state": "SolidState",
    "solid_state": "SolidState",
    "solid state": "SolidState",
    "ssb": "SolidState",
}


def normalize_battery_chemistry(value: Any) -> BatteryChemistry:
    """Normalize loose chemistry strings (e.g., 'Li-ion', 'Solid-State') to canonical enum."""
    raw = str(value or "LiPo").strip()
    if raw in ("LiPo", "LiHV", "LiIon_NMC", "LiIon_NCA", "LiFePO4", "SolidState"):
        return raw  # type: ignore[return-value]
    key = raw.lower().replace("/", "_").strip()
    if key in _CHEMISTRY_ALIASES:
        return _CHEMISTRY_ALIASES[key]
    if "hv" in key:
        return "LiHV"
    if "nca" in key:
        return "LiIon_NCA"
    if "nmc" in key or "ion" in key:
        return "LiIon_NMC"
    if "fe" in key or "lfp" in key:
        return "LiFePO4"
    if "solid" in key:
        return "SolidState"
    return "LiPo"


class BatteryConfig(BaseModel):
    """Sim2Real Battery Management System configuration."""

    model_config = ConfigDict(extra="ignore")

    chemistry: BatteryChemistry = "LiPo"
    cells_s: int = Field(default=4, ge=1, le=24)
    cells_p: int = Field(default=1, ge=1, le=16)
    capacity_mah: float = Field(default=5000.0, gt=20.0, le=500000.0)
    c_rating: float = Field(default=50.0, gt=0.5, le=200.0)
    burst_c_rating: float = Field(default=75.0, gt=1.0, le=300.0)
    internal_resistance_ohm: Optional[float] = Field(default=None, gt=0.0, le=5.0)
    peukert_exponent: Optional[float] = Field(default=None, ge=1.0, le=1.35)
    soh: float = Field(default=1.0, ge=0.5, le=1.0)
    cycle_count: int = Field(default=0, ge=0, le=10000)
    initial_soc: float = Field(default=1.0, ge=0.0, le=1.0)
    initial_temp_c: Optional[float] = Field(default=None, ge=-60.0, le=90.0)
    avionics_power_w: float = Field(default=8.0, ge=0.0, le=500.0)
    compute_power_w: float = Field(default=10.0, ge=0.0, le=500.0)
    sensor_power_w: float = Field(default=3.5, ge=0.0, le=250.0)
    esc_efficiency: float = Field(default=0.94, ge=0.70, le=0.995)
    battery_mass_kg: Optional[float] = Field(default=None, gt=0.005, le=100.0)
    include_mass_in_dynamics: bool = False
    nominal_voltage_v: Optional[float] = Field(default=None, gt=1.0, le=120.0)
    max_voltage_v: Optional[float] = Field(default=None, gt=1.0, le=130.0)
    cutoff_voltage_v: Optional[float] = Field(default=None, gt=1.0, le=110.0)
    low_warning_soc: float = Field(default=0.25, ge=0.05, le=0.60)
    critical_rtl_soc: float = Field(default=0.15, ge=0.02, le=0.45)
    forced_land_soc: float = Field(default=0.08, ge=0.01, le=0.30)
    low_warning_cell_v: Optional[float] = Field(default=None, ge=2.4, le=4.2)
    critical_rtl_cell_v: Optional[float] = Field(default=None, ge=2.2, le=4.0)
    forced_land_cell_v: Optional[float] = Field(default=None, ge=2.0, le=3.8)
    cutoff_cell_v: Optional[float] = Field(default=None, ge=1.8, le=3.6)
    max_temp_c: float = Field(default=60.0, ge=35.0, le=90.0)
    cold_derate_temp_c: float = Field(default=10.0, ge=-20.0, le=25.0)
    thermal_runaway_temp_c: float = Field(default=70.0, ge=50.0, le=110.0)
    sag_scale: float = Field(default=1.0, ge=0.2, le=4.0)

    @field_validator("chemistry", mode="before")
    @classmethod
    def _coerce_chemistry(cls, v: Any) -> BatteryChemistry:
        return normalize_battery_chemistry(v)


class BatteryTelemetry(BaseModel):
    """Live per-step telemetry emitted by the Battery Management System."""

    model_config = ConfigDict(extra="ignore")

    chemistry: BatteryChemistry = "LiPo"
    cells_s: int = 4
    cells_p: int = 1
    soc: float = 1.0
    soc_pct: float = 100.0
    soh: float = 1.0
    ocv_v: float = 16.8
    terminal_voltage_v: float = 16.6
    cell_voltage_v: float = 4.15
    nominal_voltage_v: float = 14.8
    voltage_sag_v: float = 0.2
    sag_ratio: float = 1.0
    current_a: float = 1.2
    c_rate: float = 0.24
    power_w: float = 18.0
    propulsion_power_w: float = 0.0
    esc_loss_w: float = 0.0
    avionics_power_w: float = 8.0
    compute_power_w: float = 10.0
    sensor_power_w: float = 3.5
    internal_resistance_ohm: float = 0.02
    usable_capacity_mah: float = 5000.0
    remaining_wh: float = 74.0
    consumed_mah: float = 0.0
    consumed_wh: float = 0.0
    est_remaining_time_s: float = 1200.0
    temp_c: float = 20.0
    cold_derating_factor: float = 1.0
    hot_current_limit_factor: float = 1.0
    max_discharge_current_a: float = 250.0
    overcurrent: bool = False
    battery_mass_kg: float = 0.50
    failsafe_state: BatteryFailsafeState = "nominal"
    failsafe_reason: str = ""
    rtl_recommended: bool = False
    forced_land_active: bool = False
    brownout_cutoff: bool = False


class OnboardComputeThermalInput(BaseModel):
    """All AI model, chip, sensor pipeline, and cooling inputs driving the Compute (NPU/GPU/SoC) thermal node."""

    model_config = ConfigDict(extra="ignore")

    device_name: str = "Jetson Orin Nano"
    peak_tops: float = Field(default=40.0, gt=0.05, le=2000.0)
    tdp_w: float = Field(default=15.0, ge=0.5, le=300.0)
    idle_power_w: float = Field(default=3.0, ge=0.1, le=100.0)
    efficiency_tops_per_w: float = Field(default=2.67, gt=0.05, le=50.0)
    model_name: str = "edge_mlp"
    model_param_count: int = Field(default=50_000, ge=100)
    model_flops_per_inference: float = Field(default=2.0e5, ge=0.0)
    quantization: QuantizationType = "fp16"
    inference_hz: float = Field(default=30.0, gt=0.1, le=1000.0)
    base_inference_latency_ms: float = Field(default=2.5, ge=0.05, le=500.0)
    camera_enabled: bool = True
    camera_fps: float = Field(default=30.0, ge=0.0, le=240.0)
    camera_pixels: int = Field(default=640 * 480, ge=0)
    lidar_enabled: bool = True
    lidar_rays: int = Field(default=32, ge=0, le=1024)
    sensor_fusion_load: float = Field(default=0.15, ge=0.0, le=1.0)
    active_utilization: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class ThermalConfig(BaseModel):
    """Multi-node lumped RC thermal network configuration for Motor/ESC, Battery, Compute, and Solar/Air."""

    model_config = ConfigDict(extra="ignore")

    enabled: bool = True
    compute_throttling_enabled: bool = True
    solar_heating_enabled: bool = True
    ambient_temp_c: float = Field(default=20.0, ge=-70.0, le=70.0)
    solar_irradiance_wm2: float = Field(default=450.0, ge=0.0, le=1400.0)
    surface_albedo: float = Field(default=0.20, ge=0.0, le=0.98)
    drone_solar_absorptivity: float = Field(default=0.72, ge=0.05, le=0.98)
    drone_exposed_area_m2: float = Field(default=0.08, gt=0.002, le=5.0)

    # Node 1: Motor windings + ESC
    motor_thermal_capacitance_j_per_k: float = Field(default=45.0, ge=2.0, le=5000.0)
    motor_r_th_ambient_k_per_w: float = Field(default=3.2, ge=0.1, le=50.0)
    motor_propwash_cooling_gain: float = Field(default=0.45, ge=0.0, le=5.0)
    motor_airspeed_cooling_gain: float = Field(default=0.18, ge=0.0, le=5.0)
    motor_derate_start_c: float = Field(default=105.0, ge=60.0, le=180.0)
    motor_max_temp_c: float = Field(default=140.0, ge=80.0, le=220.0)
    motor_burnout_temp_c: float = Field(default=160.0, ge=100.0, le=260.0)
    esc_thermal_share: float = Field(default=0.35, ge=0.0, le=1.0)

    # Node 2: Battery pack
    battery_thermal_capacitance_j_per_k: float = Field(default=420.0, ge=10.0, le=50000.0)
    battery_r_th_ambient_k_per_w: float = Field(default=4.5, ge=0.2, le=40.0)
    battery_airflow_cooling_gain: float = Field(default=0.25, ge=0.0, le=4.0)
    battery_cond_to_chassis_w_per_k: float = Field(default=0.35, ge=0.0, le=20.0)
    battery_cold_derate_c: float = Field(default=10.0, ge=-20.0, le=25.0)
    battery_hot_derate_c: float = Field(default=55.0, ge=35.0, le=80.0)
    battery_runaway_c: float = Field(default=65.0, ge=45.0, le=110.0)

    # Node 3: Onboard Computation unit (NPU/GPU/SoC)
    compute_thermal_capacitance_j_per_k: float = Field(default=28.0, ge=2.0, le=2000.0)
    compute_r_th_jc_k_per_w: float = Field(default=0.80, ge=0.05, le=15.0)
    compute_r_th_ca_k_per_w: float = Field(default=3.80, ge=0.15, le=40.0)
    compute_cooling_mode: CoolingMode = "active_fan"
    compute_fan_cooling_multiplier: float = Field(default=1.8, ge=1.0, le=6.0)
    compute_propwash_coupling: float = Field(default=0.35, ge=0.0, le=3.0)
    compute_throttle_start_c: float = Field(default=82.0, ge=50.0, le=110.0)
    compute_throttle_max_c: float = Field(default=98.0, ge=65.0, le=125.0)
    compute_shutdown_c: float = Field(default=105.0, ge=75.0, le=135.0)
    compute_min_throttle_factor: float = Field(default=0.25, ge=0.05, le=0.95)

    compute_input: OnboardComputeThermalInput = Field(default_factory=OnboardComputeThermalInput)


class ThermalTelemetry(BaseModel):
    """Live multi-node thermal state emitted every simulation step."""

    model_config = ConfigDict(extra="ignore")

    ambient_temp_c: float = 20.0
    air_density_kgm3: float = 1.225
    solar_irradiance_wm2: float = 450.0
    solar_heat_gain_w: float = 0.0
    propwash_mps: float = 0.0
    airspeed_mps: float = 0.0

    # Motor + ESC node
    motor_temp_c: float = 20.0
    motor_temps_c: List[float] = Field(default_factory=list)
    esc_temp_c: float = 20.0
    motor_heat_w: float = 0.0
    motor_copper_loss_w: float = 0.0
    motor_core_esc_loss_w: float = 0.0
    motor_cooling_w: float = 0.0
    motor_derating_factor: float = 1.0
    motor_burnout_risk: float = 0.0
    burned_out_motors: List[int] = Field(default_factory=list)

    # Battery pack node
    battery_temp_c: float = 20.0
    battery_joule_heat_w: float = 0.0
    battery_entropic_heat_w: float = 0.0
    battery_cooling_w: float = 0.0
    battery_cold_derating: float = 1.0
    battery_hot_derating: float = 1.0
    battery_thermal_runaway_risk: float = 0.0

    # Onboard compute (NPU/GPU/SoC) node
    compute_junction_temp_c: float = 25.0
    compute_case_temp_c: float = 22.0
    compute_power_w: float = 10.0
    compute_utilization: float = 0.15
    compute_cooling_w: float = 0.0
    compute_throttled: bool = False
    compute_throttle_factor: float = 1.0
    effective_tops: float = 40.0
    base_inference_latency_ms: float = 2.5
    effective_inference_latency_ms: float = 2.5
    added_latency_ms: float = 0.0

    thermal_state: ThermalFailsafeState = "nominal"
    thermal_warnings: List[str] = Field(default_factory=list)


class EarthThermalConditions(BaseModel):
    """Global Earth thermal & atmospheric conditions for any (lat, lon) coordinate."""

    model_config = ConfigDict(extra="ignore")

    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    location_name: str = ""
    elevation_m: float = 0.0
    source: EarthThermalSource = "physics_climate_fallback"
    timestamp_utc: str = ""
    local_solar_hour: float = 12.0
    day_of_year: int = 172
    season: SeasonType = "summer"
    biome: str = "temperate_maritime"
    ambient_temp_c: float = 15.0
    surface_temp_c: float = 20.0
    sea_level_temp_c: float = 15.0
    lapse_rate_c_per_km: float = 6.5
    pressure_hpa: float = 1013.25
    humidity_pct: float = 50.0
    dew_point_c: float = 4.6
    air_density_kgm3: float = 1.225
    wind_speed_mps: float = 2.5
    wind_direction_deg: float = 240.0
    wind_mps: List[float] = Field(default_factory=lambda: [2.16, 1.25, 0.0])
    solar_zenith_deg: float = 35.0
    solar_elevation_deg: float = 55.0
    solar_irradiance_wm2: float = 650.0
    direct_irradiance_wm2: float = 520.0
    diffuse_irradiance_wm2: float = 130.0
    cloud_cover_pct: float = 20.0
    albedo: float = 0.20
    thermal_updraft_mps: float = 0.0
    density_altitude_m: float = 0.0
    battery_cold_risk: ThermalRiskLevel = "none"
    heat_stress_risk: ThermalRiskLevel = "none"


class BatteryThermalConfigUpdate(BaseModel):
    """Request payload for updating active simulation battery & thermal settings."""

    model_config = ConfigDict(extra="ignore")

    battery: Optional[BatteryConfig] = None
    thermal: Optional[ThermalConfig] = None
    compute_input: Optional[OnboardComputeThermalInput] = None
    include_thermo_obs: Optional[bool] = None


class EarthThermalLookupRequest(BaseModel):
    """Request payload for looking up global Earth thermal conditions at any coordinate."""

    model_config = ConfigDict(extra="ignore")

    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    elevation_m: Optional[float] = Field(default=None, ge=-500.0, le=9000.0)
    location_name: str = ""
    timestamp_utc: Optional[str] = None
    local_solar_hour: Optional[float] = Field(default=None, ge=0.0, le=24.0)
    day_of_year: Optional[int] = Field(default=None, ge=1, le=366)
    live: bool = True
    apply_to_env: bool = False


class ThermalDiagnosticRequest(BaseModel):
    """Request payload for headless battery + thermal profile simulation diagnostics."""

    model_config = ConfigDict(extra="ignore")

    duration_s: float = Field(default=120.0, ge=5.0, le=3600.0)
    dt_s: float = Field(default=0.5, ge=0.05, le=5.0)
    throttle_profile: Literal["hover", "cruise", "high_load", "burst"] = "hover"
    ambient_temp_c: Optional[float] = Field(default=None, ge=-70.0, le=70.0)
    solar_irradiance_wm2: Optional[float] = Field(default=None, ge=0.0, le=1400.0)
    air_density_kgm3: Optional[float] = Field(default=None, gt=0.2, le=2.0)
    battery: Optional[BatteryConfig] = None
    thermal: Optional[ThermalConfig] = None
    compute_input: Optional[OnboardComputeThermalInput] = None


class BatteryThermalDiagnosticsResponse(BaseModel):
    """Response payload for battery + thermal diagnostic simulation."""

    model_config = ConfigDict(extra="ignore")

    summary: Dict[str, Any] = Field(default_factory=dict)
    battery: BatteryTelemetry = Field(default_factory=BatteryTelemetry)
    thermal: ThermalTelemetry = Field(default_factory=ThermalTelemetry)
    earth_thermal: Optional[EarthThermalConditions] = None
    timeline: List[Dict[str, Any]] = Field(default_factory=list)


__all__ = [
    "BatteryChemistry",
    "BatteryConfig",
    "BatteryFailsafeState",
    "BatteryTelemetry",
    "BatteryThermalConfigUpdate",
    "BatteryThermalDiagnosticsResponse",
    "CoolingMode",
    "EarthThermalConditions",
    "EarthThermalLookupRequest",
    "EarthThermalSource",
    "OnboardComputeThermalInput",
    "QuantizationType",
    "SeasonType",
    "ThermalConfig",
    "ThermalDiagnosticRequest",
    "ThermalFailsafeState",
    "ThermalRiskLevel",
    "ThermalTelemetry",
    "normalize_battery_chemistry",
]
