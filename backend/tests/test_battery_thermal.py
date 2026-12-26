"""Comprehensive unit & integration tests for Battery Management System (Req #7),
Multi-Node Thermal Model + Global Earth Thermal Environment (Req #9),
Sim2Real controller response, GIS presets, and thermo_router endpoints."""

from __future__ import annotations

import asyncio
import math
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.catalog import get_default_robot
from backend.control.adaptive_control import derive_context_control_config
from backend.control.dynamic_controller import (
    CascadedDynamicController,
    ControlEngineeringConfig,
    StructuredDroneState,
)
from backend.gis.earth_thermal import (
    compute_moist_air_density,
    resolve_earth_thermal,
    resolve_earth_thermal_offline,
)
from backend.gis.presets import get_preset_by_id, list_presets
from backend.physics.battery import (
    CHEMISTRY_PROFILES,
    BatteryManagementSystem,
    cell_ocv,
    estimate_battery_inertia_kgm2,
    estimate_battery_mass_kg,
    get_chemistry_catalog,
)
from backend.physics.constants import FIXED_CONTROL_DT, RHO_STD
from backend.physics.engine import PhysicsEngine
from backend.physics.thermal import ThermalModel
from backend.physics.thermo_router import thermo_router
from backend.schemas.battery_thermal import (
    BatteryConfig,
    OnboardComputeThermalInput,
    ThermalConfig,
    normalize_battery_chemistry,
)
from backend.schemas.models import EnvironmentSpec, PhysicsParams, TerrainData


def _flat_env(temp_c: float = 20.0, pressure_hpa: float = 1013.25) -> EnvironmentSpec:
    g = 17
    return EnvironmentSpec(
        id="thermo_test_flat",
        name="Thermo Test Flat",
        terrain=TerrainData(grid_size=g, size_m=120.0, min_height_m=0.0, max_height_m=0.0, heights=[0.0] * (g * g)),
        physics=PhysicsParams(
            temperature_c=temp_c,
            pressure_hpa=pressure_hpa,
            wind_mps=[0.0, 0.0, 0.0],
            turbulence_intensity=0.0,
            ground_effect_enabled=False,
        ),
        spawn_position=[0.0, 0.0, 8.0],
        waypoints=[[0.0, 0.0, 8.0], [30.0, 0.0, 8.0]],
    )


# --- 1. Battery Management System (Req #7) ---


def test_all_chemistries_ocv_curves_and_normalization() -> None:
    assert normalize_battery_chemistry("Li-ion") == "LiIon_NMC"
    assert normalize_battery_chemistry("Solid-State") == "SolidState"
    assert normalize_battery_chemistry("LFP") == "LiFePO4"
    assert normalize_battery_chemistry("Li-HV") == "LiHV"

    catalog = get_chemistry_catalog()
    assert len(catalog) == 6

    for chem in CHEMISTRY_PROFILES:
        v0 = cell_ocv(chem, 0.0)
        v50 = cell_ocv(chem, 0.5)
        v100 = cell_ocv(chem, 1.0)
        assert v0 < v50 < v100

    # LiFePO4 must have a noticeably flatter mid-SoC plateau (35% -> 80%) than Li-ion NMC
    lfp_span = cell_ocv("LiFePO4", 0.80) - cell_ocv("LiFePO4", 0.35)
    nmc_span = cell_ocv("LiIon_NMC", 0.80) - cell_ocv("LiIon_NMC", 0.35)
    assert lfp_span < nmc_span * 0.45

    # SolidState has highest energy density -> lightest pack for same Wh
    m_lipo = estimate_battery_mass_kg(BatteryConfig(chemistry="LiPo", cells_s=6, capacity_mah=5000))
    m_ssb = estimate_battery_mass_kg(BatteryConfig(chemistry="SolidState", cells_s=6, capacity_mah=5000))
    assert m_ssb < m_lipo * 0.65
    inertia = estimate_battery_inertia_kgm2(m_lipo)
    assert inertia.shape == (3, 3) and np.all(np.diag(inertia) > 0.0)


def test_bms_voltage_sag_peukert_cold_hot_soh_and_failsafes() -> None:
    # 1. Higher load produces deeper voltage sag & Peukert effect consumes more SoC per Wh at high C-rate
    cfg = BatteryConfig(chemistry="LiPo", cells_s=4, cells_p=1, capacity_mah=2000.0, c_rating=40.0)
    bms_low = BatteryManagementSystem(cfg, ambient_temp_c=25.0)
    bms_hi = BatteryManagementSystem(cfg, ambient_temp_c=25.0)

    # Same total energy (50W for 20s = 1000J vs 500W for 2s = 1000J)
    for _ in range(20):
        t_low = bms_low.step(1.0, propulsion_power_w=40.0, compute_power_w=5.0)
    for _ in range(20):
        t_hi = bms_hi.step(0.1, propulsion_power_w=450.0, compute_power_w=5.0)

    assert t_hi.voltage_sag_v > t_low.voltage_sag_v * 4.0
    assert t_hi.terminal_voltage_v < t_low.terminal_voltage_v
    assert t_hi.c_rate > t_low.c_rate
    # Peukert effect + higher I^2R losses mean high-rate consumes more SoC for same mechanical energy
    assert (1.0 - bms_hi.soc) > (1.0 - bms_low.soc)

    # 2. Cold temperature (<10C) increases internal resistance & reduces usable capacity
    r_warm = bms_low.compute_internal_resistance(25.0, 0.5)
    r_cold = bms_low.compute_internal_resistance(-10.0, 0.5)
    assert r_cold > r_warm * 2.0
    assert bms_low.cold_capacity_factor(-10.0) < 0.80
    assert bms_low.cold_capacity_factor(25.0) == pytest.approx(1.0)

    # 3. SoH degradation raises R_int and lowers usable capacity
    bms_aged = BatteryManagementSystem(BatteryConfig(chemistry="LiPo", cells_s=4, capacity_mah=5000.0, soh=0.75, cycle_count=400))
    bms_new = BatteryManagementSystem(BatteryConfig(chemistry="LiPo", cells_s=4, capacity_mah=5000.0, soh=1.0, cycle_count=0))
    assert bms_aged.compute_internal_resistance(25.0, 0.5) > bms_new.compute_internal_resistance(25.0, 0.5) * 1.4
    assert bms_aged.get_telemetry().usable_capacity_mah < bms_new.get_telemetry().usable_capacity_mah

    # 4. Hot temperature (>55C) derates max discharge current & triggers thermal runaway cutoff at 70C
    assert bms_new.hot_current_limit_factor(60.0) < 0.85
    t_runaway = bms_new.step(0.1, propulsion_power_w=50.0, battery_temp_c=72.0)
    assert t_runaway.failsafe_state == "cutoff"
    assert t_runaway.brownout_cutoff is True

    # 5. Failsafe progression across SoC levels
    bms_fs = BatteryManagementSystem(BatteryConfig(chemistry="LiPo", cells_s=4, capacity_mah=5000.0), ambient_temp_c=25.0)
    states_seen = []
    for soc in (0.80, 0.22, 0.13, 0.06, 0.003):
        bms_fs.soc = soc
        tel = bms_fs.step(0.05, propulsion_power_w=60.0)
        states_seen.append(tel.failsafe_state)
    assert states_seen == ["nominal", "low_warning", "critical_rtl", "forced_land", "cutoff"]


# --- 2. Multi-Node Thermal Model (Req #9) ---


def test_motor_thermal_heating_propwash_cooling_derating_and_burnout() -> None:
    # Propwash cools motors significantly compared to stalled/zero propwash at same heat load
    thm_still = ThermalModel(ThermalConfig(ambient_temp_c=25.0, solar_irradiance_wm2=0.0), num_motors=4)
    thm_wash = ThermalModel(ThermalConfig(ambient_temp_c=25.0, solar_irradiance_wm2=0.0), num_motors=4)

    for _ in range(120):
        t_still = thm_still.step(
            1.0,
            motor_copper_losses_w=[18.0] * 4,
            motor_core_losses_w=[4.0] * 4,
            esc_loss_w=12.0,
            motor_propwash_mps=[0.0] * 4,
            battery_current_a=25.0,
            battery_r_int_ohm=0.02,
            airspeed_mps=0.0,
        )
        t_wash = thm_wash.step(
            1.0,
            motor_copper_losses_w=[18.0] * 4,
            motor_core_losses_w=[4.0] * 4,
            esc_loss_w=12.0,
            motor_propwash_mps=[12.0] * 4,
            battery_current_a=25.0,
            battery_r_int_ohm=0.02,
            airspeed_mps=8.0,
        )
    assert t_still.motor_temp_c > t_wash.motor_temp_c + 15.0
    assert thm_still.winding_resistance_factor(0) > 1.10

    # Extreme heat pushes motor past derate_start (105C) and burnout (160C)
    thm_hot = ThermalModel(
        ThermalConfig(ambient_temp_c=40.0, motor_thermal_capacitance_j_per_k=15.0),
        num_motors=4,
    )
    saw_derate = False
    for _ in range(180):
        tt = thm_hot.step(
            1.0,
            motor_copper_losses_w=[55.0, 5.0, 5.0, 5.0],
            motor_core_losses_w=[10.0, 2.0, 2.0, 2.0],
            esc_loss_w=10.0,
            motor_propwash_mps=[0.0] * 4,
            battery_current_a=20.0,
            battery_r_int_ohm=0.02,
        )
        if tt.motor_derating_factor < 0.95 and 0 not in tt.burned_out_motors:
            saw_derate = True
    assert saw_derate is True
    assert 0 in thm_hot.burned_out_motors
    assert thm_hot.motor_derating_factors[0] == 0.0
    assert thm_hot.motor_derating_factors[1] == 1.0


def test_compute_thermal_throttling_from_model_load_and_cooling_modes() -> None:
    # Heavy 1.5B FP16 model on passive heatsink in hot desert -> Tj rises above 82C -> throttles TOPS & adds latency!
    heavy_ci = OnboardComputeThermalInput(
        device_name="Jetson Orin Nano",
        peak_tops=40.0,
        tdp_w=20.0,
        idle_power_w=3.5,
        model_name="qwen_1.5b",
        model_param_count=1_500_000_000,
        model_flops_per_inference=3.0e9,
        quantization="fp16",
        inference_hz=30.0,
        base_inference_latency_ms=12.0,
        camera_enabled=True,
        camera_fps=30.0,
        camera_pixels=1280 * 720,
        lidar_enabled=True,
        lidar_rays=64,
        sensor_fusion_load=0.5,
    )
    thm_passive = ThermalModel(
        ThermalConfig(
            ambient_temp_c=42.0,
            solar_irradiance_wm2=950.0,
            compute_cooling_mode="passive_heatsink",
            compute_r_th_ca_k_per_w=4.2,
            compute_input=heavy_ci,
        )
    )
    thm_liquid = ThermalModel(
        ThermalConfig(
            ambient_temp_c=42.0,
            solar_irradiance_wm2=950.0,
            compute_cooling_mode="liquid_coldplate",
            compute_r_th_ca_k_per_w=4.2,
            compute_input=heavy_ci,
        )
    )
    for _ in range(240):
        t_pas = thm_passive.step(
            1.0,
            motor_copper_losses_w=[4.0] * 4,
            motor_core_losses_w=[1.0] * 4,
            esc_loss_w=3.0,
            motor_propwash_mps=[0.0] * 4,
            battery_current_a=10.0,
            battery_r_int_ohm=0.02,
        )
        t_liq = thm_liquid.step(
            1.0,
            motor_copper_losses_w=[4.0] * 4,
            motor_core_losses_w=[1.0] * 4,
            esc_loss_w=3.0,
            motor_propwash_mps=[0.0] * 4,
            battery_current_a=10.0,
            battery_r_int_ohm=0.02,
        )

    assert t_pas.compute_junction_temp_c > t_liq.compute_junction_temp_c + 20.0
    assert t_pas.compute_throttled is True
    assert t_pas.compute_throttle_factor < 0.85
    assert t_pas.effective_tops < heavy_ci.peak_tops * 0.85
    assert t_pas.effective_inference_latency_ms > heavy_ci.base_inference_latency_ms * 1.15
    assert t_pas.added_latency_ms > 2.0
    assert t_pas.solar_heat_gain_w > 30.0


# --- 3. Global Earth Thermal Conditions (Req #9) ---


def test_earth_thermal_global_coordinates_offline_and_live_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    # Equator rainforest (Singapore), Sahara desert, Arctic (Svalbard), High-altitude (Lhasa/Tibet), Antarctica
    singapore = resolve_earth_thermal_offline(1.3521, 103.8198, elevation_m=15.0, local_solar_hour=13.5, day_of_year=172)
    sahara = resolve_earth_thermal_offline(23.8, 11.5, elevation_m=450.0, local_solar_hour=14.0, day_of_year=195)
    arctic = resolve_earth_thermal_offline(78.2232, 15.6267, elevation_m=30.0, local_solar_hour=12.0, day_of_year=15)
    tibet = resolve_earth_thermal_offline(29.65, 91.11, elevation_m=3650.0, local_solar_hour=13.0, day_of_year=172)
    antarctica = resolve_earth_thermal_offline(-77.85, 166.67, elevation_m=2200.0, local_solar_hour=12.0, day_of_year=172)

    assert singapore.biome == "equatorial_rainforest"
    assert singapore.humidity_pct > 70.0
    assert sahara.biome == "subtropical_desert"
    assert sahara.ambient_temp_c > 32.0 and sahara.humidity_pct < 30.0 and sahara.solar_irradiance_wm2 > 650.0
    assert sahara.surface_temp_c > sahara.ambient_temp_c + 5.0
    assert arctic.biome == "arctic_tundra" and arctic.ambient_temp_c < 0.0 and arctic.battery_cold_risk in ("high", "severe")
    assert tibet.biome == "alpine_high_altitude"
    assert tibet.pressure_hpa < 700.0 and tibet.air_density_kgm3 < 0.90 and tibet.density_altitude_m > 3000.0
    assert antarctica.biome == "polar_ice_cap" and antarctica.ambient_temp_c < -20.0 and antarctica.albedo >= 0.75

    # Nighttime has zero solar irradiance
    night_sahara = resolve_earth_thermal_offline(23.8, 11.5, elevation_m=450.0, local_solar_hour=2.0, day_of_year=195)
    assert night_sahara.solar_irradiance_wm2 == 0.0
    assert night_sahara.ambient_temp_c < sahara.ambient_temp_c - 10.0

    # Moist air density formula sanity
    assert compute_moist_air_density(15.0, 1013.25, 0.0) == pytest.approx(RHO_STD, abs=0.005)

    # Async live fetch timeout gracefully falls back to physics_climate_fallback
    async def _fail_get(self, url, *args, **kwargs):
        raise httpx.ConnectTimeout("simulated offline")

    monkeypatch.setattr(httpx.AsyncClient, "get", _fail_get)
    fb = asyncio.run(resolve_earth_thermal(46.5935, 7.9091, elevation_m=1500.0, live=True))
    assert fb.source == "physics_climate_fallback"
    assert fb.pressure_hpa < 900.0

    # Mocked live Open-Meteo success populates source="open_meteo_live"
    async def _ok_get(self, url, *args, **kwargs):
        return httpx.Response(
            200,
            json={
                "elevation": 820.0,
                "current": {
                    "temperature_2m": 39.4,
                    "relative_humidity_2m": 12.0,
                    "surface_pressure": 920.5,
                    "wind_speed_10m": 5.2,
                    "wind_direction_10m": 270.0,
                    "shortwave_radiation": 940.0,
                    "cloud_cover": 5.0,
                },
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", _ok_get)
    live = asyncio.run(resolve_earth_thermal(35.06, -117.88, live=True))
    assert live.source == "open_meteo_live"
    assert live.ambient_temp_c == pytest.approx(39.4, abs=0.05)
    assert live.solar_irradiance_wm2 == pytest.approx(940.0, abs=0.5)
    assert live.heat_stress_risk in ("high", "severe")


def test_all_gis_presets_carry_earth_thermal_metadata() -> None:
    presets = list_presets()
    assert len(presets) >= 6
    for env in presets:
        assert "earth_thermal" in env.source_metadata
        et = env.source_metadata["earth_thermal"]
        assert -90.0 <= et["lat"] <= 90.0
        assert -180.0 <= et["lon"] <= 180.0
        assert et["air_density_kgm3"] > 0.5
        assert env.geo_bbox is not None


# --- 4. Sim2Real Engine + Controller Integration ---


def test_engine_battery_thermal_integration_latency_injection_and_obs() -> None:
    robot = get_default_robot()
    env = _flat_env(temp_c=35.0)
    eng = PhysicsEngine(robot, env)

    # Default obs_dim stays 18 + lidar_rays (backward compatible!)
    base_dim = 18 + robot.sensors.lidar_rays
    assert eng.obs_dim == base_dim

    obs, sd = eng.step([0.0, 0.0, 0.0, 0.0], dt=FIXED_CONTROL_DT)
    assert obs.shape == (base_dim,)
    assert "battery" in sd and "thermal" in sd and "battery_thermal_obs" in sd
    assert len(sd["battery_thermal_obs"]) == 8

    # Enabling include_thermo_obs appends 8 normalized battery+thermal features
    eng.set_include_thermo_obs(True)
    assert eng.obs_dim == base_dim + 8
    obs_ext, _ = eng.step([0.0, 0.0, 0.0, 0.0], dt=FIXED_CONTROL_DT)
    assert obs_ext.shape == (base_dim + 8,)

    # Compute thermal throttling injects real latency into PhysicsEngine._effective_action_delay_ms()
    eng.thermal.compute_junction_temp_c = 95.0
    eng.thermal._update_derating_and_throttle()
    assert eng.thermal.compute_throttle_factor < 0.7
    assert eng.thermal.added_latency_ms > 0.5
    assert eng._effective_action_delay_ms() >= eng.thermal.added_latency_ms

    # Frame dict carries top-level and state-level battery & thermal payloads
    frame = eng.get_frame()
    assert "battery" in frame and "thermal" in frame
    assert "battery" in frame["state"] and "thermal" in frame["state"]


def test_controller_voltage_compensation_rtl_and_forced_land() -> None:
    ctrl = CascadedDynamicController(config=ControlEngineeringConfig(), control_mode="ctbr")
    base_sd: Dict[str, Any] = {
        "position": [20.0, 10.0, 10.0],
        "goal_position": [40.0, 10.0, 10.0],
        "velocity": [0.0, 0.0, 0.0],
        "quaternion": [1.0, 0.0, 0.0, 0.0],
        "angular_velocity": [0.0, 0.0, 0.0],
        "wind_mps": [0.0, 0.0, 0.0],
        "battery_soc": 0.90,
        "battery": {"terminal_voltage_v": 15.8, "nominal_voltage_v": 14.8, "failsafe_state": "nominal"},
        "thermal": {"motor_derating_factor": 1.0, "compute_throttle_factor": 1.0, "added_latency_ms": 0.0},
    }
    st_nom = StructuredDroneState.from_state_dict(base_sd, agl_m=10.0)
    act_nom = ctrl.compute_action(st_nom)

    # Under voltage sag (12.0V vs 14.8V nominal), controller boosts collective throttle!
    sag_sd = dict(base_sd)
    sag_sd["battery"] = {"terminal_voltage_v": 12.0, "nominal_voltage_v": 14.8, "failsafe_state": "low_warning"}
    st_sag = StructuredDroneState.from_state_dict(sag_sd, agl_m=10.0)
    act_sag = ctrl.compute_action(st_sag)
    assert act_sag[0] > act_nom[0] + 0.05

    # Critical RTL redirects velocity back toward home [0, 0, z] (-X direction from x=20)
    rtl_sd = dict(base_sd, battery_soc=0.12)
    rtl_sd["battery"] = {"terminal_voltage_v": 13.4, "nominal_voltage_v": 14.8, "failsafe_state": "critical_rtl"}
    st_rtl = StructuredDroneState.from_state_dict(rtl_sd, agl_m=10.0)
    cmd_rtl = ctrl.compute_reference_command(st_rtl)
    assert cmd_rtl.vx < -0.5

    # Forced land commands smooth vertical descent (vz < 0, vx == vy == 0)
    land_sd = dict(base_sd, battery_soc=0.05)
    land_sd["battery"] = {"terminal_voltage_v": 12.8, "nominal_voltage_v": 14.8, "failsafe_state": "forced_land"}
    st_land = StructuredDroneState.from_state_dict(land_sd, agl_m=10.0)
    cmd_land = ctrl.compute_reference_command(st_land)
    assert cmd_land.vz < -0.4 and cmd_land.vx == 0.0 and cmd_land.vy == 0.0

    # Cold environment adapts control config with higher voltage_comp_gain & earlier RTL threshold
    cold_cfg, cold_sum = derive_context_control_config(get_default_robot(), _flat_env(temp_c=-10.0))
    warm_cfg, _ = derive_context_control_config(get_default_robot(), _flat_env(temp_c=22.0))
    assert cold_sum["adjustments"]["thermal"] == "cold_battery_voltage_comp_and_early_rtl"
    assert cold_cfg.voltage_comp_gain > warm_cfg.voltage_comp_gain
    assert cold_cfg.rtl_soc_threshold > warm_cfg.rtl_soc_threshold


# --- 5. FastAPI thermo_router Endpoints ---


def test_thermo_router_endpoints_end_to_end() -> None:
    app = FastAPI()
    robot = get_default_robot()
    env = get_preset_by_id("mojave_test_range")
    assert env is not None
    app.state.active_robot = robot
    app.state.active_env = env
    app.state.physics_engine = PhysicsEngine(robot, env)
    app.include_router(thermo_router)

    with TestClient(app) as client:
        # 1. Chemistries catalog
        r_chem = client.get("/api/physics/battery/chemistries")
        assert r_chem.status_code == 200
        assert r_chem.json()["count"] == 6

        # 2. Earth thermal lookup (GET + POST with live=False for deterministic offline speed)
        r_et = client.get("/api/world/earth-thermal", params={"lat": 35.06, "lon": -117.88, "live": False, "apply_to_env": True})
        assert r_et.status_code == 200
        et_body = r_et.json()
        assert et_body["biome"] == "subtropical_desert"
        assert app.state.physics_engine.get_earth_thermal() is not None

        r_et_post = client.post("/api/world/earth-thermal", json={"lat": 78.22, "lon": 15.63, "live": False})
        assert r_et_post.status_code == 200
        assert r_et_post.json()["biome"] == "arctic_tundra"

        # 3. GET & PUT /api/physics/battery-thermal
        r_get = client.get("/api/physics/battery-thermal")
        assert r_get.status_code == 200
        assert "battery" in r_get.json() and "thermal" in r_get.json()

        r_put = client.put(
            "/api/physics/battery-thermal",
            json={
                "battery": {"chemistry": "LiIon_NMC", "cells_s": 6, "cells_p": 2, "capacity_mah": 8400.0, "c_rating": 12.0},
                "include_thermo_obs": True,
            },
        )
        assert r_put.status_code == 200
        put_body = r_put.json()
        assert put_body["battery_config"]["chemistry"] == "LiIon_NMC"
        assert put_body["battery_config"]["cells_s"] == 6
        assert put_body["battery_config"]["cells_p"] == 2
        assert put_body["include_thermo_obs"] is True

        # 4. POST /api/physics/battery-thermal/simulate diagnostics
        r_sim = client.post(
            "/api/physics/battery-thermal/simulate",
            json={"duration_s": 60.0, "dt_s": 1.0, "throttle_profile": "high_load", "ambient_temp_c": 38.0},
        )
        assert r_sim.status_code == 200
        sim_body = r_sim.json()
        assert sim_body["summary"]["peak_motor_temp_c"] > 38.0
        assert len(sim_body["timeline"]) >= 10
