"""FastAPI APIRouter for Battery Management System, Thermal Model, and Global Earth Thermal APIs.

Mounted in backend/main.py during integration (`app.include_router(thermo_router)`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request

from backend.gis.earth_thermal import resolve_earth_thermal
from backend.physics.battery import BatteryManagementSystem, get_chemistry_catalog
from backend.physics.constants import RHO_STD
from backend.physics.thermal import ThermalModel
from backend.schemas.battery_thermal import (
    BatteryConfig,
    BatteryThermalConfigUpdate,
    BatteryThermalDiagnosticsResponse,
    EarthThermalConditions,
    EarthThermalLookupRequest,
    OnboardComputeThermalInput,
    ThermalConfig,
    ThermalDiagnosticRequest,
)

thermo_router = APIRouter(tags=["battery-thermal"])


def _get_engine(request: Request) -> Any:
    return getattr(request.app.state, "physics_engine", None)


@thermo_router.get("/api/world/earth-thermal")
async def get_earth_thermal(
    request: Request,
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    elevation_m: Optional[float] = Query(default=None, ge=-500.0, le=9000.0),
    location_name: str = Query(default=""),
    timestamp_utc: Optional[str] = Query(default=None),
    local_solar_hour: Optional[float] = Query(default=None, ge=0.0, le=24.0),
    day_of_year: Optional[int] = Query(default=None, ge=1, le=366),
    live: bool = Query(default=True),
    apply_to_env: bool = Query(default=False),
) -> Dict[str, Any]:
    cond = await resolve_earth_thermal(
        lat=lat,
        lon=lon,
        elevation_m=elevation_m,
        location_name=location_name,
        timestamp_utc=timestamp_utc,
        local_solar_hour=local_solar_hour,
        day_of_year=day_of_year,
        live=live,
    )
    if apply_to_env:
        _apply_earth_thermal_to_app(request, cond)
    return cond.model_dump()


@thermo_router.post("/api/world/earth-thermal")
async def post_earth_thermal(
    req: EarthThermalLookupRequest,
    request: Request,
) -> Dict[str, Any]:
    cond = await resolve_earth_thermal(
        lat=req.lat,
        lon=req.lon,
        elevation_m=req.elevation_m,
        location_name=req.location_name,
        timestamp_utc=req.timestamp_utc,
        local_solar_hour=req.local_solar_hour,
        day_of_year=req.day_of_year,
        live=req.live,
    )
    if req.apply_to_env:
        _apply_earth_thermal_to_app(request, cond)
    return cond.model_dump()


def _apply_earth_thermal_to_app(request: Request, cond: EarthThermalConditions) -> None:
    eng = _get_engine(request)
    if eng is not None and hasattr(eng, "set_earth_thermal"):
        eng.set_earth_thermal(cond)
    env = getattr(request.app.state, "active_env", None)
    if env is not None:
        try:
            new_phys = env.physics.model_copy(
                update={
                    "temperature_c": cond.ambient_temp_c,
                    "pressure_hpa": cond.pressure_hpa,
                    "humidity_pct": cond.humidity_pct,
                    "air_density_kgm3": cond.air_density_kgm3,
                    "wind_mps": list(cond.wind_mps),
                }
            )
            meta = dict(env.source_metadata or {})
            meta["earth_thermal"] = cond.model_dump()
            request.app.state.active_env = env.model_copy(
                update={"physics": new_phys, "source_metadata": meta}
            )
        except Exception:
            pass


@thermo_router.get("/api/physics/battery/chemistries")
async def list_battery_chemistries() -> Dict[str, Any]:
    chems = get_chemistry_catalog()
    return {"chemistries": chems, "count": len(chems)}


@thermo_router.get("/api/physics/battery-thermal")
async def get_battery_thermal_status(request: Request) -> Dict[str, Any]:
    eng = _get_engine(request)
    if eng is None:
        bms = BatteryManagementSystem()
        thm = ThermalModel()
        return {
            "battery_config": bms.config.model_dump(),
            "thermal_config": thm.config.model_dump(),
            "compute_input": thm.config.compute_input.model_dump(),
            "battery": bms.to_dict(),
            "thermal": thm.to_dict(),
            "earth_thermal": None,
            "include_thermo_obs": False,
        }
    return {
        "battery_config": eng.bms.config.model_dump(),
        "thermal_config": eng.thermal.config.model_dump(),
        "compute_input": eng.thermal.config.compute_input.model_dump(),
        "battery": eng.get_battery_telemetry(),
        "thermal": eng.get_thermal_telemetry(),
        "earth_thermal": eng.get_earth_thermal(),
        "include_thermo_obs": bool(getattr(eng, "_include_thermo_obs", False)),
    }


@thermo_router.put("/api/physics/battery-thermal")
async def update_battery_thermal_config(
    payload: BatteryThermalConfigUpdate,
    request: Request,
) -> Dict[str, Any]:
    eng = _get_engine(request)
    if eng is None:
        raise HTTPException(status_code=503, detail="PhysicsEngine is not initialized.")

    if payload.battery is not None:
        eng.set_battery_config(payload.battery)
    if payload.thermal is not None:
        eng.set_thermal_config(payload.thermal)
    if payload.compute_input is not None:
        eng.set_compute_thermal_input(payload.compute_input)
    if payload.include_thermo_obs is not None:
        eng.set_include_thermo_obs(payload.include_thermo_obs)

    return {
        "ok": True,
        "battery_config": eng.bms.config.model_dump(),
        "thermal_config": eng.thermal.config.model_dump(),
        "compute_input": eng.thermal.config.compute_input.model_dump(),
        "battery": eng.get_battery_telemetry(),
        "thermal": eng.get_thermal_telemetry(),
        "earth_thermal": eng.get_earth_thermal(),
        "include_thermo_obs": bool(getattr(eng, "_include_thermo_obs", False)),
    }


@thermo_router.post("/api/physics/battery-thermal/simulate")
async def simulate_battery_thermal_diagnostics(
    req: ThermalDiagnosticRequest,
    request: Request,
) -> Dict[str, Any]:
    """Run a fast headless coupled BMS + 3-node thermal trajectory simulation for diagnostics."""
    eng = _get_engine(request)
    batt_cfg = req.battery or (eng.bms.config.model_copy(deep=True) if eng is not None else BatteryConfig())
    therm_cfg = req.thermal or (eng.thermal.config.model_copy(deep=True) if eng is not None else ThermalConfig())
    if req.compute_input is not None:
        therm_cfg = therm_cfg.model_copy(update={"compute_input": req.compute_input})
    if req.ambient_temp_c is not None:
        therm_cfg = therm_cfg.model_copy(update={"ambient_temp_c": req.ambient_temp_c})
    if req.solar_irradiance_wm2 is not None:
        therm_cfg = therm_cfg.model_copy(update={"solar_irradiance_wm2": req.solar_irradiance_wm2})

    n_motors = max(1, len(eng.robot.actuators)) if eng is not None else 4
    air_rho = float(req.air_density_kgm3) if req.air_density_kgm3 is not None else (
        float(getattr(eng, "_effective_rho", RHO_STD)) if eng is not None else RHO_STD
    )

    bms = BatteryManagementSystem(config=batt_cfg, ambient_temp_c=therm_cfg.ambient_temp_c)
    thm = ThermalModel(config=therm_cfg, num_motors=n_motors)

    # Load profile scaling (typical 2kg quadrotor hover ~180W, cruise ~240W, high_load ~420W, burst ~650W)
    profile_map = {
        "hover": (180.0, 7.5, 0.5),
        "cruise": (240.0, 9.0, 10.0),
        "high_load": (420.0, 11.5, 6.0),
        "burst": (650.0, 14.0, 14.0),
    }
    base_prop_w, wash_mps, airspeed_mps = profile_map[req.throttle_profile]
    # Scale propulsion power roughly by pack nominal Wh if a non-default pack is simulated
    pack_wh = max(5.0, bms.nominal_voltage_v * (batt_cfg.capacity_mah / 1000.0))
    scale_p = float(max(0.15, min(6.0, pack_wh / 74.0)))
    prop_w_nom = base_prop_w * scale_p

    steps = max(1, int(math.ceil(req.duration_s / req.dt_s)))
    sample_stride = max(1, steps // 80)

    timeline: List[Dict[str, Any]] = []
    peak_motor_c = thm.config.ambient_temp_c
    peak_batt_c = bms.temp_c
    peak_comp_c = thm.compute_junction_temp_c
    min_voltage_v = bms.terminal_voltage_v
    min_throttle_factor = 1.0
    throttle_onset_s: Optional[float] = None
    first_failsafe_s: Optional[float] = None
    first_failsafe_state: str = "nominal"

    for k in range(steps):
        t_s = (k + 1) * req.dt_s
        derate = float(min(thm.motor_derating_factors)) if thm.motor_derating_factors.size else 1.0
        prop_w = 0.0 if bms.failsafe_state == "cutoff" else prop_w_nom * max(0.2, derate)

        b_tel = bms.step(
            dt=req.dt_s,
            propulsion_power_w=prop_w,
            compute_power_w=thm.compute_power_w,
            battery_temp_c=thm.battery_temp_c,
        )
        per_motor_elec = prop_w / max(1, n_motors)
        # Approximate copper & core losses per motor
        cu_losses = [per_motor_elec * 0.14 * thm.winding_resistance_factor(i) for i in range(n_motors)]
        core_losses = [per_motor_elec * 0.05 for _ in range(n_motors)]
        washes = [0.0 if bms.failsafe_state == "cutoff" else wash_mps for _ in range(n_motors)]

        t_tel = thm.step(
            dt=req.dt_s,
            motor_copper_losses_w=cu_losses,
            motor_core_losses_w=core_losses,
            esc_loss_w=b_tel.esc_loss_w,
            motor_propwash_mps=washes,
            battery_current_a=b_tel.current_a,
            battery_r_int_ohm=b_tel.internal_resistance_ohm,
            battery_chemistry=b_tel.chemistry,
            airspeed_mps=airspeed_mps,
            air_density_kgm3=air_rho,
        )

        peak_motor_c = max(peak_motor_c, t_tel.motor_temp_c)
        peak_batt_c = max(peak_batt_c, t_tel.battery_temp_c)
        peak_comp_c = max(peak_comp_c, t_tel.compute_junction_temp_c)
        min_voltage_v = min(min_voltage_v, b_tel.terminal_voltage_v)
        min_throttle_factor = min(min_throttle_factor, t_tel.compute_throttle_factor)
        if throttle_onset_s is None and t_tel.compute_throttled:
            throttle_onset_s = round(t_s, 2)
        if first_failsafe_s is None and b_tel.failsafe_state != "nominal":
            first_failsafe_s = round(t_s, 2)
            first_failsafe_state = b_tel.failsafe_state

        if k % sample_stride == 0 or k == steps - 1:
            timeline.append(
                {
                    "t_s": round(t_s, 2),
                    "soc_pct": b_tel.soc_pct,
                    "voltage_v": b_tel.terminal_voltage_v,
                    "current_a": b_tel.current_a,
                    "power_w": b_tel.power_w,
                    "motor_temp_c": t_tel.motor_temp_c,
                    "battery_temp_c": t_tel.battery_temp_c,
                    "compute_tj_c": t_tel.compute_junction_temp_c,
                    "compute_throttle_factor": t_tel.compute_throttle_factor,
                    "failsafe_state": b_tel.failsafe_state,
                }
            )

    resp = BatteryThermalDiagnosticsResponse(
        summary={
            "duration_s": round(req.duration_s, 2),
            "throttle_profile": req.throttle_profile,
            "final_soc_pct": bms.get_telemetry().soc_pct,
            "min_voltage_v": round(min_voltage_v, 3),
            "peak_motor_temp_c": round(peak_motor_c, 2),
            "peak_battery_temp_c": round(peak_batt_c, 2),
            "peak_compute_tj_c": round(peak_comp_c, 2),
            "min_compute_throttle_factor": round(min_throttle_factor, 4),
            "compute_throttle_onset_s": throttle_onset_s,
            "first_failsafe_s": first_failsafe_s,
            "first_failsafe_state": first_failsafe_state,
            "est_endurance_min": round(bms.get_telemetry().est_remaining_time_s / 60.0 + req.duration_s / 60.0, 2),
        },
        battery=bms.get_telemetry(),
        thermal=thm.get_telemetry(),
        earth_thermal=None,
        timeline=timeline,
    )
    return resp.model_dump()


__all__ = ["thermo_router"]
