"""Global Earth thermal & atmospheric condition resolver (Req #9).

Resolves rich, physically accurate thermal & atmospheric conditions for ANY
coordinate (lat, lon) on Earth using:
1. Live Open-Meteo weather + elevation fetch (short timeout + TTL cache) when online
2. Deterministic physics-grade global climate/biome/elevation/season/solar-zenith/
   ISA-lapse-rate/moist-air-density/albedo/wind/updraft fallback when offline or timed out.
"""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

import httpx

from backend.physics.constants import (
    ISA_LAPSE_RATE_C_PER_M,
    ISA_SEA_LEVEL_PRESSURE_HPA,
    ISA_SEA_LEVEL_TEMP_C,
    R_DRY_AIR,
    R_WATER_VAPOR,
    RHO_STD,
    SOLAR_CONSTANT_WM2,
    T_KELVIN_OFFSET,
)
from backend.schemas.battery_thermal import (
    EarthThermalConditions,
    SeasonType,
    ThermalRiskLevel,
)

logger = logging.getLogger("dronelab.gis.earth_thermal")

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
_LIVE_CACHE: Dict[Tuple[float, float], Tuple[float, Dict[str, Any]]] = {}
_CACHE_TTL_S: float = 600.0


def compute_moist_air_density(temp_c: float, pressure_hpa: float, humidity_pct: float) -> float:
    """Moist air density (kg/m^3) via Tetens saturation vapor pressure."""
    t_k = max(180.0, float(temp_c) + T_KELVIN_OFFSET)
    p_pa = max(1000.0, float(pressure_hpa) * 100.0)
    rh = max(0.0, min(100.0, float(humidity_pct))) / 100.0
    p_sat = 610.78 * math.exp((17.27 * temp_c) / max(1.0, temp_c + 237.3))
    p_v = min(p_pa * 0.5, rh * p_sat)
    p_d = max(100.0, p_pa - p_v)
    return float(p_d / (R_DRY_AIR * t_k) + p_v / (R_WATER_VAPOR * t_k))


def compute_barometric_pressure_hpa(elevation_m: float, sea_level_pressure_hpa: float = ISA_SEA_LEVEL_PRESSURE_HPA) -> float:
    """ISA hypsometric barometric pressure (hPa) at elevation_m."""
    h = max(-500.0, min(11000.0, float(elevation_m)))
    base = max(0.1, 1.0 - (ISA_LAPSE_RATE_C_PER_M * h) / (ISA_SEA_LEVEL_TEMP_C + T_KELVIN_OFFSET))
    return float(sea_level_pressure_hpa * (base ** 5.25588))


def compute_dew_point_c(temp_c: float, humidity_pct: float) -> float:
    """Magnus-Tetens dew point temperature (C)."""
    rh = max(1.0, min(100.0, float(humidity_pct))) / 100.0
    a, b = 17.27, 237.7
    gamma = (a * temp_c) / (b + temp_c) + math.log(rh)
    return float((b * gamma) / max(0.1, a - gamma))


def compute_density_altitude_m(air_density_kgm3: float) -> float:
    """Equivalent ISA altitude (m) corresponding to air_density_kgm3."""
    ratio = max(0.15, min(1.5, float(air_density_kgm3) / RHO_STD))
    # ISA troposphere: rho / rho0 = (1 - L*h/T0)^4.25588
    term = 1.0 - (ratio ** (1.0 / 4.25588))
    return float(term * (ISA_SEA_LEVEL_TEMP_C + T_KELVIN_OFFSET) / ISA_LAPSE_RATE_C_PER_M)


def estimate_global_elevation_m(lat: float, lon: float) -> float:
    """Deterministic coarse global elevation estimator (m) when offline and elevation is unspecified."""
    # Major high-elevation plateaus & mountain ranges
    if 27.0 <= lat <= 38.0 and 74.0 <= lon <= 102.0:
        return 4400.0  # Tibetan Plateau / Himalaya
    if -34.0 <= lat <= 6.0 and -79.0 <= lon <= -65.0:
        return 3400.0  # Andes cordillera
    if 44.5 <= lat <= 47.8 and 5.5 <= lon <= 16.0:
        return 1750.0  # European Alps
    if 35.0 <= lat <= 49.0 and -115.0 <= lon <= -104.0:
        return 2100.0  # Rocky Mountains / Colorado Plateau
    if 5.0 <= lat <= 15.0 and 35.0 <= lon <= 43.0:
        return 2200.0  # Ethiopian Highlands
    if lat <= -68.0:
        return 2100.0  # Antarctic Ice Sheet
    if 65.0 <= lat <= 82.0 and -52.0 <= lon <= -24.0:
        return 1900.0  # Greenland Ice Sheet
    if 33.0 <= lat <= 38.0 and -119.5 <= lon <= -114.0:
        return 750.0  # Mojave / Great Basin
    if 16.0 <= lat <= 30.0 and -12.0 <= lon <= 34.0:
        return 450.0  # Sahara interior plateau
    if 28.0 <= lat <= 42.0 and 44.0 <= lon <= 62.0:
        return 950.0  # Iranian Plateau / Zagros
    if 36.0 <= lat <= 45.0 and 76.0 <= lon <= 108.0:
        return 1100.0  # Gobi / Tarim Basin
    # Gentle deterministic coastal/inland relief fallback
    relief = 85.0 + 65.0 * math.sin(math.radians(lat * 3.1)) * math.cos(math.radians(lon * 2.3))
    return round(max(5.0, relief), 1)


def classify_biome(lat: float, lon: float, elevation_m: float) -> Tuple[str, Dict[str, float]]:
    """Classify (lat, lon, elevation) into a climate biome with physical parameters."""
    alat = abs(lat)
    if lat <= -65.0 or (lat >= 66.0 and -55.0 <= lon <= -20.0):
        return "polar_ice_cap", {
            "temp_offset_c": -14.0,
            "diurnal_amp_c": 3.5,
            "humidity_pct": 58.0,
            "cloud_pct": 45.0,
            "albedo": 0.80,
            "wind_base_mps": 6.5,
            "updraft_gain": 0.0,
        }
    if alat >= 64.0:
        return "arctic_tundra", {
            "temp_offset_c": -4.0,
            "diurnal_amp_c": 4.5,
            "humidity_pct": 65.0,
            "cloud_pct": 55.0,
            "albedo": 0.58,
            "wind_base_mps": 5.2,
            "updraft_gain": 0.05,
        }
    if elevation_m >= 2000.0:
        return "alpine_high_altitude", {
            "temp_offset_c": -1.0,
            "diurnal_amp_c": 7.5,
            "humidity_pct": 44.0,
            "cloud_pct": 32.0,
            "albedo": 0.34,
            "wind_base_mps": 5.0,
            "updraft_gain": 0.35,
        }

    # Subtropical & mid-latitude desert belts
    is_desert = (
        (14.0 <= lat <= 33.0 and -16.0 <= lon <= 60.0)  # Sahara + Arabian
        or (24.0 <= lat <= 38.0 and -120.0 <= lon <= -104.0)  # Mojave / Sonoran
        or (-32.0 <= lat <= -18.0 and 115.0 <= lon <= 142.0)  # Australian Outback
        or (-28.0 <= lat <= -15.0 and -72.0 <= lon <= -66.5)  # Atacama
        or (37.0 <= lat <= 46.0 and 76.0 <= lon <= 108.0)  # Gobi / Taklamakan
    )
    if is_desert:
        return "subtropical_desert", {
            "temp_offset_c": 6.5,
            "diurnal_amp_c": 11.5,
            "humidity_pct": 16.0,
            "cloud_pct": 10.0,
            "albedo": 0.35,
            "wind_base_mps": 4.2,
            "updraft_gain": 0.85,
        }

    if alat < 12.0:
        return "equatorial_rainforest", {
            "temp_offset_c": 1.5,
            "diurnal_amp_c": 3.8,
            "humidity_pct": 84.0,
            "cloud_pct": 52.0,
            "albedo": 0.14,
            "wind_base_mps": 2.4,
            "updraft_gain": 0.30,
        }
    if alat < 24.0:
        return "tropical_savanna", {
            "temp_offset_c": 1.2,
            "diurnal_amp_c": 6.2,
            "humidity_pct": 68.0,
            "cloud_pct": 36.0,
            "albedo": 0.19,
            "wind_base_mps": 3.4,
            "updraft_gain": 0.45,
        }
    if alat >= 55.0:
        return "boreal_taiga", {
            "temp_offset_c": -1.5,
            "diurnal_amp_c": 6.5,
            "humidity_pct": 66.0,
            "cloud_pct": 54.0,
            "albedo": 0.28,
            "wind_base_mps": 4.0,
            "updraft_gain": 0.15,
        }
    if 30.0 <= alat <= 44.0 and ((-10.0 <= lon <= 38.0) or (-125.0 <= lon <= -116.0)):
        return "mediterranean", {
            "temp_offset_c": 2.0,
            "diurnal_amp_c": 7.0,
            "humidity_pct": 54.0,
            "cloud_pct": 22.0,
            "albedo": 0.21,
            "wind_base_mps": 3.6,
            "updraft_gain": 0.40,
        }
    return "temperate_continental", {
        "temp_offset_c": 0.0,
        "diurnal_amp_c": 7.5,
        "humidity_pct": 58.0,
        "cloud_pct": 40.0,
        "albedo": 0.20,
        "wind_base_mps": 3.5,
        "updraft_gain": 0.30,
    }


def _season_from_doy(lat: float, day_of_year: int) -> SeasonType:
    # Shift by 182.5 days in Southern Hemisphere
    eff_doy = day_of_year if lat >= 0.0 else ((day_of_year + 182) % 365) + 1
    if eff_doy < 80 or eff_doy >= 355:
        return "winter"
    if eff_doy < 172:
        return "spring"
    if eff_doy < 266:
        return "summer"
    return "autumn"


def compute_solar_irradiance(
    lat: float,
    day_of_year: int,
    local_solar_hour: float,
    elevation_m: float,
    cloud_cover_pct: float,
) -> Tuple[float, float, float, float, float]:
    """Compute (zenith_deg, elevation_deg, ghi_wm2, direct_wm2, diffuse_wm2)."""
    lat_r = math.radians(max(-89.9, min(89.9, lat)))
    decl_r = math.radians(23.44 * math.sin(2.0 * math.pi * (284.0 + day_of_year) / 365.0))
    hour_ang_r = math.radians(15.0 * (local_solar_hour - 12.0))

    cos_z = math.sin(lat_r) * math.sin(decl_r) + math.cos(lat_r) * math.cos(decl_r) * math.cos(hour_ang_r)
    cos_z_clamped = max(-1.0, min(1.0, cos_z))
    zenith_deg = math.degrees(math.acos(cos_z_clamped))
    elev_deg = 90.0 - zenith_deg

    if cos_z <= 0.0:
        return round(zenith_deg, 2), round(elev_deg, 2), 0.0, 0.0, 0.0

    # Extraterrestrial irradiance with Earth-Sun eccentricity correction
    i_ext = SOLAR_CONSTANT_WM2 * (1.0 + 0.033 * math.cos(2.0 * math.pi * day_of_year / 365.0))
    # Kasten-Young air mass + altitude pressure correction
    am = 1.0 / (cos_z + 0.50572 * ((96.07995 - min(89.5, zenith_deg)) ** -1.6364))
    p_ratio = compute_barometric_pressure_hpa(elevation_m) / ISA_SEA_LEVEL_PRESSURE_HPA
    am_eff = max(0.5, am * p_ratio)

    # Clear-sky direct + diffuse (Meinel/Ineichen approximation)
    direct_clear = i_ext * (0.70 ** (am_eff ** 0.678)) * cos_z
    diffuse_clear = 0.14 * i_ext * (1.0 - (0.70 ** (am_eff ** 0.678))) * cos_z
    # Kasten-Czeplak cloud attenuation
    c_frac = max(0.0, min(1.0, cloud_cover_pct / 100.0))
    cloud_trans = 1.0 - 0.72 * (c_frac ** 3.0)
    direct = max(0.0, direct_clear * (1.0 - 0.85 * c_frac))
    ghi = max(0.0, (direct_clear + diffuse_clear) * cloud_trans)
    diffuse = max(0.0, ghi - direct)
    return (
        round(zenith_deg, 2),
        round(elev_deg, 2),
        round(ghi, 1),
        round(direct, 1),
        round(diffuse, 1),
    )


def _risk_levels(ambient_temp_c: float, solar_wm2: float) -> Tuple[ThermalRiskLevel, ThermalRiskLevel]:
    if ambient_temp_c <= -15.0:
        cold: ThermalRiskLevel = "severe"
    elif ambient_temp_c <= 0.0:
        cold = "high"
    elif ambient_temp_c <= 10.0:
        cold = "moderate"
    else:
        cold = "none"

    heat_idx = ambient_temp_c + 0.008 * solar_wm2
    if heat_idx >= 46.0 or ambient_temp_c >= 42.0:
        heat: ThermalRiskLevel = "severe"
    elif heat_idx >= 38.0 or ambient_temp_c >= 35.0:
        heat = "high"
    elif heat_idx >= 30.0 or ambient_temp_c >= 28.0:
        heat = "moderate"
    else:
        heat = "none"
    return cold, heat


def _parse_time_context(
    lon: float,
    timestamp_utc: Optional[str] = None,
    local_solar_hour: Optional[float] = None,
    day_of_year: Optional[int] = None,
) -> Tuple[str, int, float]:
    if timestamp_utc:
        try:
            dt = datetime.fromisoformat(timestamp_utc.replace("Z", "+00:00"))
        except Exception:
            dt = datetime.now(timezone.utc)
    else:
        dt = datetime.now(timezone.utc)
    doy = int(day_of_year) if day_of_year is not None else int(dt.timetuple().tm_yday)
    if local_solar_hour is not None:
        solar_h = float(local_solar_hour) % 24.0
    else:
        utc_h = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
        solar_h = (utc_h + lon / 15.0) % 24.0
    return dt.isoformat(), max(1, min(366, doy)), round(solar_h, 3)


def resolve_earth_thermal_offline(
    lat: float,
    lon: float,
    *,
    elevation_m: Optional[float] = None,
    location_name: str = "",
    timestamp_utc: Optional[str] = None,
    local_solar_hour: Optional[float] = None,
    day_of_year: Optional[int] = None,
) -> EarthThermalConditions:
    """Deterministic physics-grade global Earth thermal & atmospheric model (100% offline-safe)."""
    lat_c = max(-90.0, min(90.0, float(lat)))
    lon_c = max(-180.0, min(180.0, float(lon)))
    elev = float(elevation_m) if elevation_m is not None else estimate_global_elevation_m(lat_c, lon_c)
    ts_iso, doy, solar_h = _parse_time_context(lon_c, timestamp_utc, local_solar_hour, day_of_year)
    season = _season_from_doy(lat_c, doy)
    biome, bp = classify_biome(lat_c, lon_c, elev)

    # 1. Sea-level zonal mean temperature + seasonal cosine + diurnal cycle
    alat_rad = math.radians(abs(lat_c))
    # Annual mean sea-level temp: ~27.5C at equator -> ~14C at 45 deg -> ~-14C at poles
    t_zonal = 27.5 - 42.0 * (math.sin(alat_rad) ** 1.65)
    # Seasonal amplitude grows with latitude (peaks mid-July in NH, mid-Jan in SH)
    hemi_sign = 1.0 if lat_c >= 0.0 else -1.0
    season_phase = math.cos(2.0 * math.pi * (doy - 200.0) / 365.0) * hemi_sign
    season_amp = 15.5 * (math.sin(alat_rad) ** 1.1)
    # Diurnal cycle peaks at ~14:30 local solar time
    diurnal = bp["diurnal_amp_c"] * math.cos(2.0 * math.pi * (solar_h - 14.5) / 24.0)

    sea_level_temp_c = t_zonal + bp["temp_offset_c"] + season_amp * season_phase + diurnal
    lapse_c_per_km = 6.5
    ambient_temp_c = sea_level_temp_c - (lapse_c_per_km / 1000.0) * max(0.0, elev)

    pressure_hpa = compute_barometric_pressure_hpa(elev)
    humidity_pct = max(5.0, min(98.0, bp["humidity_pct"] - 0.4 * max(0.0, diurnal)))
    cloud_pct = bp["cloud_pct"]

    zenith_deg, elev_deg, ghi, direct, diffuse = compute_solar_irradiance(
        lat_c, doy, solar_h, elev, cloud_pct
    )
    albedo = bp["albedo"]
    surface_temp_c = ambient_temp_c + 0.018 * (1.0 - albedo) * ghi
    air_density = compute_moist_air_density(ambient_temp_c, pressure_hpa, humidity_pct)
    dew_point = compute_dew_point_c(ambient_temp_c, humidity_pct)
    dens_alt = compute_density_altitude_m(air_density)

    # Global circulation wind belts (Trades, Westerlies, Polar Easterlies) + updrafts
    alat = abs(lat_c)
    if alat < 28.0:
        wind_dir_deg = 75.0 if lat_c >= 0.0 else 105.0  # Trade winds (from East)
    elif alat < 60.0:
        wind_dir_deg = 255.0 if lat_c >= 0.0 else 285.0  # Mid-latitude Westerlies
    else:
        wind_dir_deg = 60.0  # Polar Easterlies
    wind_speed = bp["wind_base_mps"] * (1.0 + 0.00018 * max(0.0, elev))
    # Meteorological wind direction is "coming from"; ENU wind velocity blows toward (dir + 180)
    flow_rad = math.radians((wind_dir_deg + 180.0) % 360.0)
    w_east = wind_speed * math.sin(flow_rad)
    w_north = wind_speed * math.cos(flow_rad)
    updraft = bp["updraft_gain"] * max(0.0, (ghi - 250.0) / 750.0) * (1.0 - albedo)

    cold_risk, heat_risk = _risk_levels(ambient_temp_c, ghi)

    return EarthThermalConditions(
        lat=round(lat_c, 6),
        lon=round(lon_c, 6),
        location_name=location_name or f"{lat_c:.3f}, {lon_c:.3f}",
        elevation_m=round(elev, 1),
        source="physics_climate_fallback",
        timestamp_utc=ts_iso,
        local_solar_hour=solar_h,
        day_of_year=doy,
        season=season,
        biome=biome,
        ambient_temp_c=round(ambient_temp_c, 2),
        surface_temp_c=round(surface_temp_c, 2),
        sea_level_temp_c=round(sea_level_temp_c, 2),
        lapse_rate_c_per_km=lapse_c_per_km,
        pressure_hpa=round(pressure_hpa, 2),
        humidity_pct=round(humidity_pct, 1),
        dew_point_c=round(dew_point, 2),
        air_density_kgm3=round(air_density, 4),
        wind_speed_mps=round(wind_speed, 2),
        wind_direction_deg=round(wind_dir_deg, 1),
        wind_mps=[round(w_east, 3), round(w_north, 3), round(updraft, 3)],
        solar_zenith_deg=zenith_deg,
        solar_elevation_deg=elev_deg,
        solar_irradiance_wm2=ghi,
        direct_irradiance_wm2=direct,
        diffuse_irradiance_wm2=diffuse,
        cloud_cover_pct=round(cloud_pct, 1),
        albedo=round(albedo, 3),
        thermal_updraft_mps=round(updraft, 3),
        density_altitude_m=round(dens_alt, 1),
        battery_cold_risk=cold_risk,
        heat_stress_risk=heat_risk,
    )


async def resolve_earth_thermal(
    lat: float,
    lon: float,
    *,
    elevation_m: Optional[float] = None,
    location_name: str = "",
    timestamp_utc: Optional[str] = None,
    local_solar_hour: Optional[float] = None,
    day_of_year: Optional[int] = None,
    live: bool = True,
    timeout_s: float = 2.5,
) -> EarthThermalConditions:
    """Resolve Earth thermal conditions via live Open-Meteo (with short timeout) + physics fallback."""
    base = resolve_earth_thermal_offline(
        lat,
        lon,
        elevation_m=elevation_m,
        location_name=location_name,
        timestamp_utc=timestamp_utc,
        local_solar_hour=local_solar_hour,
        day_of_year=day_of_year,
    )
    if not live or local_solar_hour is not None or day_of_year is not None:
        return base

    cache_key = (round(base.lat, 2), round(base.lon, 2))
    now = time.monotonic()
    cached = _LIVE_CACHE.get(cache_key)
    payload: Optional[Dict[str, Any]] = None
    source_tag: str = "open_meteo_live"

    if cached is not None and (now - cached[0]) < _CACHE_TTL_S:
        payload = cached[1]
        source_tag = "cache"
    else:
        params = {
            "latitude": round(base.lat, 5),
            "longitude": round(base.lon, 5),
            "current": "temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m,wind_direction_10m,shortwave_radiation,cloud_cover",
            "wind_speed_unit": "ms",
        }
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                resp = await client.get(OPEN_METEO_URL, params=params)
                if resp.status_code >= 400:
                    return base
                data = resp.json()
                if isinstance(data, dict) and isinstance(data.get("current"), dict):
                    payload = data
                    _LIVE_CACHE[cache_key] = (now, data)
        except Exception as exc:
            logger.debug("Open-Meteo live lookup unavailable for (%.3f, %.3f): %s", base.lat, base.lon, exc)
            return base

    if payload is None:
        return base

    cur = payload.get("current") or {}
    elev = float(elevation_m) if elevation_m is not None else float(payload.get("elevation", base.elevation_m))
    amb = float(cur.get("temperature_2m", base.ambient_temp_c))
    rh = float(cur.get("relative_humidity_2m", base.humidity_pct))
    pres = float(cur.get("surface_pressure", compute_barometric_pressure_hpa(elev)))
    w_spd = float(cur.get("wind_speed_10m", base.wind_speed_mps))
    w_dir = float(cur.get("wind_direction_10m", base.wind_direction_deg))
    ghi = float(cur.get("shortwave_radiation", base.solar_irradiance_wm2))
    cloud = float(cur.get("cloud_cover", base.cloud_cover_pct))

    biome, bp = classify_biome(base.lat, base.lon, elev)
    albedo = bp["albedo"]
    air_density = compute_moist_air_density(amb, pres, rh)
    dew_point = compute_dew_point_c(amb, rh)
    dens_alt = compute_density_altitude_m(air_density)
    surface_temp = amb + 0.018 * (1.0 - albedo) * ghi
    sea_level_temp = amb + (ISA_LAPSE_RATE_C_PER_M * max(0.0, elev))
    flow_rad = math.radians((w_dir + 180.0) % 360.0)
    updraft = bp["updraft_gain"] * max(0.0, (ghi - 250.0) / 750.0) * (1.0 - albedo)
    cold_risk, heat_risk = _risk_levels(amb, ghi)

    return base.model_copy(
        update={
            "elevation_m": round(elev, 1),
            "source": source_tag,
            "biome": biome,
            "ambient_temp_c": round(amb, 2),
            "surface_temp_c": round(surface_temp, 2),
            "sea_level_temp_c": round(sea_level_temp, 2),
            "pressure_hpa": round(pres, 2),
            "humidity_pct": round(rh, 1),
            "dew_point_c": round(dew_point, 2),
            "air_density_kgm3": round(air_density, 4),
            "wind_speed_mps": round(w_spd, 2),
            "wind_direction_deg": round(w_dir, 1),
            "wind_mps": [round(w_spd * math.sin(flow_rad), 3), round(w_spd * math.cos(flow_rad), 3), round(updraft, 3)],
            "solar_irradiance_wm2": round(ghi, 1),
            "direct_irradiance_wm2": round(ghi * max(0.15, 1.0 - 0.75 * cloud / 100.0), 1),
            "diffuse_irradiance_wm2": round(ghi * min(0.85, 0.75 * cloud / 100.0), 1),
            "cloud_cover_pct": round(cloud, 1),
            "albedo": round(albedo, 3),
            "thermal_updraft_mps": round(updraft, 3),
            "density_altitude_m": round(dens_alt, 1),
            "battery_cold_risk": cold_risk,
            "heat_stress_risk": heat_risk,
        }
    )


__all__ = [
    "OPEN_METEO_URL",
    "classify_biome",
    "compute_barometric_pressure_hpa",
    "compute_density_altitude_m",
    "compute_dew_point_c",
    "compute_moist_air_density",
    "compute_solar_irradiance",
    "estimate_global_elevation_m",
    "resolve_earth_thermal",
    "resolve_earth_thermal_offline",
]
