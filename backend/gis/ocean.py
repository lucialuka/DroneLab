"""Seasonal boundary conditions. Atmospheric data and seabed elevations are independent."""
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from backend.schemas.models import EnvironmentSpec, IncidentSpec

# Representative month of the local season (northern hemisphere, zero based).
MONTHS = {"winter": 0, "spring": 3, "summer": 6, "autumn": 9}


@lru_cache(maxsize=1)
def _drifter_grid():
    with np.load(Path(__file__).with_name("drifters.npz"), allow_pickle=False) as grid:
        return grid["lon"], grid["lat"], grid["fields"]


def _sample(lat: float, lon: float, month: int):
    xs, ys, fields = _drifter_grid()
    # A coastal cell may contain land. Interpolate only nearby, valid locations,
    # wrapping at the dateline. Never extrapolate across an entire basin.
    dx = np.abs((xs - lon + 180) % 360 - 180)
    dy = np.abs(ys - lat)
    ix, iy = np.flatnonzero(dx < 2), np.flatnonzero(dy < 2)
    if not len(ix) or not len(iy):
        return None
    d2 = (dx[ix, None] * math.cos(math.radians(lat)))**2 + dy[iy]**2
    samples = fields[:, month][:, ix][:, :, iy]
    valid = np.all(samples != -32768, axis=0) & (d2 <= 4)
    if not np.any(valid):
        return None
    return np.average(samples[:, valid], axis=1, weights=1 / (d2[valid] + .001)) / [1000, 1000, 100]


def ocean_conditions(lat: float, lon: float, season: str, coastal: bool) -> dict:
    month = (MONTHS[season] + (6 if lat < 0 else 0)) % 12
    sample = _sample(lat, lon, month)
    winter = math.cos(MONTHS[season] * math.pi / 6)
    if sample is None:
        phase = math.radians(lon + month*30)
        u = -.18*math.cos(math.radians(2*lat)) + .08*math.sin(phase)
        v = .10*math.cos(phase)
        temp = max(-1.8, 29 - .46*abs(lat) - 4*winter*math.sin(math.radians(abs(lat))))
    else:
        u, v, temp = map(float, sample)
    # A first-order surface equation of state about 15 C, 35 PSU.
    salt = 33.5 if coastal else 35.0
    rho = 1026 + .77*(salt-35) - .20*(temp-15)
    speed = math.hypot(u, v)
    swell = (.15 + .12*winter + .26*speed) * (.65 if coastal else 1)
    if temp < 6:
        school = "Polar cod" if lat >= 0 else "Antarctic silverfish"
    elif temp < 20:
        school = "Pacific sardines" if lon < -100 or lon > 120 else "Herring"
    elif -90 < lon < -20:
        school = "Atlantic flyingfish"
    else:
        school = "Tropical fusiliers" if 30 < lon < 170 else "Tropical jacks"
    return dict(
        season=season, month=month+1,
        water_conditions_source="NOAA GDP monthly climatology" if sample is not None else "Seasonal estimate",
        current_mps=[round(u, 4), round(v, 4), 0.0], water_temp_c=round(temp, 2),
        salinity_psu=salt, water_density_kgm3=round(rho, 2),
        wave_height_m=round(swell, 3), wave_period_s=round(4.5 + 3*swell, 2),
        wave_heading_deg=round(math.degrees(math.atan2(v, u)), 1),
        school=school, encounter_interval_s=round(12 + 3*winter + abs(lat)/12, 2),
    )


def marine_incidents(conditions: dict) -> list[IncidentSpec]:
    u, v, _ = conditions["current_mps"]
    speed = min(1.8, 1 + math.hypot(u, v))
    return [
        IncidentSpec(id="local_school", name=conditions["school"], type="fish_school",
                     trigger_mode="random_interval", trigger_value=conditions["encounter_interval_s"],
                     spawn_offset_m=[3, -4, -.5], velocity_mps=[-.45, speed, 0], target_drone=False,
                     randomize=False, mass_kg=.18, radius_m=.52, duration_s=10),
        IncidentSpec(id="local_surge", name="Current surge", type="current_surge",
                     trigger_mode="manual", gust_mps=[.45+u, -.2+v, -.035],
                     randomize=False, duration_s=6),
    ]


def apply_ocean_season(env: EnvironmentSpec, season: str) -> None:
    bathy = (env.source_metadata or {}).get("bathymetry") or {}
    if not isinstance(bathy, dict) or not bathy.get("has_marine") or season not in MONTHS:
        return
    if env.geo_bbox:
        lat, lon = env.geo_bbox.center_lat, env.geo_bbox.center_lon
    elif env.id == "coastal_harbor":
        lat, lon = 36.61, -121.89
    elif env.id == "deep_sea_trench":
        lat, lon = 36.798, -121.925
    else:
        return
    profile = ocean_conditions(lat, lon, season, bathy.get("domain") == "coastal")
    bathy.update(profile)
    p = env.physics
    p.water_current_mps = profile["current_mps"]
    p.water_temperature_c = profile["water_temp_c"]
    p.water_density_kgm3 = profile["water_density_kgm3"]
    p.salinity_psu = profile["salinity_psu"]
    p.wave_height_m = profile["wave_height_m"]
    p.wave_period_s = profile["wave_period_s"]
    p.wave_heading_deg = profile["wave_heading_deg"]
    for zone in env.water_zones:
        if zone.kind in ("ocean", "sea"):
            zone.flow_mps = p.water_current_mps.copy()
    replacements = {s.id: s for s in marine_incidents(profile)}
    for inc in env.incidents:
        if inc.id in replacements:
            updated = replacements[inc.id]
            inc.name = updated.name
            inc.trigger_value = updated.trigger_value
            inc.velocity_mps = updated.velocity_mps
            inc.gust_mps = updated.gust_mps
