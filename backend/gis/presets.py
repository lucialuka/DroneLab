"""Eight detailed procedural simulation environment presets in metric ENU coordinates."""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from backend.gis.ocean import marine_incidents, ocean_conditions
from backend.gis.earth_thermal import resolve_earth_thermal_offline
from backend.schemas.models import (
    BuildingSpec,
    EnvironmentSpec,
    GeoBBox,
    IncidentSpec,
    PhysicsParams,
    TerrainData,
    TreeSpec,
    WaterZoneSpec,
)


def _sample_height(heights: np.ndarray, size_m: float, x: float, y: float) -> float:
    g = heights.shape[0]
    half = 0.5 * size_m
    cell = size_m / float(g - 1)
    u = float(np.clip((x + half) / cell, 0.0, g - 1.0001))
    v = float(np.clip((y + half) / cell, 0.0, g - 1.0001))
    c0, r0 = int(u), int(v)
    c1, r1 = min(g - 1, c0 + 1), min(g - 1, r0 + 1)
    fu, fv = u - c0, v - r0
    h0 = heights[r0, c0] * (1 - fu) + heights[r0, c1] * fu
    h1 = heights[r1, c0] * (1 - fu) + heights[r1, c1] * fu
    return float(h0 * (1 - fv) + h1 * fv)


def _make_terrain(grid_size: int, size_m: float, fn) -> tuple[TerrainData, np.ndarray]:
    xs = np.linspace(-size_m * 0.5, size_m * 0.5, grid_size)
    ys = np.linspace(-size_m * 0.5, size_m * 0.5, grid_size)
    arr = np.zeros((grid_size, grid_size), dtype=np.float64)
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            arr[r, c] = float(fn(float(x), float(y)))
    td = TerrainData(
        grid_size=grid_size,
        size_m=size_m,
        min_height_m=round(float(arr.min()), 3),
        max_height_m=round(float(arr.max()), 3),
        heights=[round(float(v), 3) for v in arr.ravel().tolist()],
    )
    return td, arr


def _alpine_canyon() -> EnvironmentSpec:
    size = 200.0
    g = 65
    def h(x: float, y: float) -> float:
        river_meander = 12.0 * math.sin(y * 0.045)
        d_river = abs(x - river_meander)
        canyon = min(28.0, (max(0.0, d_river - 12.0) / 55.0) ** 1.55 * 28.0)
        ridge = 2.6 * math.sin(x * 0.06) * math.cos(y * 0.05) + 1.4 * math.sin(y * 0.11 + x * 0.03)
        bed = -1.6 if d_river < 11.0 else 0.0
        return max(-2.2, canyon + ridge * min(1.0, d_river / 18.0) + bed)

    td, arr = _make_terrain(g, size, h)
    trees: List[TreeSpec] = []
    rng = np.random.default_rng(101)
    for i in range(44):
        tx = float(rng.uniform(-78, 78))
        ty = float(rng.uniform(-78, 78))
        if abs(tx - 12.0 * math.sin(ty * 0.045)) < 16.0:
            continue
        tz = _sample_height(arr, size, tx, ty)
        trees.append(TreeSpec(id=f"pine_{i}", position=[round(tx, 2), round(ty, 2), round(tz, 2)], height_m=round(float(rng.uniform(7.0, 14.0)), 2), radius_m=round(float(rng.uniform(1.8, 3.0)), 2), kind="pine"))
    buildings = [
        BuildingSpec(id="ranger_outpost", position=[28.0, -24.0, round(_sample_height(arr, size, 28.0, -24.0), 2)], size=[9.0, 7.0, 6.5], color="#5c5346", kind="cabin"),
        BuildingSpec(id="weather_tower", position=[-32.0, 18.0, round(_sample_height(arr, size, -32.0, 18.0), 2)], size=[4.5, 4.5, 16.0], color="#4a5568", kind="tower"),
    ]
    return EnvironmentSpec(
        id="alpine_canyon",
        name="Alpine Canyon & River",
        source="preset",
        description="High-altitude granite canyon bisected by a fast glacier river with valley shear gusts and eagle intercepts.",
        bounds_m=[size, size, 85.0],
        physics=PhysicsParams(
            air_density_kgm3=1.06,
            temperature_c=9.0,
            pressure_hpa=845.0,
            humidity_pct=38.0,
            wind_mps=[3.2, 1.4, -0.2],
            turbulence_intensity=0.28,
            ground_friction_static=0.92,
            ground_friction_dynamic=0.72,
            ground_material="rock",
            water_enabled=True,
            water_level_m=-0.3,
            water_density_kgm3=1002.0,
            water_current_mps=[0.0, 1.8, 0.0],
        ),
        terrain=td,
        buildings=buildings,
        trees=trees,
        water_zones=[WaterZoneSpec(id="alpine_river", center=[0.0, 0.0], size=[26.0, 200.0], level_m=-0.3, kind="river", flow_mps=[0.0, 1.8, 0.0])],
        waypoints=[[0.0, -18.0, 6.0], [6.0, 5.0, 8.5], [10.0, 28.0, 11.0], [-14.0, 16.0, 9.0]],
        spawn_position=[0.0, -18.0, 4.5],
        incidents=[
            IncidentSpec(id="eagle_intercept", name="Alpine Eagle Strike", type="bird_strike", enabled=True, trigger_mode="random_interval", trigger_value=14.0, spawn_offset_m=[16.0, 6.0, 3.0], velocity_mps=[-12.0, -3.0, -0.5], mass_kg=0.9, radius_m=0.5),
            IncidentSpec(id="valley_gust", name="Canyon Wind Shear", type="wind_gust", enabled=True, trigger_mode="random_interval", trigger_value=12.0, gust_mps=[8.5, -4.0, -1.8], duration_s=4.0),
        ],
        weather="clear",
    )


def _urban_skyscrapers() -> EnvironmentSpec:
    size = 200.0
    td, arr = _make_terrain(65, size, lambda x, y: 0.08 * math.sin(x * 0.03) * math.cos(y * 0.03))
    rng = np.random.default_rng(202)
    buildings: List[BuildingSpec] = []
    coords = [
        (-28, -28, 16, 16, 36), (0, -34, 18, 14, 24), (28, -26, 15, 18, 42),
        (-32, 4, 16, 18, 48), (30, 4, 16, 16, 32),
        (-26, 32, 18, 16, 28), (4, 34, 20, 14, 44), (30, 32, 16, 18, 38),
        (-56, -12, 18, 22, 54), (58, -14, 18, 20, 50),
        (-54, 24, 16, 16, 30), (56, 26, 18, 18, 36),
    ]
    palette = ["#2d3748", "#344156", "#3d4c63", "#253042"]
    for idx, (bx, by, sx, sy, sz) in enumerate(coords):
        buildings.append(
            BuildingSpec(
                id=f"tower_{idx}",
                position=[float(bx), float(by), 0.0],
                size=[float(sx), float(sy), float(sz)],
                color=palette[idx % len(palette)],
                kind="skyscraper",
            )
        )
    trees = [
        TreeSpec(id=f"street_tree_{i}", position=[round(float(x), 1), round(float(y), 1), 0.0], height_m=round(float(rng.uniform(5.0, 8.0)), 1), radius_m=1.8, kind="oak")
        for i, (x, y) in enumerate([(-14, -14), (14, -14), (-14, 16), (14, 16), (0, 18), (0, -18)])
    ]
    return EnvironmentSpec(
        id="urban_corridor",
        name="Urban Skyscraper Corridor",
        source="preset",
        description="Dense downtown canyon with multipath GNSS jamming, Venturi crosswinds, dropped debris, and tall glass towers.",
        bounds_m=[size, size, 90.0],
        physics=PhysicsParams(
            wind_mps=[2.8, -1.5, 0.0],
            turbulence_intensity=0.35,
            ground_friction_static=0.88,
            ground_friction_dynamic=0.68,
            ground_material="asphalt",
        ),
        terrain=td,
        buildings=buildings,
        trees=trees,
        waypoints=[[-8.0, -2.0, 8.0], [10.0, 12.0, 14.0], [8.0, -12.0, 12.0], [-10.0, 14.0, 18.0]],
        spawn_position=[-8.0, -2.0, 6.0],
        incidents=[
            IncidentSpec(id="dropped_bottle", name="Dropped Rooftop Bottle", type="dropped_object", enabled=True, trigger_mode="manual", spawn_offset_m=[0.5, 0.5, 10.0], velocity_mps=[0.0, 0.0, -2.0], mass_kg=0.7, radius_m=0.25),
            IncidentSpec(id="pigeon_flock", name="Urban Bird Strike", type="bird_strike", enabled=True, trigger_mode="random_interval", trigger_value=16.0, spawn_offset_m=[14.0, -5.0, 2.0], velocity_mps=[-10.0, 2.0, 0.0], mass_kg=0.45, radius_m=0.35),
            IncidentSpec(id="urban_jam", name="Multipath GNSS Jamming", type="gps_jamming", enabled=True, trigger_mode="manual", duration_s=5.0),
        ],
        weather="overcast",
    )


def _pine_forest() -> EnvironmentSpec:
    size = 180.0
    def h(x: float, y: float) -> float:
        return 3.5 * math.sin(x * 0.035) * math.cos(y * 0.03) + 1.8 * math.cos((x + y) * 0.05) + 0.0005 * (x * x + y * y)

    td, arr = _make_terrain(65, size, h)
    rng = np.random.default_rng(303)
    trees: List[TreeSpec] = []
    for i in range(68):
        tx = float(rng.uniform(-74, 74))
        ty = float(rng.uniform(-74, 74))
        if math.hypot(tx, ty) < 8.0:
            continue
        tz = _sample_height(arr, size, tx, ty)
        trees.append(TreeSpec(id=f"forest_pine_{i}", position=[round(tx, 2), round(ty, 2), round(tz, 2)], height_m=round(float(rng.uniform(8.5, 16.5)), 2), radius_m=round(float(rng.uniform(2.0, 3.4)), 2), kind="pine"))
    return EnvironmentSpec(
        id="pine_forest",
        name="Dense Pine Forest & Wind",
        source="preset",
        description="Sloped conifer woodland requiring aggressive 3D LiDAR obstacle avoidance and canopy turbulence rejection.",
        bounds_m=[size, size, 65.0],
        physics=PhysicsParams(
            temperature_c=13.0,
            humidity_pct=68.0,
            wind_mps=[2.5, 2.2, -0.15],
            turbulence_intensity=0.38,
            ground_friction_static=0.95,
            ground_friction_dynamic=0.78,
            ground_material="forest_soil",
        ),
        terrain=td,
        trees=trees,
        waypoints=[[0.0, 0.0, 5.5], [22.0, 14.0, 6.5], [14.0, -24.0, 7.0], [-24.0, -8.0, 6.0]],
        spawn_position=[0.0, 0.0, 4.5],
        incidents=[
            IncidentSpec(id="canopy_gust", name="Canopy Crosswind Burst", type="wind_gust", enabled=True, trigger_mode="random_interval", trigger_value=11.0, gust_mps=[7.5, 5.5, -1.5], duration_s=3.5),
            IncidentSpec(id="forest_bird", name="Forest Hawk Intercept", type="bird_strike", enabled=True, trigger_mode="manual", spawn_offset_m=[15.0, 4.0, 2.0], velocity_mps=[-12.0, -2.0, -0.4], mass_kg=0.8, radius_m=0.4),
        ],
        weather="fog",
    )


def _industrial_warehouse() -> EnvironmentSpec:
    size = 140.0
    td, _ = _make_terrain(65, size, lambda x, y: 0.0)
    buildings = [
        BuildingSpec(id="rack_a1", position=[-14.0, 12.0, 0.0], size=[4.0, 18.0, 10.0], color="#434b5c", kind="warehouse_rack"),
        BuildingSpec(id="rack_a2", position=[0.0, 12.0, 0.0], size=[4.0, 18.0, 10.0], color="#434b5c", kind="warehouse_rack"),
        BuildingSpec(id="rack_a3", position=[14.0, 12.0, 0.0], size=[4.0, 18.0, 10.0], color="#434b5c", kind="warehouse_rack"),
        BuildingSpec(id="rack_b1", position=[-14.0, -14.0, 0.0], size=[4.0, 16.0, 9.0], color="#3b4252", kind="warehouse_rack"),
        BuildingSpec(id="rack_b2", position=[14.0, -14.0, 0.0], size=[4.0, 16.0, 9.0], color="#3b4252", kind="warehouse_rack"),
        BuildingSpec(id="pillar_n", position=[0.0, -28.0, 0.0], size=[2.5, 2.5, 16.0], color="#64748b", kind="pillar"),
        BuildingSpec(id="wall_w", position=[-36.0, 0.0, 0.0], size=[2.0, 68.0, 16.0], color="#1e293b", kind="wall"),
        BuildingSpec(id="wall_e", position=[36.0, 0.0, 0.0], size=[2.0, 68.0, 16.0], color="#1e293b", kind="wall"),
    ]
    return EnvironmentSpec(
        id="industrial_warehouse",
        name="Industrial Warehouse Course",
        source="preset",
        description="GPS-denied indoor logistics bay with shelving aisles, moving crane hazards, and motor-fault recovery testing.",
        bounds_m=[size, size, 30.0],
        physics=PhysicsParams(
            wind_mps=[0.3, 0.1, 0.0],
            turbulence_intensity=0.08,
            ground_friction_static=0.72,
            ground_friction_dynamic=0.52,
            ground_material="concrete",
            ground_effect_enabled=True,
        ),
        terrain=td,
        buildings=buildings,
        waypoints=[[-7.0, -2.0, 3.8], [7.0, 12.0, 4.5], [7.0, -14.0, 3.8], [-22.0, 0.0, 4.2]],
        spawn_position=[-7.0, -2.0, 3.2],
        incidents=[
            IncidentSpec(id="crane_arm", name="Moving Gantry Crane", type="moving_obstacle", enabled=True, trigger_mode="time_s", trigger_value=1.0, spawn_offset_m=[10.0, 0.0, 0.5], velocity_mps=[0.0, 3.8, 0.0], mass_kg=60.0, radius_m=1.2, duration_s=120.0),
            IncidentSpec(id="motor_fail", name="Rotor #1 ESC Failure", type="motor_failure", enabled=True, trigger_mode="manual", motor_index=0, duration_s=5.0),
            IncidentSpec(id="pallet_drop", name="Dropped Cargo Box", type="dropped_object", enabled=True, trigger_mode="manual", spawn_offset_m=[0.3, 0.2, 7.5], velocity_mps=[0.0, 0.0, -1.5], mass_kg=1.2, radius_m=0.35),
        ],
        weather="night",
    )


def _coastal_harbor() -> EnvironmentSpec:
    size = 220.0
    def h(x: float, y: float) -> float:
        # Land pier & headland on west (-X), open harbor water on east (+X)
        coast = -18.0 + 10.0 * math.sin(y * 0.04)
        if x < coast:
            return min(14.0, (coast - x) * 0.28 + 1.2 * math.cos(y * 0.07))
        return max(-12.0, -(x - coast) * 0.22 - 1.5)

    td, arr = _make_terrain(65, size, h)
    buildings = [
        BuildingSpec(id="dock_office", position=[-42.0, -12.0, round(_sample_height(arr, size, -42.0, -12.0), 2)], size=[14.0, 10.0, 8.0], color="#475569", kind="building"),
        BuildingSpec(id="lighthouse", position=[-38.0, 32.0, round(_sample_height(arr, size, -38.0, 32.0), 2)], size=[5.5, 5.5, 24.0], color="#94a3b8", kind="tower"),
        BuildingSpec(id="pier_warehouse", position=[-28.0, 6.0, round(_sample_height(arr, size, -28.0, 6.0), 2)], size=[10.0, 22.0, 7.0], color="#334155", kind="warehouse"),
    ]
    return EnvironmentSpec(
        id="coastal_harbor",
        name="Coastal Harbor (Water + Wind)",
        source="preset",
        description="Marine harbor with ocean currents, salt-air density, seawall, and multi-domain air/AUV water zone.",
        bounds_m=[size, size, 80.0],
        physics=PhysicsParams(
            air_density_kgm3=1.24,
            temperature_c=17.0,
            humidity_pct=82.0,
            wind_mps=[5.5, -2.5, 0.0],
            turbulence_intensity=0.32,
            ground_material="sand_concrete",
            water_enabled=True,
            water_level_m=0.0,
            water_density_kgm3=1025.0,
            water_current_mps=[0.6, 1.1, 0.0],
        ),
        terrain=td,
        buildings=buildings,
        water_zones=[WaterZoneSpec(id="harbor_sea", center=[48.0, 0.0], size=[145.0, 220.0], level_m=0.0, kind="ocean", flow_mps=[0.6, 1.1, 0.0])],
        waypoints=[[12.0, 0.0, 6.0], [34.0, 20.0, 8.0], [32.0, -22.0, 7.0], [-10.0, 12.0, 9.0]],
        spawn_position=[12.0, 0.0, 5.5],
        source_metadata={"bathymetry": {
            "has_marine": True, "domain": "coastal", "sea_level_z": 0.,
            "min_depth_m": 0., "max_depth_m": 12., "ocean_fraction": round(float(np.mean(arr < 0)), 3),
            "water_conditions_source": "Harbor preset",
        }},
        incidents=[
            *marine_incidents(ocean_conditions(36.61, -121.89, "summer", True)),
            IncidentSpec(id="sea_squall", name="Coastal Microburst", type="wind_gust", enabled=True, trigger_mode="random_interval", trigger_value=13.0, gust_mps=[10.0, -5.0, -1.2], duration_s=4.5),
            IncidentSpec(id="seagull", name="Seabird Intercept", type="bird_strike", enabled=True, trigger_mode="manual", spawn_offset_m=[14.0, 4.0, 2.5], velocity_mps=[-11.0, -2.0, -0.3], mass_kg=0.6, radius_m=0.4),
        ],
        weather="rain",
    )


def _mojave_range() -> EnvironmentSpec:
    size = 260.0
    def h(x: float, y: float) -> float:
        dunes = 1.8 * math.sin(x * 0.028 + y * 0.015) + 1.2 * math.cos(y * 0.04)
        mesa = 14.0 * math.exp(-(((x - 58.0) / 28.0) ** 2 + ((y - 42.0) / 24.0) ** 2))
        mesa2 = 10.0 * math.exp(-(((x + 62.0) / 26.0) ** 2 + ((y + 38.0) / 22.0) ** 2))
        return dunes + mesa + mesa2

    td, arr = _make_terrain(65, size, h)
    buildings = [
        BuildingSpec(id="test_hangar", position=[-28.0, -20.0, round(_sample_height(arr, size, -28.0, -20.0), 2)], size=[18.0, 14.0, 7.5], color="#7c6d59", kind="hangar"),
        BuildingSpec(id="radar_pad", position=[26.0, -18.0, round(_sample_height(arr, size, 26.0, -18.0), 2)], size=[7.0, 7.0, 12.0], color="#64748b", kind="radar"),
    ]
    return EnvironmentSpec(
        id="mojave_test_range",
        name="Mojave Desert Test Range",
        source="preset",
        description="Hot-and-high low-density desert proving ground with long-range ballistic projectile, gust, and GNSS-denied stress tests.",
        bounds_m=[size, size, 120.0],
        physics=PhysicsParams(
            air_density_kgm3=1.08,
            temperature_c=38.0,
            pressure_hpa=942.0,
            humidity_pct=14.0,
            wind_mps=[4.2, 1.8, 0.25],
            turbulence_intensity=0.25,
            ground_friction_static=0.78,
            ground_friction_dynamic=0.58,
            ground_material="desert_sand",
        ),
        terrain=td,
        buildings=buildings,
        waypoints=[[0.0, 0.0, 10.0], [38.0, 26.0, 16.0], [45.0, -32.0, 14.0], [-36.0, 24.0, 12.0]],
        spawn_position=[0.0, 0.0, 6.0],
        incidents=[
            IncidentSpec(id="ballistic_tracer", name="Ballistic Projectile Test", type="projectile_bullet", enabled=True, trigger_mode="manual", spawn_offset_m=[28.0, 2.0, 0.5], velocity_mps=[-48.0, -3.0, 0.6], mass_kg=0.06, radius_m=0.16, duration_s=2.5),
            IncidentSpec(id="desert_dust_devil", name="Thermal Gust Shear", type="wind_gust", enabled=True, trigger_mode="random_interval", trigger_value=14.0, gust_mps=[9.0, 6.0, 3.5], duration_s=3.5),
            IncidentSpec(id="range_jam", name="EW GNSS Jamming", type="gps_jamming", enabled=True, trigger_mode="manual", duration_s=6.0),
        ],
        weather="clear",
    )


def _deep_sea_trench() -> EnvironmentSpec:
    size = 240.0
    g = 65

    def h(x: float, y: float) -> float:
        axis_x = 18.0 * math.sin(y * 0.025)
        d = abs(x - axis_x)
        t = min(1.0, max(0.0, (d - 14.0) / 56.0))
        shelf_to_trench = -48.0 + 42.0 * (t ** 0.72)
        terrace = 1.5 * math.sin(t * math.pi * 4.0) * (1.0 - 0.35 * t)
        ridge = 1.6 * math.sin(x * 0.055) * math.cos(y * 0.048) + 0.9 * math.cos((x - y) * 0.09)
        return max(-48.0, min(-6.0, shelf_to_trench + terrace + ridge))

    td, arr = _make_terrain(g, size, h)
    obstacles = [
        BuildingSpec(
            id="vent_chimney_w",
            position=[-18.0, 14.0, round(_sample_height(arr, size, -18.0, 14.0), 2)],
            size=[4.5, 4.5, 11.5],
            color="#334155",
            kind="hydrothermal_vent",
        ),
        BuildingSpec(
            id="vent_chimney_e",
            position=[22.0, -10.0, round(_sample_height(arr, size, 22.0, -10.0), 2)],
            size=[5.0, 5.0, 14.0],
            color="#3f3f46",
            kind="hydrothermal_vent",
        ),
        BuildingSpec(
            id="vent_spire_n",
            position=[12.0, 46.0, round(_sample_height(arr, size, 12.0, 46.0), 2)],
            size=[4.0, 4.0, 10.0],
            color="#475569",
            kind="hydrothermal_vent",
        ),
        BuildingSpec(
            id="subsea_manifold",
            position=[-12.0, -48.0, round(_sample_height(arr, size, -12.0, -48.0), 2)],
            size=[8.0, 5.5, 4.5],
            color="#d97706",
            kind="subsea_structure",
        ),
        BuildingSpec(
            id="subsea_pipeline_a",
            position=[0.0, 28.0, round(_sample_height(arr, size, 0.0, 28.0), 2)],
            size=[36.0, 2.2, 2.2],
            color="#f59e0b",
            kind="subsea_pipeline",
        ),
        BuildingSpec(
            id="subsea_pipeline_b",
            position=[-20.0, -28.0, round(_sample_height(arr, size, -20.0, -28.0), 2)],
            size=[26.0, 2.0, 2.0],
            color="#eab308",
            kind="subsea_pipeline",
        ),
    ]
    return EnvironmentSpec(
        id="deep_sea_trench",
        name="Deep Sea Submarine Canyon & Reef",
        source="preset",
        description="3D underwater canyon bathymetry dropping from -6 m coral reef shelves to a -48 m abyssal trench with vents, pipelines, and ocean currents.",
        bounds_m=[size, size, 90.0],
        physics=PhysicsParams(
            air_density_kgm3=1.225,
            temperature_c=6.5,
            pressure_hpa=1013.25,
            humidity_pct=92.0,
            wind_mps=[0.0, 0.0, 0.0],
            turbulence_intensity=0.14,
            ground_friction_static=0.82,
            ground_friction_dynamic=0.64,
            ground_material="basalt_seabed",
            water_enabled=True,
            water_level_m=0.0,
            water_density_kgm3=1025.0,
            water_current_mps=[0.35, -0.2, 0.0],
            water_temperature_c=12, wave_height_m=.18, wave_period_s=5.5,
        ),
        terrain=td,
        buildings=obstacles,
        trees=[],
        water_zones=[
            WaterZoneSpec(
                id="abyssal_ocean",
                center=[0.0, 0.0],
                size=[size, size],
                level_m=0.0,
                kind="ocean",
                flow_mps=[0.35, -0.2, 0.0],
            )
        ],
        waypoints=[
            [0.0, -25.0, -14.0],
            [6.0, 4.0, -22.0],
            [-6.0, 38.0, -28.0],
            [18.0, 62.0, -18.0],
        ],
        spawn_position=[0.0, -25.0, -14.0],
        incidents=[
            *marine_incidents(ocean_conditions(36.798, -121.925, "summer", True)),
            IncidentSpec(
                id="abyssal_surge",
                name="Deep Canyon Current Surge",
                type="current_surge",
                enabled=True,
                trigger_mode="random_interval",
                trigger_value=15.0,
                gust_mps=[.55, -.35, -.08],
                duration_s=5.0,
            ),
            IncidentSpec(
                id="drifting_kelp_debris",
                name="Subsea Debris Drift",
                type="moving_obstacle",
                enabled=True,
                trigger_mode="manual",
                spawn_offset_m=[10.0, 6.0, -1.0],
                velocity_mps=[-1.2, -0.6, 0.1],
                mass_kg=4.5,
                radius_m=0.75,
                duration_s=20.0,
            ),
        ],
        weather="fog",
        source_metadata={
            "bathymetry": {
                "has_marine": True,
                "sea_level_z": 0.0,
                "min_depth_m": 6.0,
                "water_conditions_source": "Canyon preset",
                "max_depth_m": 48.0,
                "ocean_fraction": 1.0,
                "domain": "marine",
            }
        },
    )


def _metropolis_av_district() -> EnvironmentSpec:
    size = 220.0
    td, _ = _make_terrain(65, size, lambda x, y: 0.04 * math.sin(x * 0.03) * math.cos(y * 0.03))
    palette = ["#334155", "#3b4c63", "#2d3a4b", "#475569", "#1e293b"]
    buildings: List[BuildingSpec] = []
    block_specs = [
        # Inner downtown blocks framing x=0 and y=0 avenues
        (-22.0, -22.0, 14.0, 14.0, 32.0, "office"),
        (22.0, -22.0, 14.0, 14.0, 42.0, "skyscraper"),
        (-22.0, 22.0, 14.0, 14.0, 28.0, "commercial"),
        (22.0, 22.0, 14.0, 14.0, 38.0, "office"),
        # Outer blocks framing x=+-38 and y=+-44 avenues
        (-62.0, -22.0, 18.0, 18.0, 48.0, "skyscraper"),
        (62.0, -22.0, 18.0, 18.0, 36.0, "office"),
        (-62.0, 22.0, 18.0, 18.0, 34.0, "commercial"),
        (62.0, 22.0, 18.0, 18.0, 52.0, "skyscraper"),
        (-22.0, -68.0, 16.0, 14.0, 24.0, "commercial"),
        (22.0, -68.0, 16.0, 14.0, 30.0, "office"),
        (-22.0, 68.0, 16.0, 14.0, 40.0, "skyscraper"),
        (22.0, 68.0, 16.0, 14.0, 26.0, "office"),
        (-62.0, -68.0, 18.0, 16.0, 22.0, "retail"),
        (62.0, -68.0, 18.0, 16.0, 34.0, "apartments"),
        (-62.0, 68.0, 18.0, 16.0, 44.0, "apartments"),
        (62.0, 68.0, 18.0, 16.0, 28.0, "commercial"),
    ]
    for idx, (bx, by, sx, sy, sz, kind) in enumerate(block_specs):
        buildings.append(
            BuildingSpec(
                id=f"metro_bldg_{idx}",
                position=[bx, by, 0.0],
                size=[sx, sy, sz],
                color=palette[idx % len(palette)],
                kind=kind,
            )
        )
    # Elevated overpass bridge pillars flanking the central avenue crosswalk corridor
    pillar_coords = [(-13.5, -11.5), (13.5, -11.5), (-13.5, 11.5), (13.5, 11.5)]
    for idx, (px, py) in enumerate(pillar_coords):
        buildings.append(
            BuildingSpec(
                id=f"overpass_pillar_{idx}",
                position=[px, py, 0.0],
                size=[2.2, 2.2, 7.2],
                color="#64748b",
                kind="pillar",
            )
        )
    tree_coords = [
        (-12.0, -34.0), (12.0, -34.0), (-12.0, 34.0), (12.0, 34.0),
        (-30.0, -11.5), (30.0, -11.5), (-30.0, 11.5), (30.0, 11.5),
        (-12.0, -56.0), (12.0, -56.0), (-12.0, 56.0), (12.0, 56.0),
        (50.0, -11.5), (50.0, 11.5), (-50.0, -11.5), (-50.0, 11.5),
    ]
    trees = [
        TreeSpec(
            id=f"avenue_tree_{i}",
            position=[tx, ty, 0.0],
            height_m=7.2 if i % 2 == 0 else 8.4,
            radius_m=1.9,
            kind="oak",
        )
        for i, (tx, ty) in enumerate(tree_coords)
    ]
    return EnvironmentSpec(
        id="metropolis_av_district",
        name="Smart City AV & Humanoid District",
        source="preset",
        description="Dense multi-block downtown avenues, crosswalk corridors, urban plazas, elevated overpass bridge pillars, and street trees for AV, humanoid, and aerial testing.",
        bounds_m=[size, size, 95.0],
        physics=PhysicsParams(
            air_density_kgm3=1.225,
            temperature_c=21.0,
            pressure_hpa=1012.0,
            humidity_pct=52.0,
            wind_mps=[1.8, -0.8, 0.0],
            turbulence_intensity=0.22,
            ground_friction_static=0.9,
            ground_friction_dynamic=0.72,
            ground_material="asphalt",
        ),
        terrain=td,
        buildings=buildings,
        trees=trees,
        waypoints=[
            [0.0, -52.0, 1.0],
            [0.0, 0.0, 1.0],
            [38.0, 0.0, 1.0],
            [38.0, 44.0, 1.0],
            [-38.0, 44.0, 1.0],
        ],
        spawn_position=[0.0, -52.0, 1.0],
        incidents=[
            IncidentSpec(
                id="crosswalk_vehicle",
                name="Crossing Delivery Robot",
                type="moving_obstacle",
                enabled=True,
                trigger_mode="manual",
                spawn_offset_m=[16.0, 10.0, 0.0],
                velocity_mps=[-3.2, 0.0, 0.0],
                mass_kg=45.0,
                radius_m=0.85,
                duration_s=25.0,
            ),
            IncidentSpec(
                id="urban_canyon_jam",
                name="Downtown GNSS Multipath",
                type="gps_jamming",
                enabled=True,
                trigger_mode="manual",
                duration_s=6.0,
            ),
            IncidentSpec(
                id="street_gust",
                name="Intersection Crosswind",
                type="wind_gust",
                enabled=True,
                trigger_mode="random_interval",
                trigger_value=18.0,
                gust_mps=[6.5, -3.5, 0.0],
                duration_s=3.5,
            ),
        ],
        weather="clear",
        source_metadata={
            "urban_profile": {
                "complexity_tier": "dense_urban",
                "has_bridges": True,
            }
        },
    )


_PRESET_GEO: Dict[str, Dict[str, object]] = {
    "alpine_canyon": {"lat": 46.5935, "lon": 7.9091, "elev_m": 1520.0, "name": "Lauterbrunnen Valley, Swiss Alps", "hour": 13.0, "doy": 165},
    "urban_corridor": {"lat": 40.7549, "lon": -73.9840, "elev_m": 25.0, "name": "Midtown Manhattan, New York", "hour": 11.0, "doy": 140},
    "pine_forest": {"lat": 47.8021, "lon": -123.6044, "elev_m": 420.0, "name": "Olympic National Forest, WA", "hour": 10.0, "doy": 285},
    "industrial_warehouse": {"lat": 51.9054, "lon": 4.4666, "elev_m": 5.0, "name": "Rotterdam Logistics Bay, NL", "hour": 22.0, "doy": 110},
    "coastal_harbor": {"lat": 37.8080, "lon": -122.4177, "elev_m": 2.0, "name": "San Francisco Bay Harbor, CA", "hour": 15.0, "doy": 240},
    "mojave_test_range": {"lat": 35.0594, "lon": -117.8837, "elev_m": 710.0, "name": "Mojave Desert Test Range, CA", "hour": 14.0, "doy": 200},
    "deep_sea_trench": {"lat": 36.7980, "lon": -121.9250, "elev_m": 0.0, "name": "Monterey Submarine Canyon, CA", "hour": 12.0, "doy": 190},
    "metropolis_av_district": {"lat": 35.6595, "lon": 139.7005, "elev_m": 24.0, "name": "Metropolitan AV District, Tokyo", "hour": 14.0, "doy": 150},
}


def _attach_preset_earth_thermal(env: EnvironmentSpec) -> EnvironmentSpec:
    geo = _PRESET_GEO.get(env.id)
    if not geo:
        return env
    lat = float(geo["lat"])  # type: ignore[arg-type]
    lon = float(geo["lon"])  # type: ignore[arg-type]
    elev = float(geo["elev_m"])  # type: ignore[arg-type]
    loc_name = str(geo["name"])
    cond = resolve_earth_thermal_offline(
        lat=lat,
        lon=lon,
        elevation_m=elev,
        location_name=loc_name,
        local_solar_hour=float(geo["hour"]),  # type: ignore[arg-type]
        day_of_year=int(geo["doy"]),  # type: ignore[arg-type]
    )
    # Harmonize Earth thermal snapshot with the preset's tuned physics params
    cond = cond.model_copy(
        update={
            "ambient_temp_c": round(float(env.physics.temperature_c), 2),
            "pressure_hpa": round(float(env.physics.pressure_hpa), 2),
            "humidity_pct": round(float(env.physics.humidity_pct), 1),
            "air_density_kgm3": round(float(env.physics.air_density_kgm3), 4),
            "wind_mps": list(env.physics.wind_mps),
            "solar_irradiance_wm2": 0.0 if env.weather == "night" else cond.solar_irradiance_wm2,
        }
    )
    meta = dict(env.source_metadata or {})
    meta["earth_thermal"] = cond.model_dump()
    bbox = env.geo_bbox or GeoBBox(
        south=round(lat - 0.002, 5),
        west=round(lon - 0.002, 5),
        north=round(lat + 0.002, 5),
        east=round(lon + 0.002, 5),
        center_lat=lat,
        center_lon=lon,
        zoom=15,
        location_name=loc_name,
    )
    return env.model_copy(update={"geo_bbox": bbox, "source_metadata": meta})


_PRESETS: List[EnvironmentSpec] = [
    _attach_preset_earth_thermal(p)
    for p in (
        _alpine_canyon(),
        _urban_skyscrapers(),
        _pine_forest(),
        _industrial_warehouse(),
        _coastal_harbor(),
        _mojave_range(),
        _deep_sea_trench(),
        _metropolis_av_district(),
    )
]
_PRESET_MAP: Dict[str, EnvironmentSpec] = {p.id: p for p in _PRESETS}


def list_presets() -> List[EnvironmentSpec]:
    return [p.model_copy(deep=True) for p in _PRESETS]


def get_preset_by_id(env_id: str) -> Optional[EnvironmentSpec]:
    p = _PRESET_MAP.get(env_id)
    return p.model_copy(deep=True) if p else None


def get_default_environment() -> EnvironmentSpec:
    return _PRESET_MAP["alpine_canyon"].model_copy(deep=True)
