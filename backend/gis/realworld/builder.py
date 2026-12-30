"""Async real-world scene build pipeline, job registry, SSE stream, and scene persistence."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field
from scipy.ndimage import distance_transform_edt

from backend import config as _cfg
from backend.gis.earth_thermal import resolve_earth_thermal_offline
from backend.gis.ocean import apply_ocean_season, marine_incidents, ocean_conditions
from backend.gis.seafloor import seabed_obstacles
from backend.schemas.battery_thermal import SeasonType
from backend.gis.realworld.collision import RealWorldCollisionWorld
from backend.gis.realworld.geo import (
    MAX_AREA_KM2,
    LocalENU,
    bbox_area_km2,
    bbox_center,
    bbox_size_m,
    validate_bbox,
)
from backend.gis.realworld.bathymetry import SURVEY_CREDITS, bundled_survey
from backend.gis.realworld.imagery import build_imagery, build_ocean_imagery, survey_imagery
from backend.gis.realworld.terrain import TerrainSampler, build_terrain
from backend.gis.realworld.vector import (
    build_combined_query,
    compute_urban_profile,
    parse_buildings,
    parse_landcover,
    parse_roads,
    parse_vegetation_and_furniture,
    parse_water,
    points_in_ring_np,
    query_overpass,
)
from backend.schemas.models import (
    EnvironmentSpec,
    BuildingSpec,
    GeoBBox,
    IncidentSpec,
    PhysicsParams,
    TerrainData,
)

logger = logging.getLogger("dronelab.realworld.builder")

ATTRIBUTION_LINES = [
    "© OpenStreetMap contributors (ODbL)",
    "Imagery © Esri",
    "Terrain: AWS Terrain Tiles (Mapzen/USGS/NASA/etc.)",
]


class FeatureFlags(BaseModel):
    buildings: bool = True
    roads: bool = True
    water: bool = True
    vegetation: bool = True
    landcover: bool = True
    furniture: bool = True
    marine_obstacles: bool = True


class BuildRealWorldRequest(BaseModel):
    south: float
    west: float
    north: float
    east: float
    name: str = "Selected Region"
    terrain_cell_m: float = Field(default=2.0, gt=0.2, le=50.0)
    imagery_zoom: Optional[int] = Field(default=None, ge=10, le=19)
    prefer_marine: bool = False
    season: SeasonType = "summer"
    features: FeatureFlags = Field(default_factory=FeatureFlags)


class BuildJob:
    """In-memory state & SSE subscriber hub for a real-world scene build job."""

    def __init__(self, job_id: str, req: BuildRealWorldRequest) -> None:
        self.job_id = job_id
        self.req = req
        self.status: str = "queued"
        self.stage: str = "terrain"
        self.progress: float = 0.0
        self.message: str = "Queued real-world build job..."
        self.error: Optional[str] = None
        self.scene_id: Optional[str] = None
        self._subscribers: List[asyncio.Queue[Dict[str, Any]]] = []
        self._done_event = asyncio.Event()

    def snapshot(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "stage": self.stage,
            "progress": round(float(max(0.0, min(1.0, self.progress))), 4),
            "message": self.message,
            "error": self.error,
            "scene_id": self.scene_id,
        }

    def update(
        self,
        *,
        status: Optional[str] = None,
        stage: Optional[str] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        error: Optional[str] = None,
        scene_id: Optional[str] = None,
    ) -> None:
        if status is not None:
            self.status = status
        if stage is not None:
            self.stage = stage
        if progress is not None:
            self.progress = progress
        if message is not None:
            self.message = message
        if error is not None:
            self.error = error
        if scene_id is not None:
            self.scene_id = scene_id
        snap = self.snapshot()
        for q in list(self._subscribers):
            try:
                q.put_nowait(snap)
            except asyncio.QueueFull:
                pass
        if self.status in ("done", "error"):
            self._done_event.set()

    async def subscribe(self) -> AsyncIterator[Dict[str, Any]]:
        q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=64)
        self._subscribers.append(q)
        try:
            # Always emit current state immediately
            snap = self.snapshot()
            yield snap
            if snap["status"] in ("done", "error"):
                return
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield ev
                    if ev["status"] in ("done", "error"):
                        return
                except asyncio.TimeoutError:
                    # Heartbeat / re-emit current snapshot
                    cur = self.snapshot()
                    yield cur
                    if cur["status"] in ("done", "error"):
                        return
        finally:
            if q in self._subscribers:
                self._subscribers.remove(q)

    async def wait_done(self) -> Dict[str, Any]:
        await self._done_event.wait()
        return self.snapshot()


# Global in-memory job registry
_JOBS: Dict[str, BuildJob] = {}


def get_job(job_id: str) -> Optional[BuildJob]:
    return _JOBS.get(job_id)


def _make_scene_id(req: BuildRealWorldRequest) -> str:
    raw = req.model_dump_json(exclude={"name"})
    h = hashlib.sha256(f"grid-v6:{raw}".encode("utf-8")).hexdigest()[:16]
    return f"rw_{h}"


def _scenes_root(base_dir: Optional[Path]) -> Path:
    return base_dir if base_dir is not None else _cfg.REALWORLD_SCENES_DIR


def scene_dir(scene_id: str, base_dir: Optional[Path] = None) -> Path:
    root = _scenes_root(base_dir)
    safe = Path(scene_id).name
    target = (root / safe).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"Invalid scene_id: {scene_id}")
    return target


def load_realworld_scene(scene_id: str, base_dir: Optional[Path] = None) -> Dict[str, Any]:
    sdir = scene_dir(scene_id, base_dir=base_dir)
    json_path = sdir / "scene.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Real-world scene not found: {scene_id}")
    return json.loads(json_path.read_text(encoding="utf-8"))


def load_realworld_sampler_and_collision(
    scene_id: str, base_dir: Optional[Path] = None
) -> Tuple[Dict[str, Any], TerrainSampler, RealWorldCollisionWorld]:
    sdir = scene_dir(scene_id, base_dir=base_dir)
    scene = load_realworld_scene(scene_id, base_dir=base_dir)
    ter = scene["terrain"]
    size_m = (float(scene["size_m"][0]), float(scene["size_m"][1]))
    sampler = TerrainSampler.from_f32_file(
        sdir / "terrain.f32",
        rows=int(ter["rows"]),
        cols=int(ter["cols"]),
        size_m=size_m,
    )
    collision = RealWorldCollisionWorld(scene, sampler)
    return scene, sampler, collision


def list_realworld_scenes(base_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """List cached real-world scenes on disk for offline reload."""
    root = _scenes_root(base_dir)
    out: List[Dict[str, Any]] = []
    if not root.exists():
        return out
    for child in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not child.is_dir():
            continue
        sp = child / "scene.json"
        if not sp.exists():
            continue
        try:
            data = json.loads(sp.read_text(encoding="utf-8"))
            out.append(
                {
                    "id": data.get("id", child.name),
                    "name": data.get("name", child.name),
                    "bbox": data.get("bbox"),
                    "created_at": data.get("created_at"),
                    "stats": data.get("stats"),
                }
            )
        except Exception:
            continue
    return out


def _estimate_inland_beds(sampler: TerrainSampler, water: list[dict]) -> TerrainSampler:
    """Carve a shallow modeled basin where an elevation provider maps the water surface."""
    heights = sampler.heights.copy()
    xs = np.linspace(-sampler.half_w, sampler.half_w, sampler.cols)
    ys = np.linspace(-sampler.half_h, sampler.half_h, sampler.rows)
    for feature in water:
        if feature["kind"] == "sea" or not feature.get("rings"):
            continue
        for ring in feature["rings"]:
            exterior = np.asarray(ring)
            col0, row0 = np.maximum(0, np.floor((exterior.min(axis=0) + [sampler.half_w, sampler.half_h]) / [sampler.dx, sampler.dy]).astype(int) - 1)
            col1, row1 = np.minimum([sampler.cols, sampler.rows], np.ceil((exterior.max(axis=0) + [sampler.half_w, sampler.half_h]) / [sampler.dx, sampler.dy]).astype(int) + 2)
            yy, xx = np.meshgrid(ys[row0:row1], xs[col0:col1], indexing="ij")
            mask = points_in_ring_np(xx, yy, ring)
            for hole in feature.get("holes", []):
                mask &= ~points_in_ring_np(xx, yy, hole)
            if not np.any(mask):
                continue
            inside = distance_transform_edt(np.pad(mask, 1), sampling=(sampler.dy, sampler.dx))[1:-1, 1:-1]
            bed = heights[row0:row1, col0:col1]
            level = float(feature["level_z"])
            # Preserve a deeper source elevation and taper toward the shoreline.
            estimate = level - np.clip(inside / 9.0, 0.12, 5.0)
            bed[mask] = np.minimum(bed[mask], estimate[mask])
            feature["bed_source"] = "modeled_shoreline"
    return TerrainSampler(heights, (sampler.width_m, sampler.height_m))


def scene_to_environment_spec(scene: Dict[str, Any]) -> EnvironmentSpec:
    """Convert a persisted RealWorldScene into an EnvironmentSpec ready for PhysicsEngine."""
    bbox = scene["bbox"]
    origin = scene["origin"]
    size_m = scene["size_m"]
    ter = scene["terrain"]
    alt_m = float(origin.get("alt_m", 0.0))
    bathy = dict(scene.get("bathymetry") or ter.get("bathymetry") or {})
    urban_profile = dict(scene.get("urban_profile") or {})
    has_marine = bool(bathy.get("has_marine"))
    sea_level_z = float(bathy.get("sea_level_z", 0.0))
    water_list = scene.get("water") or []
    water_enabled = bool(has_marine or len(water_list) > 0)
    water_level_m = sea_level_z if has_marine else 0.0
    raw_cur = bathy.get("current_mps") or [0.0, 0.0, 0.0]
    water_current_mps = [
        float(raw_cur[0]),
        float(raw_cur[1]),
        float(raw_cur[2]) if len(raw_cur) > 2 else 0.0,
    ]

    air = resolve_earth_thermal_offline(
        lat=float(origin["lat"]), lon=float(origin["lon"]), elevation_m=max(0.0, alt_m) if has_marine else alt_m,
        location_name=str(scene.get("name") or "Selected Region"),
    )
    latitude = math.radians(float(origin["lat"]))
    gravity = 9.780327 * (1 + 0.0053024 * math.sin(latitude) ** 2 - 0.0000058 * math.sin(2 * latitude) ** 2)
    urban = urban_profile.get("building_count", 0) >= 8

    w_m = float(size_m[0])
    h_m = float(size_m[1])
    max_span = max(w_m, h_m)
    max_bldg_z = max(
        (float(b.get("base_z", 0.0)) + float(b.get("height", 0.0)) for b in scene.get("buildings") or []),
        default=0.0,
    )
    max_z = max(120.0, float(ter.get("max_z", 0.0)) + 80.0, max_bldg_z + 60.0, sea_level_z + 60.0)

    # The local ENU origin can be hundreds of metres below the waterline.
    flight_datum = max(0., water_level_m)
    spawn_z = flight_datum + 4.0

    conditions = ocean_conditions(origin["lat"], origin["lon"], bathy.get("season", "summer"),
                                   bathy.get("domain") == "coastal") if has_marine else None
    env = EnvironmentSpec(
        id=str(scene["id"]),
        name=str(scene.get("name") or "Real-World Region"),
        source="real_world_map",
        real_world_scene_id=str(scene["id"]),
        description=f"Real-world 3D environment ({w_m:.0f}m x {h_m:.0f}m) at ({origin['lat']:.4f}, {origin['lon']:.4f}).",
        bounds_m=[round(w_m, 2), round(h_m, 2), round(max_z, 2)],
        geo_bbox=GeoBBox(
            south=float(bbox["south"]),
            west=float(bbox["west"]),
            north=float(bbox["north"]),
            east=float(bbox["east"]),
            center_lat=float(origin["lat"]),
            center_lon=float(origin["lon"]),
            zoom=int(scene.get("imagery", {}).get("zoom") or 18),
            location_name=str(scene.get("name") or "Real-World Region"),
        ),
        physics=PhysicsParams(
            gravity_mps2=round(gravity - 3.086e-6 * air.elevation_m, 6),
            temperature_c=air.ambient_temp_c,
            pressure_hpa=air.pressure_hpa,
            air_density_kgm3=air.air_density_kgm3,
            humidity_pct=air.humidity_pct,
            wind_mps=air.wind_mps,
            turbulence_intensity=0.22 if urban else 0.12,
            ground_material="asphalt" if urban else "sediment" if has_marine else "soil",
            ground_friction_static=0.85 if urban else 0.68,
            ground_friction_dynamic=0.65 if urban else 0.50,
            water_enabled=water_enabled,
            water_level_m=round(water_level_m, 3),
            water_density_kgm3=1025.0 if has_marine else 1000.0,
            salinity_psu=35.0 if has_marine else 0.0,
            water_temperature_c=round(max(0.0, min(30.0, air.ambient_temp_c)), 2),
            water_current_mps=water_current_mps,
        ),
        terrain=TerrainData(
            grid_size=2,
            size_m=round(max_span, 2),
            min_height_m=float(ter.get("min_z", 0.0)),
            max_height_m=float(ter.get("max_z", 0.0)),
            heights=[0.0, 0.0, 0.0, 0.0],
        ),
        buildings=[],
        marine_obstacles=[BuildingSpec.model_validate(item) for item in scene.get("marine_obstacles", [])],
        trees=[],
        water_zones=[],
        spawn_position=[0.0, 0.0, spawn_z],
        incidents=marine_incidents(conditions) if conditions else [
            IncidentSpec(
                id="rw_gust",
                name="Regional Crosswind Gust",
                type="wind_gust",
                enabled=True,
                trigger_mode="manual",
                gust_mps=[7.5, -3.5, -1.0],
                duration_s=4.0,
            ),
            IncidentSpec(
                id="rw_bird",
                name="Regional Bird Strike",
                type="bird_strike",
                enabled=True,
                trigger_mode="manual",
                spawn_offset_m=[15.0, 4.0, 2.0],
                velocity_mps=[-10.0, -2.5, -0.4],
                mass_kg=0.55,
                radius_m=0.4,
            ),
        ],
        weather="clear",
        earth_thermal=air,
        source_metadata={
            "real_world_scene_id": scene["id"],
            "stats": scene.get("stats", {}),
            "source_status": scene.get("source_status", {}),
            "origin_alt_m": alt_m,
            "bathymetry": bathy,
            "urban_profile": urban_profile,
        },
    )
    if conditions:
        apply_ocean_season(env, conditions["season"])
    return env


async def _run_build_job(job: BuildJob, base_dir: Optional[Path] = None) -> None:
    t0 = time.perf_counter()
    req = job.req
    s_id = _make_scene_id(req)
    feat = req.features

    try:
        job.update(status="running", stage="terrain", progress=0.05, message="Starting terrain, imagery, and OpenStreetMap fetches...")

        # Prepare ONE unified Overpass QL query (with fast OSM v0.6 path for compact bboxes)
        need_buildings = feat.buildings
        need_roads = feat.roads
        need_water = feat.water
        need_landcover = feat.landcover or feat.vegetation
        need_veg_furn = feat.vegetation or feat.furniture
        local_survey = bundled_survey(req.south, req.west, req.north, req.east)
        need_any_vector = not local_survey and (need_buildings or need_roads or need_water or need_landcover or need_veg_furn)

        # Fetch terrain + vector concurrently first so ocean_fraction drives ocean_base imagery & Overpass tolerance
        async def _fetch_terrain_task():
            return await build_terrain(
                req.south,
                req.west,
                req.north,
                req.east,
                terrain_cell_m=req.terrain_cell_m,
                prefer_marine=req.prefer_marine,
                progress_cb=lambda p, m: job.update(stage="terrain", progress=0.05 + 0.25 * p, message=m),
            )

        async def _fetch_vector_task() -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[Exception]]:
            if not need_any_vector:
                return {"elements": []}, None, None
            combined_q = build_combined_query(
                req.south,
                req.west,
                req.north,
                req.east,
                buildings=need_buildings,
                roads=need_roads,
                water=need_water,
                landcover=need_landcover,
                vegetation_furniture=need_veg_furn,
            )
            try:
                payload, src = await query_overpass(
                    combined_q,
                    bbox=(req.south, req.west, req.north, req.east),
                )
                return payload, src, None
            except Exception as exc:
                return None, None, exc

        terrain_res, vec_res = await asyncio.gather(
            _fetch_terrain_task(),
            _fetch_vector_task(),
        )

        clat, clon = bbox_center(req.south, req.west, req.north, req.east)
        sampler, origin_alt_m, terrain_meta, terrain_src = terrain_res
        bathy_meta = dict(terrain_meta.get("bathymetry") or {})
        ocean_fraction = float(bathy_meta.get("ocean_fraction", 0.0))
        has_marine = bool(bathy_meta.get("has_marine"))
        sea_level_z = float(bathy_meta.get("sea_level_z", 0.0))

        if local_survey and ocean_fraction < 0.90:
            need_any_vector = need_buildings or need_roads or need_water or need_landcover or need_veg_furn
            vec_res = await _fetch_vector_task()

        if has_marine:
            bathy_meta.update(ocean_conditions(clat, clon, req.season, bathy_meta.get("domain") == "coastal"))
            terrain_meta["bathymetry"] = bathy_meta
        osm_payload_opt, vec_src_raw, vec_err = vec_res
        if vec_err is not None:
            if ocean_fraction >= 0.90:
                logger.warning(
                    "Open-ocean build %s tolerating Overpass error (ocean_fraction=%.3f): %s",
                    job.job_id,
                    ocean_fraction,
                    vec_err,
                )
                osm_payload: Dict[str, Any] = {"elements": []}
                vector_src = "ocean_empty_osm"
            else:
                raise vec_err
        else:
            osm_payload = osm_payload_opt if osm_payload_opt is not None else {"elements": []}
            vector_src = vec_src_raw or "cache"

        imagery_progress = lambda p, m: job.update(stage="imagery", progress=max(job.progress, 0.28 + 0.16 * p), message=m)
        if local_survey and bathy_meta.get("regional_coverage") == 1 and ocean_fraction == 1:
            imagery_bytes, img_w, img_h = await asyncio.to_thread(survey_imagery, sampler.heights)
            img_zoom, imagery_src = 13, "cache"
            imagery_source_label = f"{bathy_meta['regional_source_label']} depth relief"
            vector_src = "ocean_empty_osm"
        elif ocean_fraction >= 0.85:
            try:
                imagery_bytes, img_w, img_h, img_zoom, imagery_src = await build_ocean_imagery(
                    req.south,
                    req.west,
                    req.north,
                    req.east,
                    imagery_zoom=req.imagery_zoom,
                    progress_cb=imagery_progress,
                )
                imagery_source_label = "Esri World Ocean Base"
            except RuntimeError as exc:
                logger.warning("Ocean base imagery failed for %s, falling back to Esri World Imagery: %s", job.job_id, exc)
                imagery_bytes, img_w, img_h, img_zoom, imagery_src = await build_imagery(
                    req.south,
                    req.west,
                    req.north,
                    req.east,
                    imagery_zoom=req.imagery_zoom,
                    progress_cb=imagery_progress,
                )
                imagery_source_label = "Esri World Imagery"
        else:
            imagery_bytes, img_w, img_h, img_zoom, imagery_src = await build_imagery(
                req.south,
                req.west,
                req.north,
                req.east,
                imagery_zoom=req.imagery_zoom,
                progress_cb=imagery_progress,
            )
            imagery_source_label = "Esri World Imagery"

        bldg_ovp = (osm_payload, vec_src_raw)
        roads_ovp = (osm_payload, vec_src_raw)
        water_ovp = (osm_payload, vec_src_raw)
        lc_ovp = (osm_payload, vec_src_raw)
        vf_ovp = (osm_payload, vec_src_raw)

        width_m, height_m = bbox_size_m(req.south, req.west, req.north, req.east)
        half_w, half_h = 0.5 * width_m, 0.5 * height_m
        enu = LocalENU(clat, clon, origin_alt_m)

        water = (
            await asyncio.to_thread(parse_water, water_ovp[0], enu, sampler, half_w, half_h)
            if feat.water
            else []
        )
        if any(feature.get("rings") and feature["kind"] != "sea" for feature in water):
            sampler = await asyncio.to_thread(_estimate_inland_beds, sampler, water)
            terrain_meta.update(min_z=round(sampler.min_z, 3), max_z=round(sampler.max_z, 3))

        # Stage: buildings
        job.update(stage="buildings", progress=0.52, message="Assembling building footprints, heights, and roofs...")
        buildings = (
            await asyncio.to_thread(parse_buildings, bldg_ovp[0], enu, sampler, half_w, half_h)
            if feat.buildings
            else []
        )

        # Stage: roads
        job.update(stage="roads", progress=0.64, message="Draping roads, bridges, and railways onto terrain...")
        roads, roads_km = (
            await asyncio.to_thread(parse_roads, roads_ovp[0], enu, sampler, half_w, half_h)
            if feat.roads
            else ([], 0.0)
        )

        # Stage: water
        job.update(stage="water", progress=0.72, message="Extracting waterbodies and waterways...")
        has_osm_sea = any(str(w.get("kind") or "") == "sea" and bool(w.get("rings")) for w in water)
        if not has_osm_sea and (ocean_fraction >= 0.90 or (has_marine and ocean_fraction > 0.05)):
            rw = round(half_w, 3)
            rh = round(half_h, 3)
            water.append(
                {
                    "id": "global_ocean_surface",
                    "kind": "sea",
                    "rings": [[[-rw, -rh], [rw, -rh], [rw, rh], [-rw, rh]]],
                    "holes": [],
                    "level_z": round(sea_level_z, 3),
                    "line": None,
                    "width_m": None,
                }
            )

        # Stage: vegetation + landcover + furniture
        job.update(stage="vegetation", progress=0.80, message="Building landcover, trees, and street furniture...")
        landcover_all = (
            await asyncio.to_thread(parse_landcover, lc_ovp[0], enu, half_w, half_h)
            if need_landcover
            else []
        )
        trees, furniture = await asyncio.to_thread(
            parse_vegetation_and_furniture,
            vf_ovp[0],
            landcover_all,
            enu,
            sampler,
            half_w,
            half_h,
            include_vegetation=feat.vegetation,
            include_furniture=feat.furniture,
        )
        landcover = landcover_all if feat.landcover else []

        # Stage: collision validation
        job.update(stage="collision", progress=0.90, message="Indexing spatial collision geometry...")
        area_km2 = bbox_area_km2(req.south, req.west, req.north, req.east)
        urban_profile = compute_urban_profile(buildings, roads, area_km2)
        marine_obstacles = (
            seabed_obstacles(width_m, height_m, sea_level_z, clat, int(s_id[3:], 16), sampler.height_at)
            if has_marine and feat.marine_obstacles else []
        )
        build_seconds = round(time.perf_counter() - t0, 3)

        scene: Dict[str, Any] = {
            "version": 2,
            "id": s_id,
            "name": req.name or "Selected Region",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "bbox": {
                "south": req.south,
                "west": req.west,
                "north": req.north,
                "east": req.east,
            },
            "origin": {
                "lat": round(clat, 7),
                "lon": round(clon, 7),
                "alt_m": round(origin_alt_m, 3),
            },
            "size_m": [round(width_m, 3), round(height_m, 3)],
            "terrain": {
                **terrain_meta,
                "heights_url": f"/api/environments/realworld/{s_id}/terrain.f32",
            },
            "imagery": {
                "url": f"/api/environments/realworld/{s_id}/imagery.jpg",
                "width": img_w,
                "height": img_h,
                "zoom": img_zoom,
                "source": imagery_source_label,
            },
            "bathymetry": bathy_meta,
            "urban_profile": urban_profile,
            "buildings": buildings,
            "roads": roads,
            "water": water,
            "landcover": landcover,
            "trees": trees,
            "furniture": furniture,
            "marine_obstacles": [item.model_dump() for item in marine_obstacles],
            "attribution": [
                *([] if local_survey else ATTRIBUTION_LINES),
                *(["Ocean climatology · NOAA/AOML & University of Miami, Global Drifter Program (CC BY 4.0)"]
                  if has_marine and bathy_meta["water_conditions_source"].startswith("NOAA") else []),
                *(
                    [SURVEY_CREDITS[source] for source in (bathy_meta.get("source"), bathy_meta.get("fallback_source"))
                     if source in SURVEY_CREDITS]
                ),
            ],
            "stats": {
                "buildings": len(buildings),
                "roads_km": roads_km,
                "trees": len(trees),
                "build_seconds": build_seconds,
            },
            "source_status": {
                "terrain": terrain_src,
                "imagery": imagery_src,
                "vector": vector_src,
            },
        }

        # Validate collision index builds cleanly
        await asyncio.to_thread(RealWorldCollisionWorld, scene, sampler)

        # Stage: finalize & persist to disk
        job.update(stage="finalize", progress=0.96, message="Saving real-world scene assets to disk...")

        def _write_assets() -> None:
            out_dir = scene_dir(s_id, base_dir=base_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "terrain.f32").write_bytes(sampler.to_f32_bytes())
            (out_dir / "imagery.jpg").write_bytes(imagery_bytes)
            tmp_json = out_dir / "scene.json.tmp"
            tmp_json.write_text(json.dumps(scene, ensure_ascii=False), encoding="utf-8")
            tmp_json.replace(out_dir / "scene.json")

        await asyncio.to_thread(_write_assets)

        job.update(
            status="done",
            stage="finalize",
            progress=1.0,
            message=f"Built {len(buildings)} buildings, {roads_km:.2f} km roads, {len(trees)} trees in {build_seconds:.1f}s.",
            scene_id=s_id,
        )
    except Exception as exc:
        logger.warning("Real-world build job %s failed: %s", job.job_id, exc)
        job.update(
            status="error",
            error=str(exc),
            message=f"Build failed: {exc}",
        )


def start_build_job(req: BuildRealWorldRequest, base_dir: Optional[Path] = None) -> BuildJob:
    """Validate bbox (raises ValueError if invalid or > max_area_km2) and launch async build job."""
    validate_bbox(req.south, req.west, req.north, req.east, max_area_km2=MAX_AREA_KM2)
    job_id = f"rwjob_{uuid.uuid4().hex[:12]}"
    job = BuildJob(job_id, req)
    _JOBS[job_id] = job
    asyncio.create_task(_run_build_job(job, base_dir=base_dir))
    return job
