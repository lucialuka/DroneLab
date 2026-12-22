"""Real-world 3D environment pipeline (DEM, Esri imagery, Overpass vectors, tiles, geocoding, collision)."""

from .builder import (
    BuildRealWorldRequest,
    FeatureFlags,
    list_realworld_scenes,
    load_realworld_sampler_and_collision,
    load_realworld_scene,
    scene_to_environment_spec,
    start_build_job,
)
from .collision import RealWorldCollisionWorld
from .geo import LocalENU, bbox_area_km2, bbox_center, bbox_size_m, validate_bbox
from .geocode import parse_coordinate_query, reverse_geocode, search_places
from .router import realworld_router
from .terrain import TerrainSampler, decode_terrarium_png
from .tiles import get_capabilities

__all__ = [
    "BuildRealWorldRequest",
    "FeatureFlags",
    "LocalENU",
    "RealWorldCollisionWorld",
    "TerrainSampler",
    "bbox_area_km2",
    "bbox_center",
    "bbox_size_m",
    "decode_terrarium_png",
    "get_capabilities",
    "list_realworld_scenes",
    "load_realworld_sampler_and_collision",
    "load_realworld_scene",
    "parse_coordinate_query",
    "realworld_router",
    "reverse_geocode",
    "scene_to_environment_spec",
    "search_places",
    "start_build_job",
    "validate_bbox",
]
