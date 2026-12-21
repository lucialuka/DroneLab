"""GIS terrain presets and real-world AWS Terrarium + Overpass fetcher."""

from .presets import get_default_environment, get_preset_by_id, list_presets
from .world_fetcher import fetch_real_world_environment

__all__ = [
    "fetch_real_world_environment",
    "get_default_environment",
    "get_preset_by_id",
    "list_presets",
]
