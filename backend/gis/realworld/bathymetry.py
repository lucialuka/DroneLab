"""Measured bathymetry resampled onto DroneLab's south-to-north raster."""

from __future__ import annotations

import asyncio
import io
import logging
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from backend.gis.realworld.geo import bbox_size_m

GMRT_GRID_URL = "https://www.gmrt.org/services/GridServer"
GMRT_SOURCE = "gmrt_multibeam"
USGS_SOURCE = "usgs_canyon_head"
MAX_RASTER_BYTES = 8 * 1024 * 1024
MAX_RASTER_PIXELS = 1_000_000
logger = logging.getLogger(__name__)

SURVEY_LABELS = {
    GMRT_SOURCE: "GMRT multibeam",
    USGS_SOURCE: "USGS and CSUMB multibeam",
}
SURVEY_CREDITS = {
    GMRT_SOURCE: "Bathymetry · Global Multi-Resolution Topography (GMRT) Synthesis",
    USGS_SOURCE: "Bathymetry · USGS and CSUMB Seafloor Mapping Lab, DS 781",
}


@dataclass(frozen=True)
class BundledSurvey:
    source: str
    filename: str
    bounds: tuple[float, float, float, float]
    vertical_datum: str


BUNDLED_SURVEYS = (
    BundledSurvey(USGS_SOURCE, "monterey-canyon-head-usgs.tif", (36.8036, -121.8335, 36.8194, -121.8135), "NAVD88"),
    BundledSurvey(GMRT_SOURCE, "monterey-gmrt.tif", (36.750, -122.000, 36.790, -121.960), "GMRT sea level"),
)


def sample_gmrt_grid(
    raw: bytes, bbox: tuple[float, float, float, float], shape: tuple[int, int],
) -> tuple[np.ndarray, list[float]]:
    """Resample WGS84 pixel-area elevations without interpolating across no-data."""
    with Image.open(io.BytesIO(raw)) as image:
        if image.format != "TIFF" or image.mode != "F" or image.width * image.height > MAX_RASTER_PIXELS:
            raise ValueError("Expected a bounded float32 GeoTIFF")
        tags = image.tag_v2
        keys = tags.get(34735, ())
        crs = {
            keys[i]: keys[i + 3]
            for i in range(4, len(keys) - 3, 4)
            if keys[i + 1] == 0 and keys[i + 2] == 1
        }
        if crs.get(2048) != 4326 or crs.get(1025) not in (1, 2):
            raise ValueError("Expected a WGS84 geographic raster")
        dx, dy, *_ = tags[33550]
        col, row, _, lon, lat, _ = tags[33922]
        if not np.isfinite([dx, dy, col, row, lon, lat]).all() or min(dx, dy) <= 0:
            raise ValueError("Invalid GeoTIFF georeference")
        offset = 0.5 if crs[1025] == 1 else 0.0
        nodata = float(tags.get(42113, "nan").strip("\x00"))
        elevations = np.asarray(image, dtype=np.float64)

    south, west, north, east = bbox
    rows, cols = shape
    source_x = (np.linspace(west, east, cols) - lon) / dx + col - offset
    source_y = (lat - np.linspace(south, north, rows)) / dy + row - offset
    yy, xx = np.meshgrid(source_y, source_x, indexing="ij")
    valid = np.isfinite(elevations) & (elevations != nodata) & (elevations >= -12_000) & (elevations <= 9_000)
    weights = map_coordinates(valid.astype(float), [yy, xx], order=1, mode="constant", cval=0)
    heights = map_coordinates(np.where(valid, elevations, 0.0), [yy, xx], order=1, mode="constant", cval=0)
    # With incomplete coverage the existing global seabed supplies the missing cells.
    sampled = np.where(weights > 0.999999, heights, np.nan)
    native_dx, native_dy = bbox_size_m((south + north) / 2, west, (south + north) / 2 + dy, west + dx)
    return sampled, [round(native_dx, 2), round(native_dy, 2)]


def bundled_survey(south: float, west: float, north: float, east: float) -> BundledSurvey | None:
    for survey in BUNDLED_SURVEYS:
        s, w, n, e = survey.bounds
        if south >= s and west >= w and north <= n and east <= e:
            return survey
    return None


async def fetch_gmrt_grid(
    client: httpx.AsyncClient, bbox: tuple[float, float, float, float], shape: tuple[int, int],
) -> tuple[np.ndarray, list[float]] | None:
    south, west, north, east = bbox
    query = {
        "south": south, "west": west, "north": north, "east": east,
        "layer": "topo-mask", "format": "geotiff", "resolution": "default",
    }
    try:
        async with client.stream("GET", GMRT_GRID_URL, params=query, timeout=8.0) as response:
            response.raise_for_status()
            data = bytearray()
            async for chunk in response.aiter_bytes():
                data.extend(chunk)
                if len(data) > MAX_RASTER_BYTES:
                    raise ValueError("GMRT response exceeds the raster size limit")
        return await asyncio.to_thread(sample_gmrt_grid, bytes(data), bbox, shape)
    except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError) as exc:
        logger.info("GMRT marine grid unavailable: %s", exc)
        return None
