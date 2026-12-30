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
from scipy.io import netcdf_file
from scipy.ndimage import map_coordinates

from backend.gis.realworld.geo import bbox_size_m

GMRT_GRID_URL = "https://www.gmrt.org/services/GridServer"
ETOPO_GRID_URL = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s.nc"
GMRT_SOURCE = "gmrt_multibeam"
USGS_SOURCE = "usgs_canyon_head"
CHALLENGER_SOURCE = "noaa_challenger_multibeam"
ETOPO_SOURCE = "noaa_etopo_2022"
MAX_RASTER_BYTES = 8 * 1024 * 1024
MAX_RASTER_PIXELS = 1_000_000
logger = logging.getLogger(__name__)

SURVEY_LABELS = {
    GMRT_SOURCE: "GMRT multibeam",
    USGS_SOURCE: "USGS and CSUMB multibeam",
    CHALLENGER_SOURCE: "Five Deeps / NOAA NCEI multibeam",
    ETOPO_SOURCE: "NOAA ETOPO 2022 (15 arc-seconds)",
}
SURVEY_CREDITS = {
    GMRT_SOURCE: "Bathymetry · Global Multi-Resolution Topography (GMRT) Synthesis",
    USGS_SOURCE: "Bathymetry · USGS and CSUMB Seafloor Mapping Lab, DS 781",
    CHALLENGER_SOURCE: "Bathymetry · Five Deeps Expedition, NOAA NCEI PD19MT02 (75 m multibeam)",
    ETOPO_SOURCE: "Bathymetry · NOAA NCEI ETOPO 2022, doi:10.25921/fd45-gt74 (CC0)",
}


@dataclass(frozen=True)
class BundledSurvey:
    source: str
    filename: str
    bounds: tuple[float, float, float, float]
    vertical_datum: str


BUNDLED_SURVEYS = (
    BundledSurvey(CHALLENGER_SOURCE, "challenger-deep-noaa.tif", (11.101, 142.001, 11.609, 142.801), "Survey mean sea level"),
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


async def _read_raster(client: httpx.AsyncClient, url: str, **kwargs) -> bytes:
    async with client.stream("GET", url, timeout=8.0, **kwargs) as response:
        response.raise_for_status()
        data = bytearray()
        async for chunk in response.aiter_bytes():
            data.extend(chunk)
            if len(data) > MAX_RASTER_BYTES:
                raise ValueError("Elevation response exceeds the raster size limit")
    return bytes(data)


async def fetch_gmrt_grid(
    client: httpx.AsyncClient, bbox: tuple[float, float, float, float], shape: tuple[int, int],
) -> tuple[np.ndarray, list[float]] | None:
    south, west, north, east = bbox
    query = {
        "south": south, "west": west, "north": north, "east": east,
        "layer": "topo-mask", "format": "geotiff", "resolution": "default",
    }
    try:
        data = await _read_raster(client, GMRT_GRID_URL, params=query)
        return await asyncio.to_thread(sample_gmrt_grid, data, bbox, shape)
    except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError) as exc:
        logger.info("GMRT marine grid unavailable: %s", exc)
        return None


def sample_etopo_grid(
    raw: bytes, bbox: tuple[float, float, float, float], shape: tuple[int, int],
) -> np.ndarray:
    """Sample a signed-longitude, south-up NOAA ERDDAP elevation subset."""
    with netcdf_file(io.BytesIO(raw), mmap=False) as dataset:
        lat = dataset.variables["latitude"][:]
        lon = dataset.variables["longitude"][:]
        heights = np.asarray(dataset.variables["z"][:], dtype=np.float64)
    if (lat.size < 2 or lon.size < 2 or heights.shape != (lat.size, lon.size)
            or not (np.diff(lat) > 0).all() or not (np.diff(lon) > 0).all()
            or not (np.isfinite(heights) & (heights >= -12000) & (heights <= 9000)).all()):
        raise ValueError("Invalid ETOPO elevation data")
    south, west, north, east = bbox
    if south < lat[0] or north > lat[-1] or west < lon[0] or east > lon[-1]:
        raise ValueError("ETOPO subset does not cover the requested area")
    yy, xx = np.meshgrid(
        np.interp(np.linspace(south, north, shape[0]), lat, np.arange(lat.size)),
        np.interp(np.linspace(west, east, shape[1]), lon, np.arange(lon.size)),
        indexing="ij",
    )
    return map_coordinates(heights, [yy, xx], order=1, mode="nearest")


async def fetch_etopo_grid(
    client: httpx.AsyncClient, bbox: tuple[float, float, float, float], shape: tuple[int, int],
) -> np.ndarray | None:
    south, west, north, east = bbox
    margin = 1 / 120  # two native 15 arc-second cells around the subset
    query = (f"z[({max(-89.9979167, south - margin):.8f}):({min(89.9979167, north + margin):.8f})]"
             f"[({max(-179.9979167, west - margin):.8f}):({min(179.9979167, east + margin):.8f})]")
    try:
        data = await _read_raster(client, f"{ETOPO_GRID_URL}?{query.replace('[', '%5B').replace(']', '%5D')}")
        return await asyncio.to_thread(sample_etopo_grid, data, bbox, shape)
    except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        logger.info("NOAA ETOPO grid unavailable: %s", exc)
        return None
