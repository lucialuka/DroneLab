"""Esri World Imagery tile stitcher producing an exact-bbox north-up JPEG mosaic."""

from __future__ import annotations

import asyncio
import io
from typing import Callable, Optional, Tuple

import httpx
import numpy as np
from PIL import Image

from backend.gis.realworld.geo import latlon_to_tile_float, tile_bounds_for_bbox
from backend.gis.realworld.tiles import TileFetchError, fetch_tile

MAX_IMAGERY_SIDE_PX = 8192
MAX_IMAGERY_TILES = 256
DEFAULT_IMAGERY_ZOOM = 18
OCEAN_BASE_MAX_ZOOM = 13
JPEG_QUALITY = 88


def survey_imagery(heights: np.ndarray) -> tuple[bytes, int, int]:
    """Encode a north-up depth ramp for the map preview of an offshore survey."""
    t = (heights[::-1] - heights.min()) / max(1.0, float(np.ptp(heights)))
    rgb = np.array([12, 35, 80]) + t[..., None] * np.array([50, 147, 118])
    out = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(out, "JPEG", quality=JPEG_QUALITY)
    return out.getvalue(), heights.shape[1], heights.shape[0]


def choose_imagery_zoom(
    south: float,
    west: float,
    north: float,
    east: float,
    requested_zoom: Optional[int] = None,
    *,
    max_zoom: int = 19,
) -> int:
    """Pick the highest zoom <= min(requested_zoom, max_zoom) whose cropped mosaic fits <= 8192 px."""
    start_z = int(requested_zoom) if requested_zoom is not None else DEFAULT_IMAGERY_ZOOM
    cap_z = max(10, min(19, int(max_zoom)))
    start_z = max(10, min(cap_z, start_z))
    for z in range(start_z, 9, -1):
        fx0, fy0 = latlon_to_tile_float(north, west, z)
        fx1, fy1 = latlon_to_tile_float(south, east, z)
        px_w = abs(fx1 - fx0) * 256.0
        px_h = abs(fy1 - fy0) * 256.0
        tx0, ty0, tx1, ty1 = tile_bounds_for_bbox(south, west, north, east, z)
        n_tiles = (tx1 - tx0 + 1) * (ty1 - ty0 + 1)
        if max(px_w, px_h) <= MAX_IMAGERY_SIDE_PX and n_tiles <= MAX_IMAGERY_TILES:
            return z
    return 10


def _stitch_and_crop(
    tile_items: list[Tuple[int, int, bytes]],
    tx0: int,
    ty0: int,
    nx: int,
    ny: int,
    zoom: int,
    south: float,
    west: float,
    north: float,
    east: float,
) -> Tuple[bytes, int, int]:
    """Stitch RGB tiles, crop to exact bbox (north-up), cap long side <= 8192, encode JPEG."""
    mosaic = Image.new("RGB", (nx * 256, ny * 256))
    for tx, ty, raw in tile_items:
        tile_img = Image.open(io.BytesIO(raw)).convert("RGB")
        if tile_img.size != (256, 256):
            tile_img = tile_img.resize((256, 256), Image.Resampling.BILINEAR)
        mosaic.paste(tile_img, ((tx - tx0) * 256, (ty - ty0) * 256))

    fx0, fy0 = latlon_to_tile_float(north, west, zoom)
    fx1, fy1 = latlon_to_tile_float(south, east, zoom)
    left = max(0.0, (fx0 - tx0) * 256.0)
    top = max(0.0, (fy0 - ty0) * 256.0)
    right = min(float(mosaic.width), (fx1 - tx0) * 256.0)
    bottom = min(float(mosaic.height), (fy1 - ty0) * 256.0)
    width, height = right - left, bottom - top
    scale = min(1.0, MAX_IMAGERY_SIDE_PX / max(1.0, width, height))
    w, h = max(2, round(width * scale)), max(2, round(height * scale))
    cropped = mosaic.transform(
        (w, h), Image.Transform.EXTENT, (left, top, right, bottom), Image.Resampling.BICUBIC
    )

    buf = io.BytesIO()
    cropped.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return buf.getvalue(), w, h


async def _build_layer_imagery(
    layer: str,
    label: str,
    south: float,
    west: float,
    north: float,
    east: float,
    *,
    imagery_zoom: Optional[int] = None,
    max_zoom: int = 19,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[bytes, int, int, int, str]:
    zoom = choose_imagery_zoom(south, west, north, east, requested_zoom=imagery_zoom, max_zoom=max_zoom)
    tx0, ty0, tx1, ty1 = tile_bounds_for_bbox(south, west, north, east, zoom)
    nx = tx1 - tx0 + 1
    ny = ty1 - ty0 + 1

    if progress_cb:
        progress_cb(0.1, f"Fetching {nx}x{ny} {label} tiles (z{zoom})...")

    coords = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]

    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        async def _get_one(tx: int, ty: int) -> Tuple[int, int, bytes, bool]:
            raw, _, from_cache = await fetch_tile(layer, zoom, tx, ty, client=client)
            return tx, ty, raw, from_cache

        try:
            results = await asyncio.gather(*(_get_one(tx, ty) for tx, ty in coords))
        except TileFetchError as exc:
            raise RuntimeError(f"Failed to fetch {label} tiles (z{zoom}): {exc}") from exc

    all_cached = all(r[3] for r in results)
    source_status = "cache" if all_cached else "live"

    if progress_cb:
        progress_cb(0.75, f"Stitching {nx}x{ny} {label} mosaic...")

    tile_items = [(tx, ty, raw) for tx, ty, raw, _ in results]
    jpeg_bytes, w, h = await asyncio.to_thread(
        _stitch_and_crop, tile_items, tx0, ty0, nx, ny, zoom, south, west, north, east
    )

    if progress_cb:
        progress_cb(1.0, f"{label} ready ({w}x{h} px, z{zoom})")
    return jpeg_bytes, w, h, zoom, source_status


async def build_ocean_imagery(
    south: float,
    west: float,
    north: float,
    east: float,
    *,
    imagery_zoom: Optional[int] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[bytes, int, int, int, str]:
    """Fetch Esri World Ocean Base tiles (max_zoom=13) and stitch into a north-up JPEG mosaic."""
    return await _build_layer_imagery(
        "ocean_base",
        "Esri World Ocean Base",
        south,
        west,
        north,
        east,
        imagery_zoom=imagery_zoom,
        max_zoom=OCEAN_BASE_MAX_ZOOM,
        progress_cb=progress_cb,
    )


async def build_imagery(
    south: float,
    west: float,
    north: float,
    east: float,
    *,
    imagery_zoom: Optional[int] = None,
    prefer_ocean_base: bool = False,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[bytes, int, int, int, str]:
    """Fetch Esri World Imagery (or Ocean Base when prefer_ocean_base=True) tiles into one north-up JPEG mosaic.

    Falls back cleanly to Esri World Imagery if ocean_base tiles fail.
    Returns (jpeg_bytes, width, height, zoom, source_status).
    Raises RuntimeError if tiles cannot be fetched (NO synthetic fallback).
    """
    if prefer_ocean_base:
        try:
            return await build_ocean_imagery(
                south, west, north, east, imagery_zoom=imagery_zoom, progress_cb=progress_cb
            )
        except RuntimeError:
            pass

    return await _build_layer_imagery(
        "imagery",
        "Esri World Imagery",
        south,
        west,
        north,
        east,
        imagery_zoom=imagery_zoom,
        max_zoom=19,
        progress_cb=progress_cb,
    )
