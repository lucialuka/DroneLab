"""High-resolution AWS Terrarium DEM fetcher, bicubic resampler, and TerrainSampler."""

from __future__ import annotations

import asyncio
import io
import math
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import httpx
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, zoom as nd_zoom

from backend.gis.realworld.geo import (
    bbox_size_m,
    latlon_to_tile_float,
    tile_bounds_for_bbox,
)
from backend.gis.realworld.tiles import TileFetchError, fetch_tile

MAX_TERRAIN_DIM = 1025
MIN_TERRAIN_DIM = 17
MAX_TERRAIN_TILES_PER_ZOOM = 64


def decode_terrarium_png(png_bytes: bytes) -> np.ndarray:
    """Decode AWS Terrarium RGB PNG tile to metres: (R*256 + G + B/256) - 32768."""
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.float64)
    return (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0


class TerrainSampler:
    """Fast bilinear/bicubic height & normal sampler over a local ENU float32 terrain grid.

    Grid layout (per contract):
    - shape = (rows, cols)
    - row 0 = SOUTH edge (-height_ns/2), row (rows-1) = NORTH edge (+height_ns/2)
    - col 0 = WEST edge (-width_ew/2), col (cols-1) = EAST edge (+width_ew/2)
    - heights are in metres relative to origin.alt_m
    """

    def __init__(self, heights: np.ndarray, size_m: Tuple[float, float]) -> None:
        arr = np.asarray(heights, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
            raise ValueError(f"Terrain heights must be 2D with shape >= (2, 2), got {arr.shape}")
        self.heights: np.ndarray = np.ascontiguousarray(arr, dtype=np.float32)
        self.rows, self.cols = int(arr.shape[0]), int(arr.shape[1])
        self.width_m = max(1.0, float(size_m[0]))
        self.height_m = max(1.0, float(size_m[1]))
        self.half_w = 0.5 * self.width_m
        self.half_h = 0.5 * self.height_m
        self.dx = self.width_m / float(self.cols - 1)
        self.dy = self.height_m / float(self.rows - 1)

    @property
    def min_z(self) -> float:
        return float(np.min(self.heights))

    @property
    def max_z(self) -> float:
        return float(np.max(self.heights))

    def _xy_to_rc(self, x: float, y: float) -> Tuple[float, float]:
        u = (x + self.half_w) / self.dx
        v = (y + self.half_h) / self.dy
        u = max(0.0, min(float(self.cols - 1), u))
        v = max(0.0, min(float(self.rows - 1), v))
        return v, u

    def height_at(self, x: float, y: float, bicubic: bool = False) -> float:
        """Sample terrain height (m relative to origin.alt_m) at local ENU (x, y)."""
        v, u = self._xy_to_rc(x, y)
        if bicubic:
            val = map_coordinates(self.heights, [[v], [u]], order=3, mode="nearest")[0]
            return float(val)
        r0 = int(math.floor(v))
        c0 = int(math.floor(u))
        r1 = min(self.rows - 1, r0 + 1)
        c1 = min(self.cols - 1, c0 + 1)
        fr = v - r0
        fc = u - c0
        h00 = float(self.heights[r0, c0])
        h01 = float(self.heights[r0, c1])
        h10 = float(self.heights[r1, c0])
        h11 = float(self.heights[r1, c1])
        return (h00 * (1.0 - fc) + h01 * fc) * (1.0 - fr) + (h10 * (1.0 - fc) + h11 * fc) * fr

    def heights_at(self, xs: np.ndarray, ys: np.ndarray, bicubic: bool = False) -> np.ndarray:
        """Vectorized height sampling for arrays of local ENU (xs, ys)."""
        xs_a = np.asarray(xs, dtype=np.float64)
        ys_a = np.asarray(ys, dtype=np.float64)
        u = np.clip((xs_a + self.half_w) / self.dx, 0.0, float(self.cols - 1))
        v = np.clip((ys_a + self.half_h) / self.dy, 0.0, float(self.rows - 1))
        if bicubic:
            return map_coordinates(self.heights, [v, u], order=3, mode="nearest").astype(np.float64)
        r0 = np.floor(v).astype(np.int64)
        c0 = np.floor(u).astype(np.int64)
        r1 = np.minimum(self.rows - 1, r0 + 1)
        c1 = np.minimum(self.cols - 1, c0 + 1)
        fr = v - r0
        fc = u - c0
        h00 = self.heights[r0, c0]
        h01 = self.heights[r0, c1]
        h10 = self.heights[r1, c0]
        h11 = self.heights[r1, c1]
        return ((h00 * (1.0 - fc) + h01 * fc) * (1.0 - fr) + (h10 * (1.0 - fc) + h11 * fc) * fr).astype(np.float64)

    def normal_at(self, x: float, y: float) -> np.ndarray:
        """Unit surface normal at local ENU (x, y) via central finite differences."""
        eps_x = max(0.25, self.dx * 0.5)
        eps_y = max(0.25, self.dy * 0.5)
        dhdx = (self.height_at(x + eps_x, y) - self.height_at(x - eps_x, y)) / (2.0 * eps_x)
        dhdy = (self.height_at(x, y + eps_y) - self.height_at(x, y - eps_y)) / (2.0 * eps_y)
        n = np.array([-dhdx, -dhdy, 1.0], dtype=np.float64)
        return n / max(1e-9, float(np.linalg.norm(n)))

    def to_f32_bytes(self) -> bytes:
        """Serialize grid as little-endian float32 (rows * cols, row 0 = south, col 0 = west)."""
        return np.ascontiguousarray(self.heights, dtype="<f4").tobytes()

    @classmethod
    def from_f32_file(
        cls,
        path: Path,
        rows: int,
        cols: int,
        size_m: Tuple[float, float],
    ) -> "TerrainSampler":
        raw = np.fromfile(str(path), dtype="<f4")
        if raw.size != rows * cols:
            raise ValueError(f"terrain.f32 size mismatch: expected {rows * cols} float32s, got {raw.size}")
        return cls(raw.reshape((rows, cols)), size_m)


def _select_terrain_zooms(south: float, west: float, north: float, east: float) -> list[int]:
    """Return ordered candidate AWS Terrarium zoom levels (highest useful <= 15 down to 12)."""
    candidates: list[int] = []
    for z in (15, 14, 13, 12):
        tx0, ty0, tx1, ty1 = tile_bounds_for_bbox(south, west, north, east, z)
        count = (tx1 - tx0 + 1) * (ty1 - ty0 + 1)
        if count <= MAX_TERRAIN_TILES_PER_ZOOM:
            candidates.append(z)
    return candidates or [12]


def _resample_and_smooth_dem(
    mosaic: np.ndarray,
    tx0: int,
    ty0: int,
    zoom: int,
    south: float,
    west: float,
    north: float,
    east: float,
    width_m: float,
    height_m: float,
    terrain_cell_m: float,
) -> Tuple[TerrainSampler, float]:
    """Crop stitched Terrarium mosaic to exact bbox, flip south-up, bicubic resample & lightly smooth."""
    fx0, fy0 = latlon_to_tile_float(north, west, zoom)
    fx1, fy1 = latlon_to_tile_float(south, east, zoom)

    px0 = (fx0 - tx0) * 256.0
    px1 = (fx1 - tx0) * 256.0
    py0 = (fy0 - ty0) * 256.0
    py1 = (fy1 - ty0) * 256.0

    # Target grid dimensions from terrain_cell_m (capped at MAX_TERRAIN_DIM)
    cell = max(0.5, float(terrain_cell_m))
    cols = int(round(width_m / cell)) + 1
    rows = int(round(height_m / cell)) + 1
    cols = max(MIN_TERRAIN_DIM, min(MAX_TERRAIN_DIM, cols))
    rows = max(MIN_TERRAIN_DIM, min(MAX_TERRAIN_DIM, rows))

    # Sample directly at exact bbox grid coordinates with bicubic map_coordinates (order=3)
    # Row 0 = SOUTH (py1), Row (rows-1) = NORTH (py0)
    # Col 0 = WEST (px0), Col (cols-1) = EAST (px1)
    y_coords = np.linspace(py1, py0, rows, dtype=np.float64)
    x_coords = np.linspace(px0, px1, cols, dtype=np.float64)
    y_coords = np.clip(y_coords, 0.0, mosaic.shape[0] - 1.0)
    x_coords = np.clip(x_coords, 0.0, mosaic.shape[1] - 1.0)
    yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")

    resampled = map_coordinates(mosaic, [yy, xx], order=3, mode="nearest")

    # Light Gaussian smoothing to remove 1-px Terrarium quantization/terrace artifacts
    smoothed = gaussian_filter(resampled, sigma=0.7, mode="nearest")

    # Center elevation (origin.alt_m)
    temp_sampler = TerrainSampler(smoothed.astype(np.float32), (width_m, height_m))
    origin_alt_m = temp_sampler.height_at(0.0, 0.0)

    rel_heights = (smoothed - origin_alt_m).astype(np.float32)
    sampler = TerrainSampler(rel_heights, (width_m, height_m))
    return sampler, float(origin_alt_m)


async def build_terrain(
    south: float,
    west: float,
    north: float,
    east: float,
    *,
    terrain_cell_m: float = 2.0,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[TerrainSampler, float, Dict[str, Any], str]:
    """Fetch AWS Terrarium tiles, stitch, decode, bicubic-resample, and return TerrainSampler.

    Raises RuntimeError if no zoom level can be fetched (NO synthetic fallback).
    Returns (sampler, origin_alt_m, terrain_meta_dict, source_status).
    """
    width_m, height_m = bbox_size_m(south, west, north, east)
    zoom_candidates = _select_terrain_zooms(south, west, north, east)
    last_error: Optional[str] = None

    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        for zoom in zoom_candidates:
            tx0, ty0, tx1, ty1 = tile_bounds_for_bbox(south, west, north, east, zoom)
            nx = tx1 - tx0 + 1
            ny = ty1 - ty0 + 1
            if progress_cb:
                progress_cb(0.1, f"Fetching {nx}x{ny} terrain tiles (z{zoom})...")

            coords = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]

            async def _get_one(tx: int, ty: int) -> Tuple[int, int, bytes, bool]:
                raw, _, from_cache = await fetch_tile("terrain", zoom, tx, ty, client=client)
                return tx, ty, raw, from_cache

            try:
                results = await asyncio.gather(*(_get_one(tx, ty) for tx, ty in coords))
            except TileFetchError as exc:
                last_error = str(exc)
                # Fall back to lower zoom on 404 or transient failure
                continue

            all_cached = all(r[3] for r in results)
            source_status = "cache" if all_cached else "live"

            def _assemble() -> Tuple[TerrainSampler, float]:
                mosaic = np.zeros((ny * 256, nx * 256), dtype=np.float64)
                for tx, ty, raw, _ in results:
                    ix = tx - tx0
                    iy = ty - ty0
                    mosaic[iy * 256 : (iy + 1) * 256, ix * 256 : (ix + 1) * 256] = decode_terrarium_png(raw)
                return _resample_and_smooth_dem(
                    mosaic, tx0, ty0, zoom, south, west, north, east, width_m, height_m, terrain_cell_m
                )

            if progress_cb:
                progress_cb(0.7, f"Resampling DEM (z{zoom}) with bicubic interpolation...")

            sampler, origin_alt_m = await asyncio.to_thread(_assemble)
            meta = {
                "cols": sampler.cols,
                "rows": sampler.rows,
                "cell_m": [round(sampler.dx, 4), round(sampler.dy, 4)],
                "min_z": round(sampler.min_z, 3),
                "max_z": round(sampler.max_z, 3),
                "source": f"aws_terrarium z{zoom} + bicubic",
            }
            if progress_cb:
                progress_cb(1.0, f"Terrain ready ({sampler.cols}x{sampler.rows}, z{zoom})")
            return sampler, origin_alt_m, meta, source_status

    raise RuntimeError(f"Failed to fetch AWS Terrarium elevation tiles across zooms {zoom_candidates}: {last_error}")
