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
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, median_filter, rank_filter, zoom as nd_zoom

from backend.gis.realworld.bathymetry import (
    GMRT_SOURCE, SURVEY_LABELS, bundled_survey, fetch_gmrt_grid, sample_gmrt_grid,
)
from backend.gis.realworld.geo import (
    bbox_center,
    bbox_size_m,
    latlon_to_tile_float,
    meters_per_pixel,
    tile_bounds_for_bbox,
)
from backend.gis.realworld.tiles import TileFetchError, fetch_tile

MAX_TERRAIN_DIM = 1025
MIN_TERRAIN_DIM = 17
MAX_TERRAIN_TILES_PER_ZOOM = 64
BATHY_ZOOMS: Tuple[int, ...] = (10, 9, 8)
MAX_BATHY_TILES_PER_ZOOM = 16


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


def _grid_dims(width_m: float, height_m: float, terrain_cell_m: float) -> Tuple[int, int]:
    """Compute target (rows, cols) grid dimensions clamped to [MIN_TERRAIN_DIM, MAX_TERRAIN_DIM]."""
    cell = max(0.5, float(terrain_cell_m))
    cols = int(round(width_m / cell)) + 1
    rows = int(round(height_m / cell)) + 1
    cols = max(MIN_TERRAIN_DIM, min(MAX_TERRAIN_DIM, cols))
    rows = max(MIN_TERRAIN_DIM, min(MAX_TERRAIN_DIM, rows))
    return rows, cols


def _repair_elevation_outliers(mosaic: np.ndarray, pixel_m: float) -> np.ndarray:
    """Replace sharp, locally unsupported DEM peaks and pits before resampling."""
    repaired = mosaic
    # A wider window catches small groups of bad samples. Its higher cutoff and
    # neighbor agreement protect well-supported features such as cliff edges.
    for size, tolerated_neighbors, jump_m in (
        (3, 1, max(25.0, 4.0 * pixel_m)),
        (5, 5, max(65.0, 8.0 * pixel_m)),
    ):
        neighbors = np.ones((size, size), dtype=bool)
        neighbors[size // 2, size // 2] = False
        lower = rank_filter(repaired, tolerated_neighbors, footprint=neighbors, mode="mirror")
        upper = rank_filter(repaired, -tolerated_neighbors - 1, footprint=neighbors, mode="mirror")
        outliers = (repaired < lower - jump_m) | (repaired > upper + jump_m)
        if np.any(outliers):
            median = median_filter(repaired, size=size, mode="mirror")
            repaired = np.where(outliers, median, repaired)
    return repaired


def _sample_mosaic_to_bbox(
    mosaic: np.ndarray,
    tx0: int,
    ty0: int,
    zoom: int,
    south: float,
    west: float,
    north: float,
    east: float,
    rows: int,
    cols: int,
) -> np.ndarray:
    """Sample a repaired north-up mosaic on the exact south-up bbox grid."""
    mosaic = _repair_elevation_outliers(mosaic, meters_per_pixel((south + north) * 0.5, zoom))
    fx0, _ = latlon_to_tile_float(north, west, zoom)
    fx1, _ = latlon_to_tile_float(south, east, zoom)

    px0 = (fx0 - tx0) * 256.0
    px1 = (fx1 - tx0) * 256.0

    # The physics grid has equally spaced south-to-north rows in the local
    # frame. Project each corresponding latitude into the source tile space.
    latitudes = np.deg2rad(np.clip(np.linspace(south, north, rows), -85.05112878, 85.05112878))
    y_tiles = 0.5 * (1.0 - np.arcsinh(np.tan(latitudes)) / np.pi) * (2 ** zoom)
    y_coords = (y_tiles - ty0) * 256.0
    x_coords = np.linspace(px0, px1, cols, dtype=np.float64)
    y_coords = np.clip(y_coords, 0.0, mosaic.shape[0] - 1.0)
    x_coords = np.clip(x_coords, 0.0, mosaic.shape[1] - 1.0)
    yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")

    resampled = map_coordinates(mosaic, [yy, xx], order=3, mode="nearest")
    # Bound the cubic result by the source pixels around each point. This keeps
    # the interpolation from adding peaks or pits around real steep features.
    y0 = np.floor(y_coords).astype(np.intp)
    x0 = np.floor(x_coords).astype(np.intp)
    y1 = np.minimum(y0 + 1, mosaic.shape[0] - 1)
    x1 = np.minimum(x0 + 1, mosaic.shape[1] - 1)
    lower = mosaic[np.ix_(y0, x0)]
    upper = lower.copy()
    for sample_rows, sample_cols in ((y0, x1), (y1, x0), (y1, x1)):
        corner = mosaic[np.ix_(sample_rows, sample_cols)]
        np.minimum(lower, corner, out=lower)
        np.maximum(upper, corner, out=upper)
    return np.clip(resampled, lower, upper, out=resampled)


async def _fetch_bathymetry_mosaic(
    client: httpx.AsyncClient,
    south: float,
    west: float,
    north: float,
    east: float,
    rows: int,
    cols: int,
) -> Optional[np.ndarray]:
    """Fetch global AWS Terrarium bathymetry tiles (z10, fallback z9, z8) and bicubic-resample to (rows, cols).

    AWS Terrarium z11-z15 zeroes open-ocean pixels to 0.0 m, whereas z10/z9/z8 retain continuous global bathymetry.
    Returns None gracefully if bathymetry tiles cannot be fetched or decoded.
    """
    for zoom in BATHY_ZOOMS:
        tx0, ty0, tx1, ty1 = tile_bounds_for_bbox(south, west, north, east, zoom)
        nx = tx1 - tx0 + 1
        ny = ty1 - ty0 + 1
        if nx * ny > MAX_BATHY_TILES_PER_ZOOM:
            continue

        coords = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]

        async def _get_one(tx: int, ty: int) -> Tuple[int, int, bytes]:
            raw, _, _ = await fetch_tile("terrain", zoom, tx, ty, client=client)
            return tx, ty, raw

        try:
            results = await asyncio.gather(*(_get_one(tx, ty) for tx, ty in coords))
        except (TileFetchError, httpx.HTTPError, OSError, RuntimeError):
            continue

        def _assemble_bathy() -> np.ndarray:
            mosaic = np.zeros((ny * 256, nx * 256), dtype=np.float64)
            for tx, ty, raw in results:
                ix = tx - tx0
                iy = ty - ty0
                mosaic[iy * 256 : (iy + 1) * 256, ix * 256 : (ix + 1) * 256] = decode_terrarium_png(raw)
            resampled = _sample_mosaic_to_bbox(mosaic, tx0, ty0, zoom, south, west, north, east, rows, cols)
            lo = float(np.min(mosaic))
            hi = float(np.max(mosaic))
            return np.clip(resampled, lo, hi)

        try:
            return await asyncio.to_thread(_assemble_bathy)
        except Exception:
            continue

    return None


def _center_height_bilinear(arr: np.ndarray) -> float:
    """Bilinearly sample the exact geometric center (local ENU 0,0) of a (rows, cols) grid."""
    rows, cols = arr.shape
    v = 0.5 * float(rows - 1)
    u = 0.5 * float(cols - 1)
    r0 = int(math.floor(v))
    c0 = int(math.floor(u))
    r1 = min(rows - 1, r0 + 1)
    c1 = min(cols - 1, c0 + 1)
    fr = v - r0
    fc = u - c0
    h00 = float(arr[r0, c0])
    h01 = float(arr[r0, c1])
    h10 = float(arr[r1, c0])
    h11 = float(arr[r1, c1])
    return (h00 * (1.0 - fc) + h01 * fc) * (1.0 - fr) + (h10 * (1.0 - fc) + h11 * fc) * fr


def fuse_topobathymetry(
    land_abs: np.ndarray,
    bathy_abs: Optional[np.ndarray],
    center_lat: float = 0.0,
    center_lon: float = 0.0,
    *,
    cell_m: Optional[Tuple[float, float]] = None,
    regional_grid: Optional[Tuple[np.ndarray, list[float]]] = None,
    regional_source: str = GMRT_SOURCE,
    regional_vertical_datum: str | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fuse high-resolution land DEM with z10/z9/z8 global bathymetry using a ~2-cell shoreline feather.

    Returns (fused_abs_elevations_m, bathymetry_metadata_dict).
    """
    land = np.asarray(land_abs, dtype=np.float64)
    if land.ndim != 2 or land.shape[0] < 2 or land.shape[1] < 2:
        raise ValueError(f"land_abs must be 2D with shape >= (2, 2), got {land.shape}")

    has_bathy = bathy_abs is not None
    if has_bathy:
        bathy = np.asarray(bathy_abs, dtype=np.float64)
        if bathy.shape != land.shape:
            zf = (land.shape[0] / float(bathy.shape[0]), land.shape[1] / float(bathy.shape[1]))
            bathy = nd_zoom(bathy, zf, order=3, mode="nearest")
            bathy = bathy[: land.shape[0], : land.shape[1]]

        bathy_marine = (land <= 0.15) & (bathy < -0.25)
        land_marine = land < -0.25
        marine_mask = bathy_marine | land_marine

        deep_target = np.where(
            bathy_marine & land_marine,
            np.minimum(land, bathy),
            np.where(bathy_marine, bathy, land),
        )

        if np.any(marine_mask):
            if np.all(marine_mask):
                weight = np.ones_like(land, dtype=np.float64)
            else:
                # ~2-cell distance feather inside the marine side of the shoreline
                dist_cells = distance_transform_edt(marine_mask)
                t = np.clip((dist_cells - 0.5) / 2.0, 0.0, 1.0)
                weight = t * t * (3.0 - 2.0 * t)
            fused = np.where(marine_mask, land * (1.0 - weight) + deep_target * weight, land)
        else:
            fused = land.copy()
        source = "aws_terrarium_global_bathy"
    else:
        fused = land.copy()
        source = "aws_terrarium_topo_only"

    regional_cells = np.zeros_like(fused, dtype=bool)
    regional_resolution = None
    if regional_grid is not None:
        surveyed, regional_resolution = regional_grid
        if surveyed.shape != fused.shape:
            raise ValueError("Regional seafloor and terrain grids must be aligned")
        regional_cells = np.isfinite(surveyed) & (surveyed < -0.25) & (land <= 0.15)
        if np.any(regional_cells):
            if np.all(regional_cells):
                fused = surveyed.copy()
            else:
                # Blend survey boundaries in metres so changing the output grid
                # density does not sharpen the seam against a coarser provider.
                cell_x, cell_y = cell_m or (2.0, 2.0)
                blend_m = max(2 * max(cell_x, cell_y), min(120.0, 2 * max(regional_resolution)))
                distance_m = distance_transform_edt(regional_cells, sampling=(cell_y, cell_x))
                weight = np.clip(distance_m / blend_m, 0.0, 1.0)
                weight = weight * weight * (3.0 - 2.0 * weight)
                weight = np.where(fused < -0.25, weight, 1.0)
                fused[regional_cells] += weight[regional_cells] * (surveyed[regional_cells] - fused[regional_cells])
    origin_alt_m = _center_height_bilinear(fused)
    sea_level_z = round(-origin_alt_m, 3)

    ocean_mask = fused < -0.25
    ocean_count = int(np.count_nonzero(ocean_mask))
    ocean_fraction = float(ocean_count) / float(fused.size)
    has_marine = bool(ocean_fraction > 0.005 or ocean_count >= 4)

    if has_marine and not has_bathy:
        source = "aws_terrarium_highres_bathy"
    if np.any(regional_cells):
        fallback_source = source
        source = regional_source

    if ocean_fraction >= 0.85:
        domain = "marine"
    elif has_marine:
        domain = "coastal"
    else:
        domain = "land"

    dx = max(0.25, float(cell_m[0])) if cell_m is not None else 2.0
    dy = max(0.25, float(cell_m[1])) if cell_m is not None else 2.0

    if ocean_count > 0:
        depths = -fused[ocean_mask]
        min_depth_m = float(np.min(depths))
        max_depth_m = float(np.max(depths))
        mean_depth_m = float(np.mean(depths))
        gy, gx = np.gradient(fused, dy, dx)
        slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
        seabed_slope_max_deg = float(np.max(slope_deg[ocean_mask]))
    else:
        min_depth_m = 0.0
        max_depth_m = 0.0
        mean_depth_m = 0.0
        seabed_slope_max_deg = 0.0

    # Latitude + exponential depth thermocline model (toward 2.5 C at > 1000 m)
    surface_temp = max(0.0, 28.0 - 0.55 * abs(float(center_lat)))
    if has_marine:
        water_temp_c = 2.5 + (surface_temp - 2.5) * math.exp(-mean_depth_m / 350.0)
        salinity_psu = 35.0 if domain == "marine" else 33.5
        lat_r = math.radians(float(center_lat))
        lon_r = math.radians(float(center_lon))
        base_u = -0.25 * math.cos(2.0 * lat_r)
        base_v = 0.08 * math.sin(2.0 * lon_r) * math.cos(lat_r)
        depth_scale = max(0.25, math.exp(-mean_depth_m / 2500.0))
        current_mps = [round(base_u * depth_scale, 3), round(base_v * depth_scale, 3), 0.0]
    else:
        water_temp_c = surface_temp
        salinity_psu = 0.0
        current_mps = [0.0, 0.0, 0.0]

    meta: Dict[str, Any] = {
        "has_marine": has_marine,
        "sea_level_z": sea_level_z,
        "min_depth_m": round(min_depth_m, 3),
        "max_depth_m": round(max_depth_m, 3),
        "mean_depth_m": round(mean_depth_m, 3),
        "ocean_fraction": round(ocean_fraction, 4),
        "domain": domain,
        "source": source,
        "seabed_slope_max_deg": round(seabed_slope_max_deg, 2),
        "water_temp_c": round(water_temp_c, 2),
        "salinity_psu": salinity_psu,
        "current_mps": current_mps,
        "water_conditions_source": "modeled",
    }
    if source == regional_source:
        meta.update(
            regional_cell_m=regional_resolution,
            regional_coverage=round(float(np.count_nonzero(regional_cells)) / max(1, ocean_count), 4),
            regional_source_label=SURVEY_LABELS.get(regional_source, regional_source),
            vertical_datum=regional_vertical_datum,
            fallback_source=fallback_source if np.any(ocean_mask & ~regional_cells) else None,
        )
    return fused, meta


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
    rows, cols = _grid_dims(width_m, height_m, terrain_cell_m)
    resampled = _sample_mosaic_to_bbox(mosaic, tx0, ty0, zoom, south, west, north, east, rows, cols)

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
    prefer_marine: bool = False,
) -> Tuple[TerrainSampler, float, Dict[str, Any], str]:
    """Fetch AWS Terrarium tiles + global z10 bathymetry, fuse topobathymetry, and return TerrainSampler.

    Raises RuntimeError if no high-res zoom level can be fetched (NO synthetic fallback).
    Bathymetry fetch failure degrades gracefully to land-only elevation.
    Returns (sampler, origin_alt_m, terrain_meta_dict, source_status).
    """
    width_m, height_m = bbox_size_m(south, west, north, east)
    clat, clon = bbox_center(south, west, north, east)
    rows, cols = _grid_dims(width_m, height_m, terrain_cell_m)
    dx = width_m / float(cols - 1)
    dy = height_m / float(rows - 1)
    zoom_candidates = _select_terrain_zooms(south, west, north, east)
    last_error: Optional[str] = None

    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        regional_grid = None
        local_survey = bundled_survey(south, west, north, east) if prefer_marine else None
        regional_source = local_survey.source if local_survey else GMRT_SOURCE
        vertical_datum = local_survey.vertical_datum if local_survey else None
        if prefer_marine:
            if progress_cb:
                progress_cb(0.05, f"Checking {SURVEY_LABELS[regional_source]} coverage...")
            bbox = (south, west, north, east)
            if local_survey:
                regional_grid = await asyncio.to_thread(
                    lambda: sample_gmrt_grid(Path(__file__).with_name(local_survey.filename).read_bytes(), bbox, (rows, cols))
                )
                survey = regional_grid[0]
                if np.all(np.isfinite(survey) & (survey < -0.25)):
                    # Only a complete wet survey can replace the land/sea fusion.
                    fused, bathy = fuse_topobathymetry(
                        survey, None, center_lat=clat, center_lon=clon,
                        cell_m=(dx, dy), regional_grid=regional_grid,
                        regional_source=regional_source, regional_vertical_datum=vertical_datum,
                    )
                    origin = _center_height_bilinear(fused)
                    sampler = TerrainSampler(fused - origin, (width_m, height_m))
                    bathy["regional_status"] = "used"
                    return sampler, origin, {
                        "cols": cols, "rows": rows, "cell_m": [round(dx, 4), round(dy, 4)],
                        "min_z": round(sampler.min_z, 3), "max_z": round(sampler.max_z, 3),
                        "source": SURVEY_LABELS[regional_source], "sample_grid": "linear_latitude",
                        "bathymetry": bathy,
                    }, "cache"
            else:
                regional_grid = await fetch_gmrt_grid(client, bbox, (rows, cols))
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

            bathy_abs = await _fetch_bathymetry_mosaic(client, south, west, north, east, rows, cols)

            all_cached = all(r[3] for r in results)
            source_status = "cache" if all_cached else "live"

            def _assemble() -> Tuple[TerrainSampler, float, Dict[str, Any]]:
                mosaic = np.zeros((ny * 256, nx * 256), dtype=np.float64)
                for tx, ty, raw, _ in results:
                    ix = tx - tx0
                    iy = ty - ty0
                    mosaic[iy * 256 : (iy + 1) * 256, ix * 256 : (ix + 1) * 256] = decode_terrarium_png(raw)
                resampled = _sample_mosaic_to_bbox(mosaic, tx0, ty0, zoom, south, west, north, east, rows, cols)
                fused_abs, bathy_meta = fuse_topobathymetry(
                    resampled,
                    bathy_abs,
                    center_lat=clat,
                    center_lon=clon,
                    cell_m=(dx, dy),
                    regional_grid=regional_grid,
                    regional_source=regional_source, regional_vertical_datum=vertical_datum,
                )
                origin_alt = _center_height_bilinear(fused_abs)
                bathy_meta["sea_level_z"] = round(-origin_alt, 3)
                # Subtract origin_alt in float64 before float32 cast to keep sub-mm local ENU precision at trench depths
                rel_heights = (fused_abs - origin_alt).astype(np.float32)
                sampler = TerrainSampler(rel_heights, (width_m, height_m))
                return sampler, float(origin_alt), bathy_meta

            if progress_cb:
                progress_cb(0.7, f"Resampling DEM (z{zoom}) & fusing bathymetry...")

            sampler, origin_alt_m, bathy_meta = await asyncio.to_thread(_assemble)
            if prefer_marine and not bathy_meta["has_marine"]:
                raise RuntimeError("No marine bathymetry is available in this area. Select an offshore area or retry the build.")
            if prefer_marine:
                bathy_meta["regional_status"] = (
                    "used" if bathy_meta["source"] == regional_source else
                    "no_coverage" if regional_grid is not None else "unavailable"
                )
            if bathy_meta["source"] == regional_source and not local_survey:
                source_status = "live"
            src_label = (
                f"aws_terrarium z{zoom} + bathy + bicubic"
                if bathy_meta["has_marine"] and bathy_abs is not None
                else f"aws_terrarium z{zoom} + bicubic"
            )
            if bathy_meta["source"] == regional_source:
                src_label = f"{SURVEY_LABELS[regional_source]} + {src_label}"
            meta = {
                "cols": sampler.cols,
                "rows": sampler.rows,
                "cell_m": [round(sampler.dx, 4), round(sampler.dy, 4)],
                "min_z": round(sampler.min_z, 3),
                "max_z": round(sampler.max_z, 3),
                "source": src_label,
                "sample_grid": "linear_latitude",
                "bathymetry": bathy_meta,
            }
            if progress_cb:
                progress_cb(1.0, f"Terrain ready ({sampler.cols}x{sampler.rows}, z{zoom}, {bathy_meta['domain']})")
            return sampler, origin_alt_m, meta, source_status

    raise RuntimeError(f"Failed to fetch AWS Terrarium elevation tiles across zooms {zoom_candidates}: {last_error}")
