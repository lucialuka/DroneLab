"""WGS84 <-> local ENU projection (ECEF-based), Web-Mercator tile math, and bbox helpers."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

# WGS84 ellipsoid constants
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_E2 = 2.0 * WGS84_F - WGS84_F * WGS84_F
WGS84_EP2 = (WGS84_A * WGS84_A - WGS84_B * WGS84_B) / (WGS84_B * WGS84_B)

MAX_MERCATOR_LAT = 85.0511287798066
MAX_AREA_KM2 = 25.0


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> Tuple[float, float, float]:
    """Convert WGS84 geodetic (lat, lon in degrees, alt in meters) to ECEF (X, Y, Z in meters)."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lon = math.sin(lon)
    cos_lon = math.cos(lon)

    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (N + alt_m) * cos_lat * cos_lon
    y = (N + alt_m) * cos_lat * sin_lon
    z = (N * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return x, y, z


def ecef_to_geodetic(x: float, y: float, z: float) -> Tuple[float, float, float]:
    """Convert ECEF (X, Y, Z in meters) to WGS84 geodetic (lat_deg, lon_deg, alt_m) via Bowring + refinement."""
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    if p < 1e-12:
        lat = math.copysign(math.pi * 0.5, z)
        alt = abs(z) - WGS84_B
        return math.degrees(lat), math.degrees(lon), alt

    # Bowring's initial estimate
    theta = math.atan2(z * WGS84_A, p * WGS84_B)
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)
    lat = math.atan2(
        z + WGS84_EP2 * WGS84_B * sin_t * sin_t * sin_t,
        p - WGS84_E2 * WGS84_A * cos_t * cos_t * cos_t,
    )

    # 3 Newton-like iterations for sub-millimetre accuracy
    for _ in range(3):
        sin_lat = math.sin(lat)
        N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        lat = math.atan2(z + WGS84_E2 * N * sin_lat, p)

    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    if abs(cos_lat) > 1e-6:
        alt = p / cos_lat - N
    else:
        alt = z / sin_lat - N * (1.0 - WGS84_E2)
    return math.degrees(lat), math.degrees(lon), alt


class LocalENU:
    """Exact WGS84 <-> Local Tangent Plane (East, North, Up) converter via ECEF.

    +x = East (m), +y = North (m), +z = Up (m relative to origin.alt_m).
    Accuracy is sub-millimetre across >10 km domains.
    """

    def __init__(self, lat0: float, lon0: float, alt0: float = 0.0) -> None:
        self.lat0 = float(lat0)
        self.lon0 = float(lon0)
        self.alt0 = float(alt0)

        self._x0, self._y0, self._z0 = geodetic_to_ecef(self.lat0, self.lon0, self.alt0)

        lat_r = math.radians(self.lat0)
        lon_r = math.radians(self.lon0)
        self._sin_lat = math.sin(lat_r)
        self._cos_lat = math.cos(lat_r)
        self._sin_lon = math.sin(lon_r)
        self._cos_lon = math.cos(lon_r)

        # Rotation matrix ECEF -> ENU (rows are E, N, U unit vectors in ECEF)
        self._R = np.array(
            [
                [-self._sin_lon, self._cos_lon, 0.0],
                [-self._sin_lat * self._cos_lon, -self._sin_lat * self._sin_lon, self._cos_lat],
                [self._cos_lat * self._cos_lon, self._cos_lat * self._sin_lon, self._sin_lat],
            ],
            dtype=np.float64,
        )

    def geodetic_to_enu(self, lat_deg: float, lon_deg: float, alt_m: float | None = None) -> Tuple[float, float, float]:
        """Convert WGS84 (lat, lon, alt) to local ENU (east, north, up) in metres."""
        alt = self.alt0 if alt_m is None else float(alt_m)
        x, y, z = geodetic_to_ecef(lat_deg, lon_deg, alt)
        dx = x - self._x0
        dy = y - self._y0
        dz = z - self._z0
        e = -self._sin_lon * dx + self._cos_lon * dy
        n = (
            -self._sin_lat * self._cos_lon * dx
            - self._sin_lat * self._sin_lon * dy
            + self._cos_lat * dz
        )
        u = (
            self._cos_lat * self._cos_lon * dx
            + self._cos_lat * self._sin_lon * dy
            + self._sin_lat * dz
        )
        return e, n, u

    def latlon_to_xy(self, lat_deg: float, lon_deg: float) -> Tuple[float, float]:
        """Convert WGS84 (lat, lon) at origin altitude to local (east, north) metres."""
        e, n, _ = self.geodetic_to_enu(lat_deg, lon_deg, self.alt0)
        return e, n

    def latlon_to_xy_array(self, lats: np.ndarray, lons: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized WGS84 (lats, lons) -> local (east, north) in metres."""
        lat_r = np.radians(np.asarray(lats, dtype=np.float64))
        lon_r = np.radians(np.asarray(lons, dtype=np.float64))
        sin_lat = np.sin(lat_r)
        cos_lat = np.cos(lat_r)
        sin_lon = np.sin(lon_r)
        cos_lon = np.cos(lon_r)

        N = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        x = (N + self.alt0) * cos_lat * cos_lon - self._x0
        y = (N + self.alt0) * cos_lat * sin_lon - self._y0
        z = (N * (1.0 - WGS84_E2) + self.alt0) * sin_lat - self._z0

        e = -self._sin_lon * x + self._cos_lon * y
        n = (
            -self._sin_lat * self._cos_lon * x
            - self._sin_lat * self._sin_lon * y
            + self._cos_lat * z
        )
        return e, n

    def enu_to_geodetic(self, east_m: float, north_m: float, up_m: float = 0.0) -> Tuple[float, float, float]:
        """Convert local ENU (east, north, up) in metres back to WGS84 (lat_deg, lon_deg, alt_m)."""
        # Inverse rotation is R^T
        dx = (
            -self._sin_lon * east_m
            - self._sin_lat * self._cos_lon * north_m
            + self._cos_lat * self._cos_lon * up_m
        )
        dy = (
            self._cos_lon * east_m
            - self._sin_lat * self._sin_lon * north_m
            + self._cos_lat * self._sin_lon * up_m
        )
        dz = self._cos_lat * north_m + self._sin_lat * up_m
        return ecef_to_geodetic(self._x0 + dx, self._y0 + dy, self._z0 + dz)


# --- Web-Mercator tile math ---


def clamp_lat(lat: float) -> float:
    return max(-MAX_MERCATOR_LAT, min(MAX_MERCATOR_LAT, float(lat)))


def latlon_to_tile_float(lat: float, lon: float, zoom: int) -> Tuple[float, float]:
    """Return fractional Web-Mercator tile coordinates (tx, ty) at zoom."""
    lat_r = math.radians(clamp_lat(lat))
    n = 2.0 ** zoom
    tx = (float(lon) + 180.0) / 360.0 * n
    ty = (1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n
    return tx, ty


def latlon_to_tile(lat: float, lon: float, zoom: int) -> Tuple[int, int]:
    """Return integer Web-Mercator tile indices (tx, ty) clamped to [0, 2^z - 1]."""
    fx, fy = latlon_to_tile_float(lat, lon, zoom)
    limit = (1 << zoom) - 1
    return max(0, min(limit, int(math.floor(fx)))), max(0, min(limit, int(math.floor(fy))))


def tile_to_latlon(z: int, x: float, y: float) -> Tuple[float, float]:
    """Return (lat, lon) of fractional Web-Mercator tile coordinate (x, y) at zoom z."""
    n = 2.0 ** z
    lon = (float(x) / n) * 360.0 - 180.0
    lat_r = math.atan(math.sinh(math.pi * (1.0 - 2.0 * float(y) / n)))
    return math.degrees(lat_r), lon


def tile_to_bbox(z: int, x: int, y: int) -> Tuple[float, float, float, float]:
    """Return (south, west, north, east) of tile (z, x, y)."""
    north, west = tile_to_latlon(z, x, y)
    south, east = tile_to_latlon(z, x + 1, y + 1)
    return south, west, north, east


def tile_bounds_for_bbox(
    south: float, west: float, north: float, east: float, zoom: int
) -> Tuple[int, int, int, int]:
    """Return inclusive tile index bounds (tx_min, ty_min, tx_max, ty_max) covering bbox."""
    tx0, ty0 = latlon_to_tile(north, west, zoom)
    # Subtract tiny epsilon from east/south so exact tile borders don't pull an extra row/col
    eps = 1e-9
    tx1, ty1 = latlon_to_tile(south + eps, east - eps, zoom)
    return min(tx0, tx1), min(ty0, ty1), max(tx0, tx1), max(ty0, ty1)


def meters_per_pixel(lat_deg: float, zoom: int, tile_size: int = 256) -> float:
    """Ground resolution in metres per pixel at latitude and Web-Mercator zoom."""
    return (2.0 * math.pi * WGS84_A * math.cos(math.radians(lat_deg))) / (tile_size * (2.0 ** zoom))


# --- BBox helpers ---


def bbox_center(south: float, west: float, north: float, east: float) -> Tuple[float, float]:
    return 0.5 * (south + north), 0.5 * (west + east)


def bbox_size_m(south: float, west: float, north: float, east: float) -> Tuple[float, float]:
    """Return (width_east_west_m, height_north_south_m) using WGS84 ENU at bbox centre."""
    clat, clon = bbox_center(south, west, north, east)
    enu = LocalENU(clat, clon, 0.0)
    e_west, _ = enu.latlon_to_xy(clat, west)
    e_east, _ = enu.latlon_to_xy(clat, east)
    _, n_south = enu.latlon_to_xy(south, clon)
    _, n_north = enu.latlon_to_xy(north, clon)
    return abs(e_east - e_west), abs(n_north - n_south)


def bbox_area_km2(south: float, west: float, north: float, east: float) -> float:
    """Compute geodesic surface area of lat/lon bbox in square kilometres."""
    w_m, h_m = bbox_size_m(south, west, north, east)
    return (w_m * h_m) / 1e6


def validate_bbox(
    south: float,
    west: float,
    north: float,
    east: float,
    max_area_km2: float = MAX_AREA_KM2,
) -> float:
    """Validate bbox coordinates and area limit. Returns area_km2 or raises ValueError."""
    if not (-90.0 <= south < north <= 90.0):
        raise ValueError(f"Invalid latitude range: south={south}, north={north} (require -90 <= south < north <= 90).")
    if not (-180.0 <= west < east <= 180.0):
        raise ValueError(f"Invalid longitude range: west={west}, east={east} (require -180 <= west < east <= 180).")
    area = bbox_area_km2(south, west, north, east)
    if area <= 0.0:
        raise ValueError("Bounding box has zero area.")
    if area > max_area_km2:
        raise ValueError(
            f"Selected area is {area:.2f} km^2, which exceeds the maximum allowed area of {max_area_km2:.1f} km^2. "
            f"Please select a smaller region."
        )
    return area
