"""Geometry for swept contacts with stationary obstacles in ENU metres."""

import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

ContactQuery = Callable[[np.ndarray], Tuple[float, np.ndarray]]
CONTACT_EPS_M = 1e-6


@dataclass(frozen=True)
class SweepHit:
    fraction: float
    normal: np.ndarray


def sweep_sphere(start: np.ndarray, end: np.ndarray, radius: float, query: ContactQuery) -> Optional[SweepHit]:
    """Advance by the nearest surface separation, a lower bound on travel to impact."""
    delta = end - start
    length = float(np.linalg.norm(delta))
    if length <= CONTACT_EPS_M:
        return None
    distance = 0.0
    for _ in range(32):
        fraction = distance / length
        signed_distance, normal = query(start + fraction * delta)
        gap = signed_distance - radius
        if gap <= CONTACT_EPS_M:
            if float(delta @ normal) < -CONTACT_EPS_M:
                return SweepHit(fraction, normal)
            return None
        distance += gap
        if distance > length:
            return None
    return None


@dataclass(frozen=True)
class OrientedBox:
    id: str
    center: np.ndarray
    half_extent: np.ndarray
    rotation: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    @classmethod
    def from_building(cls, building):
        floor = 0.05 if building.id.startswith("seabed_") else 0.5
        half = 0.5 * np.maximum(floor, building.size[:3])
        center = np.array(building.position[:3], dtype=float)
        center[2] += half[2]
        c, s = math.cos(building.rotation_y), math.sin(building.rotation_y)
        rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        extent = np.abs(rotation) @ half
        return cls(building.id, center, half, rotation, center - extent, center + extent)

    def closest(self, point: np.ndarray) -> Tuple[float, np.ndarray]:
        """Signed distance and outward unit normal, including from inside a solid box."""
        local = self.rotation.T @ (point - self.center)
        offset = local - np.clip(local, -self.half_extent, self.half_extent)
        distance = float(np.linalg.norm(offset))
        if distance > 1e-10:
            return distance, self.rotation @ (offset / distance)
        clearances = self.half_extent - np.abs(local)
        axis = int(np.argmin(clearances))
        return -float(clearances[axis]), math.copysign(1.0, local[axis]) * self.rotation[:, axis]
