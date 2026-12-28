"""Local ENU geometry for the mission supervisor, with no third-party dependencies."""

from dataclasses import dataclass
from math import isfinite

Vec3 = tuple[float, float, float]


def finite_number(value: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def vec3(values) -> Vec3:
    if not isinstance(values, (list, tuple)) or len(values) != 3 or not all(map(finite_number, values)):
        raise ValueError("Expected three finite ENU coordinates")
    return float(values[0]), float(values[1]), float(values[2])


@dataclass(frozen=True)
class Box:
    lower: Vec3
    upper: Vec3

    def __post_init__(self) -> None:
        object.__setattr__(self, "lower", vec3(self.lower))
        object.__setattr__(self, "upper", vec3(self.upper))
        if any(a >= b for a, b in zip(self.lower, self.upper)):
            raise ValueError("Box upper coordinates must exceed lower coordinates")

    def padded(self, distance: float) -> "Box | None":
        lo = tuple(value - distance for value in self.lower)
        hi = tuple(value + distance for value in self.upper)
        if any(a >= b for a, b in zip(lo, hi)):
            return None
        return Box(lo, hi)

    def interval(self, start: Vec3, end: Vec3) -> tuple[float, float] | None:
        """The closed interval of a segment inside this box, if any."""
        enter, leave = 0.0, 1.0
        for a, b, lo, hi in zip(start, end, self.lower, self.upper):
            delta = b - a
            if abs(delta) < 1e-10:
                if a < lo or a > hi:
                    return None
                continue
            near, far = (lo - a) / delta, (hi - a) / delta
            enter = max(enter, min(near, far))
            leave = min(leave, max(near, far))
            if enter > leave:
                return None
        return enter, leave


class ClearanceMap:
    def __init__(self, geofence: Box, verified: tuple[Box, ...], obstacles: tuple[Box, ...], margin: float):
        self.geofence = geofence.padded(-margin)
        self.free = tuple(inner for box in verified if (inner := box.padded(-margin)) is not None)
        self.occupied = tuple(box.padded(margin) for box in obstacles)
        self.raw_obstacles = obstacles

    def clear(self, start: Vec3, end: Vec3) -> bool:
        if any(box.interval(start, end) is not None for box in self.occupied):
            return False
        return self._verified(start, end)

    def _verified(self, start: Vec3, end: Vec3) -> bool:
        if self.geofence is None or self.geofence.interval(start, end) != (0.0, 1.0):
            return False
        covered = 0.0
        intervals = sorted(span for box in self.free if (span := box.interval(start, end)) is not None)
        for begin, finish in intervals:
            if begin > covered:
                break
            covered = max(covered, finish)
            if covered >= 1.0:
                return True
        return False

    def retreat(self, point: Vec3, gap: float) -> Vec3 | None:
        """Move outward from a clearance buffer when a map update encloses the current pose."""
        overlapping = [box for box in self.occupied if box.interval(point, point) is not None]
        if not overlapping or any(box.interval(point, point) is not None for box in self.raw_obstacles):
            return None

        def closest_faces(box: Box):
            faces = [(point[i] - box.lower[i], i, box.lower[i] - gap) for i in range(3)]
            faces += [(box.upper[i] - point[i], i, box.upper[i] + gap) for i in range(3)]
            nearest = min(depth for depth, _, _ in faces)
            return [(i, coordinate) for depth, i, coordinate in faces if depth <= nearest + 1e-6]

        faces = [closest_faces(box) for box in overlapping]
        for i, coordinate in faces[0]:
            end = tuple(coordinate if j == i else p for j, p in enumerate(point))
            if any(not any(j == i and (value - point[i]) * (coordinate - point[i]) > 0 and
                           abs(coordinate - point[i]) >= abs(value - point[i]) for j, value in face_set)
                   for face_set in faces):
                continue
            if any(box.interval(point, end) is not None for box in self.occupied if box not in overlapping):
                continue
            if self._verified(point, end) and all(box.interval(point, end) is None for box in self.raw_obstacles):
                return end
        return None
