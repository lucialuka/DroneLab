"""Place synthetic survey obstacles on the surveyed or procedural seabed."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from backend.schemas.models import BuildingSpec


def seabed_obstacles(
    width: float, height: float, level: float, latitude: float, seed: int,
    floor_at: Callable[[float, float], float],
) -> list[BuildingSpec]:
    rng = np.random.default_rng(seed)
    obstacles: list[BuildingSpec] = []
    limit = int(np.clip(width * height / 36_000 + 20, 20, 100))
    # Keep some detail near the centre, even in a kilometre-wide survey.
    near = min(95.0, width * 0.42, height * 0.42)
    for index in range(limit * 2):
        if len(obstacles) >= limit:
            break
        if index < 18:
            x, y = rng.uniform(-near, near, 2)
            if math.hypot(x, y) < min(12.0, near * 0.2):
                continue
        else:
            x, y = rng.uniform(-0.43, 0.43, 2) * [width, height]
        floor = floor_at(x, y)
        water_depth = level - floor
        if water_depth < 4:
            continue
        kinds = ["rock_ledge", "rock_ledge", "debris"]
        if water_depth < 45 and abs(latitude) < 32:
            kinds.extend(["reef", "reef"])
        if water_depth < 500:
            kinds.extend(["wreck", "fishing_gear"])
        if water_depth < 1800:
            kinds.extend(["cable", "pipeline"])
        kind = str(rng.choice(kinds))
        angle = float(rng.uniform(-math.pi, math.pi))
        def add(dx: float, dy: float, length: float, beam: float, rise: float, color: str) -> None:
            east = x + math.cos(angle) * dx - math.sin(angle) * dy
            north = y + math.sin(angle) * dx + math.cos(angle) * dy
            if abs(east) + length > width / 2 or abs(north) + length > height / 2:
                return
            bed = floor_at(east, north)
            if bed + rise > level - 1.0:
                return
            obstacles.append(BuildingSpec(
                id=f"seabed_{kind}_{index}_{len(obstacles)}", kind=kind, color=color,
                position=[round(east, 3), round(north, 3), round(bed - 0.08, 3)],
                size=[length, beam, rise], rotation_y=angle,
            ))

        scale = float(rng.uniform(0.65, 1.35))
        if kind == "wreck":
            add(0, 0, 11 * scale, 3.1 * scale, 1.8, "#715143")
            add(-2, 0, 4 * scale, 2.1 * scale, 3.1, "#805d4a")
            add(3, 0, 2.8 * scale, 1.4 * scale, 2.45, "#513d36")
        elif kind in ("cable", "pipeline"):
            size = 0.18 if kind == "cable" else 0.7
            for segment in range(-2, 3):
                add(segment * 2.5, 0, 2.55, size, size, "#665d52")
        elif kind == "fishing_gear":
            add(0, 0, 2.5 * scale, 1.8 * scale, 0.45, "#526456")
        elif kind == "reef":
            for offset, tint in ((-1.2, "#a56a60"), (0, "#806e59"), (1.4, "#866778")):
                add(offset * scale, 0, 2.0, 1.3 * scale, float(rng.uniform(0.6, 2.5)), tint)
        elif kind == "rock_ledge":
            add(0, 0, 4 * scale, 2.2 * scale, 1.15 * scale, "#4e5150")
            add(0.65, 0.32, 1.9 * scale, 1.25 * scale, 1.75 * scale, "#5c5b54")
        else:
            add(0, 0, 0.7 * scale, 0.5 * scale, 0.55 * scale, "#706357")
    return obstacles
