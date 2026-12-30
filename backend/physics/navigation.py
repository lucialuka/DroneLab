"""Plan a collision-checked path between two user-authored mission points."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable

import numpy as np

Point = np.ndarray
Project = Callable[[float, float, float], Point]
EdgeTest = Callable[[Point, Point], bool]


def plan_leg(
    start: Point, finish: Point, half_extent: tuple[float, float],
    project: Project, edge_is_clear: EdgeTest, resolution: float,
) -> list[Point] | None:
    """Try the direct leg, then search terrain-following nodes and validate every shortcut."""
    if edge_is_clear(start, finish):
        return [finish]

    horizontal = finish[:2] - start[:2]
    length = math.hypot(*horizontal)
    if length < 1e-6:
        return None
    bounds = np.asarray(half_extent)
    # Search a finer corridor first, then allow detours across the full scene.
    padding = max(8.0, min(60.0, length * 0.35))
    corridor_low = np.maximum(-bounds, np.minimum(start[:2], finish[:2]) - padding)
    corridor_high = np.minimum(bounds, np.maximum(start[:2], finish[:2]) + padding)
    for low, high, max_cells in ((corridor_low, corridor_high, 100), (-bounds, bounds, 128)):
        spacing = max(resolution, float(np.max(high - low)) / max_cells)
        path = _search_grid(start, finish, low, high, spacing, project, edge_is_clear)
        if path:
            return path
    return None


def _search_grid(
    start: Point, finish: Point, low: Point, high: Point, spacing: float,
    project: Project, edge_is_clear: EdgeTest,
) -> list[Point] | None:
    origin = (-1, -1)
    nodes: dict[tuple[int, int], Point] = {origin: start}
    distances = {origin: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    visited: set[tuple[int, int]] = set()
    edges: dict[tuple[tuple[int, int], tuple[int, int]], bool] = {}
    queue = [(0.0, origin)]
    end_xy = finish[:2] - start[:2]
    denominator = float(end_xy @ end_xy)
    max_indices = np.floor((high - low) / spacing).astype(int)
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    start_indices = np.rint((start[:2] - low) / spacing).astype(int)

    while queue and len(visited) < 16000:
        _, cell = heapq.heappop(queue)
        if cell in visited:
            continue
        visited.add(cell)
        point = nodes[cell]
        if math.dist(point[:2], finish[:2]) <= 2 * spacing and edge_is_clear(point, finish):
            path = [finish]
            while cell != origin:
                path.append(nodes[cell])
                cell = parent[cell]
            path.reverse()
            return _simplify(start, path, edge_is_clear)

        ix, iy = start_indices if cell == origin else cell
        offsets = ((0, 0), *neighbors) if cell == origin else neighbors
        for ox, oy in offsets:
            next_cell = (ix + ox, iy + oy)
            nx, ny = next_cell
            if next_cell in visited or not (0 <= nx <= max_indices[0] and 0 <= ny <= max_indices[1]):
                continue
            if next_cell not in nodes:
                xy = low + spacing * np.array(next_cell)
                fraction = float(np.clip((xy - start[:2]) @ end_xy / denominator, 0, 1))
                z = start[2] + fraction * (finish[2] - start[2])
                nodes[next_cell] = project(float(xy[0]), float(xy[1]), float(z))
            candidate = nodes[next_cell]
            cost = distances[cell] + math.dist(point, candidate)
            if cost >= distances.get(next_cell, math.inf):
                continue
            edge = tuple(sorted((cell, next_cell)))
            if edge not in edges:
                edges[edge] = edge_is_clear(point, candidate)
            if edges[edge]:
                distances[next_cell] = cost
                parent[next_cell] = cell
                heapq.heappush(queue, (cost + math.dist(candidate, finish), next_cell))
    return None


def _simplify(start: Point, path: list[Point], edge_is_clear: EdgeTest) -> list[Point]:
    result: list[Point] = []
    cursor = 0
    while cursor < len(path):
        # Limit look-ahead so simplifying long paths remains bounded.
        end = min(len(path) - 1, cursor + 24)
        while end > cursor and not edge_is_clear(start, path[end]):
            end -= 1
        start = path[end]
        result.append(start)
        cursor = end + 1
    return result
