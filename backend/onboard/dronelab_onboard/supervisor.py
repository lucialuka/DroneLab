"""Waypoint planning, progress monitoring and local recovery for companion computers."""

from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import product
from math import dist, inf, sqrt

from .geometry import Box, ClearanceMap, Vec3, finite_number, vec3

MAX_MAP_BOXES = 64
MAX_WAYPOINTS = 128


@dataclass(frozen=True)
class Limits:
    geofence: Box
    vehicle_radius_m: float
    map_error_m: float = 0.15
    max_speed_mps: float = 1.5
    braking_mps2: float = 1.0
    reaction_s: float = 0.20
    arrival_m: float = 0.20
    min_battery: float = 0.20
    max_sample_age_s: float = 0.35
    max_map_age_s: float = 2.0
    stall_s: float = 3.0

    def __post_init__(self) -> None:
        positive = (self.vehicle_radius_m, self.max_speed_mps, self.braking_mps2, self.arrival_m,
                    self.max_sample_age_s, self.max_map_age_s, self.stall_s)
        nonnegative = (self.map_error_m, self.reaction_s, self.min_battery)
        if (not all(finite_number(x) and x > 0 for x in positive)
                or not all(finite_number(x) and x >= 0 for x in nonnegative) or self.min_battery >= 1.0):
            raise ValueError("Mission limits must be finite and within range")


@dataclass(frozen=True)
class MapFrame:
    time_s: float
    verified_free: tuple[Box, ...]
    occupied: tuple[Box, ...] = ()

    def __post_init__(self) -> None:
        if not finite_number(self.time_s) or len(self.verified_free) + len(self.occupied) > MAX_MAP_BOXES:
            raise ValueError(f"A map needs a finite timestamp and at most {MAX_MAP_BOXES} boxes")


@dataclass(frozen=True)
class Telemetry:
    time_s: float
    position: Vec3
    velocity: Vec3
    battery: float
    healthy: bool
    contact: bool = False


@dataclass(frozen=True)
class Route:
    points: tuple[Vec3, ...]
    length_m: float


@dataclass(frozen=True)
class Decision:
    mode: str
    reason: str
    reached: int
    total: int
    waypoint: Vec3 | None = None
    speed_mps: float = 0.0
    plan_id: int | None = None
    choices: tuple[Route, ...] = ()


def _candidate_routes(start: Vec3, goal: Vec3, world: ClearanceMap, failed_targets: tuple[Vec3, ...], arrival: float) -> tuple[Route, ...]:
    """Build a small visibility graph around the nearest obstacles and search from the goal."""
    def first_leg_allowed(target: Vec3) -> bool:
        return all(dist(target, failed) > 1.5 * arrival for failed in failed_targets)

    if first_leg_allowed(goal) and world.clear(start, goal):
        return (Route((goal,), dist(start, goal)),)

    corner_gap = max(0.3, 2.0 * arrival)
    boxes = sorted(world.occupied, key=lambda b: dist(start, b.lower) + dist(b.upper, goal))[:6]
    nodes = [start, goal]
    for box in boxes:
        lo, hi = box.lower, box.upper
        side_altitude = min(hi[2], max(lo[2], 0.5 * (start[2] + goal[2])))
        xs, ys = (lo[0] - corner_gap, hi[0] + corner_gap), (lo[1] - corner_gap, hi[1] + corner_gap)
        top = hi[2] + corner_gap
        mid_x, mid_y = (min(hi[i], max(lo[i], 0.5 * (start[i] + goal[i]))) for i in (0, 1))
        corners = list(product(xs, ys, (side_altitude, top)))
        roof_edges = [(x, mid_y, top) for x in xs] + [(mid_x, y, top) for y in ys]
        for point in (*corners, *roof_edges):
            if point not in nodes and world.clear(point, point):
                nodes.append(point)
    if failed_targets:
        # A controller failure can invalidate a leg even if the map still marks it free.
        # Add short, independently checked sidesteps so replanning can try a different approach.
        offset = max(1.0, 4.0 * arrival)
        for dx, dy, dz in ((offset, 0, 0), (-offset, 0, 0), (0, offset, 0), (0, -offset, 0), (0, 0, offset)):
            point = (start[0] + dx, start[1] + dy, start[2] + dz)
            if point not in nodes and world.clear(point, point):
                nodes.append(point)

    # Exclude the start from the reverse search so alternate paths cannot loop back through it.
    distances = [inf] * len(nodes)
    distances[1] = 0.0
    toward_goal = [None] * len(nodes)
    search = [(0.0, 1)]
    while search:
        cost, i = heappop(search)
        if cost != distances[i]:
            continue
        for j in range(2, len(nodes)):
            expanded = cost + dist(nodes[i], nodes[j])
            if expanded < distances[j] and world.clear(nodes[i], nodes[j]):
                distances[j] = expanded
                toward_goal[j] = i
                heappush(search, (expanded, j))

    routes = []
    straight_distance = dist(start, goal)
    for i, point in enumerate(nodes[2:], start=2):
        length = dist(start, point) + distances[i]
        if length == inf or dist(start, point) <= arrival or not first_leg_allowed(point) or not world.clear(start, point):
            continue
        points = [point]
        next_node = toward_goal[i]
        while next_node is not None:
            points.append(nodes[next_node])
            next_node = toward_goal[next_node]
        routes.append(Route(tuple(points), length))
    routes.sort(key=lambda route: route.length_m)
    if not routes:
        return ()
    max_length = max(routes[0].length_m * 1.5, straight_distance + 2.0)
    return tuple(route for route in routes[:4] if route.length_m <= max_length)


class MissionSupervisor:
    """Track a finite waypoint mission and produce high-level flight-controller references."""

    def __init__(self, limits: Limits, waypoints: tuple[Vec3, ...]):
        if not 1 <= len(waypoints) <= MAX_WAYPOINTS:
            raise ValueError(f"Provide between 1 and {MAX_WAYPOINTS} mission waypoints")
        self.limits = limits
        self.waypoints = tuple(map(vec3, waypoints))
        self.reached = 0
        self._map: MapFrame | None = None
        self._world: ClearanceMap | None = None
        self._last_pose_s = -inf
        self._last_tick_s = -inf
        self._last_attempt_s = -inf
        self._last_progress_s = 0.0
        self._best_distance = inf
        self._contact = False
        self._generation = 0
        self._choices: tuple[Route, ...] = ()
        self._choice_origin: Vec3 | None = None
        self._selection: int | None = None
        self._route: deque[Vec3] = deque()
        self._failures: deque[tuple[float, Vec3, Vec3]] = deque(maxlen=16)

    def update_map(self, frame: MapFrame) -> bool:
        if self._map is not None and frame.time_s < self._map.time_s:
            return False
        self._map = frame
        self._world = ClearanceMap(self.limits.geofence, frame.verified_free, frame.occupied,
                                   self.limits.vehicle_radius_m + self.limits.map_error_m)
        return True

    def select_route(self, plan_id: int, choice: int) -> bool:
        """Accept an optional model preference for a planner-generated alternative."""
        if (type(plan_id) is not int or type(choice) is not int or plan_id != self._generation
                or self._choice_origin is None or not 0 <= choice < len(self._choices)):
            return False
        self._selection = choice
        return True

    def _decision(self, mode: str, reason: str, **kwargs) -> Decision:
        return Decision(mode, reason, self.reached, len(self.waypoints), **kwargs)

    def _invalidate(self) -> None:
        self._route.clear()
        self._choice_origin = None
        self._selection = None

    def tick(self, telemetry: Telemetry, now_s: float) -> Decision:
        if not finite_number(now_s) or now_s < self._last_tick_s:
            return self._decision("hold", "invalid_clock")
        self._last_tick_s = now_s
        try:
            position, velocity = vec3(telemetry.position), vec3(telemetry.velocity)
        except ValueError:
            return self._decision("hold", "invalid_pose")
        if (not finite_number(telemetry.time_s) or telemetry.time_s < self._last_pose_s
                or not 0 <= now_s - telemetry.time_s <= self.limits.max_sample_age_s
                or telemetry.healthy is not True):
            self._last_progress_s = now_s
            return self._decision("hold", "pose_unavailable")
        self._last_pose_s = telemetry.time_s
        if not finite_number(telemetry.battery) or not self.limits.min_battery < telemetry.battery <= 1.0:
            return self._decision("hold", "battery_unavailable_or_low")
        if self._map is None or not 0 <= now_s - self._map.time_s <= self.limits.max_map_age_s:
            self._last_progress_s = now_s
            return self._decision("hold", "map_unavailable")
        world = self._world
        contact = telemetry.contact is True and not self._contact
        self._contact = telemetry.contact is True
        if contact:
            if self._route:
                self._failures.append((now_s, position, self._route[0]))
            self._invalidate()
            self._last_attempt_s = -inf
            return self._decision("hold", "contact")
        speed = dist((0.0, 0.0, 0.0), velocity)
        stop_time = self.limits.reaction_s + speed / (2.0 * self.limits.braking_mps2)
        stop = tuple(p + v * stop_time for p, v in zip(position, velocity))
        if not world.clear(position, stop):
            self._invalidate()
            retreat = world.retreat(position, self.limits.arrival_m)
            if retreat is not None and speed <= 0.35 and all(
                (target - current) * rate >= 0.0 if target != current else abs(rate) <= 0.02
                for current, target, rate in zip(position, retreat, velocity)
            ):
                return self._decision("track", "clearance_retreat", waypoint=retreat,
                                      speed_mps=min(0.35, self.limits.max_speed_mps))
            return self._decision("hold", "stopping_path_unverified")

        if self.reached < len(self.waypoints):
            goal = self.waypoints[self.reached]
            if dist(position, goal) <= self.limits.arrival_m and world.clear(position, goal):
                self.reached += 1
                self._invalidate()
                self._last_attempt_s = -inf
        if self.reached == len(self.waypoints):
            return self._decision("complete", "mission_complete")

        arrival = self.limits.arrival_m
        if self._route:
            target = self._route[0]
            distance = dist(position, target)
            if distance <= arrival:
                self._route.popleft()
                self._choice_origin = None
                self._last_progress_s = now_s
                self._best_distance = dist(position, self._route[0]) if self._route else inf
            elif distance < self._best_distance - max(0.03, arrival / 4.0):
                self._best_distance = distance
                self._last_progress_s = now_s
            elif now_s - self._last_progress_s >= self.limits.stall_s:
                self._failures.append((now_s, position, target))
                self._invalidate()
                self._last_attempt_s = -inf
                return self._decision("hold", "no_progress")

        if self._selection is not None:
            route = self._choices[self._selection].points
            if dist(position, self._choice_origin) <= 2.0 * arrival and world.clear(position, route[0]):
                self._route = deque(route)
                self._best_distance = dist(position, self._route[0])
                self._last_progress_s = now_s
            self._choice_origin = None
            self._selection = None

        choices = ()
        if not self._route or not world.clear(position, self._route[0]):
            self._invalidate()
            if now_s - self._last_attempt_s < 0.35:
                return self._decision("hold", "waiting_to_replan")
            self._last_attempt_s = now_s
            failed_targets = tuple(target for t, p, target in self._failures
                                   if now_s - t <= 60.0 and dist(p, position) <= max(1.0, 3.0 * arrival))
            choices = _candidate_routes(position, self.waypoints[self.reached], world, failed_targets, arrival)
            if not choices:
                return self._decision("hold", "no_verified_route")
            self._generation += 1
            self._choices = choices
            self._choice_origin = position if len(choices) > 1 else None
            self._route = deque(choices[0].points)
            self._best_distance = dist(position, self._route[0])
            self._last_progress_s = now_s

        target = self._route[0]
        # Integrate reaction travel and constant braking distance to limit speed near the target.
        distance = dist(position, target)
        brake, reaction = self.limits.braking_mps2, self.limits.reaction_s
        speed_limit = sqrt((brake * reaction)**2 + 2.0 * brake * distance) - brake * reaction
        return self._decision("track", "route_planned" if choices else "route_active", waypoint=target,
                              speed_mps=min(speed_limit, self.limits.max_speed_mps), plan_id=self._generation,
                              choices=choices if len(choices) > 1 else ())
