import json
import subprocess
import sys
from math import dist

import pytest

from backend.onboard.dronelab_onboard import Box, Limits, MapFrame, MissionSupervisor, Telemetry

START = (-3.0, 0.0, 2.0)
GOAL = (3.0, 0.0, 2.0)
WALL = Box((-0.25, -2.0, 0.0), (0.25, 2.0, 3.5))


def _scenario(width=6.0, ceiling=7.0, obstacle=(WALL,), **settings):
    fence = Box((-6.0, -width, 0.0), (6.0, width, ceiling))
    nav = MissionSupervisor(Limits(fence, 0.25, **settings), (GOAL, (3.0, 0.6, 2.0)))
    nav.update_map(MapFrame(0.0, (fence,), obstacle))
    return nav


def _sample(t, point=START, **kwargs):
    return Telemetry(t, point, kwargs.get("velocity", (0.0, 0.0, 0.0)), kwargs.get("battery", 0.8), True,
                     kwargs.get("contact", False))


@pytest.mark.parametrize("width,ceiling,axis", [(6.0, 3.4, 1), (2.3, 7.0, 2)])
def test_routes_make_progress_around_or_over_and_through_ordered_mission(width, ceiling, axis):
    nav = _scenario(width, ceiling)
    pos = START
    max_offset = 0.0
    for k in range(20):
        t = k * 0.1
        d = nav.tick(_sample(t, pos), t)
        if d.mode == "complete":
            break
        assert d.mode == "track", d.reason
        max_offset = max(max_offset, abs(d.waypoint[axis] - START[axis]))
        pos = d.waypoint
    assert d.reached == d.total == 2
    assert max_offset > 2.0


def test_expires_advice_and_replans_when_a_verified_leg_stalls():
    nav = _scenario(stall_s=0.5)
    first = nav.tick(_sample(0), 0)
    assert len(first.choices) >= 2
    assert nav.select_route(first.plan_id, 1)
    chosen = nav.tick(_sample(0.1), 0.1)
    assert chosen.waypoint == first.choices[1].points[0]
    assert not nav.select_route(first.plan_id, 0)
    assert nav.tick(_sample(0.7), 0.7).reason == "no_progress"
    retry = nav.tick(_sample(0.8), 0.8)
    assert retry.mode == "track"
    assert dist(chosen.waypoint, retry.waypoint) > 0.4
    assert not nav.select_route(first.plan_id, 0)


def test_retreats_from_buffer_without_entering_solid_after_contact():
    nav = _scenario(obstacle=())
    assert nav.tick(_sample(0), 0).waypoint == GOAL
    pos = (-0.55, 0.0, 2.0)
    nav.update_map(MapFrame(0.1, (nav.limits.geofence,), (WALL,)))
    assert nav.tick(_sample(0.1, pos, contact=True), 0.1).reason == "contact"
    retreat = nav.tick(_sample(0.2, pos), 0.2)
    assert retreat.reason == "clearance_retreat"
    assert retreat.waypoint[0] < -0.65
    detour = nav.tick(_sample(0.3, retreat.waypoint), 0.3)
    assert detour.mode == "track"
    assert detour.waypoint != GOAL
    assert nav.tick(_sample(0.4, (0.0, 0.0, 2.0)), 0.4).mode == "hold"


def test_unknown_space_stale_data_low_battery_and_unverified_braking_hold():
    nav = _scenario()
    assert nav.tick(_sample(0.0, (-1.15, 0.0, 2.0), velocity=(2, 0, 0)), 0.0).reason == "stopping_path_unverified"
    assert nav.tick(_sample(0.1, battery=0.1), 0.1).reason == "battery_unavailable_or_low"
    assert nav.tick(_sample(0.1), 0.5).reason == "pose_unavailable"
    patch = Box((-5, -1, 0), (-1, 1, 4))
    nav.update_map(MapFrame(0.6, (patch,), ()))
    assert not nav.update_map(MapFrame(0.59, (nav.limits.geofence,), ()))
    assert nav.tick(_sample(0.6), 0.6).reason == "no_verified_route"
    assert nav.tick(_sample(3.6), 3.6).reason == "map_unavailable"


def test_ndjson_interface_round_trip():
    fence = {"lower": [-5, -5, 0], "upper": [5, 5, 6]}
    messages = [
        {"type": "mission", "limits": {"geofence": fence, "vehicle_radius_m": 0.25}, "waypoints": [GOAL]},
        {"type": "map", "time_s": 1, "verified_free": [fence]},
        {"type": "telemetry", "now_s": 1, "sample": {"time_s": 1, "position": START,
                                                       "velocity": [0, 0, 0], "battery": 0.8, "healthy": True}},
    ]
    run = subprocess.run([sys.executable, "-m", "backend.onboard.dronelab_onboard"],
                         input="\n".join(map(json.dumps, messages)), text=True, capture_output=True, check=True)
    configured, mapped, decision = [json.loads(line) for line in run.stdout.splitlines()]
    assert configured["accepted"] and mapped["accepted"]
    assert decision["mode"] == "track"
    assert decision["waypoint"] == list(GOAL)
