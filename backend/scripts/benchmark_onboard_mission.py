"""Compare direct waypoint flight with the onboard supervisor in DroneLab's 6-DoF engine."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from backend.catalog import get_default_robot
from backend.onboard.dronelab_onboard import Box, Limits, MapFrame, MissionSupervisor, Telemetry
from backend.physics.control_mixer import _quat_to_euler
from backend.physics.engine import PhysicsEngine
from backend.schemas.models import BuildingSpec, EnvironmentSpec, PhysicsParams

SPAWN = (-3.0, 0.0, 2.0)
GOALS = ((3.0, 0.0, 2.0), (3.0, 1.05, 2.0))
SURVEY_GOALS = (*GOALS, (-3.0, 1.05, 2.0), (-2.0, -2.0, 2.0), (2.5, -2.0, 2.0))
WALL = Box((-0.25, -2.0, 0.0), (0.25, 2.0, 3.4))
CASES = {"side": (5.0, 3.2), "over": (2.3, 6.5), "sealed": (2.3, 3.2), "stall": (5.0, 3.2), "survey": (5.0, 3.2)}
STEP_S = 0.04


def position_action(engine: PhysicsEngine, reference, speed_limit: float) -> np.ndarray:
    """A common attitude-mixer controller for both sides of the comparison."""
    commanded_velocity = np.zeros(3)
    if reference is not None:
        offset = np.asarray(reference) - engine.pos
        distance = float(np.linalg.norm(offset))
        if distance > 1e-6:
            commanded_velocity = offset * min(1.35, speed_limit / distance)
    acceleration = np.clip(2.2 * (commanded_velocity - engine.vel), -1.8, 1.8)
    roll, pitch, yaw = _quat_to_euler(engine.quat)
    g = engine.env.physics.gravity_mps2
    forward = math.cos(yaw) * acceleration[0] + math.sin(yaw) * acceleration[1]
    lateral = -math.sin(yaw) * acceleration[0] + math.cos(yaw) * acceleration[1]
    throttle = acceleration[2] / (max(0.55, math.cos(roll) * math.cos(pitch)) * 0.65 * g)
    return np.clip([throttle, -math.atan2(lateral, g) / engine.mixer.max_tilt_rad,
                    math.atan2(forward, g) / engine.mixer.max_tilt_rad, -0.7 * yaw], -1.0, 1.0)


def run_trial(name: str, seed: int, supervised: bool) -> dict:
    width, ceiling = CASES[name]
    goals = SURVEY_GOALS if name == "survey" else GOALS
    duration = 40.0 if name == "survey" else 24.0
    fence = Box((-5.5, -width, 0.0), (5.5, width, ceiling))
    robot = get_default_robot().model_copy(update={"control_mode": "attitude"})
    physics = PhysicsParams(physics_hz=100, wind_mps=[0.35, 0.18, 0.0], turbulence_intensity=0.06,
                            action_delay_ms=24.0 + 6.0 * (seed % 3), ground_effect_enabled=False)
    environment = EnvironmentSpec(spawn_position=SPAWN, bounds_m=[11, 2 * width, ceiling],
                                  physics=physics, waypoints=list(goals),
                                  buildings=[BuildingSpec(id="wall", position=[0, 0, 0], size=[0.5, 4, 3.4])])
    engine = PhysicsEngine(robot, environment)
    engine.reset(seed=seed)
    limits = Limits(fence, engine.obstacle_radius_m, map_error_m=0.15, arrival_m=0.24,
                    braking_mps2=0.85, reaction_s=0.25, max_speed_mps=1.35, stall_s=2.5)
    supervisor = MissionSupervisor(limits, goals)
    contacts = reached = replans = stalls = 0
    distance_m = energy_j = 0.0
    max_abs_y, max_alt = 0.0, SPAWN[2]
    timings = []
    last_map = -math.inf
    reason = "time_limit"
    for _ in range(round(duration / STEP_S)):
        target, speed = None, 0.0
        if supervised:
            if engine.t - last_map >= 0.8:
                supervisor.update_map(MapFrame(engine.t, (fence,), (WALL,)))
                last_map = engine.t
            sample = Telemetry(engine.t, tuple(engine.pos), tuple(engine.vel), engine.battery_soc, not engine.crashed,
                               engine.contact_count > 0)
            start = perf_counter()
            decision = supervisor.tick(sample, engine.t)
            timings.append((perf_counter() - start) * 1000.0)
            target, speed = decision.waypoint, decision.speed_mps
            reached = decision.reached
            replans += decision.reason == "route_planned"
            stalls += decision.reason == "no_progress"
        else:
            if reached < len(goals) and math.dist(engine.pos, goals[reached]) <= limits.arrival_m:
                reached += 1
            if reached < len(goals):
                target, speed = goals[reached], limits.max_speed_mps
        if reached == len(goals):
            reason = "mission_complete"
            break
        # In this trial the low-level controller rejects requests during the first leg.
        if name == "stall" and engine.t < 3.0:
            target, speed = SPAWN, 0.5
        previous = engine.pos.copy()
        engine.step(position_action(engine, target, speed), dt=STEP_S, render_vision=False)
        distance_m += math.dist(previous, engine.pos)
        energy_j += engine.power_w * STEP_S
        max_abs_y = max(max_abs_y, abs(float(engine.pos[1])))
        max_alt = max(max_alt, float(engine.pos[2]))
        contacts += engine.contact_count
        if engine.crashed:
            reason = engine.crash_reason
            break
    return {"case": name, "seed": seed, "controller": "supervised" if supervised else "direct",
            "reached": reached, "total_waypoints": len(goals), "reason": reason, "contacts": contacts, "time_s": round(engine.t, 3),
            "distance_m": round(distance_m, 3), "energy_j": round(energy_j, 3), "max_abs_y_m": round(max_abs_y, 3),
            "max_altitude_m": round(max_alt, 3), "replans": replans, "stalls_detected": stalls,
            "tick_p95_ms": round(float(np.percentile(timings, 95)), 4) if timings else None,
            "tick_max_ms": round(max(timings), 4) if timings else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 29])
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for name in args.cases:
        for seed in args.seeds:
            for supervised in (False, True):
                trial = run_trial(name, seed, supervised)
                results.append(trial)
                print(json.dumps(trial), flush=True)
    args.output.write_text(json.dumps({"control_step_s": STEP_S, "physics_hz": 100, "waypoints": GOALS,
                                       "survey_waypoints": SURVEY_GOALS,
                                       "trials": results}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
