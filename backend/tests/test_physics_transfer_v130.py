import math

import numpy as np
import pytest
import trimesh

from backend.catalog import get_default_robot, get_robot_by_id
from backend.gis.realworld.collision import RealWorldCollisionWorld
from backend.gis.realworld.terrain import TerrainSampler
from backend.physics.collision_mesh import MeshCollider
from backend.physics.engine import PhysicsEngine
from backend.physics.incidents import IncidentManager
from backend.schemas.models import BuildingSpec, EnvironmentSpec, IncidentSpec, PhysicsParams


def test_sweep_stops_at_first_rotated_building_and_respects_roof() -> None:
    env = EnvironmentSpec(buildings=[
        BuildingSpec(id="far", position=[2, 0, 0], size=[0.5, 8, 3]),
        BuildingSpec(id="near", position=[0, 0, 0], size=[0.5, 8, 3], rotation_y=math.pi / 4),
    ])
    engine = PhysicsEngine(get_default_robot(), env)
    start = np.array([-3.0, 0.0, 1.0])
    engine.pos, engine.vel = np.array([3.0, 0.0, 1.0]), np.array([6.0, 0.0, 0.0])
    engine._resolve_contacts(1.0 / 60, start)
    assert engine.crash_reason == "building_collision (near)"
    assert engine.pos[0] == pytest.approx(-(0.25 + engine.obstacle_radius_m) * math.sqrt(2), abs=2e-6)
    assert engine.contact_impulse_n_s > 0

    engine.reset()
    altitude = 3.0 + engine.obstacle_radius_m + 0.03
    start[2] = altitude
    engine.pos, engine.vel = np.array([3.0, 0.0, altitude]), np.array([6.0, 0.0, 0.0])
    engine._resolve_contacts(1.0 / 60, start)
    assert not engine.crashed
    assert engine.pos[0] == 3.0


def test_sweep_detects_thin_mesh_and_misses_clear_edge() -> None:
    wall = trimesh.Trimesh(vertices=[[0, -2, 0], [0, 2, 0], [0, 2, 4], [0, -2, 4]], faces=[[0, 1, 2], [0, 2, 3]])
    mesh = MeshCollider(wall, convert_three_to_enu=False)
    hit = mesh.sweep_sphere_contact(np.array([-1.0, 0, 2]), np.array([1.0, 0, 2]), 0.2)
    assert hit is not None
    assert hit.fraction == pytest.approx(0.4)
    assert hit.normal == pytest.approx([-1, 0, 0])
    assert mesh.sweep_sphere_contact(np.array([-1.0, 2.3, 2]), np.array([1.0, 2.3, 2]), 0.2) is None


def test_gis_prism_courtyard_and_bottom_face() -> None:
    terrain = TerrainSampler(np.zeros((2, 2)), (20, 20))
    world = RealWorldCollisionWorld({"buildings": [{
        "id": "court", "footprint": [[-4, -4], [4, -4], [4, 4], [-4, 4]],
        "holes": [[[-2, -2], [-2, 2], [2, 2], [2, -2]]], "min_height": 1.0, "height": 4.0,
    }]}, terrain)
    contact = world.sweep_flat_buildings(np.array([0.0, 0, 2]), np.array([5.0, 0, 2]), 0.2)
    assert contact is not None
    hit, name = contact
    assert name == "court"
    assert hit.fraction == pytest.approx(0.36)
    assert hit.normal == pytest.approx([-1, 0, 0])
    pos, _, _ = world.resolve_sphere_contacts(np.array([3.0, 0, 1.1]), np.zeros(3), 0.2)
    assert pos == pytest.approx([3.0, 0, 0.8])


def test_tiny_airframe_and_custom_obstacle_keep_their_own_size() -> None:
    engine = PhysicsEngine(get_robot_by_id("crazyflie_21"), EnvironmentSpec())
    assert 0.045 < engine.obstacle_radius_m < 0.1
    spec = IncidentSpec(id="drop", type="dropped_object", radius_m=0.01, randomize=False,
                        spawn_offset_m=[0.16, 0, 0], velocity_mps=[0, 0, 0], target_drone=False)
    incidents = IncidentManager([spec])
    origin = np.array([0.0, 0.0, 2.0])
    incidents.trigger(origin, np.zeros(3), incident_id=spec.id)
    _, _, events, clearance = incidents.step_physical_hazards(
        0.01, origin, origin, np.zeros(3), engine.body_radius, engine.total_mass, lambda _x, _y: 0.0,
        obstacle_radius=engine.obstacle_radius_m,
    )
    assert all(event["kind"] != "incident_impact" for event in events)
    assert clearance == pytest.approx(0.16 - 0.01 - engine.obstacle_radius_m, abs=0.002)


def test_rk4_stage_speeds_match_integrated_thrust_on_motor_step(monkeypatch) -> None:
    engine = PhysicsEngine(get_default_robot(), EnvironmentSpec())
    motor = engine.robot.actuators[0]
    dt = 0.005
    engine.motor_omegas[:] = 0.0
    monkeypatch.setattr("backend.physics.engine.motor_target_speed", lambda *args, **kwargs: 100.0)
    monkeypatch.setattr(engine, "_compute_forces_and_torques",
                        lambda p, v, q, w, speeds, wind: (np.array([0.0, 0.0, (speeds[0] / 100)**2]) * engine.total_mass, np.zeros(3), 0.0))
    engine._rk4_substep(dt, np.zeros(3), np.ones(len(engine.motor_omegas)))
    tau = motor.motor_time_constant_s
    exact = dt - 2.0 * tau * (1.0 - math.exp(-dt / tau)) + 0.5 * tau * (1.0 - math.exp(-2.0 * dt / tau))
    assert engine.motor_omegas[0] == pytest.approx(100.0 * (1.0 - math.exp(-dt / tau)))
    assert engine.vel[2] == pytest.approx(exact, rel=0.001)


def test_short_observation_delay_with_variable_control_period(monkeypatch) -> None:
    engine = PhysicsEngine(get_default_robot(), EnvironmentSpec(physics=PhysicsParams(obs_delay_ms=12)))
    monkeypatch.setattr(engine, "_build_obs_now", lambda use_noisy=False: np.full(engine.obs_dim, engine.t))
    engine.reset()
    action = np.zeros(engine.action_dim)
    assert engine.step(action, dt=0.033)[0][0] == 0
    assert engine.step(action, dt=0.008)[0][0] == 0
    assert engine.step(action, dt=0.005)[0][0] == pytest.approx(0.033)
    assert engine.step(action, dt=0.008)[0][0] == pytest.approx(0.041)


def test_partial_ground_effect_generates_a_restoring_roll_moment() -> None:
    robot = get_default_robot()
    engine = PhysicsEngine(robot, EnvironmentSpec(physics=PhysicsParams(vortex_ring_enabled=False)))
    angle = math.radians(16)
    attitude = np.array([math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0])
    zero = np.zeros(3)
    pos = np.array([0.0, 0.0, 0.2])
    thrust, torque, _ = engine._compute_forces_and_torques(pos, zero, attitude, zero, engine.motor_omegas, zero)
    engine.env.physics.ground_effect_enabled = False
    free_force, free_torque, _ = engine._compute_forces_and_torques(pos, zero, attitude, zero, engine.motor_omegas, zero)
    assert thrust[2] > free_force[2]
    assert torque[0] < free_torque[0]
