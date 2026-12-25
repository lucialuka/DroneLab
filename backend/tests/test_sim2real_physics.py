"""Comprehensive tests for Sim2Real physics fidelity, ControlMixer airmode,
SensorSuite vibration/drift, expanded DomainRandomizer, reward action_accel, and SysID."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest

from backend.catalog import get_default_robot, get_robot_by_id
from backend.control.adaptive_control import derive_context_control_config
from backend.physics.constants import FIXED_CONTROL_DT, G0, RHO_STD
from backend.physics.control_mixer import ControlMixer
from backend.physics.engine import PhysicsEngine
from backend.physics.sensors import SensorSuite
from backend.rl.domain_rand import DomainRandomizer
from backend.rl.reward import compute_reward
from backend.rl.sysid import fit_sysid_from_transitions
from backend.schemas.models import (
    DomainRandomizationConfig,
    EnvironmentSpec,
    PhysicsParams,
    RewardConfig,
    SensorSuiteSpec,
    TerrainData,
)


def _flat_env(
    air_density: float = RHO_STD,
    wind: tuple[float, float, float] = (0.0, 0.0, 0.0),
    turbulence: float = 0.0,
    spawn: tuple[float, float, float] = (0.0, 0.0, 8.0),
    water_enabled: bool = False,
    water_level_m: float = 0.0,
    **physics_kwargs: Any,
) -> EnvironmentSpec:
    g = 17
    return EnvironmentSpec(
        id="sim2real_flat",
        name="Sim2Real Flat Test",
        terrain=TerrainData(
            grid_size=g,
            size_m=120.0,
            min_height_m=0.0,
            max_height_m=0.0,
            heights=[0.0] * (g * g),
        ),
        physics=PhysicsParams(
            air_density_kgm3=air_density,
            wind_mps=list(wind),
            turbulence_intensity=turbulence,
            ground_effect_enabled=False,
            vortex_ring_enabled=False,
            water_enabled=water_enabled,
            water_level_m=water_level_m,
            **physics_kwargs,
        ),
        spawn_position=list(spawn),
        waypoints=[list(spawn), [30.0, 0.0, spawn[2]]],
    )


def _quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def test_air_density_thrust_and_torque_scaling() -> None:
    robot = get_default_robot()
    eng_sea = PhysicsEngine(robot, _flat_env(air_density=RHO_STD, air_density_thrust_scaling=True))
    eng_alt = PhysicsEngine(robot, _flat_env(air_density=0.5 * RHO_STD, air_density_thrust_scaling=True))
    eng_off = PhysicsEngine(robot, _flat_env(air_density=0.5 * RHO_STD, air_density_thrust_scaling=False))

    w_test = np.full(len(robot.actuators), 600.0, dtype=np.float64)
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    w0 = np.zeros(3)
    pos = np.array([0.0, 0.0, 10.0])
    f_sea, _, _ = eng_sea._compute_forces_and_torques(pos, w0, q0, w0, w_test, w0)
    f_alt, _, _ = eng_alt._compute_forces_and_torques(pos, w0, q0, w0, w_test, w0)
    f_off, _, _ = eng_off._compute_forces_and_torques(pos, w0, q0, w0, w_test, w0)

    mg = eng_sea.total_mass * G0
    t_sea = f_sea[2] + mg
    t_alt = f_alt[2] + mg
    t_off = f_off[2] + mg

    # At sea level compute_air_density(15C, 1013.25hPa, 45%RH) is ~1.2215 kg/m^3 vs RHO_STD=1.225
    expected_ratio = eng_alt._effective_rho / eng_sea._effective_rho
    assert t_alt == pytest.approx(expected_ratio * t_sea, rel=1e-4)
    assert t_alt == pytest.approx(0.5 * t_off, rel=1e-4)
    assert t_sea == pytest.approx(t_off * (eng_sea._effective_rho / RHO_STD), rel=1e-4)

    # Torque scaling checked using asymmetric rotor speeds (yaw drag torque)
    w_yaw = np.array([700.0 if a.spin_direction > 0 else 200.0 for a in robot.actuators], dtype=np.float64)
    _, tau_sea, _ = eng_sea._compute_forces_and_torques(pos, w0, q0, w0, w_yaw, w0)
    _, tau_alt, _ = eng_alt._compute_forces_and_torques(pos, w0, q0, w0, w_yaw, w0)
    assert abs(tau_sea[2]) > 0.01
    assert tau_alt[2] == pytest.approx(expected_ratio * tau_sea[2], rel=1e-4)


def test_coaxial_efficiency_reduces_rotor_thrust() -> None:
    robot_std = get_default_robot()
    acts_coax = [a.model_copy(update={"coaxial_efficiency": 0.84}) for a in robot_std.actuators]
    robot_coax = robot_std.model_copy(update={"actuators": acts_coax})

    eng_std = PhysicsEngine(robot_std, _flat_env())
    eng_coax = PhysicsEngine(robot_coax, _flat_env())
    w_test = np.full(len(robot_std.actuators), 650.0)
    z = np.zeros(3)
    pos = np.array([0.0, 0.0, 10.0])
    q0 = np.array([1.0, 0.0, 0.0, 0.0])

    f_std, _, _ = eng_std._compute_forces_and_torques(pos, z, q0, z, w_test, z)
    f_coax, _, _ = eng_coax._compute_forces_and_torques(pos, z, q0, z, w_test, z)
    mg = eng_std.total_mass * G0
    assert (f_coax[2] + mg) == pytest.approx(0.84 * (f_std[2] + mg), rel=1e-4)


def test_asymmetric_bldc_motor_lag() -> None:
    base = get_default_robot()
    acts = [a.model_copy(update={"motor_time_constant_s": 0.04, "motor_tau_down_s": None}) for a in base.actuators]
    robot = base.model_copy(update={"actuators": acts})

    # Spin-up from 0 -> 0.8
    eng_up = PhysicsEngine(robot, _flat_env(asymmetric_motor_lag=True))
    eng_up.motor_omegas[:] = 0.0
    eng_up.battery_voltage_v = robot.battery.nominal_voltage_v
    eng_up._rk4_substep(0.02, np.zeros(3), np.full(len(acts), 0.8))
    omega_max = acts[0].max_rpm * (2.0 * math.pi / 60.0)
    frac_up = float(eng_up.motor_omegas[0]) / (0.8 * omega_max)

    # Spin-down from 0.8 -> 0.0 (uses default 1.45 * tau_up = 0.058s)
    eng_dn = PhysicsEngine(robot, _flat_env(asymmetric_motor_lag=True))
    eng_dn.motor_omegas[:] = 0.8 * omega_max
    eng_dn.battery_voltage_v = robot.battery.nominal_voltage_v
    eng_dn._rk4_substep(0.02, np.zeros(3), np.zeros(len(acts)))
    frac_dn = 1.0 - float(eng_dn.motor_omegas[0]) / (0.8 * omega_max)

    assert frac_dn < frac_up
    expected_up = 1.0 - math.exp(-0.02 / 0.04)
    expected_dn = 1.0 - math.exp(-0.02 / (1.45 * 0.04))
    assert frac_up == pytest.approx(expected_up, rel=1e-4)
    assert frac_dn == pytest.approx(expected_dn, rel=1e-4)

    # Explicit motor_tau_down_s overrides 1.45 multiplier
    acts_exp = [a.model_copy(update={"motor_time_constant_s": 0.04, "motor_tau_down_s": 0.10}) for a in base.actuators]
    eng_exp = PhysicsEngine(base.model_copy(update={"actuators": acts_exp}), _flat_env(asymmetric_motor_lag=True))
    eng_exp.motor_omegas[:] = 0.8 * omega_max
    eng_exp.battery_voltage_v = robot.battery.nominal_voltage_v
    eng_exp._rk4_substep(0.02, np.zeros(3), np.zeros(len(acts_exp)))
    frac_exp = 1.0 - float(eng_exp.motor_omegas[0]) / (0.8 * omega_max)
    assert frac_exp == pytest.approx(1.0 - math.exp(-0.02 / 0.10), rel=1e-4)

    # Disabled flag falls back to symmetric tau_up
    eng_sym = PhysicsEngine(robot, _flat_env(asymmetric_motor_lag=False))
    eng_sym.motor_omegas[:] = 0.8 * omega_max
    eng_sym.battery_voltage_v = robot.battery.nominal_voltage_v
    eng_sym._rk4_substep(0.02, np.zeros(3), np.zeros(len(acts)))
    frac_sym = 1.0 - float(eng_sym.motor_omegas[0]) / (0.8 * omega_max)
    assert frac_sym == pytest.approx(frac_up, rel=1e-4)


def test_rotor_gyroscopic_precession_torque() -> None:
    base = get_default_robot()
    # Unbalance net spin angular momentum so precession torque doesn't cancel
    acts = [a.model_copy(update={"spin_direction": 1, "rotor_inertia_kgm2": 5e-4}) for a in base.actuators]
    robot = base.model_copy(update={"actuators": acts})

    eng_on = PhysicsEngine(robot, _flat_env(rotor_gyro_enabled=True))
    eng_off = PhysicsEngine(robot, _flat_env(rotor_gyro_enabled=False))
    w_m = np.full(len(acts), 800.0)
    omega = np.array([0.0, 2.5, 0.0])  # pitch rate -> roll precession torque!
    pos = np.array([0.0, 0.0, 10.0])
    q0 = np.array([1.0, 0.0, 0.0, 0.0])

    _, tau_on, _ = eng_on._compute_forces_and_torques(pos, np.zeros(3), q0, omega, w_m, np.zeros(3))
    _, tau_off, _ = eng_off._compute_forces_and_torques(pos, np.zeros(3), q0, omega, w_m, np.zeros(3))
    diff = tau_on - tau_off
    # -cross([0, 2.5, 0], [0, 0, 4 * 5e-4 * 800]) = -[4.0, 0, 0]
    assert diff[0] == pytest.approx(-4.0, rel=1e-4)
    assert abs(diff[1]) < 1e-6


def test_blade_flapping_drag_and_pitch_up_moment() -> None:
    base = get_default_robot().model_copy(update={"drag_coeffs": [0.0, 0.0, 0.0]})
    acts_on = [a.model_copy(update={"blade_flapping_coeff": 0.04}) for a in base.actuators]
    acts_off = [a.model_copy(update={"blade_flapping_coeff": 0.0}) for a in base.actuators]
    eng_on = PhysicsEngine(base.model_copy(update={"actuators": acts_on}), _flat_env())
    eng_off = PhysicsEngine(base.model_copy(update={"actuators": acts_off}), _flat_env())

    pos = np.array([0.0, 0.0, 10.0])
    vel = np.array([10.0, 0.0, 0.0])  # forward flight (+X)
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    w_m = np.full(len(acts_on), 600.0)
    f_on, tau_on, _ = eng_on._compute_forces_and_torques(pos, vel, q0, np.zeros(3), w_m, np.zeros(3))
    f_off, tau_off, _ = eng_off._compute_forces_and_torques(pos, vel, q0, np.zeros(3), w_m, np.zeros(3))

    assert f_on[0] < f_off[0] - 0.5  # flapping translational drag opposes +vx
    # ENU pitch-up torque for +vx is negative tau_y
    assert tau_on[1] < tau_off[1] - 0.01


def test_ugv_rover_lateral_grip_and_ackermann_yaw_coupling() -> None:
    rover = get_robot_by_id("f1tenth_ackermann")
    assert rover is not None
    eng = PhysicsEngine(rover, _flat_env(spawn=(0.0, 0.0, 0.3)))
    eng.grounded = True
    # Pure lateral slip (+Y) creates strong opposing -Y cornering force
    f_lat, _, _ = eng._compute_forces_and_torques(
        eng.pos, np.array([0.0, 2.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.zeros(len(rover.actuators)), np.zeros(3)
    )
    assert f_lat[1] < -5.0

    # Forward motion + positive steering produces positive Ackermann yaw torque toward r_des = v * tan(delta) / L
    steer_idx = next(i for i, a in enumerate(rover.actuators) if a.type == "steering")
    eng.actuator_outputs = np.zeros(len(rover.actuators))
    eng.actuator_outputs[steer_idx] = 0.6
    _, tau_steer, _ = eng._compute_forces_and_torques(
        eng.pos, np.array([5.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.zeros(len(rover.actuators)), np.zeros(3)
    )
    assert tau_steer[2] > 0.1


def test_quadruped_torque_speed_droop_and_slope_factor() -> None:
    dog = get_robot_by_id("unitree_go2")
    assert dog is not None
    eng = PhysicsEngine(dog, _flat_env(spawn=(0.0, 0.0, 0.5)))
    eng.grounded = True
    eng.actuator_outputs = np.full(len(dog.actuators), 0.8)
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    z = np.zeros(3)

    f_slow, _, _ = eng._compute_forces_and_torques(eng.pos, np.array([0.2, 0.0, 0.0]), q0, z, np.zeros(len(dog.actuators)), z)
    f_fast, _, _ = eng._compute_forces_and_torques(eng.pos, np.array([3.5, 0.0, 0.0]), q0, z, np.zeros(len(dog.actuators)), z)
    assert f_fast[0] < f_slow[0]

    # Steep slope reduces terrain normal Z component -> smaller leg force
    g = 17
    xs = np.linspace(-60.0, 60.0, g)
    ys = np.linspace(-60.0, 60.0, g)
    _, xx = np.meshgrid(ys, xs, indexing="ij")
    heights = (0.8 * xx).ravel().tolist()
    steep_env = _flat_env(spawn=(0.0, 0.0, 0.5)).model_copy(
        update={"terrain": TerrainData(grid_size=g, size_m=120.0, min_height_m=min(heights), max_height_m=max(heights), heights=heights)}
    )
    eng_steep = PhysicsEngine(dog, steep_env)
    eng_steep.grounded = True
    eng_steep.actuator_outputs = np.full(len(dog.actuators), 0.8)
    f_steep, _, _ = eng_steep._compute_forces_and_torques(eng_steep.pos, np.array([0.2, 0.0, 0.0]), q0, z, np.zeros(len(dog.actuators)), z)
    assert f_steep[0] < f_slow[0]


def test_auv_added_mass_and_cb_cg_righting_moment() -> None:
    auv_base = get_robot_by_id("bluerov2_heavy")
    assert auv_base is not None
    auv_am = auv_base.model_copy(
        update={"structure_profile": {"added_mass_ratio": [0.1, 0.9, 1.5], "cb_offset_m": [0.0, 0.0, 0.12]}}
    )
    env = _flat_env(water_enabled=True, water_level_m=10.0, spawn=(0.0, 0.0, 5.0))
    eng_am = PhysicsEngine(auv_am, env)
    eng_base = PhysicsEngine(auv_base, env)

    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    z = np.zeros(3)
    w0 = np.zeros(len(auv_base.actuators))
    pos = np.array([0.0, 0.0, 5.0])

    f_surge, _, _ = eng_am._compute_forces_and_torques(pos, np.array([2.0, 0.0, 0.0]), q0, z, w0, z)
    f_sway, _, _ = eng_am._compute_forces_and_torques(pos, np.array([0.0, 2.0, 0.0]), q0, z, w0, z)
    assert abs(f_sway[1]) > abs(f_surge[0])

    # Roll vehicle +0.4 rad -> CB above CG produces stronger restoring negative roll torque
    q_roll = _quat_from_euler(0.4, 0.0, 0.0)
    _, tau_cb, _ = eng_am._compute_forces_and_torques(pos, z, q_roll, z, w0, z)
    _, tau_def, _ = eng_base._compute_forces_and_torques(pos, z, q_roll, z, w0, z)
    assert tau_cb[0] < tau_def[0] - 0.5


def test_fixed_wing_rate_damping_and_weathervane_yaw() -> None:
    fw = get_robot_by_id("skywalker_x8")
    assert fw is not None
    eng = PhysicsEngine(fw, _flat_env(spawn=(0.0, 0.0, 20.0)))
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    w0 = np.zeros(len(fw.actuators))
    pos = np.array([0.0, 0.0, 20.0])
    vel_cruise = np.array([18.0, 0.0, 0.0])

    _, tau_still, _ = eng._compute_forces_and_torques(pos, vel_cruise, q0, np.zeros(3), w0, np.zeros(3))
    _, tau_roll, _ = eng._compute_forces_and_torques(pos, vel_cruise, q0, np.array([2.0, 0.0, 0.0]), w0, np.zeros(3))
    _, tau_pitch, _ = eng._compute_forces_and_torques(pos, vel_cruise, q0, np.array([0.0, 2.0, 0.0]), w0, np.zeros(3))
    _, tau_yaw, _ = eng._compute_forces_and_torques(pos, vel_cruise, q0, np.array([0.0, 0.0, 2.0]), w0, np.zeros(3))
    assert tau_roll[0] < tau_still[0] - 0.1
    assert tau_pitch[1] < tau_still[1] - 0.1
    assert tau_yaw[2] < tau_still[2] - 0.1

    # Positive lateral airspeed (+vy, aircraft sliding left) -> weathervane yaws nose left (+tau_z)
    _, tau_slip, _ = eng._compute_forces_and_torques(pos, np.array([18.0, 3.0, 0.0]), q0, np.zeros(3), w0, np.zeros(3))
    assert tau_slip[2] > 0.1


def test_action_and_obs_latency_ring_buffers_and_wind_masking() -> None:
    robot = get_default_robot()
    # 2 control steps at 30 Hz = 66.67 ms
    delay_ms = 2.0 * FIXED_CONTROL_DT * 1000.0
    env_delay = _flat_env(action_delay_ms=delay_ms, wind=(6.0, -3.0, 0.0))
    env_zero = _flat_env(action_delay_ms=0.0, wind=(6.0, -3.0, 0.0))

    eng_delay = PhysicsEngine(robot, env_delay)
    eng_zero = PhysicsEngine(robot, env_zero)
    eng_delay.reset(seed=7)
    eng_zero.reset(seed=7)

    # Step 1 & Step 2 with full throttle: delayed engine must still execute queued zeros!
    _, sd1 = eng_delay.step([1.0, 0.0, 0.0, 0.0], dt=FIXED_CONTROL_DT)
    _, sd2 = eng_delay.step([1.0, 0.0, 0.0, 0.0], dt=FIXED_CONTROL_DT)
    eng_zero.step([1.0, 0.0, 0.0, 0.0], dt=FIXED_CONTROL_DT)
    eng_zero.step([1.0, 0.0, 0.0, 0.0], dt=FIXED_CONTROL_DT)
    assert eng_delay.vel[2] < eng_zero.vel[2] - 0.3

    # Step 3: delayed action [1, 0, 0, 0] finally arrives!
    vz_before = eng_delay.vel[2]
    _, sd3 = eng_delay.step([1.0, 0.0, 0.0, 0.0], dt=FIXED_CONTROL_DT)
    assert eng_delay.vel[2] > vz_before + 0.1
    assert "action_accel" in sd3 and sd3["action_accel"] >= 0.0

    # Reset clears queue cleanly
    eng_delay.reset(seed=7)
    assert len(eng_delay._action_queue) == 0
    assert len(eng_delay._obs_queue) == 0

    # Observation delay + noisy obs + wind masking while keeping ground truth in state_dict
    env_obs = _flat_env(
        sim2real_enabled=True,
        obs_delay_ms=delay_ms,
        use_noisy_obs=True,
        wind=(8.0, -4.0, 0.0),
    )
    eng_obs = PhysicsEngine(robot, env_obs)
    eng_obs._hide_wind_in_obs = True
    obs0 = eng_obs.reset(seed=11)
    assert np.allclose(obs0[12:15], 0.0)
    # Move sharply upward for 2 steps; delayed obs still reflects earlier AGL/pos while state_dict is ground truth
    obs1, sd1_o = eng_obs.step([1.0, 0.0, 0.0, 0.0], dt=FIXED_CONTROL_DT)
    obs2, sd2_o = eng_obs.step([1.0, 0.0, 0.0, 0.0], dt=FIXED_CONTROL_DT)
    obs3, sd3_o = eng_obs.step([1.0, 0.0, 0.0, 0.0], dt=FIXED_CONTROL_DT)
    assert np.allclose(obs3[12:15], 0.0)  # wind masked in obs
    assert abs(sd3_o["wind_mps"][0]) > 2.0  # ground truth preserved in state_dict
    assert np.allclose(obs1, obs0, atol=1e-6)  # exact 2-step delay
    assert np.allclose(obs2, obs0, atol=1e-6)
    assert not np.allclose(obs3, obs0, atol=1e-4)  # step-1 obs arrives at step 3
    assert sd3_o["sensors"]["latency_ms"] == pytest.approx(delay_ms, abs=0.1)


def test_sensor_suite_rotor_vibration_and_bias_drift() -> None:
    spec = SensorSuiteSpec(imu_accel_noise=0.01, imu_gyro_noise=0.001, baro_noise_m=0.05, gps_noise_m=0.1)
    s_quiet = SensorSuite(spec, seed=42)
    s_loud = SensorSuite(spec, seed=42)
    pos = np.array([0.0, 0.0, 5.0])
    vel = np.zeros(3)
    acc = np.zeros(3)
    q = np.array([1.0, 0.0, 0.0, 0.0])
    w = np.zeros(3)
    lidar = np.full(32, 15.0)

    quiet_gyros = []
    loud_gyros = []
    for _ in range(120):
        dq = s_quiet.measure(pos, vel, acc, q, w, 5.0, lidar, 25.0, motor_rpms=[0.0, 0.0, 0.0, 0.0], noise_scale=1.0, latency_ms=12.5)
        dl = s_loud.measure(pos, vel, acc, q, w, 5.0, lidar, 25.0, motor_rpms=[12000.0, 12000.0, 12000.0, 12000.0], noise_scale=1.0, latency_ms=25.0)
        quiet_gyros.append(dq["gyro_rads"])
        loud_gyros.append(dl["gyro_rads"])

    assert np.std(loud_gyros) > np.std(quiet_gyros) * 3.0
    assert dl["latency_ms"] == pytest.approx(25.0)
    assert dq["latency_ms"] == pytest.approx(12.5)
    assert dl["vibration_level"] > dq["vibration_level"]


def test_control_mixer_profile_airmode_and_anti_windup() -> None:
    base = get_default_robot()
    robot = base.model_copy(
        update={
            "control_profile": {
                "rate_kp": [12.0, 12.0, 7.0],
                "rate_ki": [2.0, 2.0, 1.0],
                "rate_kd": [0.4, 0.4, 0.2],
                "max_rate_rads": [5.0, 5.0, 3.0],
                "max_tilt_rad": 0.65,
                "d_lpf_hz": 25.0,
                "airmode_desat": True,
            }
        }
    )
    mixer = ControlMixer(robot)
    assert mixer.rate_kp[0] == pytest.approx(12.0)
    assert mixer.max_tilt_rad == pytest.approx(0.65)
    assert mixer.d_lpf_hz == pytest.approx(25.0)

    # Airmode desaturation: high collective + moderate roll moment exceeds 1.0 on upper rotors
    # but span <= 1.0, so collective shifts down preserving exact differential moment!
    weight_n = (robot.mass_kg + robot.payload_kg) * G0
    max_z = float(np.sum(np.maximum(0.0, mixer.B[2, :])))
    wrench_sat = np.array([0.0, 0.0, 0.96 * max_z, 1.4, 0.0, 0.0])
    u_raw = mixer._B_att_pinv @ wrench_sat
    assert float(np.max(u_raw)) > 1.0
    assert float(np.max(u_raw) - np.min(u_raw)) <= 1.0

    cmds_air = mixer._allocate_wrench_to_cmds(wrench_sat)
    u_air = cmds_air * cmds_air
    achieved_tx_air = float(np.dot(mixer.B[3, :], u_air))
    mixer.airmode_desat = False
    cmds_noair = mixer._allocate_wrench_to_cmds(wrench_sat)
    achieved_tx_noair = float(np.dot(mixer.B[3, :], cmds_noair * cmds_noair))
    assert achieved_tx_air == pytest.approx(1.4, rel=1e-3)
    assert achieved_tx_air > achieved_tx_noair + 0.05

    # Huge roll demand saturates span > 1.0 -> anti-windup freezes integrator on roll axis!
    mixer.airmode_desat = True
    huge_wrench = np.array([0.0, 0.0, weight_n, 20.0, 0.0, 0.0])
    mixer._allocate_wrench_to_cmds(huge_wrench)
    assert bool(mixer._saturated_axes[0]) is True
    i_before = float(mixer._rate_integral[0])
    mixer._body_rate_pid(np.array([5.0, 0.0, 0.0]), np.zeros(3), dt=0.05)
    assert float(mixer._rate_integral[0]) == pytest.approx(i_before)


def test_adaptive_control_uses_structure_and_control_profiles() -> None:
    base = get_default_robot().model_copy(update={"structure_profile": {}, "control_profile": {}})
    env = _flat_env()
    c_base, sum_base = derive_context_control_config(base, env, task="obstacle_avoidance")
    assert sum_base["structure_profile_used"] is False

    ducted = base.model_copy(
        update={
            "structure_profile": {"prop_guard": True, "foldable": True, "wind_rating_mps": 14.0},
            "control_profile": {"flight_stack": "betaflight", "max_tilt_rad": 0.62},
        }
    )
    c_prof, sum_prof = derive_context_control_config(ducted, env, task="obstacle_avoidance")
    assert sum_prof["structure_profile_used"] is True
    assert sum_prof["control_profile_used"] is True
    assert c_prof.cbf_safety_dist_m < c_base.cbf_safety_dist_m
    assert c_prof.kp_att > c_base.kp_att
    assert c_prof.max_yaw_rate_radps > c_base.max_yaw_rate_radps
    assert c_prof.k_wind > c_base.k_wind


def test_domain_randomizer_expanded_fields_and_presets() -> None:
    base_robot = get_default_robot()
    base_env = _flat_env()
    dr = DomainRandomizer()

    std_cfg = DomainRandomizer.sim2real_preset("standard")
    agg_cfg = DomainRandomizer.sim2real_preset("aggressive")
    assert std_cfg.enabled is True and std_cfg.hide_wind_in_obs is True
    assert agg_cfg.action_delay_ms_range[1] > std_cfg.action_delay_ms_range[1]
    assert agg_cfg.drag_scale_range[1] > std_cfg.drag_scale_range[1]
    with pytest.raises(ValueError):
        DomainRandomizer.sim2real_preset("unknown")

    r_out, e_out, params = dr.randomize_instance(base_robot, base_env, cfg=std_cfg, env_id=3, episode_idx=5)
    for k in (
        "com_offset_m",
        "inertia_scale",
        "motor_kt_scale",
        "motor_tau_scale",
        "drag_scale",
        "action_delay_ms",
        "sensor_noise_scale",
        "friction_scale",
        "hide_wind_in_obs",
    ):
        assert k in params

    # Inputs untouched
    assert base_robot.com_offset_m == [0.0, 0.0, 0.0]
    assert base_env.physics.action_delay_ms == 0.0
    assert e_out.physics.action_delay_ms == pytest.approx(params["action_delay_ms"])
    assert params["hide_wind_in_obs"] is True


def test_reward_includes_optional_action_accel_softly() -> None:
    rc = RewardConfig(jerk_weight=0.2)
    s_base = {"dist_goal_m": 5.0, "velocity": [0.0, 0.0, 0.0], "quaternion": [1.0, 0.0, 0.0, 0.0], "jerk": 0.4}
    s_acc = dict(s_base, action_accel=0.8)
    r_base, b_base = compute_reward(rc, 5.0, s_base)
    r_acc, b_acc = compute_reward(rc, 5.0, s_acc)
    assert b_acc["jerk"] < b_base["jerk"]
    assert r_acc < r_base
    assert (r_base - r_acc) == pytest.approx(0.2 * 0.25 * 0.8, abs=1e-4)


def test_sysid_recovers_injected_drag_and_delay_and_handles_byod() -> None:
    nominal_robot = get_default_robot()
    true_drag_scale = 2.4
    true_delay_steps = 2
    true_delay_ms = true_delay_steps * FIXED_CONTROL_DT * 1000.0

    true_robot = nominal_robot.model_copy(
        update={"drag_coeffs": [c * true_drag_scale for c in nominal_robot.drag_coeffs]}
    )
    nominal_env = _flat_env()
    true_env = _flat_env(action_delay_ms=true_delay_ms)

    eng = PhysicsEngine(true_robot, true_env)
    eng.reset(seed=123)
    # Give initial horizontal speed so drag creates a strong velocity signature
    eng.vel = np.array([6.0, -3.0, 0.0], dtype=np.float64)

    rows: List[Dict[str, Any]] = []
    for k in range(55):
        act = [
            0.55 * math.sin(k * 0.35),
            0.2 * math.cos(k * 0.25),
            0.25 * math.sin(k * 0.4),
            0.0,
        ]
        prev_sd = eng.get_state_dict()
        _, nxt_sd = eng.step(act, dt=FIXED_CONTROL_DT)
        rows.append(
            {
                "episode": 0,
                "action": act,
                "state": prev_sd,
                "next_state": nxt_sd,
                "dt": FIXED_CONTROL_DT,
                "done": False,
            }
        )

    audit = fit_sysid_from_transitions(nominal_robot, nominal_env, rows)
    assert audit["sample_count"] == 55
    assert 0.0 <= audit["sim2real_score"] <= 100.0
    assert audit["fitted_rmse_vel"] < audit["baseline_rmse_vel"]
    assert audit["improvement_pct"] > 30.0
    assert audit["estimated_delay_ms"] == pytest.approx(true_delay_ms, abs=10.0)
    assert audit["fitted_params"]["drag_scale"] > 1.7
    assert set(audit["gap_breakdown"].keys()) == {
        "aerodynamics",
        "actuator_lag",
        "latency",
        "sensor_noise",
        "control_authority",
    }
    assert "drag_coeffs" in audit["recommended_robot_patch"]
    assert "action_delay_ms_range" in audit["recommended_dr_config"]

    # Arbitrary user BYOD tabular rows (no nested state/next_state dicts)
    byod_rows = [
        {"x": 0.0, "y": 0.0, "z": 5.0, "vx": 1.0, "vy": 0.0, "vz": 0.0, "throttle": 0.1, "roll": 0.0, "pitch": 0.2, "yaw": 0.0, "t": 0.0},
        {"x": 0.03, "y": 0.0, "z": 5.0, "vx": 1.05, "vy": 0.0, "vz": 0.02, "throttle": 0.1, "roll": 0.0, "pitch": 0.2, "yaw": 0.0, "t": 0.033},
        {"x": 0.06, "y": 0.0, "z": 5.0, "vx": 1.09, "vy": 0.0, "vz": 0.04, "throttle": 0.0, "roll": 0.0, "pitch": 0.1, "yaw": 0.0, "t": 0.066},
        {"x": 0.10, "y": 0.0, "z": 5.0, "vx": 1.11, "vy": 0.0, "vz": 0.05, "throttle": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "t": 0.099},
    ]
    byod_audit = fit_sysid_from_transitions(nominal_robot, nominal_env, byod_rows)
    assert byod_audit["sample_count"] == 3
    assert 0.0 <= byod_audit["sim2real_score"] <= 100.0

    # Empty input handled gracefully
    empty_audit = fit_sysid_from_transitions(nominal_robot, nominal_env, [])
    assert empty_audit["sample_count"] == 0
    assert empty_audit["improvement_pct"] == 0.0
