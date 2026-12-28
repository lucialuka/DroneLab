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
from backend.physics.control_mixer import ControlMixer, compute_allocation_matrix
from backend.physics.engine import PhysicsEngine
from backend.physics.propulsion import motor_target_speed
from backend.physics.sensors import SensorSuite
from backend.rl.domain_rand import DomainRandomizer
from backend.rl.reward import compute_reward
from backend.rl.sysid import fit_sysid_from_transitions
from backend.schemas.models import (
    ActuatorSpec,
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


def test_nanobench_firmware_windows_use_elapsed_time_across_a_dropped_frame() -> None:
    from backend.scripts.benchmark_nanobench_firmware import tracking_window

    timestamps = np.delete(np.arange(1501) * 0.01, 1100)
    valid = np.ones(len(timestamps), dtype=bool)
    history, start, end = tracking_window(timestamps, valid, valid, 12.0)
    assert timestamps[start] - timestamps[history] == pytest.approx(2.0)
    assert timestamps[end] - timestamps[start] == pytest.approx(12.0)
    assert end - start == 1199

    short = timestamps[:850]
    with pytest.raises(ValueError, match="14 airborne seconds"):
        tracking_window(short, valid[:len(short)], valid[:len(short)], 12.0)


def test_nanobench_altitude_integrals_recover_the_pre_handoff_controller_state() -> None:
    from backend.scripts.nanobench_altitude import fit_altitude_integrals

    time = np.arange(201) * 0.01
    target = 1.0 + 0.02 * np.sin(2.0 * time)
    altitude = 1.02 + 0.02 * np.sin(3.0 * time)
    speed = 0.06 * np.cos(3.0 * time)
    initial_position, initial_velocity = 0.28, -0.31
    position_integral, velocity_integral = initial_position, initial_velocity
    hover_thrust = 58956.0
    recorded = []
    for target_z, z, vz in zip(target, altitude, speed):
        error = target_z - z
        position_integral += 0.01 * error
        velocity_error = 2.0 * error + 0.5 * position_integral - vz
        velocity_integral += 0.01 * velocity_error
        recorded.append(hover_thrust + 1000.0 * (25.0 * velocity_error + 15.0 * velocity_integral))

    restored = fit_altitude_integrals(target, altitude, speed, np.array(recorded), hover_thrust)
    assert restored.position_integral_m_s == pytest.approx(initial_position, abs=0.005)
    assert restored.velocity_integral_m == pytest.approx(initial_velocity, abs=0.005)
    assert restored.prefix_thrust_rmse < 30.0


def test_nanobench_motor_log_reconstruction_preserves_collective_and_is_causal() -> None:
    from backend.schemas.models import RobotSpec
    from backend.scripts.nanobench_motor_log import MotorLogCalibration, RotorMoments

    profile = ROOT / "docs/sim2real/nanobench-closed-loop.robotspec.json"
    model = RotorMoments(RobotSpec.model_validate_json(profile.read_text()))
    slow_gains = (0.08, 0.09, 0.0)
    calibration = MotorLogCalibration(0.07, 0.045, (1.0, 1.0, 0.0), slow_gains)
    speeds = np.tile(model.rated_speeds * [0.62, 0.68, 0.72, 0.70], (50, 1))
    speeds[25:] = model.rated_speeds * [0.98, 0.95, 1.0, 0.98]
    restored = model.reconstruct(speeds, 0.005, calibration)
    raw_wrench = model.wrench(speeds)
    restored_wrench = model.wrench(restored)

    np.testing.assert_allclose(restored_wrench[:, 0], raw_wrench[:, 0], atol=1e-12)
    np.testing.assert_allclose(restored_wrench[:25, 1:], raw_wrench[:25, 1:] * slow_gains, atol=1e-12)
    np.testing.assert_allclose(restored[:25], model.reconstruct(speeds[:25], 0.005, calibration))
    assert np.all((restored >= 0) & (restored <= model.rated_speeds))


@pytest.mark.parametrize("forecast", [False, True], ids=["constant", "load"])
def test_nanobench_firmware_forecasts_ignore_post_handoff_voltage(monkeypatch, forecast: bool) -> None:
    from types import SimpleNamespace

    import pandas as pd

    from backend.schemas.models import RobotSpec
    from backend.scripts import benchmark_nanobench_firmware as benchmark
    from backend.scripts.nanobench_battery import BatteryFit

    class FixedDutyController:
        def __init__(self, *args, **kwargs) -> None:
            self.control = SimpleNamespace(thrust=50000.0)

        def step(self, *args) -> np.ndarray:
            return np.full(4, 0.8)

    monkeypatch.setattr(benchmark, "FirmwarePID", FixedDutyController)
    profile = ROOT / "docs/sim2real/nanobench-yaw.robotspec.json"
    robot = RobotSpec.model_validate_json(profile.read_text())
    data = pd.DataFrame({
        "t": np.arange(241) * 0.01,
        "px": 0.0, "py": 0.0, "pz": 1.0,
        "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0,
        "vx": 0.0, "vy": 0.0, "vz": 0.0,
        **{f"w{axis}_vicon": 0.0 for axis in "xyz"},
        **{f"motor_motor_{motor}": 0.8 * benchmark.PWM_MAX for motor in benchmark.MOTOR_NAMES},
        "sp_ctrltarget_x": 0.0, "sp_ctrltarget_y": 0.0, "sp_ctrltarget_z": 1.0,
        "sp_ctrltarget_yaw": 0.0, "pwr_pm_vbat": 3.6,
    })
    supply = BatteryFit(0.3, 0.00065) if forecast else "constant"
    before = benchmark.flight(None, robot, data, 0.0, 0.2, voltage_source=supply)
    data.loc[data["t"] > 2.0, "pwr_pm_vbat"] = 3.1
    after = benchmark.flight(None, robot, data, 0.0, 0.2, voltage_source=supply)
    assert before["failure"] is after["failure"] is None
    assert after["voltage_range_v"] == before["voltage_range_v"]
    assert after["position_gap_rmse_m"] == before["position_gap_rmse_m"]
    assert after["voltage_gap_rmse_v"] > before["voltage_gap_rmse_v"] + 0.4


def test_nanobench_thrust_calibration_recovers_the_hover_force() -> None:
    import pandas as pd

    from backend.physics.constants import RHO_STD
    from backend.physics.engine import PhysicsEngine
    from backend.schemas.models import RobotSpec
    from backend.scripts.benchmark_nanobench import lab_environment
    from backend.scripts.calibrate_nanobench_thrust import (
        fit_thrust_gain,
        measure_vertical_acceleration,
        scale_propulsion,
    )

    profile = ROOT / "docs/sim2real/nanobench.robotspec.json"
    reference = RobotSpec.model_validate_json(profile.read_text())
    engine = PhysicsEngine(reference, lab_environment())
    voltage, duty = 3.2, 0.90
    log = pd.DataFrame({
        "t": np.arange(201) / 100.0, "pz": 1.0, "qw": 1.0, "pwr_pm_vbat": voltage,
        **dict.fromkeys("px py vx vy vz qx qy qz wx_vicon wy_vicon wz_vicon".split(), 0.0),
        **{f"imu_gyro_{axis}": 0.0 for axis in "xyz"},
        **{f"motor_motor_m{i}": duty * 65535 for i in range(1, 5)},
    })
    expected_thrust = sum(
        act.thrust_coeff_kt * (act.max_rpm * np.pi / 30) ** 2
        * (duty * voltage / reference.battery.max_voltage_v) ** (2 * act.pwm_speed_exponent)
        for act in reference.actuators
    ) * (engine._effective_rho / RHO_STD)
    evidence = measure_vertical_acceleration(log, reference, 0.0, 2.0)
    gain = fit_thrust_gain(evidence)
    np.testing.assert_allclose(gain, engine.total_mass * engine.env.physics.gravity_mps2 / expected_thrust)
    assert evidence.rmse(gain) < 1e-10
    calibrated = scale_propulsion(reference, gain)
    assert calibrated.actuators[0].thrust_coeff_kt == pytest.approx(reference.actuators[0].thrust_coeff_kt * gain)
    assert calibrated.actuators[0].torque_coeff_kq == pytest.approx(reference.actuators[0].torque_coeff_kq * gain)


@pytest.mark.parametrize("flapping_moment", [None, (0.0012, 0.0017)])
def test_nanobench_rollout_fit_matches_production_dynamics(flapping_moment) -> None:
    from backend.schemas.models import RobotSpec
    from backend.scripts.benchmark_nanobench import HORIZONS, SUBSTEPS, WIND, lab_environment
    from backend.scripts.refine_nanobench import SUBSTEP, BatchReplay, ReplayBatch, apply_parameters

    profile = ROOT / "docs/sim2real/nanobench.robotspec.json"
    reference = RobotSpec.model_validate_json(profile.read_text())
    reference.rotor_flapping_moment_s = flapping_moment
    params = np.array([0.2, -0.3, 0.3, 0.2, 0.4, 0.5, 0.6])
    env = lab_environment()
    refined = apply_parameters(reference, params)
    assert refined.actuators == reference.actuators
    assert refined.inertia_matrix[2] == reference.inertia_matrix[2]

    engine = PhysicsEngine(refined, env)
    engine.pos = np.array([0.3, -0.2, 2.5])
    engine.vel = np.array([0.18, -0.22, 0.08])
    engine.quat = _quat_from_euler(0.1, -0.12, 0.55)
    engine.omega = np.array([0.24, -0.37, 0.18])
    initial = np.concatenate((engine.pos, engine.vel, engine.quat, engine.omega))
    ticks = np.arange(max(HORIZONS) * SUBSTEPS)
    rotor_speeds = 1640.0 + 45.0 * np.sin(0.07 * ticks[:, None] + np.arange(4))
    observed = []
    sample_ticks = {step * SUBSTEPS for step in HORIZONS}
    for tick, speeds in enumerate(rotor_speeds, start=1):
        engine.motor_omegas[:] = speeds
        engine._integrate_rigid_body(SUBSTEP, WIND)
        if tick in sample_ticks:
            observed.append(np.concatenate((engine.pos, engine.vel, engine.quat, engine.omega)))

    batch = ReplayBatch(initial[None], np.array([observed]), rotor_speeds[:, None])
    errors = BatchReplay(batch, PhysicsEngine(reference, env))(params)
    assert np.linalg.norm(errors[..., :3], axis=-1).max() < 1e-3
    assert np.linalg.norm(errors[..., 3:9], axis=-1).max() < 2e-3
    assert np.linalg.norm(errors[..., 9:], axis=-1).max() < 2e-3


@pytest.mark.parametrize(("decay_s", "tilt_only"), [(None, False), (0.12, False), (0.12, True)])
def test_crazyflie_trim_uses_only_pre_handoff_poses(decay_s: float | None, tilt_only: bool) -> None:
    from dataclasses import replace

    from scipy.spatial.transform import Rotation

    from backend.scripts.benchmark_crazyflie_dynamics import Flight, trim_per_thrust
    from backend.scripts.benchmark_crazyflie_rpm import MotorCapture

    robot = get_robot_by_id("crazyflie_21")
    assert robot is not None
    robot.rotor_flapping_moment_s = (0.0012, 0.0017)
    robot.angular_drag_nm_per_radps = (4e-5, 6e-5, 2e-5)
    t = np.linspace(0, 0.5, 251)
    pose_t = np.linspace(0, 0.5, 11)
    motor_capture = MotorCapture(t, np.ones((len(t), 4)), np.ones((len(t), 4)),
                                 np.ones(len(t), dtype=bool), np.zeros(len(t)), {})
    rates = np.column_stack((np.zeros((len(t), 2)), 3.0 * t ** 2))
    flight = Flight(motor_capture, rates, np.tile([0.6, 0.3, 0.0], (len(t), 1)),
                    pose_t, np.zeros((len(pose_t), 3)), Rotation.identity(len(pose_t)))
    handoff = 0.228
    modified_yaw = np.where(pose_t > handoff, 0.8, 0.0)
    modified = replace(flight, rotation=Rotation.from_euler("z", modified_yaw[:, None]))
    speeds = np.full((len(t), 4), 2000.0)
    before = trim_per_thrust(flight, robot, Rotation.identity(), speeds, 0.05, handoff, decay_s=decay_s, tilt_only=tilt_only)
    after = trim_per_thrust(modified, robot, Rotation.identity(), speeds, 0.05, handoff, decay_s=decay_s, tilt_only=tilt_only)
    np.testing.assert_array_equal(before, after)
    if tilt_only:
        uniform = trim_per_thrust(flight, robot, Rotation.identity(), speeds, 0.05, handoff)
        assert before[2] == pytest.approx(uniform[2])


def test_crazyflie_thrust_calibration_uses_only_recent_airborne_samples() -> None:
    from scipy.spatial.transform import Rotation

    from backend.scripts.benchmark_crazyflie_dynamics import Flight
    from backend.scripts.benchmark_crazyflie_force_trim import recent_thrust_scale
    from backend.scripts.benchmark_crazyflie_rpm import MotorCapture
    from backend.scripts.benchmark_crazyflie_sparse_rpm import MotorInputs

    robot = get_robot_by_id("crazyflie_21")
    assert robot is not None
    t = np.arange(12) / 20.0
    speed = np.full((len(t), 4), 1800.0)
    predicted = 1800.0 ** 2 * sum(motor.thrust_coeff_kt for motor in robot.actuators) / (robot.mass_kg + robot.payload_kg)
    airborne = np.ones(len(t), dtype=bool)
    airborne[7] = False
    observed = np.where((t >= 0.15) & (t < 0.4) & airborne, 1.08 * predicted, 3.0 * predicted)
    capture = MotorCapture(t, speed, speed, airborne, observed, {})
    zeros = np.zeros((len(t), 3))
    flight = Flight(capture, zeros, zeros, t, zeros, Rotation.identity(len(t)))
    inputs = MotorInputs(t, speed, speed, np.ones_like(speed, dtype=bool), airborne, 0.0)

    assert recent_thrust_scale(flight, robot, inputs, speed, 0.0, 0.4) == pytest.approx(1.08)


def test_recent_tilt_fit_recovers_moment_response_alongside_trim() -> None:
    from scipy.integrate import cumulative_trapezoid

    from backend.scripts.benchmark_crazyflie_dynamics import TorqueHistory
    from backend.scripts.benchmark_crazyflie_force_trim import fit_tilt_response, scale_tilt_arms

    time = np.linspace(0.0, 0.75, 376)
    inertia = np.array([2.3e-5, 2.5e-5, 2.2e-5])
    thrust = 0.34 + 0.04 * np.sin(5.0 * time)
    rotor_moment = thrust[:, None] * np.column_stack((0.008 * np.sin(23.0 * time),
                                                      0.007 * np.cos(18.0 * time), np.zeros_like(time)))
    true_response = np.array([1.18, 0.88, 1.0])
    trim = thrust[:, None] * np.array([0.001, -0.002, 0.0])
    rate = cumulative_trapezoid((rotor_moment * true_response + trim) / inertia, time, axis=0, initial=0.0)
    fitted = fit_tilt_response(TorqueHistory(time, rate, inertia, thrust, rotor_moment, rotor_moment))
    np.testing.assert_allclose(fitted, true_response[:2], atol=0.006)

    robot = get_robot_by_id("crazyflie_21")
    assert robot is not None
    original, _ = compute_allocation_matrix(robot)
    calibrated, _ = compute_allocation_matrix(scale_tilt_arms(robot, fitted))
    np.testing.assert_allclose(calibrated[3:5], fitted[:, None] * original[3:5])
    np.testing.assert_array_equal(calibrated[[0, 1, 2, 5]], original[[0, 1, 2, 5]])


def test_measured_rpm_replay_accepts_constant_voltage_and_skips_dropout() -> None:
    from scipy.spatial.transform import Rotation

    from backend.scripts.benchmark_crazyflie_aerodynamics import measured_rpm_windows
    from backend.scripts.benchmark_crazyflie_dynamics import Flight
    from backend.scripts.benchmark_crazyflie_rpm import MOTORS, MotorCapture

    t = np.arange(8) * 0.125
    signals = {"timestamp": t * 1000, "pm.vbatMV": np.full(len(t), 3800),
               "stateEstimate.z": np.ones(len(t)), "acc.z": np.ones(len(t))}
    for motor in MOTORS:
        signals[f"pwm.{motor}_pwm"] = np.full(len(t), 42000)
        signals[f"rpm.{motor}"] = np.full(len(t), 12000)
    signals[f"rpm.{MOTORS[0]}"][2] = 0
    events = {"fixedFrequency": signals}
    with pytest.raises(ValueError, match="needs airborne motor and battery measurements"):
        MotorCapture.from_events(events, "constant_voltage")

    capture = MotorCapture.from_events(events, "constant_voltage", measured_rpm_only=True)
    zeros = np.zeros((len(t), 3))
    flight = Flight(capture, zeros, zeros, t, zeros, Rotation.identity(len(t)))
    np.testing.assert_array_equal(measured_rpm_windows(flight, 0.25), [0.375, 0.625])


def test_motor_speed_audit_recovers_half_speed_readings_without_editing_capture() -> None:
    from scipy.spatial.transform import Rotation

    from backend.scripts.benchmark_crazyflie_aerodynamics import audit_rpm
    from backend.scripts.benchmark_crazyflie_dynamics import RAD_PER_RPM, Flight
    from backend.scripts.benchmark_crazyflie_rpm import MotorCapture
    from backend.scripts.benchmark_nanobench import CATALOG_TO_LOG_ORDER

    robot = get_robot_by_id("crazyflie_21")
    assert robot is not None
    motors = [robot.actuators[i] for i in CATALOG_TO_LOG_ORDER]
    t = np.arange(8) * 0.125
    target = np.full((len(t), 4), 0.65)
    rpm = target * [motor.max_rpm for motor in motors]
    total_thrust = np.sum((rpm * RAD_PER_RPM) ** 2 * [motor.thrust_coeff_kt for motor in motors], axis=1)
    specific_force = total_thrust / (robot.mass_kg + robot.payload_kg)
    observed = rpm.copy()
    observed[:, 0] *= 0.5
    capture = MotorCapture(t, target, observed, np.ones(len(t), dtype=bool), specific_force, {})
    zeros = np.zeros((len(t), 3))
    flight = Flight(capture, zeros, zeros, t, zeros, Rotation.identity(len(t)))

    corrected, diagnostics = audit_rpm(flight, robot)
    np.testing.assert_allclose(corrected, rpm)
    np.testing.assert_allclose(capture.rpm[:, 0], rpm[:, 0] * 0.5)
    assert diagnostics["rpm_scale_in_firmware_order"] == [2.0, 1.0, 1.0, 1.0]
    assert diagnostics["audited_vertical_specific_force_rmse_mps2"] < 1e-8

    capture.rpm = rpm
    corrected, diagnostics = audit_rpm(flight, robot)
    np.testing.assert_allclose(corrected, rpm)
    assert diagnostics["rpm_scale_in_firmware_order"] == [1.0, 1.0, 1.0, 1.0]


def test_sparse_gain_fit_uses_sibling_motors_and_excludes_future_observations() -> None:
    from backend.scripts.benchmark_crazyflie_sparse_rpm import MotorInputs

    t = np.arange(6, dtype=float)
    reference = np.array([30000.0, 31000.0, 32000.0, 33000.0])
    state = np.full((len(t), 4), 0.65)
    available = np.ones_like(state, dtype=bool)
    available[:, 0] = False
    rpm = state * (reference * 0.9)
    inputs = MotorInputs(t, state, rpm.copy(), available, np.ones(len(t), dtype=bool), 1.0)
    inputs.rpm[t >= 3.0] *= 2.0

    result, counts = inputs.gains(available, reference, 0.0, 3.0)
    np.testing.assert_allclose(result, reference * 0.9)
    np.testing.assert_array_equal(counts, [0, 3, 3, 3])
    fallback, _ = inputs.gains(np.zeros_like(available), reference, 0.0, 3.0)
    np.testing.assert_array_equal(fallback, reference)


def test_command_windows_accept_pwm_with_missing_rpm_channels() -> None:
    from scipy.spatial.transform import Rotation

    from backend.scripts.benchmark_crazyflie_aerodynamics import covered_windows, measured_rpm_windows
    from backend.scripts.benchmark_crazyflie_dynamics import Flight
    from backend.scripts.benchmark_crazyflie_rpm import MOTORS, MotorCapture

    t = np.arange(8) * 0.125
    signals = {"timestamp": t * 1000, "pm.vbatMV": np.full(len(t), 3700),
               "stateEstimate.z": np.ones(len(t)), "acc.z": np.ones(len(t))}
    for motor in MOTORS:
        signals[f"pwm.{motor}_pwm"] = np.full(len(t), 42000)

    capture = MotorCapture.from_events({"fixedFrequency": signals}, "no_tachometer", command_replay=True)
    zeros = np.zeros((len(t), 3))
    flight = Flight(capture, zeros, zeros, t, zeros, Rotation.identity(len(t)))
    assert len(measured_rpm_windows(flight, 0.5)) == 0
    np.testing.assert_array_equal(covered_windows(flight, 0.5, capture.command_airborne, 0.125), [0.125])


@pytest.mark.parametrize("robot_id", ["crazyflie_21", "crazyflie_21_brushless"])
def test_crazyflie_yaw_reaction_matches_firmware_motor_positions(robot_id: str) -> None:
    from backend.scripts.benchmark_nanobench import CATALOG_TO_LOG_ORDER

    robot = get_robot_by_id(robot_id)
    assert robot is not None
    engine = PhysicsEngine(robot, _flat_env())
    axes = np.sign([robot.actuators[i].position[:2] for i in CATALOG_TO_LOG_ORDER])
    np.testing.assert_array_equal(axes, [[1, -1], [-1, -1], [-1, 1], [1, 1]])
    spins = [robot.actuators[i].spin_direction for i in CATALOG_TO_LOG_ORDER]
    np.testing.assert_array_equal(spins, [1, -1, 1, -1])
    allocation, _ = compute_allocation_matrix(robot)
    np.testing.assert_array_equal(np.sign(allocation[5, CATALOG_TO_LOG_ORDER]), [-1, 1, -1, 1])

    yaw_moments = []
    for index in CATALOG_TO_LOG_ORDER:
        rotor_speeds = np.zeros(4)
        rotor_speeds[index] = 1000.0
        _, torque, _ = engine._compute_forces_and_torques(
            engine.pos, engine.vel, engine.quat, engine.omega, rotor_speeds, np.zeros(3),
        )
        yaw_moments.append(torque[2])
    np.testing.assert_array_equal(np.sign(yaw_moments), [-1, 1, -1, 1])


def test_rate_controller_uses_validated_small_airframe_inertia() -> None:
    robot = get_robot_by_id("crazyflie_21")
    assert robot is not None
    robot.control_profile = {**(robot.control_profile or {}), "rate_ki": 0.0, "rate_kd": 0.0}
    engine = PhysicsEngine(robot, _flat_env())
    action = np.array([0.0, 0.0, 0.0, 0.02])

    for scale in (1.0, 2.0):
        scaled = robot.model_copy(update={"inertia_matrix": (np.asarray(robot.inertia_matrix) * scale).tolist()})
        engine.set_robot(scaled)
        commands = engine.mixer.mix(action, engine.quat, engine.omega, FIXED_CONTROL_DT)
        yaw_torque = engine.mixer.B[5] @ np.square(commands)
        requested = engine._I[2, 2] * engine.mixer.rate_kp[2] * engine.mixer.max_rate_rads[2] * action[3]
        assert yaw_torque == pytest.approx(requested, rel=1e-6)


@pytest.mark.parametrize("mode", ["ctbr", "attitude"])
def test_flight_allocator_uses_local_gravity_and_air_density(mode: str) -> None:
    robot = get_robot_by_id("crazyflie_21")
    assert robot is not None
    robot.control_mode = mode
    engine = PhysicsEngine(robot, _flat_env())
    low_density = _flat_env(air_density=0.8 * RHO_STD, gravity_mps2=0.9 * G0)
    engine.set_environment(low_density)

    def hover_force() -> float:
        commands = engine.mixer.mix(np.zeros(4), engine.quat, engine.omega, FIXED_CONTROL_DT)
        speeds = commands * np.array([act.max_rpm * np.pi / 30 for act in robot.actuators])
        force, _, _ = engine._compute_forces_and_torques(
            engine.pos, engine.vel, engine.quat, engine.omega, speeds, np.zeros(3),
        )
        return float(force[2])

    assert hover_force() == pytest.approx(0.0, abs=1e-8)
    unscaled = _flat_env(air_density=0.8 * RHO_STD, gravity_mps2=0.9 * G0, air_density_thrust_scaling=False)
    engine.set_environment(unscaled)
    assert hover_force() == pytest.approx(0.0, abs=1e-8)


def test_nanodrone_mass_inertia_and_linear_drag_survive_simulation_and_randomization() -> None:
    robot = get_robot_by_id("crazyflie_21")
    assert robot is not None
    robot.linear_drag_n_per_mps = (0.01, 0.0, 0.02)
    env = _flat_env()
    engine = PhysicsEngine(robot, env)
    assert engine.total_mass == pytest.approx(0.042)
    np.testing.assert_allclose(engine._I, robot.inertia_matrix)

    wind = np.array([1.0, 0.0, 0.0])
    velocity = np.array([3.0, 0.0, -4.0])
    at_rest = np.zeros(len(robot.actuators))
    force, _, _ = engine._compute_forces_and_torques(engine.pos, velocity, engine.quat, engine.omega, at_rest, wind)
    robot.linear_drag_n_per_mps = None
    quadratic_force, _, _ = engine._compute_forces_and_torques(
        engine.pos, velocity, engine.quat, engine.omega, at_rest, wind,
    )
    np.testing.assert_allclose(force - quadratic_force, [-0.02, 0.0, 0.08])

    robot.linear_drag_n_per_mps = (0.01, 0.0, 0.02)
    config = DomainRandomizationConfig(
        enabled=True, mass_scale_range=[0.75, 0.75], drag_scale_range=[1.2, 1.2], motor_kt_scale_range=[0.8, 0.8],
    )
    randomized, randomized_env, _ = DomainRandomizer().randomize_instance(robot, env, config)
    assert PhysicsEngine(randomized, randomized_env).total_mass == pytest.approx(0.0315)
    assert randomized.linear_drag_n_per_mps == pytest.approx((0.012, 0.0, 0.024))
    assert randomized.actuators[0].torque_coeff_kq == pytest.approx(
        0.8 * robot.actuators[0].torque_coeff_kq, rel=1e-9, abs=1e-16,
    )


def test_calibrated_pwm_uses_terminal_voltage_at_partial_duty() -> None:
    motor = ActuatorSpec(max_rpm=12000, pwm_speed_exponent=0.85)
    rated_speed = 12000 * 2.0 * math.pi / 60.0
    voltage_fraction = 3.36 / 4.2
    half_pwm = motor_target_speed(motor, 0.5, 3.36, 3.7, 4.2, raw_pwm=True)
    assert half_pwm == pytest.approx(rated_speed * (0.5 * voltage_fraction) ** 0.85)
    assert half_pwm < motor_target_speed(motor, 0.5, 4.2, 3.7, 4.2, raw_pwm=True)
    assert motor_target_speed(motor, 0.5, 3.36, 3.7, 4.2) == pytest.approx(0.5 * rated_speed)
    assert motor_target_speed(motor, 1.0, 3.36, 3.7, 4.2) == pytest.approx(rated_speed * voltage_fraction ** 0.85)


def test_calibrated_pwm_can_use_independent_duty_and_voltage_exponents() -> None:
    motor = ActuatorSpec(max_rpm=12000, pwm_speed_exponent=0.7, voltage_speed_exponent=0.6)
    rated_speed = 12000 * 2.0 * math.pi / 60.0
    ceiling = rated_speed * 0.8 ** 0.6
    assert motor_target_speed(motor, 0.5, 3.36, 3.7, 4.2, raw_pwm=True) == pytest.approx(0.5 ** 0.7 * ceiling)
    assert motor_target_speed(motor, 1.0, 3.36, 3.7, 4.2) == pytest.approx(ceiling)
    assert motor_target_speed(motor, 0.5, 3.36, 3.7, 4.2) == pytest.approx(0.5 * rated_speed)
    assert motor_target_speed(motor, 1.0, 3.36, 3.7, 4.2, thermal_speed_limit=0.9) == pytest.approx(0.9 * ceiling)


def test_calibrated_rotational_drag_opposes_body_rates() -> None:
    robot = get_robot_by_id("crazyflie_21")
    assert robot is not None
    robot.angular_drag_nm_per_radps = (0.001, 0.002, 0.003)
    engine = PhysicsEngine(robot, _flat_env())
    zero = np.zeros(3)
    omega = np.array([1.0, -2.0, 3.0])
    _, torque, _ = engine._compute_forces_and_torques(
        engine.pos, zero, engine.quat, omega, np.zeros(len(robot.actuators)), zero,
    )
    assert torque == pytest.approx([-0.001, 0.004, -0.009])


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


def test_recorded_motor_lag_matches_engine_rise_and_fall() -> None:
    from backend.scripts.benchmark_crazyflie_high_rate import motor_state
    from backend.scripts.benchmark_crazyflie_motor_response import FALL_S, RISE_S, with_motor_response

    robot = with_motor_response(get_default_robot(), RISE_S, FALL_S)
    engine = PhysicsEngine(robot, _flat_env(asymmetric_motor_lag=True))
    engine.battery_voltage_v = robot.battery.nominal_voltage_v
    commands = np.array([0.0, 0.63, 0.12, 0.6, 0.0, 0.0])
    times = np.array([0.0, 0.012, 0.035, 0.048, 0.062, 0.090])
    engine.motor_omegas[:] = 0.0
    omega_max = robot.actuators[0].max_rpm * (2.0 * math.pi / 60.0)
    replay = motor_state(times, commands, RISE_S, fall_tau_s=FALL_S)
    for index, dt in enumerate(np.diff(times)):
        engine._rk4_substep(float(dt), np.zeros(3), np.full(len(robot.actuators), commands[index]))
        assert engine.motor_omegas[0] / omega_max == pytest.approx(replay[index + 1], abs=1e-12)

    symmetric = motor_state(times, commands, RISE_S)
    np.testing.assert_array_equal(symmetric, motor_state(times, commands, RISE_S, fall_tau_s=RISE_S))
    assert replay[-1] > symmetric[-1]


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


def test_short_action_delay_reaches_the_mixer_at_a_physics_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = PhysicsEngine(get_default_robot(), _flat_env(action_delay_ms=12.0))
    applied = []
    mix = engine.mixer.mix

    def record_action(action, quat, omega, dt):
        applied.append(float(action[0]))
        return mix(action, quat, omega, dt)

    monkeypatch.setattr(engine.mixer, "mix", record_action)
    engine.step([1.0, 0.0, 0.0, 0.0], dt=FIXED_CONTROL_DT)
    assert applied == [0.0] * 3 + [1.0] * 5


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


@pytest.mark.parametrize("true_delay_ms", [12.0, 2.0 * FIXED_CONTROL_DT * 1000.0])
def test_sysid_recovers_injected_drag_and_delay_and_handles_byod(true_delay_ms: float) -> None:
    nominal_robot = get_default_robot()
    true_drag_scale = 2.4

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
    assert audit["estimated_delay_ms"] == pytest.approx(true_delay_ms, abs=1000 / 240 + 0.01)
    assert audit["fitted_params"]["drag_scale"] > 1.7
    assert audit["fit_sample_count"] + audit["validation"]["sample_count"] < audit["sample_count"]
    assert audit["validation"]["split"] == "held_out_tail"
    assert audit["validation"]["status"] == "improved"
    assert audit["validation"]["fitted_rmse_vel"] < audit["validation"]["baseline_rmse_vel"]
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
    assert empty_audit["validation"]["status"] == "insufficient_data"
