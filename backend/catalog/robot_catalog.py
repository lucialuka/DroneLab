"""Catalog of 25 realistic open-source and real-world robots across air, ground, legged, and marine domains."""

from __future__ import annotations

import math
from typing import Dict, List, Optional

from backend.physics.control_mixer import compute_derived_metrics
from backend.schemas.models import (
    ActuatorSpec,
    BatterySpec,
    EdgeHardwareTarget,
    RobotCategory,
    RobotSpec,
    SensorSuiteSpec,
)


def _diag_inertia(ixx: float, iyy: float, izz: float) -> List[List[float]]:
    return [[ixx, 0.0, 0.0], [0.0, iyy, 0.0], [0.0, 0.0, izz]]


def _make_multirotor_actuators(
    count: int,
    arm_len_m: float,
    kv: float,
    max_rpm: float,
    prop_d_m: float,
    prop_p_m: float,
    kt: float,
    kq: float,
    max_current_a: float,
    tau_m: float = 0.03,
    resistance_ohm: float = 0.12,
    phase_offset_deg: float = 45.0,
    z_offset: float = 0.03,
    blade_count: int = 2,
    esc_protocol: str = "DShot600",
    coaxial: bool = False,
) -> List[ActuatorSpec]:
    acts: List[ActuatorSpec] = []
    if coaxial:
        # Coaxial bicopter / stacked dual-rotor pairs at ±Y or ±X
        positions = [(arm_len_m, 0.0, z_offset), (arm_len_m, 0.0, z_offset - 0.08),
                     (-arm_len_m, 0.0, z_offset), (-arm_len_m, 0.0, z_offset - 0.08)]
        spins = [1, -1, -1, 1]
        for idx, ((px, py, pz), sp) in enumerate(zip(positions[:count], spins[:count])):
            acts.append(
                ActuatorSpec(
                    id=f"m{idx + 1}",
                    name=f"Coax Rotor {idx + 1}",
                    type="rotor",
                    position=[round(px, 4), round(py, 4), round(pz, 4)],
                    axis=[0.0, 0.0, 1.0],
                    spin_direction=sp,  # type: ignore[arg-type]
                    kv_rpm_per_v=kv,
                    winding_resistance_ohm=resistance_ohm,
                    no_load_current_a=max(0.15, max_current_a * 0.025),
                    max_current_a=max_current_a,
                    motor_time_constant_s=tau_m,
                    rotor_inertia_kgm2=max(1e-6, prop_d_m ** 3 * 1.2e-3),
                    prop_diameter_m=prop_d_m,
                    prop_pitch_m=prop_p_m,
                    blade_count=blade_count,
                    thrust_coeff_kt=kt,
                    torque_coeff_kq=kq,
                    max_rpm=max_rpm,
                    esc_protocol=esc_protocol,
                )
            )
        return acts

    for i in range(count):
        ang = math.radians(phase_offset_deg + i * (360.0 / count))
        px = arm_len_m * math.cos(ang)
        py = arm_len_m * math.sin(ang)
        spin = -1 if i % 2 == 0 else 1
        acts.append(
            ActuatorSpec(
                id=f"m{i + 1}",
                name=f"Rotor {i + 1} ({'CW' if spin == -1 else 'CCW'})",
                type="rotor",
                position=[round(px, 4), round(py, 4), round(z_offset, 4)],
                axis=[0.0, 0.0, 1.0],
                spin_direction=spin,  # type: ignore[arg-type]
                kv_rpm_per_v=kv,
                winding_resistance_ohm=resistance_ohm,
                no_load_current_a=max(0.08, max_current_a * 0.022),
                max_current_a=max_current_a,
                motor_time_constant_s=tau_m,
                rotor_inertia_kgm2=max(5e-7, (prop_d_m ** 3) * 1.0e-3),
                prop_diameter_m=prop_d_m,
                prop_pitch_m=prop_p_m,
                blade_count=blade_count,
                thrust_coeff_kt=kt,
                torque_coeff_kq=kq,
                max_rpm=max_rpm,
                esc_protocol=esc_protocol,
            )
        )
    return acts


def _make_hover_kt(total_mass_kg: float, n_rotors: int, max_rpm: float, target_twr: float = 2.4) -> float:
    """Derive physically consistent kT (N / (rad/s)^2) for desired hover TWR."""
    max_total_n = total_mass_kg * 9.80665 * target_twr
    per_rotor_n = max_total_n / max(1, n_rotors)
    w_max = max_rpm * (2.0 * math.pi / 60.0)
    return float(per_rotor_n / (w_max * w_max))


def _make_quad(
    rid: str,
    name: str,
    manufacturer: str,
    category: RobotCategory,
    desc: str,
    repo: Optional[str],
    mass: float,
    payload: float,
    wb: float,
    height: float,
    ixx: float,
    izz: float,
    n_rotors: int,
    kv: float,
    max_rpm: float,
    prop_d: float,
    prop_p: float,
    twr: float,
    batt_s: int,
    batt_mah: float,
    max_cur: float,
    style: str,
    edge_name: str = "Jetson Orin Nano",
    edge_tops: float = 40.0,
    phase_offset: float = 45.0,
    blade_count: int = 2,
    coaxial: bool = False,
    tau_m: float = 0.03,
) -> RobotSpec:
    kt = _make_hover_kt(mass + payload, n_rotors, max_rpm, target_twr=twr)
    kq = kt * prop_d * 0.075
    v_nom = batt_s * 3.7
    v_max = batt_s * 4.2
    v_cut = batt_s * 3.3
    robot = RobotSpec(
        id=rid,
        name=name,
        manufacturer=manufacturer,
        category=category,
        description=desc,
        open_source_repo=repo,
        mass_kg=mass,
        payload_kg=payload,
        dimensions_m=[round(wb, 3), round(wb, 3), round(height, 3)],
        wheelbase_m=wb,
        com_offset_m=[0.0, 0.0, 0.0],
        inertia_matrix=_diag_inertia(ixx, ixx, izz),
        drag_coeffs=[0.35, 0.35, 0.65],
        frontal_areas_m2=[round(wb * height * 0.45, 4), round(wb * height * 0.45, 4), round(wb * wb * 0.42, 4)],
        restitution=0.18,
        ground_friction=0.72,
        buoyancy_volume_m3=round(max(0.0005, mass * 0.0012), 5),
        control_mode="ctbr",
        actuators=_make_multirotor_actuators(
            count=n_rotors,
            arm_len_m=wb * 0.5,
            kv=kv,
            max_rpm=max_rpm,
            prop_d_m=prop_d,
            prop_p_m=prop_p,
            kt=kt,
            kq=kq,
            max_current_a=max_cur,
            tau_m=tau_m,
            resistance_ohm=round(max(0.03, 0.14 * (0.5 / max(0.09, wb))), 3),
            phase_offset_deg=phase_offset,
            z_offset=height * 0.25,
            blade_count=blade_count,
            coaxial=coaxial,
        ),
        battery=BatterySpec(
            chemistry="LiPo",
            cells_s=batt_s,
            nominal_voltage_v=round(v_nom, 2),
            max_voltage_v=round(v_max, 2),
            cutoff_voltage_v=round(v_cut, 2),
            capacity_mah=batt_mah,
            c_rating=45.0 if max_cur < 40 else 95.0,
            internal_resistance_ohm=round(0.004 * batt_s, 4),
            avionics_power_w=round(max(1.2, mass * 3.5), 1),
            compute_power_w=round(max(0.5, min(18.0, edge_tops * 0.25)), 1),
        ),
        sensors=SensorSuiteSpec(
            imu_hz=400,
            lidar_enabled=mass >= 0.4,
            lidar_rays=32 if mass >= 0.8 else 16,
            lidar_max_range_m=30.0 if mass >= 1.5 else 15.0,
            camera_enabled=True,
            optical_flow=True,
        ),
        edge_target=EdgeHardwareTarget(
            device_name=edge_name,
            tops=edge_tops,
            vram_mb=8192 if edge_tops >= 20 else 512,
            target_hz=100 if mass < 0.2 else 50,
            precision="fp16" if edge_tops >= 10 else "int8",
        ),
        procedural_style=style,
    )
    return robot.model_copy(update={"derived_metrics": compute_derived_metrics(robot)})


def _make_fixed_wing(
    rid: str,
    name: str,
    manufacturer: str,
    desc: str,
    repo: Optional[str],
    mass: float,
    payload: float,
    span_m: float,
    len_m: float,
    kv: float,
    max_rpm: float,
    prop_d: float,
    batt_s: int,
    batt_mah: float,
    style: str,
    vtol: bool = False,
) -> RobotSpec:
    acts: List[ActuatorSpec] = []
    if vtol:
        kt = _make_hover_kt(mass + payload, 4, max_rpm * 0.85, target_twr=2.1)
        kq = kt * prop_d * 0.08
        for idx, (px, py, sp) in enumerate([(0.42, 0.52, -1), (0.42, -0.52, 1), (-0.42, 0.52, 1), (-0.42, -0.52, -1)]):
            acts.append(
                ActuatorSpec(
                    id=f"lift_{idx + 1}",
                    name=f"VTOL Lift Rotor {idx + 1}",
                    type="rotor",
                    position=[px, py, 0.08],
                    axis=[0.0, 0.0, 1.0],
                    spin_direction=sp,  # type: ignore[arg-type]
                    kv_rpm_per_v=kv,
                    prop_diameter_m=prop_d,
                    thrust_coeff_kt=kt,
                    torque_coeff_kq=kq,
                    max_rpm=max_rpm * 0.85,
                    max_current_a=38.0,
                )
            )
    pusher_kt = _make_hover_kt(mass + payload, 1, max_rpm, target_twr=1.15)
    acts.append(
        ActuatorSpec(
            id="pusher",
            name="Pusher / Tractor Prop",
            type="rotor",
            position=[-len_m * 0.45 if not vtol else -len_m * 0.42, 0.0, 0.02],
            axis=[1.0, 0.0, 0.0],
            spin_direction=1,
            kv_rpm_per_v=kv,
            prop_diameter_m=prop_d,
            thrust_coeff_kt=pusher_kt,
            torque_coeff_kq=pusher_kt * prop_d * 0.08,
            max_rpm=max_rpm,
            max_current_a=45.0,
        )
    )
    for sid, sname, axis, pos in [
        ("ail_l", "Left Aileron", [1.0, 0.0, 0.0], [0.0, span_m * 0.35, 0.0]),
        ("ail_r", "Right Aileron", [-1.0, 0.0, 0.0], [0.0, -span_m * 0.35, 0.0]),
        ("elev", "Elevator", [0.0, 1.0, 0.0], [-len_m * 0.45, 0.0, 0.05]),
        ("rud", "Rudder", [0.0, 0.0, 1.0], [-len_m * 0.45, 0.0, 0.14]),
    ]:
        acts.append(
            ActuatorSpec(
                id=sid,
                name=sname,
                type="control_surface",
                position=pos,
                axis=axis,
                spin_direction=0,
                min_cmd=-1.0,
                max_cmd=1.0,
                max_current_a=2.5,
                esc_protocol="PWM-50Hz",
            )
        )
    robot = RobotSpec(
        id=rid,
        name=name,
        manufacturer=manufacturer,
        category="vtol_tiltrotor" if vtol else "fixed_wing",
        description=desc,
        open_source_repo=repo,
        mass_kg=mass,
        payload_kg=payload,
        dimensions_m=[len_m, span_m, round(len_m * 0.25, 3)],
        wheelbase_m=span_m,
        inertia_matrix=_diag_inertia(
            round(mass * span_m * span_m * 0.045, 4),
            round(mass * len_m * len_m * 0.08, 4),
            round(mass * span_m * span_m * 0.09, 4),
        ),
        drag_coeffs=[0.08, 0.55, 0.9],
        frontal_areas_m2=[round(len_m * 0.06, 4), round(len_m * 0.22, 4), round(span_m * 0.28, 4)],
        control_mode="attitude",
        actuators=acts,
        battery=BatterySpec(
            chemistry="Li-Ion" if batt_mah >= 8000 else "LiPo",
            cells_s=batt_s,
            nominal_voltage_v=round(batt_s * 3.7, 2),
            max_voltage_v=round(batt_s * 4.2, 2),
            cutoff_voltage_v=round(batt_s * 3.2, 2),
            capacity_mah=batt_mah,
            c_rating=20.0,
            internal_resistance_ohm=round(0.006 * batt_s, 4),
            avionics_power_w=10.0,
            compute_power_w=12.0,
        ),
        sensors=SensorSuiteSpec(imu_hz=400, lidar_enabled=True, lidar_rays=32, lidar_max_range_m=45.0),
        edge_target=EdgeHardwareTarget(device_name="Jetson Orin NX", tops=100.0, vram_mb=16384, target_hz=50, precision="fp16"),
        procedural_style=style,
    )
    return robot.model_copy(update={"derived_metrics": compute_derived_metrics(robot)})


def _make_ugv(
    rid: str,
    name: str,
    manufacturer: str,
    desc: str,
    repo: Optional[str],
    mass: float,
    payload: float,
    dims: List[float],
    ackermann: bool,
    batt_s: int,
    batt_mah: float,
    style: str,
) -> RobotSpec:
    lx, ly, lz = dims
    acts = [
        ActuatorSpec(id="fl", name="Front Left Wheel", type="wheel", position=[lx * 0.35, ly * 0.45, -lz * 0.3], axis=[1.0, 0.0, 0.0], spin_direction=0, min_cmd=-1.0, max_cmd=1.0, max_current_a=22.0, prop_diameter_m=lz * 0.5, esc_protocol="CAN-BUS"),
        ActuatorSpec(id="fr", name="Front Right Wheel", type="wheel", position=[lx * 0.35, -ly * 0.45, -lz * 0.3], axis=[1.0, 0.0, 0.0], spin_direction=0, min_cmd=-1.0, max_cmd=1.0, max_current_a=22.0, prop_diameter_m=lz * 0.5, esc_protocol="CAN-BUS"),
        ActuatorSpec(id="rl", name="Rear Left Wheel", type="wheel", position=[-lx * 0.35, ly * 0.45, -lz * 0.3], axis=[1.0, 0.0, 0.0], spin_direction=0, min_cmd=-1.0, max_cmd=1.0, max_current_a=22.0, prop_diameter_m=lz * 0.5, esc_protocol="CAN-BUS"),
        ActuatorSpec(id="rr", name="Rear Right Wheel", type="wheel", position=[-lx * 0.35, -ly * 0.45, -lz * 0.3], axis=[1.0, 0.0, 0.0], spin_direction=0, min_cmd=-1.0, max_cmd=1.0, max_current_a=22.0, prop_diameter_m=lz * 0.5, esc_protocol="CAN-BUS"),
    ]
    if ackermann:
        acts.append(ActuatorSpec(id="steer", name="Ackermann Steering Servo", type="steering", position=[lx * 0.35, 0.0, -lz * 0.25], axis=[0.0, 0.0, 1.0], spin_direction=0, min_cmd=-1.0, max_cmd=1.0, max_current_a=5.0, esc_protocol="PWM-330Hz"))
    robot = RobotSpec(
        id=rid,
        name=name,
        manufacturer=manufacturer,
        category="ugv_rover",
        description=desc,
        open_source_repo=repo,
        mass_kg=mass,
        payload_kg=payload,
        dimensions_m=dims,
        wheelbase_m=round(lx * 0.72, 3),
        inertia_matrix=_diag_inertia(
            round(mass * (ly * ly + lz * lz) / 12.0, 4),
            round(mass * (lx * lx + lz * lz) / 12.0, 4),
            round(mass * (lx * lx + ly * ly) / 12.0, 4),
        ),
        drag_coeffs=[0.42, 0.75, 0.85],
        frontal_areas_m2=[round(ly * lz, 3), round(lx * lz, 3), round(lx * ly, 3)],
        control_mode="rover_ackermann",
        actuators=acts,
        battery=BatterySpec(
            chemistry="LiFePO4" if mass > 20 else "LiPo",
            cells_s=batt_s,
            nominal_voltage_v=round(batt_s * 3.7, 2),
            max_voltage_v=round(batt_s * 4.2, 2),
            cutoff_voltage_v=round(batt_s * 3.2, 2),
            capacity_mah=batt_mah,
            c_rating=10.0,
            internal_resistance_ohm=0.025,
            avionics_power_w=12.0,
            compute_power_w=15.0,
        ),
        sensors=SensorSuiteSpec(imu_hz=200, lidar_enabled=True, lidar_rays=48, lidar_max_range_m=30.0),
        edge_target=EdgeHardwareTarget(device_name="Jetson Orin Nano", tops=40.0, vram_mb=8192, target_hz=50, precision="fp16"),
        procedural_style=style,
    )
    return robot.model_copy(update={"derived_metrics": compute_derived_metrics(robot)})


def _make_legged(
    rid: str,
    name: str,
    manufacturer: str,
    category: RobotCategory,
    desc: str,
    repo: Optional[str],
    mass: float,
    payload: float,
    dims: List[float],
    joint_count: int,
    batt_s: int,
    batt_mah: float,
    style: str,
) -> RobotSpec:
    lx, ly, lz = dims
    acts: List[ActuatorSpec] = []
    legs = [("FL", 1, 1), ("FR", 1, -1), ("RL", -1, 1), ("RR", -1, -1)]
    if category == "humanoid":
        for j in range(joint_count):
            side = 1 if j % 2 == 0 else -1
            acts.append(
                ActuatorSpec(
                    id=f"j{j + 1}",
                    name=f"Humanoid Joint {j + 1}",
                    type="joint",
                    position=[0.0, round(side * ly * 0.25, 3), round(-lz * 0.2 + (j // 2) * 0.08, 3)],
                    axis=[1.0 if j < 6 else 0.0, 1.0 if j >= 6 else 0.0, 0.0],
                    spin_direction=0,
                    min_cmd=-1.0,
                    max_cmd=1.0,
                    max_current_a=28.0,
                    esc_protocol="EtherCAT-1kHz",
                )
            )
    else:
        for i in range(joint_count):
            lname, sx, sy = legs[i % 4]
            jtype = ("Hip", "Thigh", "Calf")[i // 4] if (i // 4) < 3 else f"J{i}"
            acts.append(
                ActuatorSpec(
                    id=f"{lname.lower()}_{jtype.lower()}",
                    name=f"{lname} {jtype}",
                    type="joint",
                    position=[round(sx * lx * 0.35, 3), round(sy * ly * 0.35, 3), round(-lz * 0.15, 3)],
                    axis=[1.0 if jtype == "Hip" else 0.0, 1.0 if jtype != "Hip" else 0.0, 0.0],
                    spin_direction=0,
                    min_cmd=-1.0,
                    max_cmd=1.0,
                    max_current_a=30.0,
                    esc_protocol="CAN-FD",
                )
            )
    robot = RobotSpec(
        id=rid,
        name=name,
        manufacturer=manufacturer,
        category=category,
        description=desc,
        open_source_repo=repo,
        mass_kg=mass,
        payload_kg=payload,
        dimensions_m=dims,
        wheelbase_m=round(lx * 0.72, 3),
        inertia_matrix=_diag_inertia(
            round(mass * (ly * ly + lz * lz) / 10.0, 4),
            round(mass * (lx * lx + lz * lz) / 10.0, 4),
            round(mass * (lx * lx + ly * ly) / 10.0, 4),
        ),
        drag_coeffs=[0.5, 0.65, 0.8],
        frontal_areas_m2=[round(ly * lz * 0.7, 3), round(lx * lz * 0.7, 3), round(lx * ly * 0.7, 3)],
        control_mode="quadruped_vel",
        actuators=acts,
        battery=BatterySpec(
            chemistry="Li-Ion",
            cells_s=batt_s,
            nominal_voltage_v=round(batt_s * 3.7, 2),
            max_voltage_v=round(batt_s * 4.2, 2),
            cutoff_voltage_v=round(batt_s * 3.1, 2),
            capacity_mah=batt_mah,
            c_rating=12.0,
            internal_resistance_ohm=0.04,
            avionics_power_w=18.0,
            compute_power_w=25.0,
        ),
        sensors=SensorSuiteSpec(imu_hz=500, lidar_enabled=True, lidar_rays=48, lidar_max_range_m=30.0),
        edge_target=EdgeHardwareTarget(device_name="Jetson Orin NX", tops=100.0, vram_mb=16384, target_hz=50, precision="fp16"),
        procedural_style=style,
    )
    return robot.model_copy(update={"derived_metrics": compute_derived_metrics(robot)})


def _make_auv() -> RobotSpec:
    thrusters = [
        ("t1", "Vectored FL", [0.18, 0.14, 0.0], [0.707, -0.707, 0.0], 1),
        ("t2", "Vectored FR", [0.18, -0.14, 0.0], [0.707, 0.707, 0.0], -1),
        ("t3", "Vectored RL", [-0.18, 0.14, 0.0], [0.707, 0.707, 0.0], -1),
        ("t4", "Vectored RR", [-0.18, -0.14, 0.0], [0.707, -0.707, 0.0], 1),
        ("t5", "Vertical FL", [0.14, 0.15, 0.05], [0.0, 0.0, 1.0], 1),
        ("t6", "Vertical FR", [0.14, -0.15, 0.05], [0.0, 0.0, 1.0], -1),
        ("t7", "Vertical RL", [-0.14, 0.15, 0.05], [0.0, 0.0, 1.0], -1),
        ("t8", "Vertical RR", [-0.14, -0.15, 0.05], [0.0, 0.0, 1.0], 1),
    ]
    acts = [
        ActuatorSpec(
            id=tid,
            name=tname,
            type="thruster",
            position=pos,
            axis=ax,
            spin_direction=sp,  # type: ignore[arg-type]
            kv_rpm_per_v=360.0,
            winding_resistance_ohm=0.22,
            max_current_a=24.0,
            motor_time_constant_s=0.08,
            prop_diameter_m=0.076,
            thrust_coeff_kt=2.4e-4,
            torque_coeff_kq=1.5e-5,
            max_rpm=4200.0,
            min_cmd=-1.0,
            max_cmd=1.0,
            esc_protocol="PWM-BiDir",
        )
        for tid, tname, pos, ax, sp in thrusters
    ]
    robot = RobotSpec(
        id="bluerov2_heavy",
        name="BlueRobotics BlueROV2 Heavy",
        manufacturer="BlueRobotics",
        category="auv_underwater",
        description="8-thruster vectored 6-DoF open-source underwater ROV/AUV running ArduSub.",
        open_source_repo="https://github.com/bluerobotics/ardusub",
        mass_kg=11.5,
        payload_kg=1.2,
        dimensions_m=[0.457, 0.575, 0.254],
        wheelbase_m=0.457,
        inertia_matrix=_diag_inertia(0.26, 0.23, 0.37),
        drag_coeffs=[0.95, 1.15, 1.3],
        frontal_areas_m2=[0.11, 0.14, 0.24],
        buoyancy_volume_m3=0.0124,  # Slightly positively buoyant like real BlueROV2
        control_mode="auv_wrench",
        actuators=acts,
        battery=BatterySpec(
            chemistry="Li-Ion",
            cells_s=4,
            nominal_voltage_v=14.8,
            max_voltage_v=16.8,
            cutoff_voltage_v=12.4,
            capacity_mah=18000.0,
            c_rating=8.0,
            internal_resistance_ohm=0.03,
            avionics_power_w=14.0,
            compute_power_w=15.0,
        ),
        sensors=SensorSuiteSpec(imu_hz=200, lidar_enabled=True, lidar_rays=32, lidar_max_range_m=20.0),
        edge_target=EdgeHardwareTarget(device_name="Raspberry Pi 5 + Coral", tops=4.0, vram_mb=4096, target_hz=30, precision="int8"),
        procedural_style="auv_rov_blue",
    )
    return robot.model_copy(update={"derived_metrics": compute_derived_metrics(robot)})


def _build_catalog() -> List[RobotSpec]:
    items: List[RobotSpec] = [
        _make_quad(
            "crazyflie_21", "Bitcraze Crazyflie 2.1", "Bitcraze", "quadrotor_x",
            "27g open-source nano research quadrotor ideal for indoor swarms and micro-RL.",
            "https://github.com/bitcraze/crazyflie-firmware",
            0.027, 0.015, 0.092, 0.029, 1.4e-5, 2.2e-5, 4, 14000, 26000, 0.045, 0.025, 2.1,
            1, 250, 1.8, "quad_nano", "GAP8 RISC-V", 0.15, tau_m=0.018,
        ),
        _make_quad(
            "holybro_x500_v2", "PX4 Holybro X500 V2", "Holybro / PX4", "quadrotor_x",
            "Standard 500mm carbon-fiber PX4 development quadrotor with Jetson/Pixhawk 6C mount.",
            "https://github.com/PX4/PX4-Autopilot",
            1.65, 0.65, 0.50, 0.24, 0.029, 0.055, 4, 920, 10500, 0.254, 0.114, 2.6,
            4, 5000, 32.0, "quad_x_carbon", "Jetson Orin Nano", 40.0,
        ),
        _make_quad(
            "3dr_iris_plus", "3DR Iris+ (Plus)", "3D Robotics / ArduPilot", "quadrotor_x",
            "Classic ArduCopter/PX4 Gazebo benchmark quadrotor with 3-axis gimbal rail.",
            "https://github.com/ArduPilot/ardupilot",
            1.28, 0.40, 0.55, 0.22, 0.024, 0.044, 4, 950, 9800, 0.24, 0.11, 2.3,
            3, 3500, 22.0, "quad_x_classic", "Pixhawk 6X / Pi 5", 2.0,
        ),
        _make_quad(
            "asctec_firefly", "AscTec Firefly Hexacopter", "Ascending Technologies", "hexarotor",
            "Redundant 6-rotor ETH Zurich RotorS research platform resilient to single motor failure.",
            "https://github.com/ethz-asl/rotors_simulator",
            1.57, 0.60, 0.61, 0.18, 0.035, 0.098, 6, 1000, 10000, 0.203, 0.10, 2.5,
            4, 4500, 24.0, "hex_carbon", "Jetson Orin Nano", 40.0, phase_offset=30.0,
        ),
        _make_quad(
            "rotors_pelican", "RotorS AscTec Pelican", "Ascending Technologies", "quadrotor_plus",
            "Plus-configuration research quadrotor widely used in MPC and visual-inertial RL papers.",
            "https://github.com/ethz-asl/rotors_simulator",
            1.15, 0.50, 0.52, 0.21, 0.015, 0.028, 4, 960, 10200, 0.254, 0.11, 2.5,
            3, 6250, 25.0, "quad_plus_frame", "Jetson Xavier NX", 21.0, phase_offset=0.0,
        ),
        _make_quad(
            "dji_matrice_350_rtk", "DJI Matrice 350 RTK", "DJI Enterprise", "quadrotor_x",
            "Flagship industrial inspection quadrotor with IP55 weather sealing and dual-TB65 power.",
            None,
            6.47, 2.70, 0.895, 0.43, 0.24, 0.46, 4, 420, 6800, 0.533, 0.19, 2.25,
            12, 5880, 35.0, "quad_industrial", "Jetson AGX Orin", 275.0, tau_m=0.045,
        ),
        _make_quad(
            "dji_mavic_3_pro", "DJI Mavic 3 Pro", "DJI", "quadrotor_x",
            "Compact folding tri-camera aerial cinematographer with long endurance and APAS sensing.",
            None,
            0.958, 0.10, 0.38, 0.11, 0.011, 0.021, 4, 1380, 11800, 0.24, 0.10, 2.55,
            4, 5000, 18.0, "quad_folding", "Onboard VPU", 8.0,
        ),
        _make_quad(
            "fpv_5in_6s", "5\" 6S FPV Freestyle Quad", "OpenFPV / Betaflight", "quadrotor_x",
            "High-TWR acrobatic 5-inch racing/freestyle quad with ultra-fast 15ms motor response.",
            "https://github.com/betaflight/betaflight",
            0.68, 0.18, 0.225, 0.08, 0.0032, 0.0055, 4, 1950, 32000, 0.127, 0.095, 5.8,
            6, 1300, 48.0, "quad_fpv", "STM32H7 + Coral", 4.0, blade_count=3, tau_m=0.014,
        ),
        _make_quad(
            "agri_octocopter_25kg", "Heavy-Lift 25kg Agri Octocopter", "OpenAgri UAV", "octorotor",
            "8-rotor agricultural spraying/cargo octocopter with redundant propulsion and high inertia.",
            "https://github.com/ArduPilot/ardupilot",
            14.5, 10.5, 1.48, 0.56, 1.45, 2.65, 8, 170, 4800, 0.762, 0.25, 2.15,
            12, 22000, 65.0, "octo_heavy", "Jetson Orin NX", 100.0, phase_offset=22.5, tau_m=0.065,
        ),
        _make_quad(
            "coaxial_bicopter", "Coaxial Dual-Stack Bicopter", "DroneLab OpenAir", "coaxial",
            "Counter-rotating coaxial bicopter offering compact footprint and high disk loading.",
            None,
            1.45, 0.45, 0.34, 0.29, 0.022, 0.032, 4, 1120, 11500, 0.228, 0.11, 2.4,
            4, 4200, 28.0, "coaxial_bicopter", "Jetson Orin Nano", 40.0, coaxial=True,
        ),
        _make_quad(
            "cinewhoop_25_ducted", "Cinewhoop 2.5\" Ducted", "OpenFPV Indoor", "quadrotor_x",
            "Shrouded propeller indoor inspection quad engineered for safe proximity flight.",
            "https://github.com/betaflight/betaflight",
            0.29, 0.08, 0.14, 0.06, 0.0009, 0.0016, 4, 3800, 29000, 0.064, 0.04, 3.2,
            4, 850, 20.0, "quad_ducted", "Raspberry Pi Zero 2 + NPU", 2.0, blade_count=3, tau_m=0.016,
        ),
        _make_fixed_wing(
            "px4_standard_vtol", "PX4 Standard VTOL QuadPlane", "PX4 Foundation",
            "Hybrid 4+1 QuadPlane offering vertical takeoff and efficient fixed-wing cruise.",
            "https://github.com/PX4/PX4-Autopilot",
            5.2, 1.5, 2.1, 1.25, 480, 9500, 0.355, 6, 10000, "vtol_quadplane", vtol=True,
        ),
        _make_fixed_wing(
            "tiltrotor_osprey_vtol", "Tiltrotor Osprey VTOL", "OpenVTOL Lab",
            "Long-range tiltrotor VTOL concept transitioning between hover lift and forward wing flight.",
            "https://github.com/ArduPilot/ardupilot",
            6.8, 2.2, 2.4, 1.45, 410, 8800, 0.40, 6, 14000, "vtol_tiltrotor", vtol=True,
        ),
        _make_fixed_wing(
            "skywalker_x8", "Skywalker X8 Flying Wing", "Skywalker / ArduPlane",
            "2.12m EPO blended flying wing benchmark for mapping, wind-soaring, and autonomy.",
            "https://github.com/ArduPilot/ardupilot",
            3.4, 1.2, 2.12, 0.85, 580, 10200, 0.305, 4, 10000, "fixed_flying_wing", vtol=False,
        ),
        _make_fixed_wing(
            "mini_talon_fw", "X-UAV Mini Talon Fixed-Wing", "X-UAV / PX4",
            "Compact V-tail pusher fixed-wing UAV favored for rapid autonomous corridor testing.",
            "https://github.com/PX4/PX4-Autopilot",
            2.1, 0.6, 1.3, 0.83, 860, 11800, 0.228, 4, 5200, "fixed_vtail", vtol=False,
        ),
        _make_fixed_wing(
            "survey_cessna_uav", "Survey Cessna High-Wing UAV", "OpenSurvey Aero",
            "High-wing mapping airframe with forgiving stall characteristics and photogrammetry bay.",
            "https://github.com/ArduPilot/ardupilot",
            7.8, 2.5, 2.8, 1.75, 360, 7600, 0.43, 6, 16000, "fixed_highwing", vtol=False,
        ),
        _make_legged(
            "unitree_go2", "Unitree Go2 Quadruped", "Unitree Robotics", "quadruped",
            "12-DoF agile quadruped robot with 4D LiDAR L1 and high-torque joint actuators.",
            "https://github.com/unitreerobotics/unitree_sdk2",
            15.0, 7.0, [0.70, 0.31, 0.40], 12, 8, 8000, "quadruped_go2",
        ),
        _make_legged(
            "unitree_g1", "Unitree G1 Humanoid", "Unitree Robotics", "humanoid",
            "Bipedal research humanoid with 3D LiDAR, depth camera, and balanced loco-manipulation.",
            "https://github.com/unitreerobotics/unitree_sdk2",
            35.0, 5.0, [0.42, 0.45, 1.27], 12, 13, 9000, "humanoid_g1",
        ),
        _make_legged(
            "boston_dynamics_spot", "Boston Dynamics Spot", "Boston Dynamics", "quadruped",
            "Industrial autonomous inspection quadruped rated for rugged stairs and outdoor weather.",
            "https://github.com/boston-dynamics/spot-sdk",
            32.5, 14.0, [1.10, 0.50, 0.61], 12, 14, 11800, "quadruped_spot",
        ),
        _make_legged(
            "anybotics_anymal_c", "ANYbotics ANYmal C", "ANYbotics / ETH", "quadruped",
            "Heavy-duty IP67 quadruped used extensively in legged RL terrain-traversal benchmarks.",
            "https://github.com/ANYbotics/anymal_c_simple_description",
            50.0, 10.0, [0.93, 0.53, 0.89], 12, 14, 18000, "quadruped_anymal",
        ),
        _make_ugv(
            "turtlebot3_waffle_pi", "TurtleBot3 Waffle Pi", "ROBOTIS / ROS 2",
            "Modular open-source ROS 2 ground robot with 360-deg LDS LiDAR and Raspberry Pi.",
            "https://github.com/ROBOTIS-GIT/turtlebot3",
            1.8, 1.2, [0.281, 0.306, 0.141], False, 3, 1800, "ugv_turtlebot",
        ),
        _make_ugv(
            "clearpath_husky_a200", "Clearpath Husky A200 UGV", "Clearpath Robotics",
            "Rugged 4WD field UGV built for rough outdoor off-road navigation and heavy sensors.",
            "https://github.com/husky/husky",
            50.0, 75.0, [0.99, 0.67, 0.39], False, 6, 20000, "ugv_husky",
        ),
        _make_ugv(
            "f1tenth_ackermann", "F1TENTH Ackermann Racer", "F1TENTH Foundation",
            "1:10 scale high-speed autonomous Ackermann racing car with 2D Hokuyo/RPLiDAR.",
            "https://github.com/f1tenth/f1tenth_gym",
            3.6, 0.8, [0.54, 0.28, 0.18], True, 3, 5000, "ugv_f1tenth",
        ),
        _make_auv(),
        _make_quad(
            "custom_modular_quad", "Custom Modular Research Quad", "DroneLab Studio", "custom",
            "Configurable sandbox quadrotor template ready for CAD mesh import and actuator tuning.",
            None,
            2.1, 0.9, 0.58, 0.26, 0.041, 0.078, 4, 780, 9600, 0.305, 0.13, 2.75,
            6, 6000, 35.0, "quad_custom_modular", "Jetson Orin NX", 100.0,
        ),
    ]
    return items


_CATALOG: List[RobotSpec] = _build_catalog()
_CATALOG_MAP: Dict[str, RobotSpec] = {r.id: r for r in _CATALOG}


def list_robots() -> List[RobotSpec]:
    return [r.model_copy(deep=True) for r in _CATALOG]


def search_robots(query: str = "") -> List[RobotSpec]:
    q = (query or "").strip().lower()
    if not q:
        return list_robots()
    results = []
    for r in _CATALOG:
        haystack = f"{r.id} {r.name} {r.manufacturer} {r.category} {r.description} {r.control_mode}".lower()
        if all(tok in haystack for tok in q.split()):
            results.append(r.model_copy(deep=True))
    return results


def get_robot_by_id(robot_id: str) -> Optional[RobotSpec]:
    r = _CATALOG_MAP.get(robot_id)
    return r.model_copy(deep=True) if r else None


def get_default_robot() -> RobotSpec:
    return _CATALOG_MAP["holybro_x500_v2"].model_copy(deep=True)
