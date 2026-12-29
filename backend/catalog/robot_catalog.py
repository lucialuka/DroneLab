"""Warehouse presets and upstream simulator airframes for DroneLab.

Spans air (micro whoops, FPV, cinewhoops, research, consumer, enterprise,
agricultural coaxial, heavy cinema, VTOL, fixed-wing), ground (ROS 2, field UGVs,
Ackermann/4WD rovers), legged (quadrupeds, humanoids), and marine (ROVs/AUVs),
with detailed physical structure profiles, tuned control profiles, asymmetric
motor spin-down lag, coaxial rotor efficiency, and blade-flapping coefficients.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from backend.catalog.mesh_airframes import OMNICOPTER_LAYOUT, ROTOR_AIRFRAMES, ROTOR_LAYOUTS, WING_AIRFRAMES
from backend.catalog.marine_fleet import additional_vehicles
from backend.catalog.mesh_sources import MESH_ASSET_SPECS
from backend.physics.control_mixer import compute_derived_metrics
from backend.schemas.models import (
    ActuatorSpec,
    BatterySpec,
    EdgeHardwareTarget,
    RobotCategory,
    RobotMeshSource,
    RobotSpec,
    SensorSuiteSpec,
)


def _diag_inertia(ixx: float, iyy: float, izz: float) -> List[List[float]]:
    return [[ixx, 0.0, 0.0], [0.0, iyy, 0.0], [0.0, 0.0, izz]]


def _control_profile(
    flight_stack: str,
    rate_kp: List[float],
    rate_ki: List[float],
    rate_kd: List[float],
    max_rate_rads: float,
    max_tilt_rad: float,
    d_lpf_hz: float,
    airmode_desat: bool,
    motor_tau_down_ratio: float,
    **extra: Any,
) -> Dict[str, Any]:
    prof: Dict[str, Any] = {
        "flight_stack": flight_stack,
        "rate_kp": rate_kp,
        "rate_ki": rate_ki,
        "rate_kd": rate_kd,
        "max_rate_rads": round(max_rate_rads, 3),
        "max_tilt_rad": round(max_tilt_rad, 3),
        "d_lpf_hz": round(d_lpf_hz, 1),
        "airmode_desat": bool(airmode_desat),
        "motor_tau_down_ratio": round(motor_tau_down_ratio, 2),
    }
    prof.update(extra)
    return prof


def _default_multirotor_control(
    mass: float,
    wb: float,
    flight_stack: str,
    tau_down_ratio: float,
    acro: bool = False,
) -> Dict[str, Any]:
    if acro:
        if wb < 0.12:
            return _control_profile(
                flight_stack,
                [8.5, 8.5, 5.2], [1.4, 1.4, 0.8], [0.28, 0.28, 0.08],
                12.5, 1.35, 120.0, True, tau_down_ratio,
            )
        if wb < 0.26:
            return _control_profile(
                flight_stack,
                [12.0, 12.0, 7.2], [1.8, 1.8, 1.1], [0.36, 0.36, 0.10],
                11.8, 1.40, 110.0, True, tau_down_ratio,
            )
        return _control_profile(
            flight_stack,
            [9.8, 9.8, 6.0], [1.4, 1.4, 0.8], [0.34, 0.34, 0.12],
            8.5, 1.22, 85.0, True, tau_down_ratio,
        )
    if mass < 0.15:
        return _control_profile(
            flight_stack,
            [9.0, 9.0, 5.5], [1.3, 1.3, 0.7], [0.25, 0.25, 0.08],
            6.5, 0.78, 95.0, True, tau_down_ratio,
        )
    if mass < 1.2:
        return _control_profile(
            flight_stack,
            [10.2, 10.2, 6.2], [1.3, 1.3, 0.7], [0.34, 0.34, 0.14],
            4.8, 0.70, 72.0, True, tau_down_ratio,
        )
    if mass < 8.0:
        return _control_profile(
            flight_stack,
            [9.2, 9.2, 5.6], [1.1, 1.1, 0.6], [0.36, 0.36, 0.16],
            3.2, 0.58, 52.0, True, tau_down_ratio,
        )
    if mass < 20.0:
        return _control_profile(
            flight_stack,
            [7.5, 7.5, 4.4], [0.85, 0.85, 0.45], [0.32, 0.32, 0.15],
            2.1, 0.48, 36.0, True, tau_down_ratio,
        )
    return _control_profile(
        flight_stack,
        [6.2, 6.2, 3.6], [0.70, 0.70, 0.35], [0.30, 0.30, 0.14],
        1.5, 0.42, 28.0, True, tau_down_ratio,
    )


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
    tau_down_ratio: float = 1.45,
    coaxial_eff_lower: float = 0.84,
    blade_flapping_coeff: float = 0.015,
    resistance_ohm: float = 0.12,
    phase_offset_deg: float = 45.0,
    z_offset: float = 0.03,
    blade_count: int = 2,
    esc_protocol: str = "DShot600",
    coaxial: bool = False,
    reverse_rotor_reaction: bool = False,
) -> List[ActuatorSpec]:
    acts: List[ActuatorSpec] = []
    tau_down_s = round(tau_m * tau_down_ratio, 4)
    if coaxial:
        if count == 4:
            # Coaxial bicopter: 2 arms along ±X, stacked counter-rotating pairs
            positions = [
                (arm_len_m, 0.0, z_offset),
                (arm_len_m, 0.0, z_offset - 0.08),
                (-arm_len_m, 0.0, z_offset),
                (-arm_len_m, 0.0, z_offset - 0.08),
            ]
            spins = [1, -1, -1, 1]
            is_lower = [False, True, False, True]
        else:
            # Coaxial multi-arm stack (e.g. X8 coaxial octocopter: 4 arms × 2 stacked rotors)
            n_arms = max(2, count // 2)
            positions = []
            spins = []
            is_lower = []
            z_gap = max(0.08, prop_d_m * 0.16)
            for arm_idx in range(n_arms):
                ang = math.radians(phase_offset_deg + arm_idx * (360.0 / n_arms))
                px = arm_len_m * math.cos(ang)
                py = arm_len_m * math.sin(ang)
                upper_spin = -1 if arm_idx % 2 == 0 else 1
                positions.append((px, py, z_offset))
                spins.append(upper_spin)
                is_lower.append(False)
                positions.append((px, py, z_offset - z_gap))
                spins.append(-upper_spin)
                is_lower.append(True)

        for idx, ((px, py, pz), sp, lower) in enumerate(zip(positions[:count], spins[:count], is_lower[:count])):
            tier = "Lower" if lower else "Upper"
            acts.append(
                ActuatorSpec(
                    id=f"m{idx + 1}",
                    name=f"Coax {tier} Rotor {idx + 1} ({'CW' if sp == -1 else 'CCW'})",
                    type="rotor",
                    position=[round(px, 4), round(py, 4), round(pz, 4)],
                    axis=[0.0, 0.0, 1.0],
                    spin_direction=sp,  # type: ignore[arg-type]
                    reaction_torque_direction=-sp if reverse_rotor_reaction else None,  # type: ignore[arg-type]
                    kv_rpm_per_v=kv,
                    winding_resistance_ohm=resistance_ohm,
                    no_load_current_a=max(0.15, max_current_a * 0.025),
                    max_current_a=max_current_a,
                    motor_time_constant_s=tau_m,
                    motor_tau_down_s=tau_down_s,
                    coaxial_efficiency=coaxial_eff_lower if lower else 1.0,
                    blade_flapping_coeff=blade_flapping_coeff,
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
                reaction_torque_direction=-spin if reverse_rotor_reaction else None,  # type: ignore[arg-type]
                kv_rpm_per_v=kv,
                winding_resistance_ohm=resistance_ohm,
                no_load_current_a=max(0.08, max_current_a * 0.022),
                max_current_a=max_current_a,
                motor_time_constant_s=tau_m,
                motor_tau_down_s=tau_down_s,
                coaxial_efficiency=1.0,
                blade_flapping_coeff=blade_flapping_coeff,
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
    *,
    family_id: str,
    family_name: str,
    size_label: str,
    size_rank: int,
    edge_name: str = "Jetson Orin Nano",
    edge_tops: float = 40.0,
    phase_offset: float = 45.0,
    blade_count: int = 2,
    coaxial: bool = False,
    coaxial_eff_lower: float = 0.84,
    tau_m: float = 0.03,
    tau_down_ratio: float = 1.45,
    blade_flapping_coeff: float = 0.015,
    esc_protocol: str = "DShot600",
    batt_chem: str = "LiPo",
    batt_c: Optional[float] = None,
    batt_ir_ohm: Optional[float] = None,
    flight_stack: str = "PX4 v1.15",
    acro: bool = False,
    structure_profile: Optional[Dict[str, Any]] = None,
    control_profile: Optional[Dict[str, Any]] = None,
    reverse_rotor_reaction: bool = False,
) -> RobotSpec:
    kt = _make_hover_kt(mass + payload, n_rotors, max_rpm, target_twr=twr)
    kq = kt * prop_d * 0.075
    v_nom = batt_s * 3.7 if batt_chem != "Li-Ion" else batt_s * 3.6
    v_max = batt_s * 4.2
    v_cut = batt_s * (3.0 if batt_chem == "Li-Ion" else 3.3)
    c_rate = batt_c if batt_c is not None else (15.0 if batt_chem == "Li-Ion" else (45.0 if max_cur < 40 else 95.0))
    ir_ohm = batt_ir_ohm if batt_ir_ohm is not None else round(0.0045 * batt_s, 4)

    arm_count = (n_rotors // 2) if coaxial else n_rotors
    sp: Dict[str, Any] = {
        "frame_material": "carbon_fiber",
        "arm_count": arm_count,
        "rotor_count": n_rotors,
        "coaxial_stack": coaxial,
        "foldable": False,
        "prop_guard": False,
        "ip_rating": "IP20",
        "landing_gear": "skid" if mass >= 1.2 else "foam_pads",
        "prop_diameter_in": round(prop_d / 0.0254, 2),
        "wheelbase_m": round(wb, 3),
        "wind_rating_mps": round(min(18.0, 5.5 + math.sqrt(mass) * 3.6), 1),
    }
    if structure_profile:
        sp.update(structure_profile)

    cp = control_profile or _default_multirotor_control(
        mass=mass,
        wb=wb,
        flight_stack=flight_stack,
        tau_down_ratio=tau_down_ratio,
        acro=acro,
    )

    robot = RobotSpec(
        id=rid,
        name=name,
        manufacturer=manufacturer,
        category=category,
        family_id=family_id,
        family_name=family_name,
        size_label=size_label,
        size_rank=size_rank,
        description=desc,
        open_source_repo=repo,
        mass_kg=mass,
        payload_kg=payload,
        dimensions_m=[round(wb, 3), round(wb, 3), round(height, 3)],
        wheelbase_m=wb,
        com_offset_m=[0.0, 0.0, 0.0],
        inertia_matrix=_diag_inertia(ixx, ixx, izz),
        drag_coeffs=[0.35, 0.35, 0.65],
        frontal_areas_m2=[
            round(wb * height * 0.45, 4),
            round(wb * height * 0.45, 4),
            round(wb * wb * 0.42, 4),
        ],
        restitution=0.18,
        ground_friction=0.72,
        buoyancy_volume_m3=round(max(0.0004, mass * 0.0012), 5),
        control_mode="ctbr",
        actuators=_make_multirotor_actuators(
            reverse_rotor_reaction=reverse_rotor_reaction,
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
            tau_down_ratio=tau_down_ratio,
            coaxial_eff_lower=coaxial_eff_lower,
            blade_flapping_coeff=blade_flapping_coeff,
            resistance_ohm=round(max(0.025, 0.14 * (0.5 / max(0.065, wb))), 3),
            phase_offset_deg=phase_offset,
            z_offset=height * 0.25,
            blade_count=blade_count,
            esc_protocol=esc_protocol,
            coaxial=coaxial,
        ),
        battery=BatterySpec(
            chemistry=batt_chem,
            cells_s=batt_s,
            nominal_voltage_v=round(v_nom, 2),
            max_voltage_v=round(v_max, 2),
            cutoff_voltage_v=round(v_cut, 2),
            capacity_mah=batt_mah,
            c_rating=c_rate,
            internal_resistance_ohm=ir_ohm,
            avionics_power_w=round(max(0.8, mass * 3.5), 1),
            compute_power_w=round(max(0.4, min(18.0, edge_tops * 0.25)), 1),
        ),
        sensors=SensorSuiteSpec(
            imu_hz=800 if acro else 400,
            lidar_enabled=mass >= 0.4,
            lidar_rays=32 if mass >= 0.8 else 16,
            lidar_max_range_m=30.0 if mass >= 1.5 else 15.0,
            camera_enabled=True,
            optical_flow=True,
        ),
        edge_target=EdgeHardwareTarget(
            device_name=edge_name,
            tops=edge_tops,
            vram_mb=16384 if edge_tops >= 80 else (8192 if edge_tops >= 20 else 512),
            target_hz=100 if mass < 0.2 else 50,
            precision="fp16" if edge_tops >= 10 else "int8",
        ),
        procedural_style=style,
        structure_profile=sp,
        control_profile=cp,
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
    *,
    family_id: str,
    family_name: str,
    size_label: str,
    size_rank: int,
    vtol: bool = False,
    vtol_type: str = "quadplane",
    tau_m: float = 0.045,
    tau_down_ratio: float = 1.55,
    blade_flapping_coeff: float = 0.018,
    flight_stack: str = "PX4 FixedWing",
    batt_chem: Optional[str] = None,
    structure_profile: Optional[Dict[str, Any]] = None,
    control_profile: Optional[Dict[str, Any]] = None,
) -> RobotSpec:
    acts: List[ActuatorSpec] = []
    tau_down_s = round(tau_m * tau_down_ratio, 4)

    if vtol:
        if vtol_type == "tailsitter":
            lift_positions = [(0.0, span_m * 0.28, 0.04, -1), (0.0, -span_m * 0.28, 0.04, 1)]
        elif vtol_type == "tritilt":
            lift_positions = [
                (len_m * 0.26, span_m * 0.24, 0.06, -1),
                (len_m * 0.26, -span_m * 0.24, 0.06, 1),
                (-len_m * 0.34, 0.0, 0.06, -1),
            ]
        else:
            lift_positions = [
                (0.42, 0.52, 0.08, -1),
                (0.42, -0.52, 0.08, 1),
                (-0.42, 0.52, 0.08, 1),
                (-0.42, -0.52, 0.08, -1),
            ]
        n_lift = len(lift_positions)
        kt = _make_hover_kt(mass + payload, n_lift, max_rpm * 0.85, target_twr=2.15)
        kq = kt * prop_d * 0.08
        for idx, (px, py, pz, sp) in enumerate(lift_positions):
            acts.append(
                ActuatorSpec(
                    id=f"lift_{idx + 1}",
                    name=f"VTOL Lift Rotor {idx + 1}",
                    type="rotor",
                    position=[round(px, 4), round(py, 4), round(pz, 4)],
                    axis=[0.0, 0.0, 1.0],
                    spin_direction=sp,  # type: ignore[arg-type]
                    kv_rpm_per_v=kv,
                    motor_time_constant_s=tau_m,
                    motor_tau_down_s=tau_down_s,
                    coaxial_efficiency=1.0,
                    blade_flapping_coeff=blade_flapping_coeff,
                    prop_diameter_m=prop_d,
                    thrust_coeff_kt=kt,
                    torque_coeff_kq=kq,
                    max_rpm=max_rpm * 0.85,
                    max_current_a=38.0,
                    esc_protocol="DroneCAN",
                )
            )

    if not (vtol and vtol_type == "tailsitter"):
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
                motor_time_constant_s=tau_m,
                motor_tau_down_s=tau_down_s,
                coaxial_efficiency=1.0,
                blade_flapping_coeff=blade_flapping_coeff,
                prop_diameter_m=prop_d,
                thrust_coeff_kt=pusher_kt,
                torque_coeff_kq=pusher_kt * prop_d * 0.08,
                max_rpm=max_rpm,
                max_current_a=45.0,
                esc_protocol="PWM-400Hz",
            )
        )

    for sid, sname, axis, pos in [
        ("ail_l", "Left Aileron", [1.0, 0.0, 0.0], [0.0, round(span_m * 0.35, 3), 0.0]),
        ("ail_r", "Right Aileron", [-1.0, 0.0, 0.0], [0.0, round(-span_m * 0.35, 3), 0.0]),
        ("elev", "Elevator", [0.0, 1.0, 0.0], [round(-len_m * 0.45, 3), 0.0, 0.05]),
        ("rud", "Rudder", [0.0, 0.0, 1.0], [round(-len_m * 0.45, 3), 0.0, 0.14]),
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

    wing_chord_est = max(0.18, len_m * 0.24)
    aspect_ratio = round(span_m / wing_chord_est, 1)
    chem = batt_chem or ("Li-Ion" if batt_mah >= 8000 else "LiPo")

    sp: Dict[str, Any] = {
        "frame_material": "epo_foam_carbon_spar" if mass < 4.0 else "carbon_kevlar_composite",
        "wing_span_m": round(span_m, 3),
        "fuselage_length_m": round(len_m, 3),
        "aspect_ratio": aspect_ratio,
        "vtol_config": vtol_type if vtol else "fixed_wing",
        "coaxial_stack": False,
        "foldable": False,
        "prop_guard": False,
        "ip_rating": "IP43",
        "landing_gear": "vertical_tail_legs" if vtol and vtol_type == "tailsitter" else ("fixed_tricycle" if mass > 6.0 else "belly_land"),
        "wind_rating_mps": round(10.0 + span_m * 1.8, 1),
    }
    if structure_profile:
        sp.update(structure_profile)

    cp = control_profile or _control_profile(
        flight_stack,
        [6.5, 5.8, 3.2] if vtol else [4.8, 5.2, 2.4],
        [0.75, 0.70, 0.35],
        [0.24, 0.26, 0.12],
        2.6 if vtol else 3.2,
        0.58 if vtol else 0.78,
        38.0,
        vtol,
        tau_down_ratio,
    )

    robot = RobotSpec(
        id=rid,
        name=name,
        manufacturer=manufacturer,
        category="vtol_tiltrotor" if vtol else "fixed_wing",
        family_id=family_id,
        family_name=family_name,
        size_label=size_label,
        size_rank=size_rank,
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
            chemistry=chem,
            cells_s=batt_s,
            nominal_voltage_v=round(batt_s * (3.6 if chem == "Li-Ion" else 3.7), 2),
            max_voltage_v=round(batt_s * 4.2, 2),
            cutoff_voltage_v=round(batt_s * 3.1, 2),
            capacity_mah=batt_mah,
            c_rating=15.0 if chem == "Li-Ion" else 25.0,
            internal_resistance_ohm=round(0.006 * batt_s, 4),
            avionics_power_w=10.0,
            compute_power_w=12.0,
        ),
        sensors=SensorSuiteSpec(imu_hz=400, lidar_enabled=True, lidar_rays=32, lidar_max_range_m=45.0),
        edge_target=EdgeHardwareTarget(device_name="Jetson Orin NX", tops=100.0, vram_mb=16384, target_hz=50, precision="fp16"),
        procedural_style=style,
        structure_profile=sp,
        control_profile=cp,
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
    *,
    family_id: str,
    family_name: str,
    size_label: str,
    size_rank: int,
    batt_chem: Optional[str] = None,
    wheel_radius_m: Optional[float] = None,
    max_current_a: float = 22.0,
    ip_rating: str = "IP54",
    drive_type: Optional[str] = None,
    flight_stack: str = "ROS 2 Nav2",
    structure_profile: Optional[Dict[str, Any]] = None,
    control_profile: Optional[Dict[str, Any]] = None,
) -> RobotSpec:
    lx, ly, lz = dims
    wr = wheel_radius_m if wheel_radius_m is not None else round(lz * 0.25, 3)
    acts = [
        ActuatorSpec(id="fl", name="Front Left Wheel", type="wheel", position=[round(lx * 0.35, 3), round(ly * 0.45, 3), round(-lz * 0.3, 3)], axis=[1.0, 0.0, 0.0], spin_direction=0, min_cmd=-1.0, max_cmd=1.0, max_current_a=max_current_a, prop_diameter_m=round(wr * 2.0, 3), esc_protocol="CAN-BUS"),
        ActuatorSpec(id="fr", name="Front Right Wheel", type="wheel", position=[round(lx * 0.35, 3), round(-ly * 0.45, 3), round(-lz * 0.3, 3)], axis=[1.0, 0.0, 0.0], spin_direction=0, min_cmd=-1.0, max_cmd=1.0, max_current_a=max_current_a, prop_diameter_m=round(wr * 2.0, 3), esc_protocol="CAN-BUS"),
        ActuatorSpec(id="rl", name="Rear Left Wheel", type="wheel", position=[round(-lx * 0.35, 3), round(ly * 0.45, 3), round(-lz * 0.3, 3)], axis=[1.0, 0.0, 0.0], spin_direction=0, min_cmd=-1.0, max_cmd=1.0, max_current_a=max_current_a, prop_diameter_m=round(wr * 2.0, 3), esc_protocol="CAN-BUS"),
        ActuatorSpec(id="rr", name="Rear Right Wheel", type="wheel", position=[round(-lx * 0.35, 3), round(-ly * 0.45, 3), round(-lz * 0.3, 3)], axis=[1.0, 0.0, 0.0], spin_direction=0, min_cmd=-1.0, max_cmd=1.0, max_current_a=max_current_a, prop_diameter_m=round(wr * 2.0, 3), esc_protocol="CAN-BUS"),
    ]
    if ackermann:
        acts.append(ActuatorSpec(id="steer", name="Ackermann Steering Servo", type="steering", position=[round(lx * 0.35, 3), 0.0, round(-lz * 0.25, 3)], axis=[0.0, 0.0, 1.0], spin_direction=0, min_cmd=-1.0, max_cmd=1.0, max_current_a=5.0, esc_protocol="PWM-330Hz"))

    chem = batt_chem or ("LiFePO4" if mass > 20 else "LiPo")
    nom_cell_v = 3.2 if chem == "LiFePO4" else (3.6 if chem == "Li-Ion" else 3.7)
    max_cell_v = 3.65 if chem == "LiFePO4" else 4.2
    cut_cell_v = 2.8 if chem == "LiFePO4" else 3.1

    sp: Dict[str, Any] = {
        "frame_material": "anodized_aluminum_steel" if mass >= 15.0 else "abs_aluminum_extrusion",
        "drive_type": drive_type or ("ackermann_4wd" if ackermann else "skid_steer_4wd"),
        "wheel_count": 4,
        "wheel_radius_m": wr,
        "track_width_m": round(ly * 0.88, 3),
        "ip_rating": ip_rating,
        "foldable": False,
        "prop_guard": False,
        "landing_gear": "none",
    }
    if structure_profile:
        sp.update(structure_profile)

    cp = control_profile or _control_profile(
        flight_stack,
        [4.0, 4.0, 3.2],
        [0.4, 0.4, 0.25],
        [0.12, 0.12, 0.08],
        2.5 if not ackermann else 4.2,
        0.35,
        25.0,
        False,
        1.4,
    )

    robot = RobotSpec(
        id=rid,
        name=name,
        manufacturer=manufacturer,
        category="ugv_rover",
        family_id=family_id,
        family_name=family_name,
        size_label=size_label,
        size_rank=size_rank,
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
            chemistry=chem,
            cells_s=batt_s,
            nominal_voltage_v=round(batt_s * nom_cell_v, 2),
            max_voltage_v=round(batt_s * max_cell_v, 2),
            cutoff_voltage_v=round(batt_s * cut_cell_v, 2),
            capacity_mah=batt_mah,
            c_rating=10.0,
            internal_resistance_ohm=0.025 if mass < 100 else 0.015,
            avionics_power_w=12.0,
            compute_power_w=15.0 if mass < 100 else 28.0,
        ),
        sensors=SensorSuiteSpec(imu_hz=200, lidar_enabled=True, lidar_rays=48, lidar_max_range_m=30.0),
        edge_target=EdgeHardwareTarget(device_name="Jetson Orin Nano", tops=40.0, vram_mb=8192, target_hz=50, precision="fp16"),
        procedural_style=style,
        structure_profile=sp,
        control_profile=cp,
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
    *,
    family_id: str,
    family_name: str,
    size_label: str,
    size_rank: int,
    leg_dof: int = 3,
    ip_rating: str = "IP54",
    batt_chem: str = "Li-Ion",
    flight_stack: str = "Unitree SDK2 / MPC",
    structure_profile: Optional[Dict[str, Any]] = None,
    control_profile: Optional[Dict[str, Any]] = None,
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

    sp: Dict[str, Any] = {
        "frame_material": "forged_aluminum_carbon",
        "leg_count": 2 if category == "humanoid" else 4,
        "leg_dof": leg_dof,
        "joint_count": joint_count,
        "track_width_m": round(ly * 0.85, 3),
        "ip_rating": ip_rating,
        "foldable": False,
        "prop_guard": False,
        "landing_gear": "biped_feet" if category == "humanoid" else "quadruped_rubber_feet",
    }
    if structure_profile:
        sp.update(structure_profile)

    cp = control_profile or _control_profile(
        flight_stack,
        [14.0, 14.0, 6.5] if category == "humanoid" else [11.5, 11.5, 5.5],
        [0.6, 0.6, 0.3],
        [0.45, 0.45, 0.18],
        2.0 if category == "humanoid" else 2.8,
        0.32 if category == "humanoid" else 0.45,
        45.0,
        False,
        1.25,
    )

    robot = RobotSpec(
        id=rid,
        name=name,
        manufacturer=manufacturer,
        category=category,
        family_id=family_id,
        family_name=family_name,
        size_label=size_label,
        size_rank=size_rank,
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
            chemistry=batt_chem,
            cells_s=batt_s,
            nominal_voltage_v=round(batt_s * (3.6 if batt_chem == "Li-Ion" else 3.7), 2),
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
        structure_profile=sp,
        control_profile=cp,
    )
    return robot.model_copy(update={"derived_metrics": compute_derived_metrics(robot)})


def _make_auv(
    rid: str,
    name: str,
    manufacturer: str,
    desc: str,
    repo: Optional[str],
    mass: float,
    payload: float,
    dims: List[float],
    buoyancy_volume_m3: float,
    batt_s: int,
    batt_mah: float,
    thrusters: List[tuple],
    style: str,
    *,
    family_id: str,
    family_name: str,
    size_label: str,
    size_rank: int,
    inertia: List[float],
    depth_rating_m: float = 100.0,
    cb_offset_m: Optional[List[float]] = None,
    added_mass_ratio: float = 0.6,
    flight_stack: str = "ArduSub",
    structure_profile: Optional[Dict[str, Any]] = None,
    control_profile: Optional[Dict[str, Any]] = None,
) -> RobotSpec:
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
            motor_tau_down_s=0.14,
            coaxial_efficiency=1.0,
            blade_flapping_coeff=0.0,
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

    sp: Dict[str, Any] = {
        "frame_material": "hdpe_acrylic_pressure_hull",
        "thruster_count": len(thrusters),
        "cb_offset_m": cb_offset_m or [0.0, 0.0, 0.025],
        "added_mass_ratio": added_mass_ratio,
        "depth_rating_m": depth_rating_m,
        "ip_rating": "IP68",
        "foldable": False,
        "prop_guard": True,
        "landing_gear": "ballast_skids",
    }
    if structure_profile:
        sp.update(structure_profile)

    cp = control_profile or _control_profile(
        flight_stack,
        [5.5, 5.5, 4.2],
        [0.65, 0.65, 0.45],
        [0.45, 0.45, 0.30],
        1.8,
        0.75,
        18.0,
        False,
        1.75,
    )

    robot = RobotSpec(
        id=rid,
        name=name,
        manufacturer=manufacturer,
        category="auv_underwater",
        family_id=family_id,
        family_name=family_name,
        size_label=size_label,
        size_rank=size_rank,
        description=desc,
        open_source_repo=repo,
        mass_kg=mass,
        payload_kg=payload,
        dimensions_m=dims,
        wheelbase_m=dims[0],
        inertia_matrix=_diag_inertia(inertia[0], inertia[1], inertia[2]),
        drag_coeffs=[0.95, 1.15, 1.3],
        frontal_areas_m2=[
            round(dims[1] * dims[2] * 0.78, 3),
            round(dims[0] * dims[2] * 0.90, 3),
            round(dims[0] * dims[1] * 0.92, 3),
        ],
        buoyancy_volume_m3=buoyancy_volume_m3,
        control_mode="auv_wrench",
        actuators=acts,
        battery=BatterySpec(
            chemistry="Li-Ion",
            cells_s=batt_s,
            nominal_voltage_v=round(batt_s * 3.7, 2),
            max_voltage_v=round(batt_s * 4.2, 2),
            cutoff_voltage_v=round(batt_s * 3.1, 2),
            capacity_mah=batt_mah,
            c_rating=8.0,
            internal_resistance_ohm=0.03,
            avionics_power_w=14.0,
            compute_power_w=15.0,
        ),
        sensors=SensorSuiteSpec(imu_hz=200, lidar_enabled=True, lidar_rays=32, lidar_max_range_m=20.0),
        edge_target=EdgeHardwareTarget(device_name="Raspberry Pi 5 + Coral", tops=4.0, vram_mb=4096, target_hz=30, precision="int8"),
        procedural_style=style,
        structure_profile=sp,
        control_profile=cp,
    )
    return robot.model_copy(update={"derived_metrics": compute_derived_metrics(robot)})


def _build_warehouse_catalog() -> List[RobotSpec]:
    items: List[RobotSpec] = [
        # ------------------------------------------------------------------
        # 1. openfpv_quad — OpenFPV Freestyle / LR / Cinelifter (4 variants)
        # ------------------------------------------------------------------
        _make_quad(
            "fpv_3in_4s", "3\" 4S Micro FPV Toothpick", "OpenFPV / Betaflight", "quadrotor_x",
            "Agile sub-250g 3-inch 4S micro freestyle quad for tight parks and indoor gaps.",
            "https://github.com/betaflight/betaflight",
            0.21, 0.06, 0.145, 0.048, 4.2e-4, 7.6e-4, 4, 4000, 31000, 0.076, 0.056, 5.2,
            4, 650, 22.0, "quad_fpv",
            family_id="openfpv_quad", family_name="OpenFPV Freestyle / LR / Cinelifter",
            size_label='3" Micro', size_rank=1,
            edge_name="STM32F7 FC", edge_tops=0.5, blade_count=3, tau_m=0.012, tau_down_ratio=1.32,
            blade_flapping_coeff=0.008, esc_protocol="DShot600", batt_c=95.0, batt_ir_ohm=0.022,
            flight_stack="Betaflight 4.5", acro=True,
            structure_profile={"frame_material": "t700_carbon_3mm", "landing_gear": "battery_pad", "ip_rating": "IP20", "wind_rating_mps": 9.5},
        ),
        _make_quad(
            "fpv_5in_6s", "5\" 6S FPV Freestyle Quad", "OpenFPV / Betaflight", "quadrotor_x",
            "High-TWR acrobatic 5-inch racing/freestyle quad with ultra-fast 14ms motor response.",
            "https://github.com/betaflight/betaflight",
            0.68, 0.18, 0.225, 0.08, 0.0032, 0.0055, 4, 1950, 32000, 0.127, 0.095, 5.8,
            6, 1300, 48.0, "quad_fpv",
            family_id="openfpv_quad", family_name="OpenFPV Freestyle / LR / Cinelifter",
            size_label='5" Freestyle', size_rank=2,
            edge_name="STM32H7 + Coral", edge_tops=4.0, blade_count=3, tau_m=0.014, tau_down_ratio=1.35,
            blade_flapping_coeff=0.009, esc_protocol="DShot600", batt_c=120.0, batt_ir_ohm=0.018,
            flight_stack="Betaflight 4.5", acro=True,
            structure_profile={"frame_material": "t700_carbon_5mm", "landing_gear": "tpu_arm_skids", "ip_rating": "IP20", "wind_rating_mps": 13.5},
        ),
        _make_quad(
            "fpv_7in_6s", "7\" 6S Long-Range Mountain Cruiser", "OpenFPV / iNav", "quadrotor_x",
            "Deadcat 7-inch long-range FPV explorer powered by a 4000mAh 21700 Li-Ion pack.",
            "https://github.com/iNavFlight/inav",
            0.96, 0.32, 0.295, 0.09, 0.0074, 0.0132, 4, 1300, 21500, 0.178, 0.102, 3.9,
            6, 4000, 34.0, "quad_fpv",
            family_id="openfpv_quad", family_name="OpenFPV Freestyle / LR / Cinelifter",
            size_label='7" Long Range', size_rank=3,
            edge_name="STM32H7 + VPU", edge_tops=4.0, blade_count=2, tau_m=0.020, tau_down_ratio=1.40,
            blade_flapping_coeff=0.012, esc_protocol="DShot600", batt_chem="Li-Ion", batt_c=12.0, batt_ir_ohm=0.032,
            flight_stack="iNav / Betaflight", acro=True,
            structure_profile={"frame_material": "t700_carbon_6mm", "landing_gear": "tpu_arm_skids", "ip_rating": "IP20", "wind_rating_mps": 15.0},
        ),
        _make_quad(
            "fpv_10in_6s", "10\" 6S Heavy Cinelifter Quad", "OpenFPV / Betaflight", "quadrotor_x",
            "10-inch cinema-camera lifter built for high-speed tracking shots with cinema payloads.",
            "https://github.com/betaflight/betaflight",
            1.85, 1.10, 0.435, 0.14, 0.026, 0.048, 4, 900, 14800, 0.254, 0.127, 3.6,
            6, 6000, 62.0, "quad_fpv",
            family_id="openfpv_quad", family_name="OpenFPV Freestyle / LR / Cinelifter",
            size_label='10" Cinelifter', size_rank=4,
            edge_name="STM32H7 + Orin Nano", edge_tops=40.0, blade_count=3, tau_m=0.028, tau_down_ratio=1.42,
            blade_flapping_coeff=0.015, esc_protocol="DShot600", batt_c=100.0, batt_ir_ohm=0.016,
            flight_stack="Betaflight / ArduCopter", acro=True,
            structure_profile={"frame_material": "t700_carbon_8mm", "landing_gear": "carbon_arch_skid", "ip_rating": "IP20", "wind_rating_mps": 16.5},
        ),

        # ------------------------------------------------------------------
        # 2. betafpv_meteor — BetaFPV Meteor Whoops (3 variants)
        # ------------------------------------------------------------------
        _make_quad(
            "betafpv_meteor65", "BetaFPV Meteor65 1S Whoop", "BetaFPV", "quadrotor_x",
            "Ultralight 65mm ducted 1S brushless tiny whoop with 0802 19500KV motors.",
            "https://github.com/betaflight/betaflight",
            0.023, 0.008, 0.065, 0.032, 8.2e-6, 1.4e-5, 4, 19500, 38000, 0.031, 0.020, 2.9,
            1, 300, 4.5, "quad_ducted",
            family_id="betafpv_meteor", family_name="BetaFPV Meteor Whoops",
            size_label="65mm 1S", size_rank=1,
            edge_name="STM32F411 FC", edge_tops=0.1, blade_count=3, tau_m=0.011, tau_down_ratio=1.28,
            blade_flapping_coeff=0.007, esc_protocol="DShot300", batt_c=75.0, batt_ir_ohm=0.085,
            flight_stack="Betaflight 4.5", acro=True,
            structure_profile={"frame_material": "injection_molded_pp", "prop_guard": True, "landing_gear": "integrated_ducts", "ip_rating": "IP20", "wind_rating_mps": 3.0},
        ),
        _make_quad(
            "betafpv_meteor75", "BetaFPV Meteor75 1S Whoop", "BetaFPV", "quadrotor_x",
            "75mm indoor/backyard 1S whoop with 40mm propellers and BT2.0 450mAh battery.",
            "https://github.com/betaflight/betaflight",
            0.025, 0.012, 0.075, 0.035, 1.3e-5, 2.2e-5, 4, 19500, 34000, 0.040, 0.024, 3.1,
            1, 450, 5.2, "quad_ducted",
            family_id="betafpv_meteor", family_name="BetaFPV Meteor Whoops",
            size_label="75mm 1S", size_rank=2,
            edge_name="STM32F411 FC", edge_tops=0.1, blade_count=2, tau_m=0.012, tau_down_ratio=1.30,
            blade_flapping_coeff=0.008, esc_protocol="DShot300", batt_c=75.0, batt_ir_ohm=0.072,
            flight_stack="Betaflight 4.5", acro=True,
            structure_profile={"frame_material": "injection_molded_pp", "prop_guard": True, "landing_gear": "integrated_ducts", "ip_rating": "IP20", "wind_rating_mps": 4.0},
        ),
        _make_quad(
            "betafpv_meteor85", "BetaFPV Meteor85 2S Whoop", "BetaFPV", "quadrotor_x",
            "Punchy 85mm 2S outdoor acro whoop running 1103 11000KV motors and 2-inch props.",
            "https://github.com/betaflight/betaflight",
            0.044, 0.028, 0.088, 0.040, 3.8e-5, 6.6e-5, 4, 11000, 32000, 0.051, 0.038, 3.5,
            2, 450, 9.5, "quad_ducted",
            family_id="betafpv_meteor", family_name="BetaFPV Meteor Whoops",
            size_label="85mm 2S", size_rank=3,
            edge_name="STM32F405 FC", edge_tops=0.2, blade_count=2, tau_m=0.013, tau_down_ratio=1.32,
            blade_flapping_coeff=0.009, esc_protocol="DShot600", batt_c=75.0, batt_ir_ohm=0.055,
            flight_stack="Betaflight 4.5", acro=True,
            structure_profile={"frame_material": "pa12_reinforced_pp", "prop_guard": True, "landing_gear": "integrated_ducts", "ip_rating": "IP20", "wind_rating_mps": 6.5},
        ),

        # ------------------------------------------------------------------
        # 3. cinewhoop_ducted — Cinewhoop Ducted (2 variants)
        # ------------------------------------------------------------------
        _make_quad(
            "cinewhoop_25_ducted", "Cinewhoop 2.5\" Ducted", "OpenFPV Indoor", "quadrotor_x",
            "Shrouded propeller indoor inspection quad engineered for safe proximity flight.",
            "https://github.com/betaflight/betaflight",
            0.29, 0.08, 0.14, 0.06, 0.0009, 0.0016, 4, 3800, 29000, 0.064, 0.04, 3.2,
            4, 850, 20.0, "quad_ducted",
            family_id="cinewhoop_ducted", family_name="Cinewhoop Ducted",
            size_label='2.5" Ducted', size_rank=1,
            edge_name="Raspberry Pi Zero 2 + NPU", edge_tops=2.0, blade_count=3,
            tau_m=0.016, tau_down_ratio=1.35, blade_flapping_coeff=0.010, batt_c=80.0, batt_ir_ohm=0.024,
            flight_stack="Betaflight 4.5", acro=True,
            structure_profile={"frame_material": "carbon_eva_ducts", "prop_guard": True, "landing_gear": "duct_rim", "ip_rating": "IP20", "wind_rating_mps": 7.5},
        ),
        _make_quad(
            "cinewhoop_35_ducted", "Cinewhoop 3.5\" HD Ducted", "OpenFPV Cinema", "quadrotor_x",
            "Ducted 3.5-inch 6S cinema quad carrying action or naked cinema cameras indoors.",
            "https://github.com/betaflight/betaflight",
            0.56, 0.18, 0.175, 0.072, 0.0024, 0.0044, 4, 2050, 27000, 0.089, 0.064, 3.4,
            6, 1300, 32.0, "quad_ducted",
            family_id="cinewhoop_ducted", family_name="Cinewhoop Ducted",
            size_label='3.5" Cine', size_rank=2,
            edge_name="STM32H7 + Coral", edge_tops=4.0, blade_count=3,
            tau_m=0.018, tau_down_ratio=1.38, blade_flapping_coeff=0.011, batt_c=95.0, batt_ir_ohm=0.020,
            flight_stack="Betaflight 4.5", acro=True,
            structure_profile={"frame_material": "carbon_pc_ducts", "prop_guard": True, "landing_gear": "duct_rim", "ip_rating": "IP20", "wind_rating_mps": 10.5},
        ),

        # ------------------------------------------------------------------
        # 4. bitcraze_crazyflie — Bitcraze Crazyflie (2 variants)
        # Catalog order starts front-left (firmware M4), spinning CW with positive yaw reaction.
        # ------------------------------------------------------------------
        _make_quad(
            "crazyflie_21", "Bitcraze Crazyflie 2.1", "Bitcraze", "quadrotor_x",
            "27g open-source nano research quadrotor ideal for indoor swarms and micro-RL.",
            "https://github.com/bitcraze/crazyflie-firmware",
            0.027, 0.015, 0.092, 0.029, 1.4e-5, 2.2e-5, 4, 14000, 26000, 0.045, 0.025, 2.1,
            1, 250, 1.8, "quad_nano",
            family_id="bitcraze_crazyflie", family_name="Bitcraze Crazyflie",
            size_label="27g Brushed", size_rank=1,
            reverse_rotor_reaction=True,
            edge_name="GAP8 RISC-V", edge_tops=0.15, tau_m=0.018, tau_down_ratio=1.25,
            blade_flapping_coeff=0.012, esc_protocol="PWM-Brushed", batt_c=25.0, batt_ir_ohm=0.12,
            flight_stack="Crazyflie Firmware",
            structure_profile={"frame_material": "pcb_structural", "prop_guard": False, "landing_gear": "motor_pod_feet", "ip_rating": "IP10", "wind_rating_mps": 1.8},
        ),
        _make_quad(
            "crazyflie_21_brushless", "Bitcraze Crazyflie 2.1 Brushless", "Bitcraze", "quadrotor_x",
            "34g brushless upgrade of Crazyflie 2.1 with 100mm diagonal frame and higher payload.",
            "https://github.com/bitcraze/crazyflie-firmware",
            0.034, 0.022, 0.100, 0.034, 2.1e-5, 3.6e-5, 4, 10000, 28000, 0.055, 0.030, 2.9,
            1, 350, 4.2, "quad_nano",
            family_id="bitcraze_crazyflie", family_name="Bitcraze Crazyflie",
            size_label="34g Brushless", size_rank=2,
            reverse_rotor_reaction=True,
            edge_name="GAP8 RISC-V", edge_tops=0.15, tau_m=0.013, tau_down_ratio=1.32,
            blade_flapping_coeff=0.010, esc_protocol="DShot300", batt_c=40.0, batt_ir_ohm=0.08,
            flight_stack="Crazyflie Firmware",
            structure_profile={"frame_material": "pcb_carbon_frame", "prop_guard": False, "landing_gear": "plastic_legs", "ip_rating": "IP10", "wind_rating_mps": 3.5},
        ),

        # ------------------------------------------------------------------
        # 5. holybro_px4 — Holybro PX4 Research (3 variants)
        # ------------------------------------------------------------------
        _make_quad(
            "holybro_s500_v2", "Holybro S500 V2 Development Quad", "Holybro / PX4", "quadrotor_x",
            "Entry-level 480mm glass-fiber reinforced PX4 educational and prototyping quadrotor.",
            "https://github.com/PX4/PX4-Autopilot",
            1.32, 0.50, 0.48, 0.24, 0.021, 0.039, 4, 920, 10200, 0.254, 0.114, 2.4,
            4, 4000, 28.0, "quad_x_classic",
            family_id="holybro_px4", family_name="Holybro PX4 Research",
            size_label="480mm S500", size_rank=1,
            edge_name="Raspberry Pi 5", edge_tops=2.0, tau_m=0.028, tau_down_ratio=1.44,
            blade_flapping_coeff=0.015, flight_stack="PX4 v1.15",
            structure_profile={"frame_material": "fr4_carbon_arms", "landing_gear": "tall_t_skid", "ip_rating": "IP20", "wind_rating_mps": 10.0},
        ),
        _make_quad(
            "holybro_x500_v2", "PX4 Holybro X500 V2", "Holybro / PX4", "quadrotor_x",
            "Standard 500mm carbon-fiber PX4 development quadrotor with Jetson/Pixhawk 6C mount.",
            "https://github.com/PX4/PX4-Autopilot",
            1.65, 0.65, 0.50, 0.24, 0.029, 0.055, 4, 920, 10500, 0.254, 0.114, 2.6,
            4, 5000, 32.0, "quad_x_carbon",
            family_id="holybro_px4", family_name="Holybro PX4 Research",
            size_label="500mm X500", size_rank=2,
            edge_name="Jetson Orin Nano", edge_tops=40.0, tau_m=0.030, tau_down_ratio=1.45,
            blade_flapping_coeff=0.015, flight_stack="PX4 v1.15",
            structure_profile={"frame_material": "carbon_fiber_tubes", "landing_gear": "tall_t_skid", "ip_rating": "IP20", "wind_rating_mps": 11.5},
        ),
        _make_quad(
            "holybro_x650", "Holybro X650 Carbon Research Quad", "Holybro / PX4", "quadrotor_x",
            "650mm folding-arm heavy research quadrotor for LiDAR, Jetson Orin NX, and payloads.",
            "https://github.com/PX4/PX4-Autopilot",
            2.85, 2.10, 0.65, 0.34, 0.088, 0.165, 4, 380, 7800, 0.381, 0.140, 2.45,
            6, 10000, 42.0, "quad_x_carbon",
            family_id="holybro_px4", family_name="Holybro PX4 Research",
            size_label="650mm X650", size_rank=3,
            edge_name="Jetson Orin NX", edge_tops=100.0, tau_m=0.038, tau_down_ratio=1.52,
            blade_flapping_coeff=0.018, esc_protocol="DroneCAN", flight_stack="PX4 v1.15",
            structure_profile={"frame_material": "carbon_fiber_folding", "foldable": True, "landing_gear": "carbon_t_skid", "ip_rating": "IP33", "wind_rating_mps": 13.0},
        ),

        # ------------------------------------------------------------------
        # 6. modalai_starling — ModalAI VOXL Autonomy (2 variants)
        # ------------------------------------------------------------------
        _make_quad(
            "modalai_starling_2", "ModalAI Starling 2", "ModalAI", "quadrotor_x",
            "NDAA-compliant 285g VOXL 2 autonomy drone engineered for GPS-denied indoor flight.",
            "https://github.com/PX4/PX4-Autopilot",
            0.285, 0.10, 0.230, 0.085, 0.0012, 0.0022, 4, 3600, 22000, 0.076, 0.048, 2.8,
            2, 3000, 14.0, "quad_x_carbon",
            family_id="modalai_starling", family_name="ModalAI VOXL Autonomy",
            size_label="230mm Indoor", size_rank=1,
            edge_name="VOXL 2 QRB5165", edge_tops=15.0, blade_count=3, tau_m=0.016, tau_down_ratio=1.38,
            blade_flapping_coeff=0.010, batt_chem="Li-Ion", batt_c=10.0, batt_ir_ohm=0.035,
            flight_stack="PX4 / VOXL SDK",
            structure_profile={"frame_material": "carbon_fiber", "prop_guard": True, "landing_gear": "carbon_feet", "ip_rating": "IP20", "wind_rating_mps": 8.0},
        ),
        _make_quad(
            "modalai_starling_2_max", "ModalAI Starling 2 Max", "ModalAI", "quadrotor_x",
            "Outdoor-capable 566g VOXL 2 development drone with dual 2S 18650 series packs (4S).",
            "https://github.com/PX4/PX4-Autopilot",
            0.566, 0.50, 0.322, 0.115, 0.0052, 0.0094, 4, 1650, 15500, 0.152, 0.076, 2.7,
            4, 3000, 22.0, "quad_x_carbon",
            family_id="modalai_starling", family_name="ModalAI VOXL Autonomy",
            size_label="322mm Max", size_rank=2,
            edge_name="VOXL 2 QRB5165", edge_tops=15.0, tau_m=0.022, tau_down_ratio=1.42,
            blade_flapping_coeff=0.013, batt_chem="Li-Ion", batt_c=10.0, batt_ir_ohm=0.055,
            flight_stack="PX4 / VOXL SDK",
            structure_profile={"frame_material": "carbon_fiber", "landing_gear": "carbon_feet", "ip_rating": "IP32", "wind_rating_mps": 12.0},
        ),

        # ------------------------------------------------------------------
        # 7. dji_folding — DJI Consumer Folding (3 variants)
        # ------------------------------------------------------------------
        _make_quad(
            "dji_mini_4_pro", "DJI Mini 4 Pro", "DJI", "quadrotor_x",
            "Sub-249g folding omnidirectional-sensing camera drone with 34-minute endurance.",
            None,
            0.249, 0.04, 0.247, 0.064, 0.0011, 0.0020, 4, 2750, 16200, 0.152, 0.068, 2.35,
            2, 2593, 9.5, "quad_folding",
            family_id="dji_folding", family_name="DJI Consumer Folding",
            size_label="<249g Sub-250", size_rank=1,
            edge_name="Onboard VPU", edge_tops=4.0, tau_m=0.022, tau_down_ratio=1.45,
            blade_flapping_coeff=0.016, esc_protocol="DJI-SmartESC", batt_chem="Li-Ion", batt_c=5.0,
            batt_ir_ohm=0.045, flight_stack="DJI FlightController",
            structure_profile={"frame_material": "injection_magnesium_polymer", "foldable": True, "landing_gear": "integrated_front_legs", "ip_rating": "IP20", "wind_rating_mps": 10.7},
        ),
        _make_quad(
            "dji_air_3s", "DJI Air 3S", "DJI", "quadrotor_x",
            "724g dual-camera folding drone with forward-facing LiDAR and 45-min Li-Ion endurance.",
            None,
            0.724, 0.08, 0.338, 0.095, 0.0068, 0.0128, 4, 1480, 12800, 0.221, 0.092, 2.5,
            4, 4276, 15.0, "quad_folding",
            family_id="dji_folding", family_name="DJI Consumer Folding",
            size_label="724g Mid-Size", size_rank=2,
            edge_name="Onboard VPU", edge_tops=6.0, tau_m=0.028, tau_down_ratio=1.48,
            blade_flapping_coeff=0.016, esc_protocol="DJI-SmartESC", batt_chem="Li-Ion", batt_c=5.0,
            batt_ir_ohm=0.040, flight_stack="DJI FlightController",
            structure_profile={"frame_material": "reinforced_polymer_magnesium", "foldable": True, "landing_gear": "integrated_front_legs", "ip_rating": "IP20", "wind_rating_mps": 12.0},
        ),
        _make_quad(
            "dji_mavic_3_pro", "DJI Mavic 3 Pro", "DJI", "quadrotor_x",
            "Compact folding tri-camera aerial cinematographer with long endurance and APAS sensing.",
            None,
            0.958, 0.10, 0.38, 0.11, 0.011, 0.021, 4, 1380, 11800, 0.24, 0.10, 2.55,
            4, 5000, 18.0, "quad_folding",
            family_id="dji_folding", family_name="DJI Consumer Folding",
            size_label="958g Pro", size_rank=3,
            edge_name="Onboard VPU", edge_tops=8.0, tau_m=0.030, tau_down_ratio=1.52,
            blade_flapping_coeff=0.016, esc_protocol="DJI-SmartESC", batt_chem="Li-Ion", batt_c=5.0,
            batt_ir_ohm=0.035, flight_stack="DJI FlightController",
            structure_profile={"frame_material": "reinforced_polymer_magnesium", "foldable": True, "landing_gear": "integrated_front_legs", "ip_rating": "IP20", "wind_rating_mps": 12.0},
        ),

        # ------------------------------------------------------------------
        # 8. dji_matrice — DJI Matrice Enterprise (3 variants)
        # ------------------------------------------------------------------
        _make_quad(
            "dji_matrice_30t", "DJI Matrice 30T", "DJI Enterprise", "quadrotor_x",
            "Compact IP55 thermal/zoom enterprise drone with folding arms and dual TB30 batteries.",
            None,
            3.77, 0.23, 0.668, 0.215, 0.095, 0.180, 4, 620, 8400, 0.406, 0.145, 2.35,
            6, 11760, 28.0, "quad_industrial",
            family_id="dji_matrice", family_name="DJI Matrice Enterprise",
            size_label="668mm M30T", size_rank=1,
            edge_name="Jetson Orin NX", edge_tops=100.0, tau_m=0.038, tau_down_ratio=1.55,
            blade_flapping_coeff=0.019, esc_protocol="DJI-SmartESC", batt_c=15.0, batt_ir_ohm=0.018,
            flight_stack="DJI Enterprise SDK",
            structure_profile={"frame_material": "carbon_magnesium_sealed", "foldable": True, "ip_rating": "IP55", "landing_gear": "fixed_carbon_skid", "wind_rating_mps": 15.0},
        ),
        _make_quad(
            "dji_matrice_350_rtk", "DJI Matrice 350 RTK", "DJI Enterprise", "quadrotor_x",
            "Flagship industrial inspection quadrotor with IP55 weather sealing and dual-TB65 power.",
            None,
            6.47, 2.70, 0.895, 0.43, 0.24, 0.46, 4, 420, 6800, 0.533, 0.19, 2.25,
            12, 5880, 35.0, "quad_industrial",
            family_id="dji_matrice", family_name="DJI Matrice Enterprise",
            size_label="895mm M350", size_rank=2,
            edge_name="Jetson AGX Orin", edge_tops=275.0, tau_m=0.045, tau_down_ratio=1.64,
            blade_flapping_coeff=0.021, esc_protocol="DJI-SmartESC", batt_c=20.0, batt_ir_ohm=0.028,
            flight_stack="DJI Enterprise SDK",
            structure_profile={"frame_material": "carbon_composite_sealed", "foldable": True, "ip_rating": "IP55", "landing_gear": "detachable_t_skid", "wind_rating_mps": 12.0},
        ),
        _make_quad(
            "dji_matrice_600_pro", "DJI Matrice 600 Pro Hexacopter", "DJI Enterprise", "hexarotor",
            "Heavy-lift 6-rotor cinema/LiDAR platform with 6-pack TB47S redundancy and A3 Pro FC.",
            None,
            9.50, 6.00, 1.133, 0.727, 0.62, 1.15, 6, 360, 6200, 0.533, 0.18, 2.2,
            6, 27000, 42.0, "hex_carbon",
            family_id="dji_matrice", family_name="DJI Matrice Enterprise",
            size_label="1133mm M600 Hexa", size_rank=3,
            edge_name="Jetson AGX Orin", edge_tops=275.0, phase_offset=30.0, tau_m=0.052, tau_down_ratio=1.68,
            blade_flapping_coeff=0.022, esc_protocol="DJI-SmartESC", batt_c=20.0, batt_ir_ohm=0.012,
            flight_stack="DJI A3 Pro",
            structure_profile={"frame_material": "carbon_fiber_folding", "foldable": True, "ip_rating": "IP43", "landing_gear": "retractable_t_skid", "wind_rating_mps": 8.0},
        ),

        # ------------------------------------------------------------------
        # 9. dji_agras — DJI Agras Heavy Coaxial (2 coaxial octocopters)
        # ------------------------------------------------------------------
        _make_quad(
            "dji_agras_t25", "DJI Agras T25 Coaxial X8", "DJI Agriculture", "octorotor",
            "Compact coaxial X8 agricultural spraying octocopter (8 stacked rotors, 20kg tank).",
            None,
            32.0, 20.0, 1.925, 0.78, 4.6, 8.2, 8, 135, 4200, 1.270, 0.36, 2.15,
            14, 15500, 95.0, "octo_heavy",
            family_id="dji_agras", family_name="DJI Agras Heavy Coaxial",
            size_label="1925mm Coax X8", size_rank=1,
            edge_name="Dual Phased-Array Radar + NPU", edge_tops=40.0, phase_offset=45.0,
            coaxial=True, coaxial_eff_lower=0.84, tau_m=0.075, tau_down_ratio=1.82,
            blade_flapping_coeff=0.026, esc_protocol="DJI-CAN-FOC", batt_c=15.0, batt_ir_ohm=0.024,
            flight_stack="DJI Agras FC",
            structure_profile={"frame_material": "carbon_truss_sealed", "foldable": True, "coaxial_stack": True, "ip_rating": "IP67", "landing_gear": "heavy_arch_skid", "wind_rating_mps": 8.0},
        ),
        _make_quad(
            "dji_agras_t50", "DJI Agras T50 Coaxial X8", "DJI Agriculture", "octorotor",
            "Heavy-lift coaxial X8 agricultural octocopter (8 stacked rotors, 40kg spray payload).",
            None,
            52.0, 40.0, 2.200, 0.85, 9.8, 17.6, 8, 115, 3800, 1.372, 0.40, 2.10,
            14, 30000, 120.0, "octo_heavy",
            family_id="dji_agras", family_name="DJI Agras Heavy Coaxial",
            size_label="2200mm Coax X8", size_rank=2,
            edge_name="Dual Phased-Array Radar + NPU", edge_tops=60.0, phase_offset=45.0,
            coaxial=True, coaxial_eff_lower=0.84, tau_m=0.088, tau_down_ratio=1.85,
            blade_flapping_coeff=0.028, esc_protocol="DJI-CAN-FOC", batt_c=15.0, batt_ir_ohm=0.016,
            flight_stack="DJI Agras FC",
            structure_profile={"frame_material": "carbon_truss_sealed", "foldable": True, "coaxial_stack": True, "ip_rating": "IP67", "landing_gear": "heavy_arch_skid", "wind_rating_mps": 8.0},
        ),

        # ------------------------------------------------------------------
        # 10. freefly_systems — Freefly Industrial & Cinema (2 variants)
        # ------------------------------------------------------------------
        _make_quad(
            "freefly_astro", "Freefly Astro Industrial Quad", "Freefly Systems", "quadrotor_x",
            "NDAA-compliant folding industrial mapping quadrotor with Auterion Skynode avionics.",
            "https://github.com/PX4/PX4-Autopilot",
            4.55, 2.40, 0.96, 0.35, 0.16, 0.30, 4, 380, 6400, 0.559, 0.178, 2.4,
            6, 14000, 38.0, "quad_industrial",
            family_id="freefly_systems", family_name="Freefly Industrial & Cinema",
            size_label="Astro Mapping", size_rank=1,
            edge_name="Auterion Skynode / Orin NX", edge_tops=100.0, tau_m=0.044, tau_down_ratio=1.60,
            blade_flapping_coeff=0.020, esc_protocol="DroneCAN", batt_chem="Li-Ion", batt_c=10.0,
            batt_ir_ohm=0.022, flight_stack="PX4 / AuterionOS",
            structure_profile={"frame_material": "carbon_fiber_monocoque", "foldable": True, "ip_rating": "IP43", "landing_gear": "retractable_carbon_skid", "wind_rating_mps": 12.0},
        ),
        _make_quad(
            "freefly_alta_x", "Freefly Alta X Heavy Cinema Quad", "Freefly Systems", "quadrotor_x",
            "15.9kg payload heavy-lift folding cinema quadrotor running open-source PX4 firmware.",
            "https://github.com/PX4/PX4-Autopilot",
            10.8, 15.9, 1.415, 0.56, 1.38, 2.55, 4, 210, 4800, 0.838, 0.254, 2.15,
            12, 16000, 75.0, "quad_industrial",
            family_id="freefly_systems", family_name="Freefly Industrial & Cinema",
            size_label="Alta X Heavy", size_rank=2,
            edge_name="Jetson AGX Orin", edge_tops=275.0, tau_m=0.068, tau_down_ratio=1.75,
            blade_flapping_coeff=0.024, esc_protocol="DroneCAN", batt_c=35.0, batt_ir_ohm=0.018,
            flight_stack="PX4 / Freefly",
            structure_profile={"frame_material": "carbon_fiber_activeblade", "foldable": True, "ip_rating": "IP43", "landing_gear": "vibration_isolated_skid", "wind_rating_mps": 15.0},
        ),

        # ------------------------------------------------------------------
        # 11. parrot_anafi — Parrot Anafi (2 variants)
        # ------------------------------------------------------------------
        _make_quad(
            "parrot_anafi_usa", "Parrot Anafi USA", "Parrot", "quadrotor_x",
            "Lightweight IP53 ruggedized thermal/32x-zoom inspection drone built for defense/SAR.",
            None,
            0.50, 0.148, 0.340, 0.084, 0.0041, 0.0078, 4, 1850, 14500, 0.152, 0.072, 2.45,
            3, 3400, 13.0, "quad_folding",
            family_id="parrot_anafi", family_name="Parrot Anafi",
            size_label="500g USA", size_rank=1,
            edge_name="Onboard DSP", edge_tops=4.0, tau_m=0.025, tau_down_ratio=1.45,
            blade_flapping_coeff=0.015, batt_c=10.0, batt_ir_ohm=0.036, flight_stack="Parrot Olympe",
            structure_profile={"frame_material": "carbon_reinforced_polyamide", "foldable": True, "ip_rating": "IP53", "landing_gear": "folded_arm_feet", "wind_rating_mps": 14.7},
        ),
        _make_quad(
            "parrot_anafi_ai", "Parrot Anafi Ai", "Parrot", "quadrotor_x",
            "4G-connected autonomous photogrammetry drone with tilting stereo avoidance gimbal.",
            "https://github.com/Parrot-Developers/olympe",
            0.898, 0.18, 0.410, 0.115, 0.0098, 0.0185, 4, 1480, 12600, 0.210, 0.088, 2.40,
            3, 6800, 18.0, "quad_folding",
            family_id="parrot_anafi", family_name="Parrot Anafi",
            size_label="898g 4G AI", size_rank=2,
            edge_name="Onboard NPU", edge_tops=6.0, tau_m=0.029, tau_down_ratio=1.48,
            blade_flapping_coeff=0.016, batt_c=10.0, batt_ir_ohm=0.026, flight_stack="Parrot Olympe / AirSDK",
            structure_profile={"frame_material": "carbon_reinforced_polyamide", "foldable": True, "ip_rating": "IP53", "landing_gear": "fixed_rear_feet", "wind_rating_mps": 12.7},
        ),

        # ------------------------------------------------------------------
        # 12. skydio_uav — Skydio Autonomous (2 variants)
        # ------------------------------------------------------------------
        _make_quad(
            "skydio_2_plus", "Skydio 2+", "Skydio", "quadrotor_x",
            "6-camera 360-degree visual-navigation autonomy drone for dynamic obstacle tracking.",
            None,
            0.775, 0.08, 0.273, 0.076, 0.0054, 0.0102, 4, 1720, 14800, 0.165, 0.078, 2.55,
            3, 5410, 20.0, "quad_x_carbon",
            family_id="skydio_uav", family_name="Skydio Autonomous",
            size_label="2+ Consumer", size_rank=1,
            edge_name="Jetson TX2", edge_tops=1.3, tau_m=0.024, tau_down_ratio=1.44,
            blade_flapping_coeff=0.014, batt_c=12.0, batt_ir_ohm=0.028, flight_stack="Skydio Autonomy",
            structure_profile={"frame_material": "magnesium_unibody", "foldable": False, "ip_rating": "IP20", "landing_gear": "motor_pod_pads", "wind_rating_mps": 11.2},
        ),
        _make_quad(
            "skydio_x10", "Skydio X10 Enterprise", "Skydio", "quadrotor_x",
            "IP55 autonomous enterprise drone with Jetson Orin SoC and night-capable spatial AI.",
            None,
            2.11, 0.64, 0.590, 0.145, 0.042, 0.079, 4, 780, 9600, 0.305, 0.118, 2.45,
            5, 8419, 30.0, "quad_industrial",
            family_id="skydio_uav", family_name="Skydio Autonomous",
            size_label="X10 Enterprise", size_rank=2,
            edge_name="Jetson Orin SoC", edge_tops=40.0, tau_m=0.034, tau_down_ratio=1.52,
            blade_flapping_coeff=0.017, batt_c=15.0, batt_ir_ohm=0.024, flight_stack="Skydio Autonomy",
            structure_profile={"frame_material": "carbon_magnesium_sealed", "foldable": True, "ip_rating": "IP55", "landing_gear": "integrated_arm_legs", "wind_rating_mps": 12.8},
        ),

        # ------------------------------------------------------------------
        # 13. research_multirotors — Research Multirotors (4 variants)
        # ------------------------------------------------------------------
        _make_quad(
            "3dr_iris_plus", "3DR Iris+ (Plus)", "3D Robotics / ArduPilot", "quadrotor_x",
            "Classic ArduCopter/PX4 Gazebo benchmark quadrotor with 3-axis gimbal rail.",
            "https://github.com/ArduPilot/ardupilot",
            1.28, 0.40, 0.55, 0.22, 0.024, 0.044, 4, 950, 9800, 0.24, 0.11, 2.3,
            3, 3500, 22.0, "quad_x_classic",
            family_id="research_multirotors", family_name="Research Multirotors",
            size_label="550mm Quad", size_rank=1,
            edge_name="Pixhawk 6X / Pi 5", edge_tops=2.0, tau_m=0.030, tau_down_ratio=1.45,
            blade_flapping_coeff=0.015, flight_stack="ArduCopter 4.5",
            structure_profile={"frame_material": "glass_filled_nylon", "landing_gear": "arched_legs", "ip_rating": "IP20", "wind_rating_mps": 9.0},
        ),
        _make_quad(
            "rotors_pelican", "RotorS AscTec Pelican", "Ascending Technologies", "quadrotor_plus",
            "Plus-configuration research quadrotor widely used in MPC and visual-inertial RL papers.",
            "https://github.com/ethz-asl/rotors_simulator",
            1.15, 0.50, 0.52, 0.21, 0.015, 0.028, 4, 960, 10200, 0.254, 0.11, 2.5,
            3, 6250, 25.0, "quad_plus_frame",
            family_id="research_multirotors", family_name="Research Multirotors",
            size_label="520mm Plus", size_rank=2,
            edge_name="Jetson Xavier NX", edge_tops=21.0, phase_offset=0.0, tau_m=0.030, tau_down_ratio=1.42,
            blade_flapping_coeff=0.016, flight_stack="ETH RotorS MPC",
            structure_profile={"frame_material": "carbon_fiber", "landing_gear": "cross_skid", "ip_rating": "IP20", "wind_rating_mps": 10.0},
        ),
        _make_quad(
            "asctec_firefly", "AscTec Firefly Hexacopter", "Ascending Technologies", "hexarotor",
            "Redundant 6-rotor ETH Zurich RotorS research platform resilient to single motor failure.",
            "https://github.com/ethz-asl/rotors_simulator",
            1.57, 0.60, 0.61, 0.18, 0.035, 0.098, 6, 1000, 10000, 0.203, 0.10, 2.5,
            4, 4500, 24.0, "hex_carbon",
            family_id="research_multirotors", family_name="Research Multirotors",
            size_label="610mm Hexa", size_rank=3,
            edge_name="Jetson Orin Nano", edge_tops=40.0, phase_offset=30.0, tau_m=0.030, tau_down_ratio=1.44,
            blade_flapping_coeff=0.015, flight_stack="ETH RotorS MPC",
            structure_profile={"frame_material": "carbon_fiber", "landing_gear": "tripod_skid", "ip_rating": "IP20", "wind_rating_mps": 11.0},
        ),
        _make_quad(
            "tarot_t960_hexa", "Tarot T960 Folding Hexacopter", "Tarot / ArduPilot", "hexarotor",
            "960mm folding carbon-tube hexacopter supporting heavy cinema gimbals and LiDAR rigs.",
            "https://github.com/ArduPilot/ardupilot",
            3.85, 3.00, 0.96, 0.36, 0.19, 0.36, 6, 380, 6500, 0.457, 0.145, 2.35,
            6, 12000, 38.0, "hex_carbon",
            family_id="research_multirotors", family_name="Research Multirotors",
            size_label="960mm Hexa", size_rank=4,
            edge_name="Jetson Orin NX", edge_tops=100.0, phase_offset=30.0, tau_m=0.048, tau_down_ratio=1.68,
            blade_flapping_coeff=0.020, flight_stack="ArduCopter 4.5",
            structure_profile={"frame_material": "carbon_fiber_tubes", "foldable": True, "landing_gear": "retractable_t_skid", "ip_rating": "IP20", "wind_rating_mps": 11.5},
        ),

        # ------------------------------------------------------------------
        # 14. heavy_coaxial — Heavy & Coaxial Templates (3 variants)
        # ------------------------------------------------------------------
        _make_quad(
            "coaxial_bicopter", "Coaxial Dual-Stack Bicopter", "DroneLab OpenAir", "coaxial",
            "Counter-rotating coaxial bicopter offering compact footprint and high disk loading.",
            None,
            1.45, 0.45, 0.34, 0.29, 0.022, 0.032, 4, 1120, 11500, 0.228, 0.11, 2.4,
            4, 4200, 28.0, "coaxial_bicopter",
            family_id="heavy_coaxial", family_name="Heavy & Coaxial Templates",
            size_label="340mm Coax Bi", size_rank=1,
            edge_name="Jetson Orin Nano", edge_tops=40.0, coaxial=True, coaxial_eff_lower=0.84,
            tau_m=0.030, tau_down_ratio=1.48, blade_flapping_coeff=0.017, flight_stack="PX4 v1.15",
            structure_profile={"frame_material": "carbon_aluminum_cnc", "coaxial_stack": True, "landing_gear": "t_skid", "ip_rating": "IP32", "wind_rating_mps": 11.0},
        ),
        _make_quad(
            "custom_modular_quad", "Custom Modular Research Quad", "DroneLab Studio", "custom",
            "Configurable sandbox quadrotor template ready for CAD mesh import and actuator tuning.",
            None,
            2.1, 0.9, 0.58, 0.26, 0.041, 0.078, 4, 780, 9600, 0.305, 0.13, 2.75,
            6, 6000, 35.0, "quad_custom_modular",
            family_id="heavy_coaxial", family_name="Heavy & Coaxial Templates",
            size_label="580mm Modular", size_rank=2,
            edge_name="Jetson Orin NX", edge_tops=100.0, tau_m=0.032, tau_down_ratio=1.48,
            blade_flapping_coeff=0.016, flight_stack="PX4 / Custom",
            structure_profile={"frame_material": "modular_carbon_plate", "foldable": False, "landing_gear": "modular_skid", "ip_rating": "IP32", "wind_rating_mps": 12.5},
        ),
        _make_quad(
            "agri_octocopter_25kg", "Heavy-Lift 25kg Agri Octocopter", "OpenAgri UAV", "octorotor",
            "8-rotor agricultural spraying/cargo octocopter with redundant propulsion and high inertia.",
            "https://github.com/ArduPilot/ardupilot",
            14.5, 10.5, 1.48, 0.56, 1.45, 2.65, 8, 170, 4800, 0.762, 0.25, 2.15,
            12, 22000, 65.0, "octo_heavy",
            family_id="heavy_coaxial", family_name="Heavy & Coaxial Templates",
            size_label="1480mm Octo 25kg", size_rank=3,
            edge_name="Jetson Orin NX", edge_tops=100.0, phase_offset=22.5, tau_m=0.065, tau_down_ratio=1.75,
            blade_flapping_coeff=0.023, esc_protocol="DroneCAN", batt_c=25.0, batt_ir_ohm=0.022,
            flight_stack="ArduCopter 4.5",
            structure_profile={"frame_material": "carbon_truss_sealed", "foldable": True, "ip_rating": "IP65", "landing_gear": "heavy_arch_skid", "wind_rating_mps": 10.5},
        ),

        # ------------------------------------------------------------------
        # 15. vtol_fleet — VTOL Aircraft (4 variants)
        # ------------------------------------------------------------------
        _make_fixed_wing(
            "wingtra_one_gen2", "WingtraOne Gen II Tailsitter VTOL", "Wingtra",
            "Compact surveying tailsitter VTOL combining vertical takeoff with 59-min wing cruise.",
            None,
            3.7, 0.8, 1.25, 0.68, 520, 8600, 0.355, 6, 9000, "vtol_tiltrotor",
            family_id="vtol_fleet", family_name="VTOL Aircraft",
            size_label="1.25m Tailsitter", size_rank=1, vtol=True, vtol_type="tailsitter",
            tau_m=0.040, tau_down_ratio=1.48, flight_stack="PX4 Tailsitter",
            structure_profile={"frame_material": "composite_foam_shell", "ip_rating": "IP43", "wind_rating_mps": 12.0},
        ),
        _make_fixed_wing(
            "px4_standard_vtol", "PX4 Standard VTOL QuadPlane", "PX4 Foundation",
            "Hybrid 4+1 QuadPlane offering vertical takeoff and efficient fixed-wing cruise.",
            "https://github.com/PX4/PX4-Autopilot",
            5.2, 1.5, 2.1, 1.25, 480, 9500, 0.355, 6, 10000, "vtol_quadplane",
            family_id="vtol_fleet", family_name="VTOL Aircraft",
            size_label="2.10m QuadPlane", size_rank=2, vtol=True, vtol_type="quadplane",
            tau_m=0.045, tau_down_ratio=1.52, flight_stack="PX4 VTOL",
        ),
        _make_fixed_wing(
            "quantum_trinity_pro", "Quantum-Systems Trinity Pro eVTOL", "Quantum-Systems",
            "2.39m tri-tilt eVTOL mapping aircraft delivering 90-minute autonomous survey coverage.",
            None,
            4.8, 0.95, 2.394, 1.18, 430, 8900, 0.356, 6, 12000, "vtol_tiltrotor",
            family_id="vtol_fleet", family_name="VTOL Aircraft",
            size_label="2.39m eVTOL", size_rank=3, vtol=True, vtol_type="tritilt",
            tau_m=0.044, tau_down_ratio=1.55, flight_stack="Quantum Autonomy / PX4",
            structure_profile={"frame_material": "epo_carbon_composite", "ip_rating": "IP55", "wind_rating_mps": 14.0},
        ),
        _make_fixed_wing(
            "tiltrotor_osprey_vtol", "Tiltrotor Osprey VTOL", "OpenVTOL Lab",
            "Long-range tiltrotor VTOL concept transitioning between hover lift and forward wing flight.",
            "https://github.com/ArduPilot/ardupilot",
            6.8, 2.2, 2.4, 1.45, 410, 8800, 0.40, 6, 14000, "vtol_tiltrotor",
            family_id="vtol_fleet", family_name="VTOL Aircraft",
            size_label="2.40m Tiltrotor", size_rank=4, vtol=True, vtol_type="tiltrotor",
            tau_m=0.050, tau_down_ratio=1.60, flight_stack="ArduPlane VTOL",
        ),

        # ------------------------------------------------------------------
        # 16. fixed_wing_fleet — Fixed-Wing UAVs (4 variants)
        # ------------------------------------------------------------------
        _make_fixed_wing(
            "sensefly_ebee_x", "AgEagle / senseFly eBee X", "AgEagle / senseFly",
            "Lightweight 1.16m hand-launched mapping wing capable of 90-minute photogrammetry flights.",
            None,
            1.1, 0.5, 1.16, 0.68, 1050, 12800, 0.229, 4, 4900, "fixed_flying_wing",
            family_id="fixed_wing_fleet", family_name="Fixed-Wing UAVs",
            size_label="1.16m Hand-Launch", size_rank=1, vtol=False,
            tau_m=0.032, tau_down_ratio=1.42, flight_stack="eMotion / ArduPlane",
            structure_profile={"frame_material": "epp_foam_carbon_core", "ip_rating": "IP43", "wind_rating_mps": 12.8},
        ),
        _make_fixed_wing(
            "mini_talon_fw", "X-UAV Mini Talon Fixed-Wing", "X-UAV / PX4",
            "Compact V-tail pusher fixed-wing UAV favored for rapid autonomous corridor testing.",
            "https://github.com/PX4/PX4-Autopilot",
            2.1, 0.6, 1.3, 0.83, 860, 11800, 0.228, 4, 5200, "fixed_vtail",
            family_id="fixed_wing_fleet", family_name="Fixed-Wing UAVs",
            size_label="1.30m V-Tail", size_rank=2, vtol=False,
            tau_m=0.036, tau_down_ratio=1.42, flight_stack="PX4 FixedWing",
        ),
        _make_fixed_wing(
            "skywalker_x8", "Skywalker X8 Flying Wing", "Skywalker / ArduPlane",
            "2.12m EPO blended flying wing benchmark for mapping, wind-soaring, and autonomy.",
            "https://github.com/ArduPilot/ardupilot",
            3.4, 1.2, 2.12, 0.85, 580, 10200, 0.305, 4, 10000, "fixed_flying_wing",
            family_id="fixed_wing_fleet", family_name="Fixed-Wing UAVs",
            size_label="2.12m Flying Wing", size_rank=3, vtol=False,
            tau_m=0.042, tau_down_ratio=1.48, flight_stack="ArduPlane 4.5",
        ),
        _make_fixed_wing(
            "survey_cessna_uav", "Survey Cessna High-Wing UAV", "OpenSurvey Aero",
            "High-wing mapping airframe with forgiving stall characteristics and photogrammetry bay.",
            "https://github.com/ArduPilot/ardupilot",
            7.8, 2.5, 2.8, 1.75, 360, 7600, 0.43, 6, 16000, "fixed_highwing",
            family_id="fixed_wing_fleet", family_name="Fixed-Wing UAVs",
            size_label="2.80m High-Wing", size_rank=4, vtol=False,
            tau_m=0.055, tau_down_ratio=1.64, flight_stack="ArduPlane 4.5",
        ),

        # ------------------------------------------------------------------
        # 17. unitree_quadruped — Unitree Quadrupeds (2 variants)
        # ------------------------------------------------------------------
        _make_legged(
            "unitree_go2", "Unitree Go2 Quadruped", "Unitree Robotics", "quadruped",
            "12-DoF agile quadruped robot with 4D LiDAR L1 and high-torque joint actuators.",
            "https://github.com/unitreerobotics/unitree_sdk2",
            15.0, 7.0, [0.70, 0.31, 0.40], 12, 8, 8000, "quadruped_go2",
            family_id="unitree_quadruped", family_name="Unitree Quadrupeds",
            size_label="15kg Go2", size_rank=1, leg_dof=3, ip_rating="IP54",
            flight_stack="Unitree SDK2 / Isaac Lab",
            structure_profile={"max_speed_mps": 3.5, "peak_joint_torque_nm": 45.0},
        ),
        _make_legged(
            "unitree_b2", "Unitree B2 Industrial Quadruped", "Unitree Robotics", "quadruped",
            "60kg IP67 industrial quadruped with 40kg payload, 2250Wh battery, and 6 m/s sprint.",
            "https://github.com/unitreerobotics/unitree_sdk2",
            60.0, 40.0, [1.098, 0.45, 0.645], 12, 16, 45000, "quadruped_go2",
            family_id="unitree_quadruped", family_name="Unitree Quadrupeds",
            size_label="60kg B2", size_rank=2, leg_dof=3, ip_rating="IP67",
            flight_stack="Unitree SDK2 / ROS 2",
            structure_profile={"max_speed_mps": 6.0, "peak_joint_torque_nm": 360.0},
        ),

        # ------------------------------------------------------------------
        # 18. industrial_quadruped — Research & Industrial Quadrupeds (3)
        # ------------------------------------------------------------------
        _make_legged(
            "mit_mini_cheetah", "MIT Mini Cheetah", "MIT Biomimetic Robotics", "quadruped",
            "9kg open-research dynamic quadruped capable of high-speed trotting and backflips.",
            "https://github.com/mit-biomimetics/Cheetah-Software",
            9.0, 3.0, [0.565, 0.287, 0.320], 12, 6, 5200, "quadruped_go2",
            family_id="industrial_quadruped", family_name="Research & Industrial Quadrupeds",
            size_label="9kg Mini Cheetah", size_rank=1, leg_dof=3, ip_rating="IP20",
            batt_chem="LiPo", flight_stack="MIT Cheetah Convex MPC",
            structure_profile={"max_speed_mps": 3.7, "peak_joint_torque_nm": 17.0},
        ),
        _make_legged(
            "boston_dynamics_spot", "Boston Dynamics Spot", "Boston Dynamics", "quadruped",
            "Industrial autonomous inspection quadruped rated for rugged stairs and outdoor weather.",
            "https://github.com/boston-dynamics/spot-sdk",
            32.5, 14.0, [1.10, 0.50, 0.61], 12, 14, 11800, "quadruped_spot",
            family_id="industrial_quadruped", family_name="Research & Industrial Quadrupeds",
            size_label="32.5kg Spot", size_rank=2, leg_dof=3, ip_rating="IP54",
            flight_stack="Boston Dynamics Spot SDK",
            structure_profile={"max_speed_mps": 1.6, "peak_joint_torque_nm": 140.0},
        ),
        _make_legged(
            "anybotics_anymal_c", "ANYbotics ANYmal C", "ANYbotics / ETH", "quadruped",
            "Heavy-duty IP67 quadruped used extensively in legged RL terrain-traversal benchmarks.",
            "https://github.com/ANYbotics/anymal_c_simple_description",
            50.0, 10.0, [0.93, 0.53, 0.89], 12, 14, 18000, "quadruped_anymal",
            family_id="industrial_quadruped", family_name="Research & Industrial Quadrupeds",
            size_label="50kg ANYmal C", size_rank=3, leg_dof=3, ip_rating="IP67",
            flight_stack="ANYmal Control / RL",
            structure_profile={"max_speed_mps": 1.3, "peak_joint_torque_nm": 80.0},
        ),

        # ------------------------------------------------------------------
        # 19. humanoid_fleet — Humanoid Robots (3 variants)
        # ------------------------------------------------------------------
        _make_legged(
            "unitree_g1", "Unitree G1 Humanoid", "Unitree Robotics", "humanoid",
            "Bipedal research humanoid with 3D LiDAR, depth camera, and balanced loco-manipulation.",
            "https://github.com/unitreerobotics/unitree_sdk2",
            35.0, 5.0, [0.42, 0.45, 1.27], 12, 13, 9000, "humanoid_g1",
            family_id="humanoid_fleet", family_name="Humanoid Robots",
            size_label="1.27m G1", size_rank=1, leg_dof=6, ip_rating="IP20",
            flight_stack="Unitree SDK2 / Isaac Lab",
            structure_profile={"max_speed_mps": 2.0, "peak_joint_torque_nm": 120.0},
        ),
        _make_legged(
            "unitree_h1", "Unitree H1 Full-Size Humanoid", "Unitree Robotics", "humanoid",
            "Full-size 1.8m bipedal research humanoid with 360Nm knee actuators and 3D LiDAR.",
            "https://github.com/unitreerobotics/unitree_sdk2",
            47.0, 8.0, [0.22, 0.57, 1.80], 19, 16, 15000, "humanoid_g1",
            family_id="humanoid_fleet", family_name="Humanoid Robots",
            size_label="1.80m H1", size_rank=2, leg_dof=5, ip_rating="IP20",
            flight_stack="Unitree SDK2 / RL",
            structure_profile={"max_speed_mps": 3.3, "peak_joint_torque_nm": 360.0},
        ),
        _make_legged(
            "agility_digit", "Agility Robotics Digit", "Agility Robotics", "humanoid",
            "1.75m bipedal logistics humanoid engineered for tote manipulation and warehouse work.",
            None,
            65.0, 16.0, [0.40, 0.58, 1.75], 16, 16, 18000, "humanoid_g1",
            family_id="humanoid_fleet", family_name="Humanoid Robots",
            size_label="1.75m Digit", size_rank=3, leg_dof=6, ip_rating="IP54",
            flight_stack="Agility Arc / WBC",
            structure_profile={"max_speed_mps": 1.5, "peak_joint_torque_nm": 240.0},
        ),

        # ------------------------------------------------------------------
        # 20. turtlebot_ros2 — TurtleBot ROS 2 (2 variants)
        # ------------------------------------------------------------------
        _make_ugv(
            "turtlebot3_waffle_pi", "TurtleBot3 Waffle Pi", "ROBOTIS / ROS 2",
            "Modular open-source ROS 2 ground robot with 360-deg LDS LiDAR and Raspberry Pi.",
            "https://github.com/ROBOTIS-GIT/turtlebot3",
            1.8, 1.2, [0.281, 0.306, 0.141], False, 3, 1800, "ugv_turtlebot",
            family_id="turtlebot_ros2", family_name="TurtleBot ROS 2",
            size_label="TB3 Waffle Pi", size_rank=1,
            wheel_radius_m=0.033, max_current_a=4.0, ip_rating="IP20", drive_type="diff_drive",
            flight_stack="ROS 2 Nav2",
            structure_profile={"max_speed_mps": 0.26},
        ),
        _make_ugv(
            "turtlebot4_standard", "TurtleBot4 Standard", "Clearpath / Open Robotics",
            "Next-gen ROS 2 mobile platform built on iRobot Create 3 with OAK-D and RPLiDAR.",
            "https://github.com/turtlebot/turtlebot4",
            3.9, 9.0, [0.341, 0.339, 0.351], False, 4, 1800, "ugv_turtlebot",
            family_id="turtlebot_ros2", family_name="TurtleBot ROS 2",
            size_label="TB4 Standard", size_rank=2,
            batt_chem="Li-Ion", wheel_radius_m=0.036, max_current_a=5.0, ip_rating="IP20", drive_type="diff_drive",
            flight_stack="ROS 2 Nav2 / Create 3",
            structure_profile={"max_speed_mps": 0.46},
        ),

        # ------------------------------------------------------------------
        # 21. clearpath_ugv — Clearpath Field UGVs (3 variants)
        # ------------------------------------------------------------------
        _make_ugv(
            "clearpath_jackal", "Clearpath Jackal UGV", "Clearpath Robotics",
            "Compact IP62 weatherproof 4WD outdoor research UGV with fast 2 m/s skid steering.",
            "https://github.com/jackal/jackal",
            17.0, 20.0, [0.508, 0.430, 0.250], False, 6, 12000, "ugv_husky",
            family_id="clearpath_ugv", family_name="Clearpath Field UGVs",
            size_label="Jackal 17kg", size_rank=1,
            batt_chem="Li-Ion", wheel_radius_m=0.098, max_current_a=18.0, ip_rating="IP62",
            flight_stack="ROS 2 Nav2 / Clearpath",
            structure_profile={"max_speed_mps": 2.0},
        ),
        _make_ugv(
            "clearpath_husky_a200", "Clearpath Husky A200 UGV", "Clearpath Robotics",
            "Rugged 4WD field UGV built for rough outdoor off-road navigation and heavy sensors.",
            "https://github.com/husky/husky",
            50.0, 75.0, [0.99, 0.67, 0.39], False, 6, 20000, "ugv_husky",
            family_id="clearpath_ugv", family_name="Clearpath Field UGVs",
            size_label="Husky A200 50kg", size_rank=2,
            batt_chem="LiFePO4", wheel_radius_m=0.165, max_current_a=22.0, ip_rating="IP54",
            flight_stack="ROS 2 Nav2 / Clearpath",
            structure_profile={"max_speed_mps": 1.0},
        ),
        _make_ugv(
            "clearpath_warthog", "Clearpath Warthog Amphibious UGV", "Clearpath Robotics",
            "280kg heavy-duty amphibious all-terrain UGV rated for mining, forestry, and field RL.",
            "https://github.com/warthog-cpr/warthog",
            280.0, 272.0, [1.52, 1.38, 0.83], False, 13, 105000, "ugv_husky",
            family_id="clearpath_ugv", family_name="Clearpath Field UGVs",
            size_label="Warthog 280kg", size_rank=3,
            batt_chem="Li-Ion", wheel_radius_m=0.315, max_current_a=65.0, ip_rating="IP65",
            flight_stack="ROS 2 Nav2 / Clearpath",
            structure_profile={"frame_material": "welded_steel_amphibious_hull", "amphibious": True, "max_speed_mps": 5.0},
        ),

        # ------------------------------------------------------------------
        # 22. rover_fleet — Autonomous Rovers (2 variants)
        # ------------------------------------------------------------------
        _make_ugv(
            "f1tenth_ackermann", "F1TENTH Ackermann Racer", "F1TENTH Foundation",
            "1:10 scale high-speed autonomous Ackermann racing car with 2D Hokuyo/RPLiDAR.",
            "https://github.com/f1tenth/f1tenth_gym",
            3.6, 0.8, [0.54, 0.28, 0.18], True, 3, 5000, "ugv_f1tenth",
            family_id="rover_fleet", family_name="Autonomous Rovers",
            size_label="1:10 F1TENTH", size_rank=1,
            batt_chem="LiPo", wheel_radius_m=0.052, max_current_a=30.0, ip_rating="IP20",
            flight_stack="F1TENTH ROS 2 / MPC",
            structure_profile={"max_speed_mps": 15.0},
        ),
        _make_ugv(
            "agilex_scout_mini", "AgileX Scout Mini 4WD", "AgileX Robotics",
            "High-speed compact 4WD mobile chassis with independent suspension and CAN control.",
            "https://github.com/agilexrobotics/scout_ros2",
            20.0, 10.0, [0.627, 0.550, 0.252], False, 7, 15000, "ugv_husky",
            family_id="rover_fleet", family_name="Autonomous Rovers",
            size_label="Scout Mini 4WD", size_rank=2,
            batt_chem="Li-Ion", wheel_radius_m=0.087, max_current_a=24.0, ip_rating="IP22",
            flight_stack="ROS 2 Nav2 / AgileX",
            structure_profile={"max_speed_mps": 2.7},
        ),

        # ------------------------------------------------------------------
        # 23. marine_rov — Underwater ROVs / AUVs (3 variants)
        # ------------------------------------------------------------------
        _make_auv(
            "chasing_m2_pro", "Chasing M2 Pro ROV", "Chasing Innovation",
            "Compact 8-thruster industrial inspection ROV rated to 150m depth with swappable pack.",
            None,
            5.7, 1.5, [0.480, 0.267, 0.165], 0.0058, 6, 13500,
            [
                ("t1", "Vectored FL", [0.16, 0.10, 0.0], [0.707, -0.707, 0.0], 1),
                ("t2", "Vectored FR", [0.16, -0.10, 0.0], [0.707, 0.707, 0.0], -1),
                ("t3", "Vectored RL", [-0.16, 0.10, 0.0], [0.707, 0.707, 0.0], -1),
                ("t4", "Vectored RR", [-0.16, -0.10, 0.0], [0.707, -0.707, 0.0], 1),
                ("t5", "Vertical FL", [0.12, 0.10, 0.03], [0.0, 0.0, 1.0], 1),
                ("t6", "Vertical FR", [0.12, -0.10, 0.03], [0.0, 0.0, 1.0], -1),
                ("t7", "Vertical RL", [-0.12, 0.10, 0.03], [0.0, 0.0, 1.0], -1),
                ("t8", "Vertical RR", [-0.12, -0.10, 0.03], [0.0, 0.0, 1.0], 1),
            ],
            "auv_rov_blue",
            family_id="marine_rov", family_name="Underwater ROVs / AUVs",
            size_label="M2 Pro 5.7kg", size_rank=1,
            inertia=[0.08, 0.13, 0.18], depth_rating_m=150.0,
            cb_offset_m=[0.0, 0.0, 0.022], added_mass_ratio=0.55,
            flight_stack="Chasing ROV Controller",
        ),
        _make_auv(
            "bluerov2_standard", "BlueRobotics BlueROV2 Standard", "BlueRobotics",
            "6-thruster open-source underwater ROV with vectored horizontal control and ArduSub.",
            "https://github.com/bluerobotics/ardusub",
            11.0, 1.0, [0.457, 0.338, 0.254], 0.0112, 4, 18000,
            [
                ("t1", "Vectored FL", [0.16, 0.12, 0.0], [0.707, -0.707, 0.0], 1),
                ("t2", "Vectored FR", [0.16, -0.12, 0.0], [0.707, 0.707, 0.0], -1),
                ("t3", "Vectored RL", [-0.16, 0.12, 0.0], [0.707, 0.707, 0.0], -1),
                ("t4", "Vectored RR", [-0.16, -0.12, 0.0], [0.707, -0.707, 0.0], 1),
                ("t5", "Vertical L", [0.0, 0.13, 0.05], [0.0, 0.0, 1.0], 1),
                ("t6", "Vertical R", [0.0, -0.13, 0.05], [0.0, 0.0, 1.0], -1),
            ],
            "auv_rov_blue",
            family_id="marine_rov", family_name="Underwater ROVs / AUVs",
            size_label="BlueROV2 6T", size_rank=2,
            inertia=[0.18, 0.22, 0.30], depth_rating_m=100.0,
            cb_offset_m=[0.0, 0.0, 0.028], added_mass_ratio=0.60,
            flight_stack="ArduSub",
        ),
        _make_auv(
            "bluerov2_heavy", "BlueRobotics BlueROV2 Heavy", "BlueRobotics",
            "8-thruster vectored 6-DoF open-source underwater ROV/AUV running ArduSub.",
            "https://github.com/bluerobotics/ardusub",
            11.5, 1.2, [0.457, 0.575, 0.254], 0.0124, 4, 18000,
            [
                ("t1", "Vectored FL", [0.18, 0.14, 0.0], [0.707, -0.707, 0.0], 1),
                ("t2", "Vectored FR", [0.18, -0.14, 0.0], [0.707, 0.707, 0.0], -1),
                ("t3", "Vectored RL", [-0.18, 0.14, 0.0], [0.707, 0.707, 0.0], -1),
                ("t4", "Vectored RR", [-0.18, -0.14, 0.0], [0.707, -0.707, 0.0], 1),
                ("t5", "Vertical FL", [0.14, 0.15, 0.05], [0.0, 0.0, 1.0], 1),
                ("t6", "Vertical FR", [0.14, -0.15, 0.05], [0.0, 0.0, 1.0], -1),
                ("t7", "Vertical RL", [-0.14, 0.15, 0.05], [0.0, 0.0, 1.0], -1),
                ("t8", "Vertical RR", [-0.14, -0.15, 0.05], [0.0, 0.0, 1.0], 1),
            ],
            "auv_rov_blue",
            family_id="marine_rov", family_name="Underwater ROVs / AUVs",
            size_label="BlueROV2 Heavy 8T", size_rank=3,
            inertia=[0.26, 0.23, 0.37], depth_rating_m=100.0,
            cb_offset_m=[0.0, 0.0, 0.030], added_mass_ratio=0.65,
            flight_stack="ArduSub",
        ),
    ]
    items.extend(additional_vehicles(_make_auv))
    return [robot.model_copy(update={"in_warehouse": True}) for robot in items]


def _build_mesh_rotorcraft(mesh: Dict[str, Any]) -> RobotSpec:
    mesh_id = mesh["id"]
    airframe = ROTOR_AIRFRAMES[mesh_id]
    prop_d = airframe.prop_inches * 0.0254
    micro = airframe.mass_kg < 0.1
    battery_chemistry = "Li-Ion" if mesh_id in {"dji_mavic_2_pro", "skydio_x2"} else "LiPo"
    robot = _make_quad(
        mesh_id, mesh["name"], airframe.manufacturer, airframe.category,
        f"{mesh['name']} with an upstream airframe mesh and editable simulation parameters.",
        mesh["source_url"], airframe.mass_kg, 0.0, airframe.wheelbase_m, airframe.height_m,
        airframe.inertia[0], airframe.inertia[2], airframe.rotors, airframe.motor_kv,
        airframe.max_rpm, prop_d, prop_d * 0.48, 2.3, airframe.cells,
        airframe.capacity_mah, 4.0 if micro else 30.0, "quad_x_carbon",
        family_id=mesh_id, family_name=mesh["name"], size_label=f"{airframe.rotors} rotors", size_rank=1,
        edge_name="Flight controller", edge_tops=0.1 if micro else 1.0,
        phase_offset=airframe.phase_deg, batt_chem=battery_chemistry,
        tau_m=0.012 if micro else 0.032, flight_stack=airframe.manufacturer,
        acro=mesh_id == "cvar_racing_quad",
        structure_profile={"rotor_plane_mounts": True} if "meters_per_unit" in mesh else None,
        reverse_rotor_reaction="meters_per_unit" in mesh and mesh_id != "skydio_x2",
    )
    if mesh_id == "skydio_x2":
        # The two aft propellers sit below the booms. Thrust is still upward.
        robot.structure_profile["underslung_rotors"] = [a.id for a in robot.actuators[:2]]
    rotor_positions = ROTOR_LAYOUTS.get(mesh_id)
    for i, actuator in enumerate(robot.actuators):
        if rotor_positions:
            actuator.position = list(rotor_positions[i])
        if airframe.thrust_coefficient is not None:
            actuator.thrust_coeff_kt = airframe.thrust_coefficient
            actuator.torque_coeff_kq = airframe.thrust_coefficient * prop_d * 0.075

    if mesh_id == "px4_omnicopter":
        robot.control_mode = "direct_motor"
        for actuator, (position, (roll, pitch, yaw), _) in zip(robot.actuators, OMNICOPTER_LAYOUT):
            actuator.position = list(position)
            actuator.axis = [
                math.cos(yaw) * math.sin(pitch) * math.cos(roll) + math.sin(yaw) * math.sin(roll),
                math.sin(yaw) * math.sin(pitch) * math.cos(roll) - math.cos(yaw) * math.sin(roll),
                math.cos(pitch) * math.cos(roll),
            ]
            actuator.spin_direction = 1
            actuator.min_cmd = -1.0
            actuator.torque_coeff_kq = actuator.thrust_coeff_kt * 0.06

    robot.inertia_matrix = _diag_inertia(*airframe.inertia)
    return robot


def _build_mesh_wing(mesh: Dict[str, Any]) -> RobotSpec:
    mesh_id = mesh["id"]
    airframe = WING_AIRFRAMES[mesh_id]
    prop_d = airframe.prop_inches * 0.0254
    vtol = airframe.layout != "fixed_wing"
    robot = _make_fixed_wing(
        mesh_id, mesh["name"], airframe.manufacturer,
        f"{mesh['name']} with an upstream airframe mesh and editable simulation parameters.",
        mesh["source_url"], airframe.mass_kg, 0.0, airframe.span_m, airframe.length_m,
        airframe.motor_kv, airframe.max_rpm, prop_d, airframe.cells, airframe.capacity_mah,
        "vtol_tiltrotor" if vtol else "fixed_wing",
        family_id=mesh_id, family_name=mesh["name"], size_label=f"{airframe.span_m:g} m span", size_rank=1,
        vtol=vtol, vtol_type=airframe.layout, flight_stack=airframe.manufacturer,
    )
    surfaces = [act for act in robot.actuators if act.type == "control_surface"]
    if vtol:
        positions = ROTOR_LAYOUTS[mesh_id]
        rotors = _make_multirotor_actuators(
            len(positions), airframe.span_m * 0.3, airframe.motor_kv, airframe.max_rpm,
            prop_d, prop_d * 0.48,
            _make_hover_kt(airframe.mass_kg, len(positions), airframe.max_rpm, target_twr=2.15),
            2.2e-7, 38.0,
        )
        for actuator, position in zip(rotors, positions):
            actuator.position = list(position)
            actuator.torque_coeff_kq = actuator.thrust_coeff_kt * prop_d * 0.08
        robot.actuators = rotors + surfaces
    elif mesh_id == "px4_believer_twin":
        motor = robot.actuators[0]
        robot.actuators = [
            motor.model_copy(update={
                "id": f"tractor_{side}", "name": f"{side.title()} tractor prop",
                "position": [0.05, offset, 0.05], "spin_direction": spin,
                "thrust_coeff_kt": motor.thrust_coeff_kt / 2,
                "torque_coeff_kq": motor.torque_coeff_kq / 2,
            })
            for side, offset, spin in [("left", 0.25, 1), ("right", -0.25, -1)]
        ] + surfaces
    elif mesh_id == "px4_rc_cessna":
        tractor = robot.actuators[0]
        tractor.id = "tractor"
        tractor.name = "Nose propeller"
        tractor.position = [airframe.length_m * 0.5, 0, 0]

    robot.inertia_matrix = _diag_inertia(*airframe.inertia)
    robot.edge_target = EdgeHardwareTarget(device_name="Flight controller", tops=1.0, vram_mb=512, target_hz=50)
    return robot


_MESH_CATALOG_IDS = {
    "3dr_iris": "3dr_iris_plus",
    "ardu_mini_talon": "mini_talon_fw",
    "asctec_pelican": "rotors_pelican",
    "px4_bluerov2_heavy": "bluerov2_heavy",
}


def _build_catalog() -> List[RobotSpec]:
    catalog = {robot.id: robot for robot in _build_warehouse_catalog()}
    for mesh in MESH_ASSET_SPECS:
        mesh_id = mesh["id"]
        robot_id = _MESH_CATALOG_IDS.get(mesh_id, mesh_id)
        robot = catalog.get(robot_id)
        if robot is None:
            robot = _build_mesh_rotorcraft(mesh) if mesh_id in ROTOR_AIRFRAMES else _build_mesh_wing(mesh)
            robot.derived_metrics = compute_derived_metrics(robot)
        robot.model_asset_url = f"/models/drones/{mesh_id}.glb"
        robot.model_format = "glb"
        robot.model_asset_source = RobotMeshSource(
            id=mesh_id, url=mesh["source_url"], license=mesh["license"],
            has_baked_rotors=mesh.get("has_baked_rotors", False),
        )
        catalog[robot_id] = robot
    return list(catalog.values())


_CATALOG: List[RobotSpec] = _build_catalog()
_CATALOG_MAP: Dict[str, RobotSpec] = {r.id: r for r in _CATALOG}


def _flatten_profile_tokens(profile: Dict[str, Any]) -> str:
    parts: List[str] = []
    for k, v in (profile or {}).items():
        if isinstance(v, bool):
            if v:
                parts.append(k)
        elif isinstance(v, (list, tuple)):
            parts.extend(str(item) for item in v)
        elif v is not None:
            parts.append(str(v))
    return " ".join(parts)


def list_robots(*, warehouse_only: bool = False) -> List[RobotSpec]:
    return [r.model_copy(deep=True) for r in _CATALOG if not warehouse_only or r.in_warehouse]


def search_robots(query: str = "", *, warehouse_only: bool = False) -> List[RobotSpec]:
    q = (query or "").strip().lower()
    if not q:
        return list_robots(warehouse_only=warehouse_only)
    results = []
    for r in _CATALOG:
        if warehouse_only and not r.in_warehouse:
            continue
        struct_text = _flatten_profile_tokens(r.structure_profile)
        haystack = (
            f"{r.id} {r.name} {r.manufacturer} {r.category} {r.description} {r.control_mode} "
            f"{r.family_id or ''} {r.family_name or ''} {r.size_label or ''} {struct_text} "
            f"{r.model_asset_source.id if r.model_asset_source else ''}"
        ).lower()
        if all(tok in haystack for tok in q.split()):
            results.append(r.model_copy(deep=True))
    return results


def list_robot_families(query: str = "", *, warehouse_only: bool = False) -> List[Dict[str, Any]]:
    """Group catalog robots by family_id with variants sorted by size_rank."""
    matched = search_robots(query, warehouse_only=warehouse_only)
    grouped: Dict[str, List[RobotSpec]] = {}
    order: List[str] = []
    for r in matched:
        fid = r.family_id or r.id
        if fid not in grouped:
            grouped[fid] = []
            order.append(fid)
        grouped[fid].append(r)

    families: List[Dict[str, Any]] = []
    for fid in order:
        variants_sorted = sorted(grouped[fid], key=lambda item: (item.size_rank, item.mass_kg, item.id))
        head = variants_sorted[0]
        families.append(
            {
                "family_id": fid,
                "family_name": head.family_name or head.name,
                "manufacturer": head.manufacturer,
                "category": head.category,
                "variant_count": len(variants_sorted),
                "variants": [v.model_dump() for v in variants_sorted],
            }
        )
    return families


def get_robot_by_id(robot_id: str) -> Optional[RobotSpec]:
    r = _CATALOG_MAP.get(_MESH_CATALOG_IDS.get(robot_id, robot_id))
    return r.model_copy(deep=True) if r else None


def get_default_robot() -> RobotSpec:
    return _CATALOG_MAP["holybro_x500_v2"].model_copy(deep=True)
