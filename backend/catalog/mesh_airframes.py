"""Simulator defaults for mesh airframes that don't already have a catalog preset.

Mass, inertia, and actuator geometry use the upstream simulator where available.
Motor and battery values without upstream measurements are editable estimates.
Coordinates are in the physics frame (X forward, Y left, Z up), in meters.
"""

from dataclasses import dataclass

from backend.schemas.models import RobotCategory


@dataclass(frozen=True)
class RotorAirframe:
    manufacturer: str
    mass_kg: float
    wheelbase_m: float
    height_m: float
    inertia: tuple[float, float, float]
    rotors: int
    motor_kv: float
    max_rpm: float
    prop_inches: float
    cells: int
    capacity_mah: int
    category: RobotCategory = "quadrotor_x"
    phase_deg: float = 45.0
    thrust_coefficient: float | None = None


# Menagerie (Crazyflie, Skydio), RotorS (AscTec), PX4 and ArduPilot SDF,
# Aerostack2 SDF (F330/CVaR), Webots (Mavic), and MRS frame geometry.
ROTOR_AIRFRAMES = {
    "bitcraze_crazyflie_2": RotorAirframe(
        "Bitcraze", 0.027, 0.092, 0.028, (2.3951e-5, 2.3951e-5, 3.2347e-5),
        4, 15500, 22000, 1.77, 1, 250,
    ),
    "skydio_x2": RotorAirframe(
        "Skydio", 1.325, 0.456, 0.22, (0.022, 0.017, 0.031),
        4, 830, 9600, 10.4, 4, 6350,
    ),
    "px4_vision": RotorAirframe(
        "PX4 / Holybro", 1.52, 0.284, 0.216, (0.029125, 0.029125, 0.055225),
        4, 2300, 9550, 5, 4, 2200, thrust_coefficient=8.54858e-6,
    ),
    "dji_mavic_2_pro": RotorAirframe(
        "DJI", 0.907, 0.354, 0.094, (0.0095, 0.0102, 0.0183),
        4, 960, 10500, 8.7, 4, 3850,
    ),
    "dji_f330": RotorAirframe(
        "DJI", 1.52, 0.361, 0.127, (0.025, 0.009, 0.033),
        4, 1200, 10500, 8, 3, 2200,
    ),
    "dji_f450": RotorAirframe(
        "DJI", 1.20, 0.450, 0.12, (0.018, 0.018, 0.034),
        4, 920, 9200, 10, 4, 3300,
    ),
    "dji_f550": RotorAirframe(
        "DJI", 1.75, 0.55, 0.14, (0.039, 0.039, 0.072),
        6, 920, 9000, 10, 4, 5000, "hexarotor", 30,
    ),
    "tarot_t650": RotorAirframe(
        "Tarot", 2.45, 0.65, 0.22, (0.060, 0.060, 0.110),
        4, 620, 7100, 13, 6, 6500,
    ),
    "tdrones_m690b": RotorAirframe(
        "T-Drones", 4.65, 0.7145, 0.321, (0.083, 0.085, 0.156),
        4, 380, 5800, 18, 6, 12000,
    ),
    "ctu_mrs_naki": RotorAirframe(
        "CTU MRS", 4.5, 0.94, 0.36, (0.18, 0.18, 0.33),
        4, 340, 5400, 18, 6, 16000,
    ),
    "ctu_mrs_robofly": RotorAirframe(
        "CTU MRS", 0.78, 0.270, 0.197, (0.005, 0.005, 0.008),
        4, 2400, 17500, 5, 4, 1500,
    ),
    "asctec_hummingbird": RotorAirframe(
        "Ascending Technologies", 0.716, 0.340, 0.074, (0.007, 0.007, 0.012),
        4, 1100, 11000, 8, 3, 2200, "quadrotor_plus", 0, 8.54858e-6,
    ),
    "asctec_neo9": RotorAirframe(
        "Ascending Technologies", 2.70703, 0.499, 0.2101, (0.0341171, 0.0363089, 0.0627386),
        6, 800, 10600, 9, 4, 5000, "hexarotor", 30, 6.8e-6,
    ),
    "asctec_neo11": RotorAirframe(
        "Ascending Technologies", 3.42, 0.579, 0.2437, (0.0608, 0.0688, 0.1489),
        6, 680, 9800, 11, 4, 6500, "hexarotor", 30, 1.269e-5,
    ),
    "yuneec_typhoon_h480": RotorAirframe(
        "Yuneec", 1.85, 0.48, 0.27, (0.047, 0.049, 0.084),
        6, 890, 9200, 9, 4, 5400, "hexarotor", 30,
    ),
    "parrot_bebop_2": RotorAirframe(
        "Parrot", 0.50, 0.31, 0.14, (0.0039, 0.0042, 0.0072),
        4, 1400, 12000, 5.9, 3, 2700,
    ),
    "parrot_ardrone_2": RotorAirframe(
        "Parrot", 0.436, 0.352, 0.115, (0.0022, 0.0022, 0.0044),
        4, 3300, 10000, 7, 3, 1000,
    ),
    "hector_quadrotor": RotorAirframe(
        "TU Darmstadt", 1.477, 0.55, 0.16, (0.013, 0.013, 0.023),
        4, 920, 10000, 10, 4, 4000, "quadrotor_plus", 0,
    ),
    "cvar_racing_quad": RotorAirframe(
        "CVaR / Aerostack2", 1.0, 0.354, 0.096, (0.0032384, 0.0040254, 0.00459895),
        4, 1950, 20500, 5, 6, 1300,
    ),
    "px4_omnicopter": RotorAirframe(
        "PX4 / ETH Zurich", 1.54, 0.52, 0.516, (0.085225, 0.085225, 0.085225),
        8, 920, 10504, 8, 4, 5000, "custom", 45, 2.50972e-5,
    ),
    "ardu_bicopter": RotorAirframe(
        "ArduPilot", 0.60, 0.34, 0.1604, (0.0046, 0.0037, 0.0029),
        2, 920, 10500, 9, 4, 2200, "custom", 90,
    ),
}


@dataclass(frozen=True)
class WingAirframe:
    manufacturer: str
    mass_kg: float
    span_m: float
    length_m: float
    inertia: tuple[float, float, float]
    motor_kv: float
    max_rpm: float
    prop_inches: float
    cells: int
    capacity_mah: int
    layout: str = "fixed_wing"


WING_AIRFRAMES = {
    "px4_quadtailsitter": WingAirframe(
        "PX4", 1.62, 1.10, 0.52, (0.1133, 0.0316, 0.0847), 920, 11500, 8, 4, 4500, "tailsitter",
    ),
    "px4_rc_cessna": WingAirframe(
        "PX4", 1.54, 1.40, 1.02, (0.197563, 0.1458929, 0.1477), 950, 11500, 10, 4, 4000,
    ),
    "px4_believer_twin": WingAirframe(
        "MFD / PX4", 2.10, 1.96, 1.18, (0.16632, 0.3899, 0.5243), 900, 10500, 8, 4, 6000,
    ),
    "eth_techpod": WingAirframe(
        "ETH Zurich / HobbyUAV", 2.90, 2.59, 1.08, (0.30, 0.18, 0.43), 850, 9500, 10, 4, 7000,
    ),
    "ardu_swan_k1": WingAirframe(
        "HEQ / ArduPilot", 1.75, 1.15, 0.43, (0.020, 0.021, 0.027), 1050, 11500, 6, 4, 4000, "tailsitter",
    ),
    "ardu_skycat_tvbs": WingAirframe(
        "ArduPilot", 2.97, 1.45, 0.81, (0.055, 0.12, 0.154), 900, 11200, 9, 4, 6000, "tiltrotor",
    ),
    "ardu_zephyr_delta": WingAirframe(
        "Ritewing / ArduPilot", 1.57, 1.42, 0.75, (0.083137104, 0.387382402, 0.469845106),
        1200, 13500, 8, 4, 4500,
    ),
    "amvlab_evtol": WingAirframe(
        "amvlab", 6.0, 2.35, 1.70, (0.58, 0.80, 1.28), 460, 9200, 14, 6, 12000, "tiltrotor",
    ),
}


# Position and spin data from upstream models where the mounts are not a regular polygon.
ROTOR_LAYOUTS = {
    "tdrones_m690b": [(0.245, 0.26, 0.052), (-0.245, 0.26, 0.052), (-0.245, -0.26, 0.052), (0.245, -0.26, 0.052)],
    "ctu_mrs_robofly": [(x * 0.135 / 2**0.5, y * 0.135 / 2**0.5, 0.021)
                         for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))],
    "skydio_x2": [(-0.14, -0.18, 0.05), (-0.14, 0.18, 0.05), (0.14, 0.18, 0.08), (0.14, -0.18, 0.08)],
    "px4_vision": [(0.0935, 0.107, 0.03), (-0.0935, 0.107, 0.03), (-0.0935, -0.107, 0.03), (0.0935, -0.107, 0.03)],
    "cvar_racing_quad": [(0.144, 0.104, 0), (-0.121, 0.130, 0), (-0.121, -0.130, 0), (0.144, -0.104, 0)],
    "ardu_bicopter": [(0.0103, 0.159, 0.10), (0.0103, -0.153, 0.10)],
    "px4_quadtailsitter": [(0.145, 0.23, 0.06), (-0.145, 0.23, 0.06), (-0.145, -0.23, 0.06), (0.145, -0.23, 0.06)],
    "ardu_swan_k1": [(0.16, 0.25, 0), (-0.16, 0.25, 0), (-0.16, -0.25, 0), (0.16, -0.25, 0)],
    "ardu_skycat_tvbs": [(0.12, 0.327, 0.06), (0.12, -0.327, 0.06)],
    "amvlab_evtol": [(0.30, 0.72, 0.04), (-0.30, 0.72, 0.04), (-0.30, -0.72, 0.04), (0.30, -0.72, 0.04)],
}

# XY offsets and Euler rotations for PX4's reversible 6-DoF Octo, in SDF order.
OMNICOPTER_LAYOUT = [
    ((0.1, 0.1, 0.1), (-0.350879, -0.908651, 0.172719), -1),
    ((-0.1, 0.1, 0.1), (-2.20271, 0.21293, -0.415283), 1),
    ((0.1, -0.1, 0.1), (2.20271, -0.21293, -0.415283), 1),
    ((-0.1, -0.1, 0.1), (0.350879, 0.908651, 0.172719), -1),
    ((0.1, 0.1, -0.1), (0.350879, 0.908651, 0.172719), 1),
    ((-0.1, 0.1, -0.1), (2.20271, -0.21293, -0.415283), -1),
    ((0.1, -0.1, -0.1), (-2.20271, 0.21293, -0.415283), -1),
    ((-0.1, -0.1, -0.1), (-0.350879, -0.908651, 0.172719), 1),
]
