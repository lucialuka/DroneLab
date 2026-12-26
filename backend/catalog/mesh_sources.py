"""Upstream 3D drone mesh sources for DroneLab GLB asset generation.

Licenses describe the upstream asset or package when declared. Static propeller
meshes are omitted where separate so the viewport can draw animated rotors.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

RAW = "https://raw.githubusercontent.com"

# Palette constants (RGBA 0..255)
CARBON = (32, 37, 46, 255)
DARK_GREY = (48, 54, 66, 255)
SLATE = (92, 102, 118, 255)
WHITE = (228, 233, 240, 255)
RED = (210, 48, 48, 255)
ORANGE = (232, 116, 36, 255)
BLUE = (46, 128, 224, 255)
TEAL = (24, 152, 198, 255)
GLASS = (28, 44, 68, 220)


def _x500v2_parts() -> List[Dict[str, Any]]:
    base = f"{RAW}/ctu-mrs/mrs_uav_gazebo_simulator/ros2/models/mrs_robots_description/meshes/x500v2"
    parts: List[Dict[str, Any]] = [
        {"url": f"{base}/bottom_board_mesh_file.dae", "rpy": (0, 0, math.pi / 2), "rgba": CARBON},
        {"url": f"{base}/top_board_mesh_file.dae", "rpy": (0, 0, math.pi / 2), "rgba": CARBON},
        {"url": f"{base}/pixhawk6c_mesh_file.stl", "rpy": (0, 0, math.pi / 2), "rgba": DARK_GREY},
        {"url": f"{base}/battery_mesh_file.stl", "xyz": (0, 0, 0.001), "rpy": (0, 0, math.pi / 2), "rgba": BLUE},
        {"url": f"{base}/battery_mount_mesh_file.stl", "xyz": (0, 0, 0.001), "rpy": (0, 0, math.pi / 2), "rgba": RED},
        {"url": f"{base}/gps_mount_mesh_file.stl", "rpy": (0, 0, math.pi / 2), "rgba": DARK_GREY},
        {"url": f"{base}/gps_module_mesh_file.stl", "rpy": (0, 0, math.pi / 2), "rgba": SLATE},
    ]
    for i in range(4):
        yaw = i * (math.pi / 2)
        parts.append({"url": f"{base}/arm_carbon_mesh_file.stl", "rpy": (0, 0, yaw), "rgba": CARBON})
        parts.append({"url": f"{base}/arm_plastic1_mesh_file.stl", "rpy": (0, 0, yaw), "rgba": DARK_GREY})
        parts.append({"url": f"{base}/leg_3d_print_mesh_file.stl", "rpy": (0, 0, yaw), "rgba": CARBON})
        parts.append({"url": f"{base}/motor_bottom_mesh_file.stl", "rpy": (0, 0, yaw), "rgba": SLATE})
    return parts


def _dji_f550_parts() -> List[Dict[str, Any]]:
    base = f"{RAW}/ctu-mrs/mrs_uav_gazebo_simulator/ros2/models/mrs_robots_description/meshes/dji/f550"
    br = 0.095
    z_arm = 0.015
    parts: List[Dict[str, Any]] = [
        {"url": f"{base}/dji_f550_central_board.dae", "xyz": (0, 0, -0.02), "rgba": DARK_GREY},
        {"url": f"{base}/dji_f550_central_board.dae", "xyz": (0, 0, z_arm), "rgba": DARK_GREY},
    ]
    angles_deg = [30, -30, 90, -90, 150, -150]
    for deg in angles_deg:
        rad = math.radians(deg)
        col = RED if abs(deg) > 100 else WHITE
        parts.append({
            "url": f"{base}/dji_f550_arm.dae",
            "xyz": (br * math.cos(rad), br * math.sin(rad), z_arm),
            "rpy": (0, 0, rad),
            "rgba": col,
        })
    return parts


def _dji_f450_parts() -> List[Dict[str, Any]]:
    base450 = f"{RAW}/ctu-mrs/mrs_uav_gazebo_simulator/ros2/models/mrs_robots_description/meshes/dji/f450"
    base550 = f"{RAW}/ctu-mrs/mrs_uav_gazebo_simulator/ros2/models/mrs_robots_description/meshes/dji/f550"
    br = 0.075
    z_arm = 0.015
    parts: List[Dict[str, Any]] = [
        {"url": f"{base450}/dji_f450_central_bottom.dae", "xyz": (0, 0, -0.02), "rgba": DARK_GREY},
        {"url": f"{base450}/dji_f450_central_top.dae", "xyz": (0, 0, z_arm), "rgba": DARK_GREY},
    ]
    for deg in [45, -45, 135, -135]:
        rad = math.radians(deg)
        col = RED if abs(deg) > 90 else WHITE
        parts.append({
            "url": f"{base550}/dji_f550_arm.dae",
            "xyz": (br * math.cos(rad), br * math.sin(rad), z_arm),
            "rpy": (0, 0, rad),
            "rgba": col,
        })
    return parts


def _tarot_t650_parts() -> List[Dict[str, Any]]:
    base = f"{RAW}/ctu-mrs/mrs_uav_gazebo_simulator/ros2/models/mrs_robots_description/meshes/tarot/t650"
    parts: List[Dict[str, Any]] = [
        {"url": f"{base}/tarot_t650_bottom_board.dae", "rgba": CARBON},
        {"url": f"{base}/tarot_t650_top_board.dae", "rgba": CARBON},
        {"url": f"{base}/tarot_t650_arm_black.dae", "rpy": (0, 0, math.radians(45)), "rgba": CARBON},
        {"url": f"{base}/tarot_t650_arm_black.dae", "rpy": (0, 0, math.radians(-45)), "rgba": CARBON},
        {"url": f"{base}/tarot_t650_arm_red.dae", "rpy": (0, 0, math.radians(135)), "rgba": RED},
        {"url": f"{base}/tarot_t650_arm_red.dae", "rpy": (0, 0, math.radians(-135)), "rgba": RED},
    ]
    return parts


def _tdrones_m690b_parts() -> List[Dict[str, Any]]:
    base = f"{RAW}/ctu-mrs/mrs_uav_gazebo_simulator/ros2/models/mrs_robots_description/meshes/t_drones/m690b"
    return [
        {"url": f"{base}/t_drone_m690b_central_body.stl", "rgba": CARBON},
        {"url": f"{base}/t_drone_m690b_legs.stl", "rgba": DARK_GREY},
        {"url": f"{base}/t_drone_m690b_battery.stl", "rgba": BLUE},
        {"url": f"{base}/t_drone_m690b_arm.stl", "rpy": (0, 0, math.radians(45)), "rgba": CARBON},
        {"url": f"{base}/t_drone_m690b_arm.stl", "rpy": (0, 0, math.radians(-45)), "rgba": CARBON},
        {"url": f"{base}/t_drone_m690b_arm.stl", "rpy": (0, 0, math.radians(135)), "rgba": CARBON},
        {"url": f"{base}/t_drone_m690b_arm.stl", "rpy": (0, 0, math.radians(-135)), "rgba": CARBON},
    ]


def _mavic2_parts() -> List[Dict[str, Any]]:
    base = f"{RAW}/cyberbotics/webots/master/projects/robots/dji/mavic/protos/Mavic2Pro/meshes"
    return [
        {"url": f"{base}/body.obj", "rgba": SLATE},
        {"url": f"{base}/body_metal_parts.obj", "rgba": DARK_GREY},
        {"url": f"{base}/body_lenses.obj", "rgba": GLASS},
        {"url": f"{base}/camera_chassis.obj", "xyz": (0.049, 0.006, -0.031), "rgba": DARK_GREY},
        {"url": f"{base}/camera_lens.obj", "xyz": (0.049, 0.006, -0.031), "rgba": GLASS},
    ]


def _crazyflie2_parts() -> List[Dict[str, Any]]:
    base = f"{RAW}/google-deepmind/mujoco_menagerie/main/bitcraze_crazyflie_2/assets"
    colors = [CARBON, SLATE, DARK_GREY, WHITE, CARBON, SLATE, DARK_GREY]
    return [{"url": f"{base}/cf2_{i}.obj", "rgba": colors[i]} for i in range(7)]


def _typhoon_h480_parts() -> List[Dict[str, Any]]:
    base = f"{RAW}/PX4/PX4-SITL_gazebo-classic/main/models/typhoon_h480/meshes"
    sc = (0.001, 0.001, 0.001)
    return [
        {"url": f"{base}/main_body_remeshed_v3.stl", "rpy": (0, 0, math.pi), "scale": sc, "rgba": DARK_GREY},
        {"url": f"{base}/leg1_remeshed_v3.stl", "scale": sc, "rgba": CARBON},
        {"url": f"{base}/leg2_remeshed_v3.stl", "scale": sc, "rgba": CARBON},
        {"url": f"{base}/cgo3_camera_remeshed_v1.stl", "xyz": (-0.05, 0, 0), "rpy": (0, 0, math.pi), "scale": sc, "rgba": SLATE},
    ]


def _rc_cessna_parts() -> List[Dict[str, Any]]:
    base = f"{RAW}/PX4/PX4-gazebo-models/main/models/rc_cessna/meshes"
    sc = (0.1, 0.1, 0.1)
    xyz = (0.07, 0.0, -0.08)
    return [
        {"url": f"{base}/body.dae", "xyz": xyz, "scale": sc, "rgba": WHITE},
        {"url": f"{base}/left_aileron.dae", "xyz": xyz, "scale": sc, "rgba": RED},
        {"url": f"{base}/right_aileron.dae", "xyz": xyz, "scale": sc, "rgba": RED},
        {"url": f"{base}/elevators.dae", "xyz": xyz, "scale": sc, "rgba": RED},
        {"url": f"{base}/rudder.dae", "xyz": xyz, "scale": sc, "rgba": RED},
    ]


def _mini_talon_parts() -> List[Dict[str, Any]]:
    base = f"{RAW}/ArduPilot/SITL_Models/master/Gazebo/models/mini_talon_vtail/meshes"
    return [
        {"url": f"{base}/mini_talon_fuselage.dae", "rgba": WHITE},
        {"url": f"{base}/mini_talon_forward_deck.dae", "rgba": DARK_GREY},
        {"url": f"{base}/mini_talon_left_wing.dae", "rgba": WHITE},
        {"url": f"{base}/mini_talon_right_wing.dae", "rgba": WHITE},
        {"url": f"{base}/mini_talon_left_tail.dae", "rgba": ORANGE},
        {"url": f"{base}/mini_talon_right_tail.dae", "rgba": ORANGE},
    ]


def _skywalker_x8_parts() -> List[Dict[str, Any]]:
    base = f"{RAW}/PX4/PX4-gazebo-models/main/models/standard_vtol/meshes"
    sc = (0.001, 0.001, 0.001)
    # The Collada loader has already mapped Y_UP to Gazebo's Z_UP.
    rpy = (0.0, 0.0, math.pi)
    return [
        {"url": f"{base}/x8_wing.dae", "xyz": (0.53, -1.072, -0.1), "rpy": rpy, "scale": sc, "rgba": WHITE},
        {"url": f"{base}/x8_elevon_left.dae", "xyz": (-0.105, 0.004, -0.034), "rpy": rpy, "scale": sc, "rgba": ORANGE},
        {"url": f"{base}/x8_elevon_right.dae", "xyz": (0.281, -1.032, -0.034), "rpy": rpy, "scale": sc, "rgba": ORANGE},
    ]


def _techpod_parts() -> List[Dict[str, Any]]:
    base = f"{RAW}/ethz-asl/rotors_simulator/master/rotors_description/meshes/techpod"
    return [
        {"url": f"{base}/techpod_body.dae", "rgba": WHITE},
        {"url": f"{base}/techpod_aileron_left.dae", "rgba": BLUE},
        {"url": f"{base}/techpod_aileron_right.dae", "rgba": BLUE},
        {"url": f"{base}/techpod_elevator.dae", "rgba": BLUE},
        {"url": f"{base}/techpod_rudder.dae", "rgba": BLUE},
    ]


def _believer_parts() -> List[Dict[str, Any]]:
    base = f"{RAW}/PX4/PX4-SITL_gazebo-classic/main/models/believer/meshes"
    return [
        {"url": f"{base}/believer_body.dae", "rpy": (math.pi / 2, 0, math.pi), "rgba": WHITE},
        {"url": f"{base}/believer_aileron_left.dae", "rpy": (0, 0, math.pi), "rgba": TEAL},
        {"url": f"{base}/believer_aileron_right.dae", "rpy": (0, 0, math.pi), "rgba": TEAL},
        {"url": f"{base}/believer_taileron_left.dae", "rpy": (0, 0, math.pi), "rgba": TEAL},
        {"url": f"{base}/believer_taileron_right.dae", "rpy": (0, 0, math.pi), "rgba": TEAL},
    ]


def _skycat_parts() -> List[Dict[str, Any]]:
    base = f"{RAW}/ArduPilot/SITL_Models/master/Gazebo/models/skycat_tvbs/meshes"
    return [
        {"url": f"{base}/skycat_base.dae", "rgba": WHITE},
        {"url": f"{base}/skycat_elevon_left.dae", "rgba": ORANGE},
        {"url": f"{base}/skycat_elevon_right.dae", "rgba": ORANGE},
        {"url": f"{base}/skycat_tilt_left.dae", "rgba": DARK_GREY},
        {"url": f"{base}/skycat_tilt_right.dae", "rgba": DARK_GREY},
    ]


MESH_ASSET_SPECS: List[Dict[str, Any]] = [
    {
        "id": "bitcraze_crazyflie_2",
        "name": "Bitcraze Crazyflie 2",
        "source_repo": "google-deepmind/mujoco_menagerie",
        "source_url": "https://github.com/google-deepmind/mujoco_menagerie/tree/main/bitcraze_crazyflie_2",
        "license": "MIT",
        "target_max_m": 0.092,
        "max_faces": 3200,
        "has_baked_rotors": False,
        "parts": _crazyflie2_parts(),
    },
    {
        "id": "skydio_x2",
        "name": "Skydio X2",
        "source_repo": "google-deepmind/mujoco_menagerie",
        "source_url": "https://github.com/google-deepmind/mujoco_menagerie/tree/main/skydio_x2",
        "license": "Apache-2.0",
        "coord_mode": "three",
        "pre_rpy_deg": (0.0, 0.0, 0.0),
        "target_max_m": 0.38,
        "max_faces": 3800,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/google-deepmind/mujoco_menagerie/main/skydio_x2/assets/X2_lowpoly.obj", "rgba": TEAL}],
    },
    {
        "id": "holybro_x500_v2",
        "name": "Holybro X500 V2",
        "source_repo": "ctu-mrs/mrs_uav_gazebo_simulator",
        "source_url": "https://github.com/ctu-mrs/mrs_uav_gazebo_simulator/tree/ros2/models/mrs_robots_description/meshes/x500v2",
        "license": "BSD-3-Clause",
        "target_max_m": 0.50,
        "max_faces": 4200,
        "has_baked_rotors": False,
        "parts": _x500v2_parts(),
    },
    {
        "id": "px4_vision",
        "name": "Holybro PX4 Vision",
        "source_repo": "PX4/PX4-gazebo-models",
        "source_url": "https://github.com/PX4/PX4-gazebo-models/tree/main/models/px4vision",
        "license": "BSD-3-Clause",
        "target_max_m": 0.33,
        "max_faces": 4000,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/PX4/PX4-gazebo-models/main/models/px4vision/meshes/body.dae", "rgba": CARBON}],
    },
    {
        "id": "3dr_iris",
        "name": "3DR Iris+",
        "source_repo": "PX4/PX4-SITL_gazebo-classic",
        "source_url": "https://github.com/PX4/PX4-SITL_gazebo-classic/tree/main/models/iris",
        "license": "BSD",
        "target_max_m": 0.55,
        "max_faces": 4000,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/PX4/PX4-SITL_gazebo-classic/main/models/iris/meshes/iris.stl", "rgba": DARK_GREY}],
    },
    {
        "id": "dji_mavic_2_pro",
        "name": "DJI Mavic 2 Pro",
        "source_repo": "cyberbotics/webots",
        "source_url": "https://github.com/cyberbotics/webots/tree/master/projects/robots/dji/mavic",
        "license": "Apache-2.0",
        "target_max_m": 0.354,
        "max_faces": 4200,
        "has_baked_rotors": False,
        "parts": _mavic2_parts(),
    },
    {
        "id": "dji_f330",
        "name": "DJI FlameWheel F330",
        "source_repo": "aerostack2/aerostack2",
        "source_url": "https://github.com/aerostack2/aerostack2/tree/main/as2_simulation_assets/as2_gazebo_assets/models/f330",
        "license": "BSD-3-Clause",
        "target_max_m": 0.33,
        "max_faces": 4000,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/aerostack2/aerostack2/main/as2_simulation_assets/as2_gazebo_assets/models/f330/meshes/model.dae", "rgba": WHITE}],
    },
    {
        "id": "dji_f450",
        "name": "DJI FlameWheel F450",
        "source_repo": "ctu-mrs/mrs_uav_gazebo_simulator",
        "source_url": "https://github.com/ctu-mrs/mrs_uav_gazebo_simulator/tree/ros2/models/mrs_robots_description/meshes/dji/f450",
        "license": "BSD-3-Clause",
        "target_max_m": 0.45,
        "max_faces": 4000,
        "has_baked_rotors": False,
        "parts": _dji_f450_parts(),
    },
    {
        "id": "dji_f550",
        "name": "DJI FlameWheel F550",
        "source_repo": "ctu-mrs/mrs_uav_gazebo_simulator",
        "source_url": "https://github.com/ctu-mrs/mrs_uav_gazebo_simulator/tree/ros2/models/mrs_robots_description/meshes/dji/f550",
        "license": "BSD-3-Clause",
        "target_max_m": 0.55,
        "max_faces": 4200,
        "has_baked_rotors": False,
        "parts": _dji_f550_parts(),
    },
    {
        "id": "tarot_t650",
        "name": "Tarot T650 Sport",
        "source_repo": "ctu-mrs/mrs_uav_gazebo_simulator",
        "source_url": "https://github.com/ctu-mrs/mrs_uav_gazebo_simulator/tree/ros2/models/mrs_robots_description/meshes/tarot/t650",
        "license": "BSD-3-Clause",
        "target_max_m": 0.65,
        "max_faces": 4200,
        "has_baked_rotors": False,
        "parts": _tarot_t650_parts(),
    },
    {
        "id": "tdrones_m690b",
        "name": "T-Drones M690B",
        "source_repo": "ctu-mrs/mrs_uav_gazebo_simulator",
        "source_url": "https://github.com/ctu-mrs/mrs_uav_gazebo_simulator/tree/ros2/models/mrs_robots_description/meshes/t_drones/m690b",
        "license": "BSD-3-Clause",
        "target_max_m": 0.69,
        "max_faces": 4000,
        "has_baked_rotors": False,
        "parts": _tdrones_m690b_parts(),
    },
    {
        "id": "ctu_mrs_naki",
        "name": "CTU-MRS NAKI Hexacopter",
        "source_repo": "ctu-mrs/mrs_uav_gazebo_simulator",
        "source_url": "https://github.com/ctu-mrs/mrs_uav_gazebo_simulator/tree/ros2/models/mrs_robots_description/meshes/custom/naki",
        "license": "BSD-3-Clause",
        "target_max_m": 0.94,
        "max_faces": 4200,
        "has_baked_rotors": False,
        "parts": [
            {"url": f"{RAW}/ctu-mrs/mrs_uav_gazebo_simulator/ros2/models/mrs_robots_description/meshes/custom/naki/NAKI_legless_frame.dae", "rgba": CARBON},
            {"url": f"{RAW}/ctu-mrs/mrs_uav_gazebo_simulator/ros2/models/mrs_robots_description/meshes/custom/naki/NAKI_legs.dae", "rgba": ORANGE},
        ],
    },
    {
        "id": "ctu_mrs_robofly",
        "name": "CTU-MRS RoboFly",
        "source_repo": "ctu-mrs/mrs_uav_gazebo_simulator",
        "source_url": "https://github.com/ctu-mrs/mrs_uav_gazebo_simulator/tree/ros2/models/mrs_robots_description/meshes/robofly",
        "license": "BSD-3-Clause",
        "target_max_m": 0.27,
        "max_faces": 3600,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/ctu-mrs/mrs_uav_gazebo_simulator/ros2/models/mrs_robots_description/meshes/robofly/body.dae", "rgba": DARK_GREY}],
    },
    {
        "id": "asctec_firefly",
        "name": "AscTec Firefly Hexacopter",
        "source_repo": "ethz-asl/rotors_simulator",
        "source_url": "https://github.com/ethz-asl/rotors_simulator/tree/master/rotors_description",
        "license": "Apache-2.0",
        "coord_mode": "three",
        "pre_rpy_deg": (0.0, 0.0, 0.0),
        "target_max_m": 0.61,
        "max_faces": 4000,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/ethz-asl/rotors_simulator/master/rotors_description/meshes/firefly.dae", "rgba": CARBON}],
    },
    {
        "id": "asctec_hummingbird",
        "name": "AscTec Hummingbird",
        "source_repo": "ethz-asl/rotors_simulator",
        "source_url": "https://github.com/ethz-asl/rotors_simulator/tree/master/rotors_description",
        "license": "Apache-2.0",
        "coord_mode": "three",
        "pre_rpy_deg": (0.0, 0.0, 0.0),
        "target_max_m": 0.34,
        "max_faces": 3800,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/ethz-asl/rotors_simulator/master/rotors_description/meshes/hummingbird.dae", "rgba": SLATE}],
    },
    {
        "id": "asctec_pelican",
        "name": "AscTec Pelican",
        "source_repo": "ethz-asl/rotors_simulator",
        "source_url": "https://github.com/ethz-asl/rotors_simulator/tree/master/rotors_description",
        "license": "Apache-2.0",
        "coord_mode": "three",
        "pre_rpy_deg": (0.0, 0.0, 0.0),
        "target_max_m": 0.52,
        "max_faces": 3800,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/ethz-asl/rotors_simulator/master/rotors_description/meshes/pelican.dae", "rgba": CARBON}],
    },
    {
        "id": "asctec_neo9",
        "name": "AscTec Neo 9 Hexacopter",
        "source_repo": "ethz-asl/rotors_simulator",
        "source_url": "https://github.com/ethz-asl/rotors_simulator/tree/master/rotors_description",
        "license": "Apache-2.0",
        "target_max_m": 0.50,
        "max_faces": 4000,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/ethz-asl/rotors_simulator/master/rotors_description/meshes/neo9.dae", "rgba": CARBON}],
    },
    {
        "id": "asctec_neo11",
        "name": "AscTec Neo 11 Hexacopter",
        "source_repo": "ethz-asl/rotors_simulator",
        "source_url": "https://github.com/ethz-asl/rotors_simulator/tree/master/rotors_description",
        "license": "Apache-2.0",
        "target_max_m": 0.58,
        "max_faces": 4000,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/ethz-asl/rotors_simulator/master/rotors_description/meshes/neo11.dae", "rgba": CARBON}],
    },
    {
        "id": "yuneec_typhoon_h480",
        "name": "Yuneec Typhoon H480",
        "source_repo": "PX4/PX4-SITL_gazebo-classic",
        "source_url": "https://github.com/PX4/PX4-SITL_gazebo-classic/tree/main/models/typhoon_h480",
        "license": "BSD",
        "target_max_m": 0.48,
        "max_faces": 4200,
        "has_baked_rotors": False,
        "parts": _typhoon_h480_parts(),
    },
    {
        "id": "parrot_bebop_2",
        "name": "Parrot Bebop 2",
        "source_repo": "gsilano/BebopS",
        "source_url": "https://github.com/gsilano/BebopS",
        "license": "Apache-2.0",
        "target_max_m": 0.38,
        "max_faces": 3800,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/gsilano/BebopS/master/meshes/bebop.dae", "rgba": RED}],
    },
    {
        "id": "parrot_ardrone_2",
        "name": "Parrot AR.Drone 2.0",
        "source_repo": "gsilano/BebopS",
        "source_url": "https://github.com/gsilano/BebopS",
        "license": "Apache-2.0",
        "coord_mode": "three",
        "pre_rpy_deg": (0.0, 0.0, 0.0),
        "target_max_m": 0.52,
        "max_faces": 3800,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/gsilano/BebopS/master/meshes/ardrone_indoor.dae", "rgba": DARK_GREY}],
    },
    {
        "id": "hector_quadrotor",
        "name": "TU Darmstadt Hector Quadrotor",
        "source_repo": "tu-darmstadt-ros-pkg/hector_quadrotor",
        "source_url": "https://github.com/tu-darmstadt-ros-pkg/hector_quadrotor",
        "license": "BSD-3-Clause",
        "target_max_m": 0.55,
        "max_faces": 3500,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/tu-darmstadt-ros-pkg/hector_quadrotor/noetic-devel/hector_quadrotor_description/meshes/quadrotor/quadrotor_base.stl", "rgba": SLATE}],
    },
    {
        "id": "cvar_racing_quad",
        "name": "Aerostack2 CVAR Racing Quad",
        "source_repo": "aerostack2/aerostack2",
        "source_url": "https://github.com/aerostack2/aerostack2/tree/main/as2_simulation_assets/as2_gazebo_assets/models/quadrotor_cvar_racing",
        "license": "BSD-3-Clause",
        "target_max_m": 0.25,
        "max_faces": 3800,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/aerostack2/aerostack2/main/as2_simulation_assets/as2_gazebo_assets/models/quadrotor_cvar_racing/meshes/model.dae", "rgba": ORANGE}],
    },
    {
        "id": "px4_omnicopter",
        "name": "PX4 6-DoF Omnicopter",
        "source_repo": "PX4/PX4-gazebo-models",
        "source_url": "https://github.com/PX4/PX4-gazebo-models/tree/main/models/omnicopter",
        "license": "BSD-3-Clause",
        "target_max_m": 0.52,
        "max_faces": 3800,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/PX4/PX4-gazebo-models/main/models/omnicopter/meshes/omnicopter.stl", "rgba": CARBON}],
    },
    {
        "id": "px4_standard_vtol",
        "name": "PX4 Standard VTOL QuadPlane",
        "source_repo": "PX4/PX4-gazebo-models",
        "source_url": "https://github.com/PX4/PX4-gazebo-models/tree/main/models/standard_vtol",
        "license": "BSD-3-Clause",
        "target_max_m": 2.10,
        "max_faces": 4000,
        "has_baked_rotors": False,
        "parts": _skywalker_x8_parts(),
    },
    {
        "id": "px4_quadtailsitter",
        "name": "PX4 QuadTailsitter VTOL",
        "source_repo": "PX4/PX4-gazebo-models",
        "source_url": "https://github.com/PX4/PX4-gazebo-models/tree/main/models/quadtailsitter",
        "license": "BSD-3-Clause",
        "pre_rpy_deg": (0, 0, 90),
        "target_max_m": 1.10,
        "max_faces": 3800,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/PX4/PX4-gazebo-models/main/models/quadtailsitter/meshes/body.dae", "rgba": WHITE}],
    },
    {
        "id": "px4_rc_cessna",
        "name": "PX4 RC Cessna Fixed-Wing",
        "source_repo": "PX4/PX4-gazebo-models",
        "source_url": "https://github.com/PX4/PX4-gazebo-models/tree/main/models/rc_cessna",
        "license": "BSD-3-Clause",
        "target_max_m": 1.40,
        "max_faces": 4000,
        "has_baked_rotors": False,
        "parts": _rc_cessna_parts(),
    },
    {
        "id": "px4_believer_twin",
        "name": "PX4 Believer Twin-Motor Mapping UAV",
        "source_repo": "PX4/PX4-SITL_gazebo-classic",
        "source_url": "https://github.com/PX4/PX4-SITL_gazebo-classic/tree/main/models/believer",
        "license": "Apache-2.0",
        "target_max_m": 1.96,
        "max_faces": 4000,
        "has_baked_rotors": False,
        "parts": _believer_parts(),
    },
    {
        "id": "eth_techpod",
        "name": "ETH Techpod Long-Endurance Glider",
        "source_repo": "ethz-asl/rotors_simulator",
        "source_url": "https://github.com/ethz-asl/rotors_simulator/tree/master/rotors_description/meshes/techpod",
        "license": "Apache-2.0",
        "target_max_m": 2.59,
        "max_faces": 4200,
        "has_baked_rotors": False,
        "parts": _techpod_parts(),
    },
    {
        "id": "ardu_mini_talon",
        "name": "X-UAV Mini Talon V-Tail",
        "source_repo": "ArduPilot/SITL_Models",
        "source_url": "https://github.com/ArduPilot/SITL_Models/tree/master/Gazebo/models/mini_talon_vtail",
        "license": "NOASSERTION",
        "target_max_m": 1.30,
        "max_faces": 4200,
        "has_baked_rotors": False,
        "parts": _mini_talon_parts(),
    },
    {
        "id": "ardu_swan_k1",
        "name": "HEQ Swan-K1 H-Wing Tailsitter",
        "source_repo": "ArduPilot/SITL_Models",
        "source_url": "https://github.com/ArduPilot/SITL_Models/tree/master/Gazebo/models/swan_k1_hwing",
        "license": "NOASSERTION",
        "target_max_m": 1.15,
        "max_faces": 4000,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/ArduPilot/SITL_Models/master/Gazebo/models/swan_k1_hwing/meshes/swan_k1_hwing_fuselage.dae", "rgba": WHITE}],
    },
    {
        "id": "ardu_skycat_tvbs",
        "name": "Skycat TVBS Tilt-Vector VTOL",
        "source_repo": "ArduPilot/SITL_Models",
        "source_url": "https://github.com/ArduPilot/SITL_Models/tree/master/Gazebo/models/skycat_tvbs",
        "license": "NOASSERTION",
        "target_max_m": 1.45,
        "max_faces": 4000,
        "has_baked_rotors": False,
        "parts": _skycat_parts(),
    },
    {
        "id": "ardu_zephyr_delta",
        "name": "ArduPilot Zephyr Delta Wing",
        "source_repo": "ArduPilot/ardupilot_gazebo",
        "source_url": "https://github.com/ArduPilot/ardupilot_gazebo/tree/main/models/zephyr",
        "license": "LGPL-3.0-only",
        "pre_rpy_deg": (0, 0, 90),
        "target_max_m": 1.42,
        "max_faces": 3200,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/ArduPilot/ardupilot_gazebo/main/models/zephyr/meshes/wing.dae", "rgba": WHITE}],
    },
    {
        "id": "ardu_bicopter",
        "name": "ArduPilot Dual-Tilt Bicopter",
        "source_repo": "ArduPilot/SITL_Models",
        "source_url": "https://github.com/ArduPilot/SITL_Models/tree/master/Gazebo/models/bicopter",
        "license": "NOASSERTION",
        "target_max_m": 0.34,
        "max_faces": 3800,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/ArduPilot/SITL_Models/master/Gazebo/models/bicopter/meshes/base.stl", "rgba": DARK_GREY}],
    },
    {
        "id": "amvlab_evtol",
        "name": "AMVLab Tilt-Wing eVTOL",
        "source_repo": "amvlab/aircraft-models",
        "source_url": "https://github.com/amvlab/aircraft-models",
        "license": "CC-BY-4.0",
        "coord_mode": "three",
        "target_max_m": 2.35,
        "max_faces": 4200,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/amvlab/aircraft-models/main/models/EVTOL_nologo.glb", "rgba": WHITE}],
    },
    {
        "id": "px4_bluerov2_heavy",
        "name": "BlueRobotics BlueROV2 Heavy",
        "source_repo": "PX4/PX4-gazebo-models",
        "source_url": "https://github.com/PX4/PX4-gazebo-models/tree/main/models/uuv_bluerov2_heavy",
        "license": "BSD-3-Clause",
        "target_max_m": 0.575,
        "max_faces": 3800,
        "has_baked_rotors": False,
        "parts": [{"url": f"{RAW}/PX4/PX4-gazebo-models/main/models/uuv_bluerov2_heavy/meshes/BlueROV2heavy.dae", "rgba": TEAL}],
    },
]
