"""Record the sensor, software and actuator interface used to train a policy."""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from pathlib import Path
from typing import Any

from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.sensors import range_ray_count, range_ray_directions
from backend.schemas.models import RobotSpec

ACTION_LAYOUTS = {
    "ctbr": ["collective_thrust_delta", "roll_rate", "pitch_rate", "yaw_rate"],
    "attitude": ["collective_thrust_delta", "roll_angle", "pitch_angle", "yaw_rate"],
    "rover_ackermann": ["throttle", "steering"],
    "quadruped_vel": ["forward_velocity", "left_velocity", "yaw_rate"],
    "auv_wrench": ["surge", "sway", "heave", "roll", "pitch", "yaw"],
}


def target_platform(robot: RobotSpec) -> str:
    target = robot.edge_target
    if target.deployment_platform != "auto":
        return target.deployment_platform
    board = target.device_name.casefold()
    if any(name in board for name in ("jetson", "raspberry pi", "rk3588")):
        return "linux-arm64"
    return "simulation"


def policy_target(robot: RobotSpec) -> dict[str, Any]:
    platform = target_platform(robot)
    return {
        "board": robot.edge_target.device_name,
        "platform": platform,
        "runtime": "ONNX Runtime CPU" if platform != "simulation" else None,
        "model_precision": "fp32",
        "opset": 17,
        "policy_rate_hz": 1.0 / FIXED_CONTROL_DT,
        "frame_world": "east, north, up",
        "frame_body": "forward, left, up",
        "flight_stack": robot.control_profile.get("flight_stack") or "Custom controller",
        "control_mode": robot.control_mode,
    }


def target_issue(robot: RobotSpec) -> str | None:
    if target_platform(robot) == "simulation":
        return "No Linux companion computer is configured for this policy."
    if robot.edge_target.target_hz < 1.0 / FIXED_CONTROL_DT - 1e-6:
        return "The configured computer rate is below the simulator's 30 Hz policy rate."
    return None


def _observation_layout(robot: RobotSpec, include_thermal: bool) -> list[dict[str, Any]]:
    layout: list[dict[str, Any]] = []

    def feature(name: str, scale: float = 1.0, limits: tuple[float, float] | None = None, **extra) -> None:
        layout.append({"name": name, "divide_by": scale, "clip": list(limits) if limits else None, **extra})

    for axis in ("east", "north", "up"):
        feature(f"goal_delta_{axis}_m", 25, (-4, 4))
    for axis in ("east", "north", "up"):
        feature(f"velocity_{axis}_mps", 15, (-4, 4))
    for axis in ("roll", "pitch", "yaw"):
        feature(f"{axis}_rad", math.pi)
    for axis in ("roll", "pitch", "yaw"):
        feature(f"{axis}_rate_rads", 6, (-4, 4))

    surface = robot.category == "usv_surface"
    diving = robot.category == "auv_underwater"
    if surface:
        feature("current_east_mps", 1, (-4, 4))
        feature("current_north_mps", 1, (-4, 4))
        feature("gnss_valid", 1, (0, 1))
    elif diving:
        feature("pressure_depth_m", 40, (0, 4), missing_value=0.0)
        feature("dvl_bottom_lock", 1, (0, 1))
        feature("pressure_valid", 1, (0, 1))
    else:
        for axis in ("east", "north", "up"):
            feature(f"wind_{axis}_mps", 15, (-4, 4))

    feature("battery_soc", 1, (0, 1))
    clearance = "sounder_depth_m" if surface else "dvl_altitude_m" if diving else "height_above_ground_m"
    feature(clearance, 20, (-1, 4), **({"missing_value": -20.0} if surface or diving else {}))
    feature("in_water", 1, (0, 1))

    for i, direction in enumerate(range_ray_directions(robot.sensors)):
        feature(
            f"range_{i:02d}_m", max(2.0, robot.sensors.lidar_max_range_m), (0, 1),
            body_direction_flu=direction.tolist(),
        )

    if include_thermal:
        for name in (
            "terminal_voltage_ratio", "battery_c_rate_ratio", "battery_temperature_normalized",
            "motor_temperature_normalized", "compute_temperature_normalized", "compute_throttle_factor",
            "motor_derating_factor", "battery_failsafe_code",
        ):
            feature(name)
    return layout


def policy_deployment(robot: RobotSpec, obs_dim: int, action_dim: int) -> dict[str, Any]:
    """Snapshot the configured vehicle and interface before collecting transitions."""
    vehicle = robot.model_dump(mode="json", exclude={
        "derived_metrics", "description", "model_asset_url", "model_asset_source", "model_format",
        "name", "open_source_repo", "family_id", "family_name", "size_label", "size_rank", "in_warehouse",
    })
    layout = _observation_layout(robot, include_thermal=obs_dim == 26 + range_ray_count(robot.sensors))
    actions = (
        [actuator.id for actuator in robot.actuators]
        if robot.control_mode == "direct_motor" else ACTION_LAYOUTS[robot.control_mode]
    )
    issue = target_issue(robot)
    if len(layout) != obs_dim or len(actions) != action_dim:
        issue = "The simulator input or control layout is unsupported by this exporter."

    return {
        "schema_version": 1,
        "robot_id": robot.id,
        "robot_name": robot.name,
        "robot_fingerprint": hashlib.sha256(json.dumps(vehicle, sort_keys=True).encode("utf-8")).hexdigest(),
        "vehicle": vehicle,
        "target": policy_target(robot),
        "observations": layout,
        "actions": actions,
        "blocking_issue": issue,
    }


def verify_policy_target(deployment: dict[str, Any], current: dict[str, Any]) -> None:
    if (deployment.get("schema_version") != current["schema_version"]
            or deployment.get("robot_fingerprint") != current["robot_fingerprint"]
            or deployment.get("observations") != current["observations"]
            or deployment.get("actions") != current["actions"]):
        raise RuntimeError("The checkpoint was trained for a different setup. Restore its vehicle in Runs & Hub or train for the current vehicle.")


def write_deployment_bundle(
    model_path: Path,
    runtime_profile: dict[str, Any],
    sample: dict[str, Any],
) -> Path:
    """Package one executable policy and the files needed to verify its inference."""
    archive_path = model_path.with_suffix(".deployment.zip")
    readme = """# DroneLab policy

Install NumPy and ONNX Runtime in the companion computer's Python environment.

```console
python3 -m pip install -r requirements.txt
python3 run_policy.py
python3 run_policy.py --check-target
```

The first run verifies the included replay sample. `--check-target` also checks
the operating system, CPU architecture and measured inference time on the host.
Feed JSON-line observations to `run_policy.py --stream`, or import `Policy`
and call it with an ordered simulator observation or a mapping of sensor fields
from `deployment.json`. The runner applies the saved normalization and emits
normalized action values in the recorded order.

Use the vehicle's telemetry and control adapter to supply those observations
and interpret the policy actions. The runner has no actuator connection.
Test the adapter with recorded logs and software-in-the-loop before hardware
tests. Retain the flight controller's own rate limits and failsafes.
"""
    with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(model_path, "policy.onnx")
        bundle.write(Path(__file__).with_name("deployment_runner.py"), "run_policy.py")
        bundle.writestr("deployment.json", json.dumps(runtime_profile, indent=2))
        bundle.writestr("self_test.json", json.dumps(sample, indent=2))
        bundle.writestr("requirements.txt", "numpy>=1.26\nonnxruntime>=1.18\n")
        bundle.writestr("README.md", readme)
    return archive_path
