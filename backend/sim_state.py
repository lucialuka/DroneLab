"""Single place that applies robot/world changes to the live simulation.

Both the REST routes and the Lucia agent go through these helpers so the physics
engine and RL manager stay in step with `app.state`.
"""

from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List

from backend.config import ENV_ASSETS_DIR
from backend.physics.control_mixer import compute_derived_metrics
from backend.physics.engine import PhysicsEngine
from backend.schemas.models import EnvironmentSpec, RobotSpec

logger = logging.getLogger("dronelab.sim_state")


def sync_rl_robot(mgr: Any, robot: RobotSpec, engine: PhysicsEngine) -> None:
    if mgr is None:
        return
    try:
        if hasattr(mgr, "on_robot_changed"):
            mgr.on_robot_changed(robot)
        elif hasattr(mgr, "bind_engine"):
            mgr.bind_engine(engine)
    except Exception as exc:
        logger.warning("Failed syncing robot to RL manager: %s", exc)


def sync_rl_env(mgr: Any, env: EnvironmentSpec, engine: PhysicsEngine) -> None:
    if mgr is None:
        return
    try:
        if hasattr(mgr, "on_env_changed"):
            mgr.on_env_changed(env)
        elif hasattr(mgr, "bind_engine"):
            mgr.bind_engine(engine)
    except Exception as exc:
        logger.warning("Failed syncing env to RL manager: %s", exc)


def apply_robot(app: Any, robot: RobotSpec) -> RobotSpec:
    robot = robot.model_copy(update={"derived_metrics": compute_derived_metrics(robot)})
    app.state.active_robot = robot
    app.state.physics_engine.set_robot(robot)
    sync_rl_robot(app.state.rl_manager, robot, app.state.physics_engine)
    return robot


def apply_environment(app: Any, env: EnvironmentSpec) -> EnvironmentSpec:
    """Raises ValueError / FileNotFoundError when the physics engine rejects the world."""
    app.state.physics_engine.set_environment(env)
    app.state.active_env = env
    sync_rl_env(app.state.rl_manager, env, app.state.physics_engine)
    return env


def apply_world_asset(app: Any, filename: str, content: bytes) -> EnvironmentSpec:
    """Store an imported 3D world mesh and make it the active world's geometry."""
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(filename or "scene.glb").name)
    stored_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
    (ENV_ASSETS_DIR / stored_name).write_bytes(content)
    env: EnvironmentSpec = app.state.active_env
    updated = env.model_copy(
        update={
            "source": "imported_3d",
            "world_asset_url": f"/api/assets/environments/{stored_name}",
            "source_metadata": {**env.source_metadata, "imported_file": stored_name},
        }
    )
    return apply_environment(app, updated)


def apply_manual_patch(app: Any, patch: Dict[str, Any]) -> List[str]:
    """Apply fields extracted from a datasheet or manual; returns the applied field names."""
    applied: List[str] = []
    robot: RobotSpec = app.state.active_robot
    updates: Dict[str, Any] = {}
    if "mass_kg" in patch:
        updates["mass_kg"] = max(0.02, float(patch["mass_kg"]))
        applied.append("mass_kg")
    if "wheelbase_m" in patch:
        updates["wheelbase_m"] = max(0.05, float(patch["wheelbase_m"]))
        applied.append("wheelbase_m")
    if "dimensions_m" in patch and isinstance(patch["dimensions_m"], list) and len(patch["dimensions_m"]) == 3:
        updates["dimensions_m"] = [max(0.03, float(v)) for v in patch["dimensions_m"]]
        applied.append("dimensions_m")
    if "battery" in patch and isinstance(patch["battery"], dict):
        fields = {k: v for k, v in patch["battery"].items() if hasattr(robot.battery, k)}
        updates["battery"] = robot.battery.model_copy(update=fields)
        applied.extend(f"battery.{k}" for k in fields)
    if "kv_rpm_per_v" in patch:
        kv = float(patch["kv_rpm_per_v"])
        updates["actuators"] = [
            a.model_copy(update={"kv_rpm_per_v": kv}) if a.type in ("rotor", "thruster") else a
            for a in robot.actuators
        ]
        applied.append("actuators.kv_rpm_per_v")
    if updates:
        apply_robot(app, robot.model_copy(update=updates))
    return applied
