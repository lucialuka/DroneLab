"""DroneLab FastAPI backend entrypoint (port 8420)."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from backend.catalog import (
    export_urdf,
    get_default_robot,
    get_robot_by_id,
    import_robot_file,
    parse_manual_bytes,
    search_robots,
)
from backend.config import (
    BACKEND_HOST,
    BACKEND_PORT,
    DEFAULT_NVIDIA_MODEL,
    ENV_ASSETS_DIR,
    OPENROUTER_DEEPSEEK_MODEL,
    OPENROUTER_MUSE_MODEL,
    OPENROUTER_NEMOTRON_FALLBACK,
    ROBOT_ASSETS_DIR,
    get_cors_origins,
    get_env_key_status,
    get_workspace_paths,
    is_public_mode,
)
from backend.gis import (
    fetch_real_world_environment,
    get_default_environment,
    get_preset_by_id,
    list_presets,
)
from backend.gis.realworld.builder import load_realworld_scene, scene_to_environment_spec
from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.control_mixer import compute_derived_metrics
from backend.physics.engine import PhysicsEngine
from backend.schemas.models import (
    BuildingSpec,
    CourseBuildRequest,
    EnvironmentSpec,
    PhysicsParams,
    RobotSpec,
    TerrainData,
    TreeSpec,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("dronelab.main")


class FetchGeoRequest(BaseModel):
    south: float
    west: float
    north: float
    east: float
    location_name: str = "Selected Region"
    zoom: int = 14


class TriggerIncidentRequest(BaseModel):
    incident_id: Optional[str] = None
    incident_type: Optional[str] = None


class WSConnectionHub:
    """Manages active /ws/sim clients and manual override state for preview fallback."""

    def __init__(self) -> None:
        self.clients: Set[WebSocket] = set()
        self.manual_state: Dict[str, Any] = {
            "active": False,
            "sticky": False,
            "throttle": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "yaw": 0.0,
        }
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self.clients.add(ws)

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self.clients.discard(ws)

    async def broadcast_json(self, payload: Dict[str, Any]) -> None:
        if not self.clients:
            return
        text = json.dumps(payload)
        dead: List[WebSocket] = []
        async with self._lock:
            targets = list(self.clients)
        for ws in targets:
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self.clients.discard(ws)


def _safe_asset_path(base_dir: Path, filename: str) -> Path:
    cleaned = Path(filename).name
    target = (base_dir / cleaned).resolve()
    if not target.is_relative_to(base_dir.resolve()) or not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Asset not found: {cleaned}")
    return target


def _try_load_rl_manager(engine: PhysicsEngine) -> Any:
    try:
        from backend.rl.trainer import get_rl_manager

        mgr = get_rl_manager()
        if hasattr(mgr, "bind_engine"):
            mgr.bind_engine(engine)
        elif hasattr(mgr, "attach_engine"):
            mgr.attach_engine(engine)
        logger.info("Attached OnlineRLManager from backend.rl.trainer")
        return mgr
    except Exception as exc:
        logger.warning("OnlineRLManager not attached yet (running preview fallback): %s", exc)
        return None


def _sync_rl_robot(mgr: Any, robot: RobotSpec, engine: PhysicsEngine) -> None:
    if mgr is None:
        return
    try:
        if hasattr(mgr, "on_robot_changed"):
            mgr.on_robot_changed(robot)
        elif hasattr(mgr, "bind_engine"):
            mgr.bind_engine(engine)
    except Exception as exc:
        logger.warning("Failed syncing robot to RL manager: %s", exc)


def _sync_rl_env(mgr: Any, env: EnvironmentSpec, engine: PhysicsEngine) -> None:
    if mgr is None:
        return
    try:
        if hasattr(mgr, "on_env_changed"):
            mgr.on_env_changed(env)
        elif hasattr(mgr, "bind_engine"):
            mgr.bind_engine(engine)
    except Exception as exc:
        logger.warning("Failed syncing env to RL manager: %s", exc)


hub = WSConnectionHub()


@asynccontextmanager
async def lifespan(app: FastAPI):
    robot = get_default_robot()
    env = get_default_environment()
    engine = PhysicsEngine(robot, env)

    app.state.active_robot = robot
    app.state.active_env = env
    app.state.physics_engine = engine
    app.state.hub = hub
    app.state.rl_manager = _try_load_rl_manager(engine)

    # Register WS broadcaster callback if RL manager supports it
    ws_cb = lambda frame: asyncio.create_task(hub.broadcast_json(frame))  # noqa: E731
    if app.state.rl_manager is not None and hasattr(app.state.rl_manager, "register_ws_callback"):
        try:
            app.state.rl_manager.register_ws_callback(ws_cb)
        except Exception as exc:
            logger.warning("Could not register ws callback on RL manager: %s", exc)

    # Fallback preview broadcaster when RL manager is absent or stopped
    stop_event = asyncio.Event()

    async def fallback_loop() -> None:
        step_counter = 0
        last_t = time.perf_counter()
        accumulator = 0.0
        while not stop_event.is_set():
            if not hub.clients:
                last_t = time.perf_counter()
                accumulator = 0.0
                await asyncio.sleep(FIXED_CONTROL_DT)
                continue
            mgr = app.state.rl_manager
            # Skip stepping here when RL manager is actively running training/preview loop
            if mgr is not None and hasattr(mgr, "get_status"):
                try:
                    st = mgr.get_status()
                    if isinstance(st, dict) and st.get("mode") in ("training", "preview"):
                        last_t = time.perf_counter()
                        accumulator = 0.0
                        await asyncio.sleep(FIXED_CONTROL_DT)
                        continue
                except Exception:
                    pass

            now = time.perf_counter()
            frame_dt = min(0.1, max(0.0, now - last_t))
            last_t = now
            accumulator += frame_dt

            steps = 0
            while accumulator >= FIXED_CONTROL_DT and steps < 2:
                m = hub.manual_state
                manual_active = bool(m.get("active") or m.get("sticky"))
                manual_arg = (
                    {
                        "throttle": float(m.get("throttle", 0.0)),
                        "pitch": float(m.get("pitch", 0.0)),
                        "roll": float(m.get("roll", 0.0)),
                        "yaw": float(m.get("yaw", 0.0)),
                    }
                    if manual_active
                    else None
                )
                eng: PhysicsEngine = app.state.physics_engine
                eng.step(
                    [0.0] * eng.action_dim,
                    dt=FIXED_CONTROL_DT,
                    manual_override=manual_arg,
                    fixed_step=True,
                )
                step_counter += 1
                steps += 1
                accumulator -= FIXED_CONTROL_DT
                fps = min(120.0, 1.0 / max(1e-3, frame_dt))
                frame = eng.get_frame(
                    mode="preview",
                    control_source="human_override" if manual_active else "idle",
                    step=step_counter,
                    fps=fps,
                )
                await hub.broadcast_json(frame)
                if eng.crashed or eng.task_completed:
                    eng.reset()

            if accumulator > 2.0 * FIXED_CONTROL_DT:
                accumulator = 0.0

            await asyncio.sleep(max(0.002, FIXED_CONTROL_DT - accumulator))

    bg_task = asyncio.create_task(fallback_loop())
    logger.info("DroneLab backend started on %s:%s", BACKEND_HOST, BACKEND_PORT)
    yield
    stop_event.set()
    bg_task.cancel()
    if app.state.rl_manager is not None and hasattr(app.state.rl_manager, "unregister_ws_callback"):
        try:
            app.state.rl_manager.unregister_ws_callback(ws_cb)
        except Exception:
            pass


app = FastAPI(title="DroneLab Simulator API", version="1.0.1", lifespan=lifespan)

_cors_origins = get_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials="*" not in _cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _security_headers_middleware(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


# --- Health & static assets ---

@app.get("/api/health")
async def health() -> Dict[str, Any]:
    robot: RobotSpec = app.state.active_robot
    env: EnvironmentSpec = app.state.active_env
    public = is_public_mode()
    payload: Dict[str, Any] = {
        "status": "ok",
        "service": "dronelab-backend",
        "version": "1.0.1",
        "public_mode": public,
        "device": "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"),
        "torch_version": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "env_keys": get_env_key_status(),  # boolean/masked ONLY — never raw secrets!
        "triad_models": {
            "nemotron_ultra": DEFAULT_NVIDIA_MODEL,
            "muse_ember": OPENROUTER_MUSE_MODEL,
            "deepseek_flash": OPENROUTER_DEEPSEEK_MODEL,
            "nemotron_fallback": OPENROUTER_NEMOTRON_FALLBACK,
        },
        "active_robot_id": robot.id,
        "active_env_id": env.id,
        "rl_manager_attached": app.state.rl_manager is not None,
    }
    if not public:
        workspace = get_workspace_paths()
        payload["dronelab_home"] = workspace["home"]
        payload["models_dir"] = workspace["models"]
        payload["datasets_dir"] = workspace["datasets"]
        payload["workspace"] = workspace
    return payload


@app.get("/api/assets/robots/{filename}")
async def serve_robot_asset(filename: str) -> FileResponse:
    path = _safe_asset_path(ROBOT_ASSETS_DIR, filename)
    return FileResponse(path)


@app.get("/api/assets/environments/{filename}")
async def serve_env_asset(filename: str) -> FileResponse:
    path = _safe_asset_path(ENV_ASSETS_DIR, filename)
    return FileResponse(path)


# --- Robots & Catalog ---

@app.get("/api/robots/catalog")
async def get_robot_catalog(q: str = Query(default="")) -> Dict[str, Any]:
    items = search_robots(q)
    return {"robots": [r.model_dump() for r in items], "count": len(items)}


@app.get("/api/robots/active")
async def get_active_robot() -> Dict[str, Any]:
    return app.state.active_robot.model_dump()


@app.put("/api/robots/active")
async def set_active_robot(payload: Dict[str, Any]) -> Dict[str, Any]:
    # Support loading by catalog id OR replacing with full/partial RobotSpec
    if "robot_id" in payload and len(payload) <= 2:
        found = get_robot_by_id(str(payload["robot_id"]))
        if not found:
            raise HTTPException(status_code=404, detail=f"Unknown robot_id: {payload['robot_id']}")
        robot = found
    else:
        robot = RobotSpec(**payload)
    robot = robot.model_copy(update={"derived_metrics": compute_derived_metrics(robot)})
    app.state.active_robot = robot
    app.state.physics_engine.set_robot(robot)
    _sync_rl_robot(app.state.rl_manager, robot, app.state.physics_engine)
    return robot.model_dump()


@app.post("/api/robots/upload-cad")
async def upload_robot_cad(file: UploadFile = File(...)) -> Dict[str, Any]:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        result = import_robot_file(file.filename or "robot.stl", content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed parsing robot file: {exc}")

    robot = RobotSpec(**result["robot"])
    app.state.active_robot = robot
    app.state.physics_engine.set_robot(robot)
    _sync_rl_robot(app.state.rl_manager, robot, app.state.physics_engine)
    notes = result.get("notes") or []
    return {
        **result,
        "summary": "; ".join(notes) if notes else f"Imported {robot.name} ({result.get('format')})",
        "warnings": [],
    }


@app.post("/api/robots/upload-manual")
async def upload_robot_manual(
    file: UploadFile = File(...),
    apply: bool = Query(default=True),
) -> Dict[str, Any]:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded manual is empty.")
    try:
        parsed = parse_manual_bytes(file.filename or "manual.txt", content)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed parsing manual: {exc}")

    patch = parsed.get("extracted_patch") or {}
    c_list = parsed.get("citations") or []
    citations_map = {str(c["field"]): str(c.get("citation", c.get("raw_match", ""))) for c in c_list if "field" in c}
    applied_fields: List[str] = []
    robot: RobotSpec = app.state.active_robot

    if apply and isinstance(patch, dict) and patch:
        updates: Dict[str, Any] = {}
        if "mass_kg" in patch:
            updates["mass_kg"] = max(0.02, float(patch["mass_kg"]))
            applied_fields.append("mass_kg")
        if "wheelbase_m" in patch:
            updates["wheelbase_m"] = max(0.05, float(patch["wheelbase_m"]))
            applied_fields.append("wheelbase_m")
        if "dimensions_m" in patch and isinstance(patch["dimensions_m"], list) and len(patch["dimensions_m"]) == 3:
            updates["dimensions_m"] = [max(0.03, float(v)) for v in patch["dimensions_m"]]
            applied_fields.append("dimensions_m")
        if "battery" in patch and isinstance(patch["battery"], dict):
            batt = robot.battery.model_copy(update={k: v for k, v in patch["battery"].items() if hasattr(robot.battery, k)})
            updates["battery"] = batt
            applied_fields.extend(f"battery.{k}" for k in patch["battery"].keys() if hasattr(robot.battery, k))
        if "kv_rpm_per_v" in patch:
            kv = float(patch["kv_rpm_per_v"])
            updates["actuators"] = [
                a.model_copy(update={"kv_rpm_per_v": kv}) if a.type in ("rotor", "thruster") else a
                for a in robot.actuators
            ]
            applied_fields.append("actuators.kv_rpm_per_v")
        if updates:
            robot = robot.model_copy(update=updates)
            robot = robot.model_copy(update={"derived_metrics": compute_derived_metrics(robot)})
            app.state.active_robot = robot
            app.state.physics_engine.set_robot(robot)
            _sync_rl_robot(app.state.rl_manager, robot, app.state.physics_engine)

    return {
        "extracted": patch,
        "extracted_patch": patch,
        "citations": citations_map,
        "citations_list": c_list,
        "applied_fields": applied_fields,
        "summary": f"Extracted {len(patch)} field(s) and applied {len(applied_fields)} update(s) from {file.filename}.",
        "robot": robot.model_dump(),
        "raw_text_preview": parsed.get("text_preview", ""),
    }


@app.get("/api/robots/export-urdf")
async def download_robot_urdf() -> Response:
    robot: RobotSpec = app.state.active_robot
    urdf_xml = export_urdf(robot)
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", robot.id)
    return Response(
        content=urdf_xml,
        media_type="application/xml",
        headers={"Content-Disposition": f'attachment; filename="{safe_id}.urdf"'},
    )


# --- Environments & GIS ---

@app.get("/api/environments/presets")
async def get_env_presets() -> Dict[str, Any]:
    presets = list_presets()
    return {"presets": [p.model_dump() for p in presets], "count": len(presets)}


@app.get("/api/environments/active")
async def get_active_environment() -> Dict[str, Any]:
    return app.state.active_env.model_dump()


@app.put("/api/environments/active")
async def set_active_environment(payload: Dict[str, Any]) -> Dict[str, Any]:
    if "preset_id" in payload and len(payload) <= 2:
        found = get_preset_by_id(str(payload["preset_id"]))
        if not found:
            raise HTTPException(status_code=404, detail=f"Unknown preset_id: {payload['preset_id']}")
        env = found
    elif "real_world_scene_id" in payload and len(payload) <= 2 and payload["real_world_scene_id"]:
        scene_id = str(payload["real_world_scene_id"])
        try:
            scene = load_realworld_scene(scene_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        env = scene_to_environment_spec(scene)
    else:
        env = EnvironmentSpec(**payload)
    try:
        app.state.physics_engine.set_environment(env)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    app.state.active_env = env
    _sync_rl_env(app.state.rl_manager, env, app.state.physics_engine)
    return env.model_dump()


@app.post("/api/environments/fetch-geo")
async def fetch_geo_environment(req: FetchGeoRequest) -> Dict[str, Any]:
    if req.north <= req.south or req.east <= req.west:
        raise HTTPException(status_code=400, detail="Invalid bounding box (north > south and east > west required).")
    try:
        env = await fetch_real_world_environment(
            south=req.south,
            west=req.west,
            north=req.north,
            east=req.east,
            location_name=req.location_name,
            zoom=req.zoom,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Real-world GIS fetch failed (no synthetic fallback): {exc}")
    app.state.active_env = env
    app.state.physics_engine.set_environment(env)
    _sync_rl_env(app.state.rl_manager, env, app.state.physics_engine)
    return env.model_dump()


@app.post("/api/environments/upload-3d")
async def upload_environment_3d(file: UploadFile = File(...)) -> Dict[str, Any]:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded 3D world file is empty.")
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(file.filename or "scene.glb").name)
    stored_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
    stored_path = ENV_ASSETS_DIR / stored_name
    stored_path.write_bytes(content)

    env: EnvironmentSpec = app.state.active_env
    updated = env.model_copy(
        update={
            "source": "imported_3d",
            "world_asset_url": f"/api/assets/environments/{stored_name}",
            "source_metadata": {**env.source_metadata, "imported_file": stored_name},
        }
    )
    app.state.active_env = updated
    app.state.physics_engine.set_environment(updated)
    _sync_rl_env(app.state.rl_manager, updated, app.state.physics_engine)
    return updated.model_dump()


def _sample_course_terrain(terrain: TerrainData, x: float, y: float) -> float:
    g = int(terrain.grid_size)
    if g < 2 or len(terrain.heights) != g * g:
        return 0.0
    size_m = max(10.0, float(terrain.size_m))
    half = 0.5 * size_m
    cell = size_m / float(g - 1)
    u = float(np.clip((x + half) / cell, 0.0, g - 1.0001))
    v = float(np.clip((y + half) / cell, 0.0, g - 1.0001))
    c0, r0 = int(math.floor(u)), int(math.floor(v))
    c1, r1 = min(g - 1, c0 + 1), min(g - 1, r0 + 1)
    fu, fv = u - c0, v - r0
    h00 = float(terrain.heights[r0 * g + c0])
    h10 = float(terrain.heights[r0 * g + c1])
    h01 = float(terrain.heights[r1 * g + c0])
    h11 = float(terrain.heights[r1 * g + c1])
    h0 = h00 * (1.0 - fu) + h10 * fu
    h1 = h01 * (1.0 - fu) + h11 * fu
    return float(h0 * (1.0 - fv) + h1 * fv)


def _clears_points_2d(
    points: List[List[float]],
    bx: float,
    by: float,
    sx: float,
    sy: float,
    theta: float,
    min_clearance: float = 3.0,
) -> bool:
    hx = max(0.5, sx) * 0.5
    hy = max(0.5, sy) * 0.5
    c = math.cos(theta)
    s = math.sin(theta)
    for pt in points:
        dx = float(pt[0]) - bx
        dy = float(pt[1]) - by
        xl = dx * c + dy * s
        yl = -dx * s + dy * c
        qx = max(abs(xl) - hx, 0.0)
        qy = max(abs(yl) - hy, 0.0)
        if math.hypot(qx, qy) < min_clearance:
            return False
    return True


def _build_procedural_course(req: CourseBuildRequest, current_env: EnvironmentSpec) -> EnvironmentSpec:
    rng = np.random.default_rng(int(req.seed))
    area = max(40.0, min(400.0, float(req.area_size_m)))
    half = 0.5 * area
    n_obs = max(0, min(100, int(req.num_obstacles)))
    h_min = max(2.0, float(req.min_height_m))
    h_max = max(h_min + 1.0, float(req.max_height_m))

    base_env: Optional[EnvironmentSpec] = None
    if req.preset_id:
        base_env = get_preset_by_id(req.preset_id)
        if base_env is None:
            raise HTTPException(status_code=404, detail=f"Unknown preset_id: {req.preset_id}")

    if base_env is not None:
        env = base_env.model_copy(deep=True)
        terrain = env.terrain
        physics = env.physics
    elif req.course_type == "custom":
        env = current_env.model_copy(deep=True)
        terrain = env.terrain
        physics = env.physics
    else:
        g = 65
        terrain = TerrainData(
            grid_size=g,
            size_m=area,
            min_height_m=0.0,
            max_height_m=0.0,
            heights=[0.0] * (g * g),
        )
        physics = PhysicsParams(
            wind_mps=[1.2, -0.4, 0.0],
            turbulence_intensity=0.14,
            ground_material="asphalt",
        )
        env = EnvironmentSpec(
            id=f"course_{req.course_type}_{req.seed}",
            name=f"Procedural {req.course_type.replace('_', ' ').title()}",
            source="preset",
            description=f"Procedural {req.course_type} obstacle course ({n_obs} obstacles, seed={req.seed}).",
            bounds_m=[area, area, max(60.0, h_max + 25.0)],
            physics=physics,
            terrain=terrain,
            buildings=[],
            trees=[],
            water_zones=[],
            incidents=[],
            weather="clear",
        )

    course = req.course_type
    palette = ["#334155", "#475569", "#3b4252", "#2d3748", "#64748b"]

    if course in ("slalom", "corridor"):
        span = min(half - 10.0, area * 0.36)
        spawn = [-span, 0.0, _sample_course_terrain(terrain, -span, 0.0) + 4.5]
        if course == "slalom":
            waypoints = [
                [round(-span, 2), 0.0, round(spawn[2], 2)],
                [round(-0.45 * span, 2), 5.5, round(_sample_course_terrain(terrain, -0.45 * span, 5.5) + 6.0, 2)],
                [0.0, -5.5, round(_sample_course_terrain(terrain, 0.0, -5.5) + 6.5, 2)],
                [round(0.45 * span, 2), 5.5, round(_sample_course_terrain(terrain, 0.45 * span, 5.5) + 6.0, 2)],
                [round(span, 2), 0.0, round(_sample_course_terrain(terrain, span, 0.0) + 5.5, 2)],
            ]
        else:
            waypoints = [
                [round(-span, 2), 0.0, round(spawn[2], 2)],
                [round(-0.33 * span, 2), 1.8, round(_sample_course_terrain(terrain, -0.33 * span, 1.8) + 6.0, 2)],
                [round(0.33 * span, 2), -1.8, round(_sample_course_terrain(terrain, 0.33 * span, -1.8) + 6.5, 2)],
                [round(span, 2), 0.0, round(_sample_course_terrain(terrain, span, 0.0) + 5.5, 2)],
            ]
    elif course == "urban_canyon":
        span = min(half - 12.0, area * 0.35)
        spawn = [-span, -2.0, _sample_course_terrain(terrain, -span, -2.0) + 5.0]
        waypoints = [
            [round(-span, 2), -2.0, round(spawn[2], 2)],
            [round(-0.25 * span, 2), 0.0, round(_sample_course_terrain(terrain, -0.25 * span, 0.0) + 8.0, 2)],
            [round(0.25 * span, 2), 0.0, round(_sample_course_terrain(terrain, 0.25 * span, 0.0) + 10.0, 2)],
            [round(span, 2), 2.0, round(_sample_course_terrain(terrain, span, 2.0) + 8.0, 2)],
        ]
    else:
        spawn = list(env.spawn_position[:3]) if course == "custom" and base_env is not None else [0.0, 0.0, _sample_course_terrain(terrain, 0.0, 0.0) + 4.5]
        if course == "custom" and len(env.waypoints) >= 2:
            waypoints = [list(wp) for wp in env.waypoints]
        else:
            r_wp = min(half - 12.0, area * 0.28)
            waypoints = [
                [round(float(spawn[0]), 2), round(float(spawn[1]), 2), round(float(spawn[2]), 2)],
                [round(r_wp * 0.7, 2), round(r_wp * 0.5, 2), round(_sample_course_terrain(terrain, r_wp * 0.7, r_wp * 0.5) + 7.5, 2)],
                [round(r_wp, 2), round(-r_wp * 0.6, 2), round(_sample_course_terrain(terrain, r_wp, -r_wp * 0.6) + 8.5, 2)],
                [round(-r_wp * 0.6, 2), round(-r_wp * 0.5, 2), round(_sample_course_terrain(terrain, -r_wp * 0.6, -r_wp * 0.5) + 7.0, 2)],
            ]

    protected_pts: List[List[float]] = [spawn] + waypoints
    buildings: List[BuildingSpec] = list(env.buildings) if (course == "custom" and req.preset_id is not None) else []

    if course == "slalom":
        xs = np.linspace(-0.75 * min(half - 8.0, area * 0.36), 0.75 * min(half - 8.0, area * 0.36), max(1, n_obs))
        for i, bx in enumerate(xs):
            side = 1.0 if i % 2 == 0 else -1.0
            by = side * float(rng.uniform(2.5, 5.5))
            sx = float(rng.uniform(2.2, 3.8))
            sy = float(rng.uniform(2.2, 3.8))
            sz = float(rng.uniform(h_min, h_max))
            theta = float(rng.uniform(-0.35, 0.35))
            if _clears_points_2d(protected_pts, float(bx), by, sx, sy, theta, min_clearance=2.6):
                bz = _sample_course_terrain(terrain, float(bx), by)
                buildings.append(
                    BuildingSpec(
                        id=f"slalom_{i}",
                        position=[round(float(bx), 2), round(by, 2), round(bz, 2)],
                        size=[round(sx, 2), round(sy, 2), round(sz, 2)],
                        rotation_y=round(theta, 4),
                        color=palette[i % len(palette)],
                        kind="pillar",
                    )
                )
    elif course == "corridor":
        span = min(half - 10.0, area * 0.36)
        n_walls = max(2, n_obs)
        for i in range(n_walls):
            frac = (i // 2) / max(1, (n_walls - 1) // 2)
            bx = -0.8 * span + frac * (1.6 * span)
            side = 1.0 if i % 2 == 0 else -1.0
            by = side * float(rng.uniform(6.5, 11.5))
            sx = float(rng.uniform(5.0, 9.5))
            sy = float(rng.uniform(3.0, 5.5))
            sz = float(rng.uniform(h_min, h_max))
            theta = float(rng.uniform(-0.15, 0.15))
            if _clears_points_2d(protected_pts, float(bx), by, sx, sy, theta, min_clearance=2.8):
                bz = _sample_course_terrain(terrain, float(bx), by)
                buildings.append(
                    BuildingSpec(
                        id=f"corridor_{i}",
                        position=[round(float(bx), 2), round(by, 2), round(bz, 2)],
                        size=[round(sx, 2), round(sy, 2), round(sz, 2)],
                        rotation_y=round(theta, 4),
                        color=palette[i % len(palette)],
                        kind="wall",
                    )
                )
    elif course == "urban_canyon":
        span = min(half - 12.0, area * 0.36)
        canyon_h_min = max(h_min, 12.0)
        canyon_h_max = max(canyon_h_min + 4.0, h_max, 28.0)
        placed = 0
        for i in range(max(1, n_obs * 3)):
            if placed >= n_obs:
                break
            bx = float(rng.uniform(-span, span))
            by = float(rng.choice([-1.0, 1.0]) * rng.uniform(9.5, min(half - 8.0, 32.0)))
            sx = float(rng.uniform(7.0, 14.0))
            sy = float(rng.uniform(7.0, 14.0))
            sz = float(rng.uniform(canyon_h_min, canyon_h_max))
            theta = float(rng.choice([0.0, 0.25, -0.25, math.pi * 0.5]))
            if _clears_points_2d(protected_pts, bx, by, sx, sy, theta, min_clearance=3.2):
                bz = _sample_course_terrain(terrain, bx, by)
                buildings.append(
                    BuildingSpec(
                        id=f"canyon_{placed}",
                        position=[round(bx, 2), round(by, 2), round(bz, 2)],
                        size=[round(sx, 2), round(sy, 2), round(sz, 2)],
                        rotation_y=round(theta, 4),
                        color=palette[placed % len(palette)],
                        kind="skyscraper",
                    )
                )
                placed += 1
    else:
        lim = max(12.0, half - 10.0)
        placed = 0
        for _ in range(max(1, n_obs * 8)):
            if placed >= n_obs:
                break
            bx = float(rng.uniform(-lim * 0.85, lim * 0.85))
            by = float(rng.uniform(-lim * 0.85, lim * 0.85))
            sx = float(rng.uniform(2.2, 5.2))
            sy = float(rng.uniform(2.2, 5.2))
            sz = float(rng.uniform(h_min, h_max))
            theta = float(rng.uniform(-math.pi, math.pi))
            if _clears_points_2d(protected_pts, bx, by, sx, sy, theta, min_clearance=3.0):
                bz = _sample_course_terrain(terrain, bx, by)
                buildings.append(
                    BuildingSpec(
                        id=f"pillar_{placed}",
                        position=[round(bx, 2), round(by, 2), round(bz, 2)],
                        size=[round(sx, 2), round(sy, 2), round(sz, 2)],
                        rotation_y=round(theta, 4),
                        color=palette[placed % len(palette)],
                        kind="pillar",
                    )
                )
                placed += 1

    trees: List[TreeSpec] = list(env.trees) if (course == "custom" and req.preset_id is not None) else []
    if req.include_trees:
        n_trees = max(4, n_obs // 2)
        lim = max(12.0, half - 8.0)
        t_placed = 0
        for _ in range(n_trees * 6):
            if t_placed >= n_trees:
                break
            tx = float(rng.uniform(-lim * 0.85, lim * 0.85))
            ty = float(rng.uniform(-lim * 0.85, lim * 0.85))
            tr_rad = float(rng.uniform(1.6, 3.0))
            if all(math.hypot(tx - pt[0], ty - pt[1]) >= tr_rad + 3.0 for pt in protected_pts):
                tz = _sample_course_terrain(terrain, tx, ty)
                kind = "pine" if t_placed % 2 == 0 else "oak"
                trees.append(
                    TreeSpec(
                        id=f"course_tree_{t_placed}",
                        position=[round(tx, 2), round(ty, 2), round(tz, 2)],
                        height_m=round(float(rng.uniform(6.0, 14.0)), 2),
                        radius_m=round(tr_rad, 2),
                        trunk_radius_m=0.35,
                        kind=kind,
                    )
                )
                t_placed += 1

    env = env.model_copy(
        update={
            "id": f"course_{course}_{req.seed}",
            "name": f"Procedural {course.replace('_', ' ').title()}",
            "source": "preset",
            "description": f"Procedural {course} course ({len(buildings)} obstacles, seed={req.seed}).",
            "bounds_m": [area, area, max(60.0, h_max + 25.0)],
            "buildings": buildings,
            "trees": trees,
            "spawn_position": [round(float(v), 3) for v in spawn],
            "waypoints": waypoints if req.add_waypoints else env.waypoints,
        }
    )
    return env


@app.post("/api/environments/build-course")
async def build_environment_course(req: CourseBuildRequest) -> Dict[str, Any]:
    current_env: EnvironmentSpec = app.state.active_env
    env = _build_procedural_course(req, current_env)
    app.state.active_env = env
    app.state.physics_engine.set_environment(env)
    _sync_rl_env(app.state.rl_manager, env, app.state.physics_engine)
    return env.model_dump()


@app.post("/api/environments/incidents/trigger")
async def trigger_incident_route(req: TriggerIncidentRequest) -> Dict[str, Any]:
    mgr = app.state.rl_manager
    evt = None
    if mgr is not None and hasattr(mgr, "trigger_incident"):
        try:
            evt = mgr.trigger_incident(incident_id=req.incident_id, incident_type=req.incident_type)
        except Exception:
            evt = None
    if evt is None:
        evt = app.state.physics_engine.trigger_incident(
            incident_id=req.incident_id,
            incident_type=req.incident_type,
        )
    return {"triggered": bool(evt), "event": evt}


# --- WebSocket /ws/sim ---

@app.websocket("/ws/sim")
async def ws_sim(websocket: WebSocket) -> None:
    await hub.connect(websocket)
    # Send an immediate snapshot so the 3D scene populates without waiting
    try:
        eng: PhysicsEngine = app.state.physics_engine
        await websocket.send_text(json.dumps(eng.get_frame(mode="preview", control_source="idle")))
    except Exception:
        pass

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            mtype = msg.get("type")
            mgr = app.state.rl_manager

            if mtype == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))
            elif mtype == "manual_control":
                active = bool(msg.get("active", False))
                sticky = bool(msg.get("sticky", False))
                throttle = float(msg.get("throttle", 0.0))
                pitch = float(msg.get("pitch", 0.0))
                roll = float(msg.get("roll", 0.0))
                yaw = float(msg.get("yaw", 0.0))
                hub.manual_state.update(
                    {
                        "active": active,
                        "sticky": sticky,
                        "throttle": throttle,
                        "pitch": pitch,
                        "roll": roll,
                        "yaw": yaw,
                    }
                )
                if mgr is not None and hasattr(mgr, "set_manual_control"):
                    try:
                        mgr.set_manual_control(
                            active=active,
                            throttle=throttle,
                            pitch=pitch,
                            roll=roll,
                            yaw=yaw,
                            sticky=sticky,
                        )
                    except TypeError:
                        mgr.set_manual_control(active, throttle, pitch, roll, yaw)
            elif mtype == "trigger_incident":
                inc_id = msg.get("incident_id")
                inc_type = msg.get("incident_type")
                if mgr is not None and hasattr(mgr, "trigger_incident"):
                    mgr.trigger_incident(incident_id=inc_id, incident_type=inc_type)
                else:
                    app.state.physics_engine.trigger_incident(incident_id=inc_id, incident_type=inc_type)
            elif mtype == "reset_episode":
                if mgr is not None and hasattr(mgr, "reset_episode"):
                    mgr.reset_episode()
                else:
                    app.state.physics_engine.reset()
    except WebSocketDisconnect:
        await hub.disconnect(websocket)
    except Exception:
        await hub.disconnect(websocket)


# --- Mount AI & RL routers cleanly (no double prefix!) ---

try:
    from backend.ai.router import ai_router

    app.include_router(ai_router)
    logger.info("Mounted ai_router (/api/ai/*)")
except Exception as exc:
    logger.warning("ai_router not mounted yet: %s", exc)

try:
    from backend.rl.router import rl_router

    app.include_router(rl_router)
    logger.info("Mounted rl_router (/api/rl/*, /api/models/*, /api/ssh/*, /api/dataset/*)")
except Exception as exc:
    logger.warning("rl_router not mounted yet: %s", exc)

try:
    from backend.gis.realworld.router import realworld_router

    app.include_router(realworld_router)
    logger.info("Mounted realworld_router (/api/geo/*, /api/environments/realworld/*)")
except Exception as exc:
    logger.warning("realworld_router not mounted yet: %s", exc)
