"""DroneLab FastAPI backend entrypoint (port 8420)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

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
    get_env_key_status,
    get_workspace_paths,
)
from backend.gis import (
    fetch_real_world_environment,
    get_default_environment,
    get_preset_by_id,
    list_presets,
)
from backend.physics.control_mixer import compute_derived_metrics
from backend.physics.engine import PhysicsEngine
from backend.schemas.models import EnvironmentSpec, RobotSpec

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
        while not stop_event.is_set():
            await asyncio.sleep(1.0 / 30.0)
            if not hub.clients:
                last_t = time.perf_counter()
                continue
            mgr = app.state.rl_manager
            # Skip stepping here when RL manager is actively running training/preview loop
            if mgr is not None and hasattr(mgr, "get_status"):
                try:
                    st = mgr.get_status()
                    if isinstance(st, dict) and st.get("mode") in ("training", "preview"):
                        continue
                except Exception:
                    pass
            now = time.perf_counter()
            dt = max(0.01, min(0.06, now - last_t))
            last_t = now
            fps = 1.0 / max(0.001, dt)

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
            eng.step([0.0] * eng.action_dim, dt=dt, manual_override=manual_arg)
            if eng.crashed:
                eng.reset()
            step_counter += 1
            frame = eng.get_frame(
                mode="preview",
                control_source="human_override" if manual_active else "idle",
                step=step_counter,
                fps=fps,
            )
            await hub.broadcast_json(frame)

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


app = FastAPI(title="DroneLab Simulator API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Health & static assets ---

@app.get("/api/health")
async def health() -> Dict[str, Any]:
    robot: RobotSpec = app.state.active_robot
    env: EnvironmentSpec = app.state.active_env
    workspace = get_workspace_paths()
    return {
        "status": "ok",
        "service": "dronelab-backend",
        "version": "1.0.0",
        "dronelab_home": workspace["home"],
        "models_dir": workspace["models"],
        "datasets_dir": workspace["datasets"],
        "device": "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"),
        "torch_version": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "workspace": workspace,
        "env_keys": get_env_key_status(),  # masked/boolean ONLY — never raw secrets!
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
    else:
        env = EnvironmentSpec(**payload)
    app.state.active_env = env
    app.state.physics_engine.set_environment(env)
    _sync_rl_env(app.state.rl_manager, env, app.state.physics_engine)
    return env.model_dump()


@app.post("/api/environments/fetch-geo")
async def fetch_geo_environment(req: FetchGeoRequest) -> Dict[str, Any]:
    if req.north <= req.south or req.east <= req.west:
        raise HTTPException(status_code=400, detail="Invalid bounding box (north > south and east > west required).")
    env = await fetch_real_world_environment(
        south=req.south,
        west=req.west,
        north=req.north,
        east=req.east,
        location_name=req.location_name,
        zoom=req.zoom,
    )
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
