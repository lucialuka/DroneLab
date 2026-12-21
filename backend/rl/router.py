"""FastAPI router for RL training, local/HF models, remote SSH compute, and dataset exports.

Mounted at root (NO prefix!) so all routes match locked contract:
- /api/rl/*
- /api/models/*
- /api/ssh/*
- /api/dataset/*
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict

from backend.rl.model_manager import get_model_manager
from backend.rl.ssh_runner import get_ssh_runner
from backend.rl.trainer import get_rl_manager
from backend.schemas.models import ExportConfig, RLConfig, SSHConfig

rl_router = APIRouter(tags=["rl"])


class ConnectFolderPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    path: Optional[str] = None
    folder_path: Optional[str] = None


class HFDownloadPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    repo_id: str


class ExportEdgePayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    precision: str = "fp32"


class SSHSyncRunPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ssh: SSHConfig
    rl_config: Optional[RLConfig] = None


# --- RL Control ---

@rl_router.get("/api/rl/config")
async def get_rl_config() -> Dict[str, Any]:
    return get_rl_manager().config.model_dump()


@rl_router.put("/api/rl/config")
async def update_rl_config(cfg: RLConfig) -> Dict[str, Any]:
    return get_rl_manager().update_config(cfg).model_dump()


@rl_router.post("/api/rl/start")
async def start_rl(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return get_rl_manager().start(override_cfg=payload or None)


@rl_router.post("/api/rl/pause")
async def pause_rl() -> Dict[str, Any]:
    return get_rl_manager().pause()


@rl_router.post("/api/rl/resume")
async def resume_rl() -> Dict[str, Any]:
    return get_rl_manager().resume()


@rl_router.post("/api/rl/stop")
async def stop_rl() -> Dict[str, Any]:
    return get_rl_manager().stop()


@rl_router.post("/api/rl/sim/preview")
async def preview_sim() -> Dict[str, Any]:
    return get_rl_manager().start_preview()


@rl_router.get("/api/rl/status")
async def get_rl_status() -> Dict[str, Any]:
    return get_rl_manager().get_status()


# --- Local & Hugging Face Models ---

@rl_router.get("/api/models/local")
async def list_local_models() -> Dict[str, Any]:
    return get_model_manager().list_local_models()


@rl_router.post("/api/models/connect-folder")
async def connect_model_folder(payload: ConnectFolderPayload) -> Dict[str, Any]:
    target = payload.path or payload.folder_path or ""
    if not target.strip():
        raise HTTPException(status_code=400, detail="Folder path is required.")
    res = get_model_manager().connect_folder(target.strip())
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error", "Invalid folder"))
    return res


@rl_router.get("/api/models/hf/search")
async def search_hf_models(q: str = Query(default="robotics"), limit: int = Query(default=12)) -> Dict[str, Any]:
    try:
        items = get_model_manager().search_hf(q, limit=limit)
        return {"models": items, "items": items, "results": items, "count": len(items)}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Hugging Face Hub search failed: {str(exc)[:220]}")


@rl_router.post("/api/models/hf/download")
async def download_hf_model(payload: HFDownloadPayload) -> Dict[str, Any]:
    res = get_model_manager().start_hf_download(payload.repo_id)
    if "error" in res and not res.get("job_id"):
        raise HTTPException(status_code=400, detail=res["error"])
    return res


@rl_router.get("/api/models/hf/download/{job_id}")
async def get_hf_download_status(job_id: str) -> Dict[str, Any]:
    job = get_model_manager().get_job_status(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown download job_id: {job_id}")
    return job


@rl_router.post("/api/models/export-edge")
async def export_edge_policy(payload: ExportEdgePayload) -> Dict[str, Any]:
    prec = payload.precision.lower() if payload.precision.lower() in ("fp32", "fp16", "int8") else "fp32"
    try:
        return get_rl_manager().export_edge(precision=prec)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Edge model export failed: {str(exc)[:220]}")


@rl_router.get("/api/models/download/{filename}")
async def download_model_file(filename: str) -> FileResponse:
    try:
        path = get_model_manager().resolve_download_file(filename)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Model not found: {filename}")
    return FileResponse(
        path,
        filename=path.name,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{path.name}"'},
    )


# --- Remote SSH Compute ---

@rl_router.post("/api/ssh/test")
async def ssh_test(cfg: SSHConfig) -> Dict[str, Any]:
    return get_ssh_runner().test_connection(cfg)


@rl_router.post("/api/ssh/sync-and-run")
async def ssh_sync_and_run(payload: SSHSyncRunPayload) -> Dict[str, Any]:
    return get_ssh_runner().sync_and_run(payload.ssh, payload.rl_config)


@rl_router.get("/api/ssh/status")
async def ssh_status() -> Dict[str, Any]:
    return get_ssh_runner().get_status()


@rl_router.post("/api/ssh/stop")
async def ssh_stop() -> Dict[str, Any]:
    return get_ssh_runner().stop_remote()


@rl_router.post("/api/ssh/pull")
async def ssh_pull() -> Dict[str, Any]:
    return get_ssh_runner().pull_artifacts()


# --- Live Dataset Explorer & 5-Format Export ---

@rl_router.get("/api/dataset/summary")
async def get_dataset_summary() -> Dict[str, Any]:
    return get_rl_manager().dataset.summary()


@rl_router.get("/api/dataset/episodes")
async def get_dataset_episodes() -> Dict[str, Any]:
    eps = get_rl_manager().dataset.list_episodes()
    return {"episodes": eps, "count": len(eps)}


@rl_router.get("/api/dataset/transitions")
async def get_dataset_transitions(
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    source: str = Query(default="all"),
    episode: Optional[int] = Query(default=None),
) -> Dict[str, Any]:
    return get_rl_manager().dataset.query_transitions(limit=limit, offset=offset, source=source, episode=episode)


@rl_router.post("/api/dataset/export")
async def export_dataset(cfg: ExportConfig) -> Dict[str, Any]:
    try:
        return get_rl_manager().dataset.export(cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Dataset export failed: {str(exc)[:220]}")


@rl_router.get("/api/dataset/download/{filename}")
async def download_dataset_file(filename: str) -> FileResponse:
    try:
        path = get_rl_manager().dataset.resolve_export_file(filename)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Dataset file not found: {filename}")
    return FileResponse(
        path,
        filename=path.name,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{path.name}"'},
    )


@rl_router.delete("/api/dataset/clear")
async def clear_dataset() -> Dict[str, Any]:
    return get_rl_manager().dataset.clear()
