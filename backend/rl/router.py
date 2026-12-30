"""FastAPI router for RL training, local/HF models, remote SSH compute, and dataset exports.

Mounted at root (NO prefix!) so all routes match locked contract:
- /api/rl/*
- /api/models/*
- /api/ssh/*
- /api/dataset/*
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, get_args

import numpy as np
import torch
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, ValidationError

from backend.catalog import get_default_robot, get_robot_by_id
from backend.config import MODELS_DIR, RUNS_DIR, is_public_mode
from backend.gis import get_default_environment, get_preset_by_id
from backend.local_security import DESKTOP_UPDATE_PATH, TOKEN_HEADER
from backend.rl.collector import HeadlessDataCollector
from backend.rl.compute_budget import (
    UnrealisticHardwareConfigError,
    derive_onboard_compute_budget,
    extract_thermal_throttle_multiplier,
    validate_hardware_model_realism,
)
from backend.rl.readiness import TrainingReadinessError, validate_training_readiness
from backend.rl.deployment import policy_target, target_issue
from backend.rl.eval_suite import run_multi_model_eval_suite
from backend.rl.hardware_selector import (
    probe_hardware_capabilities,
    resolve_model_selection,
)
from backend.rl.headless_trainer import (
    HeadlessRLTrainer,
    evaluate_policy,
    normalize_obs_with_stats,
)
from backend.rl.local_llm_experiment import (
    DEFAULT_LORA_ADAPTER_DIR,
    run_local_1b_experiment,
)
from backend.rl.model_manager import get_model_manager
from backend.rl.model_registry import (
    MAX_MODEL_PARAMS,
    get_model_entry,
    list_model_catalog,
    validate_hf_repo_param_cap,
)
from backend.rl.policies import load_edge_policy
from backend.rl.ssh_runner import get_ssh_runner
from backend.rl.trainer import get_rl_manager
from backend.rl.vec_env import VectorizedDroneEnv
from backend.schemas.models import (
    ControlNudgeRequest,
    EdgeHardwareTarget,
    EnvironmentSpec,
    ExportConfig,
    HeadlessTrainRequest,
    JobStatusResponse,
    LoadPolicyRequest,
    Local1BExperimentRequest,
    ModelSelectRequest,
    MultiModelEvalRequest,
    NewSimulationRequest,
    ParallelCollectRequest,
    PolicyEvalRequest,
    PolicyType,
    RLConfig,
    RobotSpec,
    SSHConfig,
    SysIDFitRequest,
    UserDatasetConfigRequest,
)

rl_router = APIRouter(tags=["rl"])
logger = logging.getLogger(__name__)

_JOBS_LOCK = threading.RLock()
_JOBS: Dict[str, Dict[str, Any]] = {}
_JOB_STOP_EVENTS: Dict[str, threading.Event] = {}


def _cancel_all_active_jobs() -> List[str]:
    """Signal all running/queued background RL jobs to stop immediately."""
    cancelled: List[str] = []
    with _JOBS_LOCK:
        for jid, ev in list(_JOB_STOP_EVENTS.items()):
            ev.set()
            job = _JOBS.get(jid)
            if job is not None and job.get("status") in ("queued", "running"):
                job["status"] = "failed"
                job["message"] = "Stopped immediately by user."
                job["error"] = "cancelled"
                cancelled.append(jid)
    return cancelled


def _create_job(kind: str, message: str = "Queued") -> str:
    job_id = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "kind": kind,
            "status": "queued",
            "progress_pct": 0.0,
            "message": message,
            "result": None,
            "error": None,
        }
    return job_id


def _update_job(
    job_id: str,
    *,
    status: Optional[str] = None,
    progress_pct: Optional[float] = None,
    message: Optional[str] = None,
    result: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return
        if status is not None:
            job["status"] = status
        if progress_pct is not None:
            job["progress_pct"] = float(progress_pct)
        if message is not None:
            job["message"] = message
        if result is not None:
            job["result"] = result
        if error is not None:
            job["error"] = error


def _launch_job(
    kind: str,
    initial_message: str,
    worker_fn: Callable[[Callable[[float, str], None]], Dict[str, Any]],
    *,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, str]:
    job_id = _create_job(kind, initial_message)
    ev = stop_event or threading.Event()
    with _JOBS_LOCK:
        _JOB_STOP_EVENTS[job_id] = ev

    def _progress(pct: float, msg: str) -> None:
        if ev.is_set():
            return
        _update_job(job_id, status="running", progress_pct=pct, message=msg)

    def _runner() -> None:
        try:
            if ev.is_set():
                return
            _update_job(job_id, status="running", progress_pct=2.0, message=initial_message)
            res = worker_fn(_progress)
            if ev.is_set() or (isinstance(res, dict) and res.get("cancelled")):
                _update_job(job_id, status="failed", message=f"{kind} stopped by user", result=res, error="cancelled")
            else:
                _update_job(
                    job_id,
                    status="completed",
                    progress_pct=100.0,
                    message=f"{kind} completed",
                    result=res,
                )
        except Exception as exc:
            _update_job(
                job_id,
                status="failed",
                message=f"{kind} failed: {str(exc)[:220]}",
                error=str(exc)[:500],
            )
        finally:
            with _JOBS_LOCK:
                _JOB_STOP_EVENTS.pop(job_id, None)

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    return {"job_id": job_id, "status": "queued"}


def _active_robot_and_env():
    mgr = get_rl_manager()
    if mgr.engine is not None:
        return mgr.engine.robot.model_copy(deep=True), mgr.engine.env.model_copy(deep=True)
    return get_default_robot(), get_default_environment()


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


class ValidateConfigPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model_id: Optional[str] = None
    rl_config: Optional[RLConfig] = None
    edge_target: Optional[EdgeHardwareTarget] = None
    control_hz: Optional[int] = None
    thermal_throttle_multiplier: Optional[float] = None
    tdp_w: Optional[float] = None


_VALID_POLICY_TYPES = frozenset(get_args(PolicyType))


class ReadinessCheckPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    rl_config: Optional[Dict[str, Any]] = None
    robot: Optional[Dict[str, Any]] = None
    env: Optional[Dict[str, Any]] = None
    robot_id: Optional[str] = None
    env_id: Optional[str] = None
    model_id: Optional[str] = None
    selected_model_id: Optional[str] = None
    execution_mode: Optional[str] = None


# --- RL Control ---

@rl_router.get("/api/rl/models")
async def list_rl_models(
    family: Optional[str] = Query(default=None),
    include_compatibility: bool = Query(default=True),
) -> Dict[str, Any]:
    """Req #2: Return all RL models ranked strictly largest-to-smallest with 1-line descriptions."""
    mgr = get_rl_manager()
    robot, _ = _active_robot_and_env()
    entries = list_model_catalog(family=family if family in ("hf_llm", "neural_policy", "decision_model") else None)
    models_out: List[Dict[str, Any]] = []
    for entry in entries:
        item = entry.to_dict()
        if include_compatibility:
            check = validate_hardware_model_realism(
                robot=robot,
                rl_config=mgr.config,
                model_id=entry.model_id,
                include_suggestions=False,
            )
            item["compatible"] = bool(check.fit_level != "not_fit")
            item["fit_level"] = check.fit_level
            item["fit_label"] = check.fit_label
            item["fit_ratios"] = dict(check.fit_ratios)
            item["warnings"] = list(check.warnings)
            item["compatibility_reason"] = check.reason
            item["bottleneck"] = check.bottleneck
            if check.budget is not None:
                item["est_latency_ms"] = check.budget.simulated_inference_latency_ms
                item["est_memory_mb"] = check.budget.model_memory_mb
                item["max_control_hz"] = check.budget.max_control_hz
        models_out.append(item)
    return {
        "models": models_out,
        "count": len(models_out),
        "sort_order": "param_count_desc",
        "max_param_cap": MAX_MODEL_PARAMS,
        "device_name": robot.edge_target.device_name,
    }


@rl_router.post("/api/rl/validate-config")
async def validate_rl_config(payload: Optional[ValidateConfigPayload] = None) -> Any:
    """Req #8: Validate hardware/model realism and reject unrealistic settings with HTTP 422."""
    mgr = get_rl_manager()
    robot, _ = _active_robot_and_env()
    req = payload or ValidateConfigPayload()
    cfg = req.rl_config or mgr.config
    throttle = (
        float(req.thermal_throttle_multiplier)
        if req.thermal_throttle_multiplier is not None
        else extract_thermal_throttle_multiplier(mgr.engine)
    )
    res = validate_hardware_model_realism(
        robot=robot,
        rl_config=cfg,
        model_id=req.model_id,
        edge_target_override=req.edge_target,
        control_hz=req.control_hz,
        thermal_throttle_multiplier=throttle,
        tdp_override_w=req.tdp_w,
        execution_mode="remote_ssh" if mgr.is_remote_ssh_active() else "local",
    )
    body = res.to_dict()
    deployment_robot = robot.model_copy(update={"edge_target": req.edge_target}) if req.edge_target else robot
    body["deployment_target"] = {**policy_target(deployment_robot), "blocking_issue": target_issue(deployment_robot)}
    if res.fit_level == "not_fit":
        return JSONResponse(status_code=422, content=body)
    return body


@rl_router.post("/api/rl/readiness")
async def check_rl_readiness(payload: Optional[ReadinessCheckPayload] = None) -> Dict[str, Any]:
    """Fix #1: Run pre-flight training readiness checks across robot, env, model, and parameters."""
    mgr = get_rl_manager()
    active_robot, active_env = _active_robot_and_env()
    req = payload or ReadinessCheckPayload()

    if req.robot is not None:
        try:
            robot = RobotSpec.model_validate(req.robot)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid robot override: {exc.errors()[0]['msg']}") from exc
    elif req.robot_id:
        found_robot = get_robot_by_id(req.robot_id)
        if found_robot is None:
            raise HTTPException(status_code=404, detail=f"Unknown robot_id: {req.robot_id}")
        robot = found_robot
    else:
        robot = active_robot

    env_overridden = False
    if req.env is not None:
        try:
            env = EnvironmentSpec.model_validate(req.env)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid env override: {exc.errors()[0]['msg']}") from exc
        env_overridden = True
    elif req.env_id:
        found_env = get_preset_by_id(req.env_id)
        if found_env is None:
            raise HTTPException(status_code=404, detail=f"Unknown env_id: {req.env_id}")
        env = found_env
        env_overridden = True
    else:
        env = active_env

    merged_cfg = mgr.config.model_dump()
    raw_rl = req.rl_config or {}
    if raw_rl:
        merged_cfg.update(raw_rl)
        raw_pt = raw_rl.get("policy_type")
        if isinstance(raw_pt, str) and raw_pt.strip() and raw_pt not in _VALID_POLICY_TYPES:
            merged_cfg["policy_type"] = "hf_backbone_adapter"
            if not raw_rl.get("selected_model_id"):
                merged_cfg["selected_model_id"] = raw_pt.strip()
            merged_cfg["model_selection_mode"] = "explicit"

    override_model_id = (req.selected_model_id or req.model_id or "").strip()
    if override_model_id:
        merged_cfg["selected_model_id"] = override_model_id
        merged_cfg["model_selection_mode"] = "explicit"

    if raw_rl or override_model_id:
        try:
            cfg = RLConfig.model_validate(merged_cfg)
        except ValidationError as exc:
            first = exc.errors()[0]
            loc = ".".join(str(p) for p in first["loc"])
            raise HTTPException(status_code=422, detail=f"Invalid rl_config ({loc}): {first['msg']}") from exc
    else:
        cfg = mgr.config

    ssh_connected = mgr.is_remote_ssh_active()
    exec_mode = req.execution_mode or ("remote_ssh" if ssh_connected else "local")
    rw_scene = getattr(mgr.engine, "_rw_scene", None)
    if env_overridden and env.real_world_scene_id != getattr(active_env, "real_world_scene_id", None):
        rw_scene = None
    res = validate_training_readiness(
        robot=robot,
        env=env,
        rl_config=cfg,
        ssh_connected=ssh_connected,
        ssh_config=get_ssh_runner().get_active_config(),
        real_world_scene=rw_scene,
        execution_mode=exec_mode,
    )
    return res.to_dict()


@rl_router.get("/api/rl/compute-budget")
async def get_rl_compute_budget() -> Dict[str, Any]:
    """Req #8: Return active per-task onboard NPU/GPU compute budget & live enforcement telemetry."""
    mgr = get_rl_manager()
    robot, _ = _active_robot_and_env()
    enforcer = mgr.compute_budget_enforcer or mgr.refresh_compute_budget(apply_quotas=False)
    if enforcer is not None:
        budget_dict = enforcer.budget.to_dict()
        telemetry = enforcer.to_telemetry_dict()
    else:
        model_id = mgr.config.selected_model_id or mgr.config.policy_type
        budget_obj = derive_onboard_compute_budget(
            robot=robot,
            model_id=model_id,
            control_hz=int(mgr.config.target_sim_hz),
            parallel_tasks=int(mgr.config.num_envs),
            execution_mode="remote_ssh" if mgr.is_remote_ssh_active() else "local",
        )
        budget_dict = budget_obj.to_dict()
        telemetry = budget_dict
    return {
        "ok": True,
        "execution_mode": "remote_ssh" if mgr.is_remote_ssh_active() else "local",
        "local_compute_pct": 0.0 if mgr.is_remote_ssh_active() else 100.0,
        "budget": budget_dict,
        "telemetry": telemetry,
    }


@rl_router.get("/api/rl/config")
async def get_rl_config() -> Dict[str, Any]:
    return get_rl_manager().config.model_dump()


@rl_router.put("/api/rl/config")
async def update_rl_config(cfg: RLConfig) -> Any:
    # Req #10: never block saving RL config on hardware fit warnings
    return get_rl_manager().update_config(cfg).model_dump()


@rl_router.post("/api/rl/start")
async def start_rl(payload: Optional[Dict[str, Any]] = None) -> Any:
    mgr = get_rl_manager()
    mgr.register_cancel_jobs_callback(_cancel_all_active_jobs)
    try:
        return mgr.start(override_cfg=payload or None)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@rl_router.post("/api/rl/pause")
async def pause_rl() -> Dict[str, Any]:
    return get_rl_manager().pause()


@rl_router.post("/api/rl/resume")
async def resume_rl() -> Dict[str, Any]:
    return get_rl_manager().resume()


@rl_router.post("/api/rl/stop")
async def stop_rl() -> Dict[str, Any]:
    mgr = get_rl_manager()
    mgr.register_cancel_jobs_callback(_cancel_all_active_jobs)
    return mgr.stop(reset_simulation=True)


@rl_router.post("/api/rl/sim/preview")
async def preview_sim() -> Dict[str, Any]:
    return get_rl_manager().start_preview()


@rl_router.get("/api/rl/status")
async def get_rl_status() -> Dict[str, Any]:
    return get_rl_manager().get_status()


@rl_router.api_route(DESKTOP_UPDATE_PATH, methods=["POST", "DELETE"], include_in_schema=False)
async def prepare_desktop_update(request: Request) -> Dict[str, Any]:
    token = os.getenv("DRONELAB_APP_TOKEN")
    supplied = request.headers.get(TOKEN_HEADER.decode(), "")
    if is_public_mode() or not token or not hmac.compare_digest(supplied.encode(), token.encode()):
        raise HTTPException(status_code=404, detail="Desktop update unavailable")
    state = request.app.state
    if request.method == "DELETE":
        if getattr(state, "desktop_update_prepared", False):
            get_rl_manager().resume_after_desktop_update(state.desktop_update_previous_mode)
            state.desktop_update_prepared = False
            state.desktop_update_preparing = False
        return {"ready": False}
    if getattr(state, "desktop_update_prepared", False):
        return {"ready": True}
    if getattr(state, "desktop_update_preparing", False):
        return {"ready": False}

    manager = get_rl_manager()
    with _JOBS_LOCK:
        jobs_active = bool(_JOB_STOP_EVENTS)
    if jobs_active or manager.is_remote_ssh_active() or getattr(state, "desktop_active_mutations", 0):
        return {"ready": False}

    state.desktop_update_preparing = True
    try:
        state.desktop_update_previous_mode = await manager.prepare_desktop_update()
        state.desktop_update_prepared = True
        return {"ready": True}
    except Exception:
        logger.exception("Could not save training progress for a desktop update")
        raise HTTPException(status_code=500, detail="Could not save training progress. See the engine log for details.")
    finally:
        if not getattr(state, "desktop_update_prepared", False):
            state.desktop_update_preparing = False


@rl_router.get("/api/rl/jobs/{job_id}", response_model=JobStatusResponse)
async def get_rl_job_status(job_id: str) -> JobStatusResponse:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Unknown job_id: {job_id}")
        return JobStatusResponse(**job)


@rl_router.post("/api/rl/collect-parallel", status_code=202)
async def collect_parallel_rl(req: ParallelCollectRequest) -> Dict[str, str]:
    robot, env = _active_robot_and_env()
    engine = get_rl_manager().engine
    issue = engine.training_issue(req.task) if engine is not None else None
    if issue:
        raise HTTPException(status_code=422, detail=issue)

    def _work(progress_cb: Callable[[float, str], None]) -> Dict[str, Any]:
        mgr = get_rl_manager()
        progress_cb(10.0, f"Spawning {req.num_envs} headless environment(s)...")

        policy_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None
        if req.policy_path:
            loaded_pol, obs_rms, _ = load_edge_policy(req.policy_path)
            loaded_pol = loaded_pol.to("cpu").eval()

            def _pol_fn(obs_batch: np.ndarray) -> np.ndarray:
                norm_o = normalize_obs_with_stats(obs_batch, obs_rms)
                with torch.no_grad():
                    t = torch.as_tensor(norm_o, dtype=torch.float32, device="cpu")
                    a, _, _ = loaded_pol.act(t, deterministic=False)
                    return a.detach().cpu().numpy().astype(np.float32)

            policy_fn = _pol_fn
        elif mgr.policy is not None:
            pol_ref = mgr.policy
            rms_ref = mgr._obs_rms
            dev = next(pol_ref.parameters()).device if any(True for _ in pol_ref.parameters()) else torch.device("cpu")

            def _mgr_fn(obs_batch: np.ndarray) -> np.ndarray:
                if obs_batch.shape[1] != pol_ref.obs_dim:
                    return np.zeros((obs_batch.shape[0], pol_ref.action_dim), dtype=np.float32)
                norm_o = normalize_obs_with_stats(obs_batch, rms_ref)
                with torch.no_grad():
                    t = torch.as_tensor(norm_o, dtype=torch.float32, device=dev)
                    a, _, _ = pol_ref.act(t, deterministic=False)
                    return a.detach().cpu().numpy().astype(np.float32)

            policy_fn = _mgr_fn

        with VectorizedDroneEnv(
            robot=robot,
            env=env,
            num_envs=max(1, int(req.num_envs)),
            max_episode_steps=max(32, int(mgr.config.max_episode_steps)),
            task=req.task,
            domain_rand=req.domain_randomization,
            base_seed=int(req.seed),
            backend="auto",
            render_vision=False,
        ) as vec_env:
            progress_cb(30.0, f"Collecting {req.num_envs}x{req.steps_per_env} transitions...")
            result = HeadlessDataCollector.collect(
                vec_env=vec_env,
                policy_or_fn=policy_fn,
                num_steps_per_env=req.steps_per_env,
                dataset_pipeline=mgr.dataset,
                clear_existing=req.clear_existing,
                seed=req.seed,
                control_source="ai_policy",
            )

        if req.export_format:
            progress_cb(90.0, f"Exporting dataset as {req.export_format}...")
            result["export"] = mgr.dataset.export(ExportConfig(format=req.export_format))
        return result

    return _launch_job("collect_parallel", "Queued parallel rollout data collection", _work)


@rl_router.post("/api/rl/train-headless", status_code=202)
async def train_headless_rl(req: HeadlessTrainRequest) -> Any:
    mgr = get_rl_manager()
    robot, env = _active_robot_and_env()
    cfg = req.rl_config.model_copy(deep=True) if req.rl_config is not None else mgr.config.model_copy(deep=True)
    issue = mgr.engine.training_issue(cfg.task) if mgr.engine is not None else None
    if issue:
        raise HTTPException(status_code=422, detail=issue)
    if cfg.execution_target == "remote_ssh" and not mgr.is_remote_ssh_active():
        cfg.execution_target = "local"

    stop_ev = threading.Event()

    def _work(progress_cb: Callable[[float, str], None]) -> Dict[str, Any]:
        bc_data = list(mgr.human_bc.buf) if len(mgr.human_bc) > 0 else None
        trainer = HeadlessRLTrainer(
            robot=robot,
            env=env,
            config=cfg,
            bc_dataset=bc_data,
            user_data_manager=mgr.external_data,
        )
        return trainer.train(
            total_steps=max(32, int(req.total_steps)),
            eval_episodes=max(1, int(req.eval_episodes)),
            export_precision=req.export_precision,
            progress_cb=progress_cb,
            stop_event=stop_ev,
            enforce_realism=False,
        )

    return _launch_job("train_headless", "Queued headless parallel RL training", _work, stop_event=stop_ev)


_PATH_KEYS_TO_MASK = {
    "path",
    "report_path",
    "eval_report_path",
    "lora_adapter_dir",
    "lora_adapter_path",
    "local_path",
    "artifact_path",
    "loaded_policy_path",
    "last_checkpoint",
    "models_dir",
    "source_folder",
}


def _looks_like_local_path(model_id: str) -> bool:
    s = str(model_id or "").strip()
    if not s or get_model_entry(s) is not None:
        return False
    if s.startswith(("/", "~", "./", "../", ".\\", "..\\")):
        return True
    if len(s) >= 2 and s[1] == ":" and s[0].isalpha():
        return True
    p = Path(s).expanduser()
    if p.suffix.lower() in {".pt", ".pth", ".onnx", ".safetensors", ".bin", ".json", ".engine", ".tflite", ".hef", ".rknn"}:
        return True
    try:
        return p.exists()
    except OSError:
        return False


def _is_hf_model_locally_available(repo_id: str) -> bool:
    rid = str(repo_id or "").strip()
    if not rid or _looks_like_local_path(rid):
        return False

    # 1. Check DRONELAB_HOME/models/<org__model>
    local_dir = MODELS_DIR / rid.replace("/", "__")
    if local_dir.is_dir() and (local_dir / "config.json").exists():
        if any(local_dir.glob("*.safetensors")) or any(local_dir.glob("*.bin")):
            return True

    # 2. Check local Hugging Face Hub cache without making network requests
    try:
        from huggingface_hub import try_to_load_from_cache

        cached_cfg = try_to_load_from_cache(repo_id=rid, filename="config.json")
        if isinstance(cached_cfg, str):
            cfg_path = Path(cached_cfg)
            if cfg_path.exists():
                snap_dir = cfg_path.parent
                if any(snap_dir.glob("*.safetensors")) or any(snap_dir.glob("*.bin")):
                    return True
    except Exception:
        pass
    return False


def _mask_paths_for_public(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if k in _PATH_KEYS_TO_MASK:
                out[k] = None if not isinstance(v, str) or v else None
            elif k == "connected_folders":
                out[k] = []
            elif k == "hardware_constraints" and isinstance(v, list):
                out[k] = [
                    item
                    for item in v
                    if not (isinstance(item, str) and item.startswith("loaded_from_local_dir:"))
                ]
            else:
                out[k] = _mask_paths_for_public(v)
        return out
    if isinstance(obj, list):
        return [_mask_paths_for_public(item) for item in obj]
    return obj


def _build_control_status_payload(mgr: Any) -> Dict[str, Any]:
    snap = mgr.get_control_status_snapshot()
    public = is_public_mode()
    lora_ready = (DEFAULT_LORA_ADAPTER_DIR / "adapter_config.json").exists()
    eval_path = RUNS_DIR / "local_1b_control_eval.json"
    eval_exists = eval_path.exists()
    return {
        **snap,
        "control_prior_active": bool(snap.get("control_prior_active", getattr(mgr, "control_prior_active", False))),
        "use_control_prior": bool(snap.get("use_control_prior", getattr(mgr.config, "use_control_prior", True))),
        "control_mode": snap.get("control_mode") or (mgr.engine.robot.control_mode if mgr.engine is not None else "ctbr"),
        "lora_adapter_dir": None if public else str(DEFAULT_LORA_ADAPTER_DIR),
        "lora_adapter_ready": bool(lora_ready),
        "eval_report_exists": bool(eval_exists),
        "eval_report_path": None if public else (str(eval_path) if eval_exists else None),
    }


@rl_router.get("/api/rl/control-status")
async def get_control_status() -> Dict[str, Any]:
    return _build_control_status_payload(get_rl_manager())


@rl_router.post("/api/rl/control-nudge")
async def nudge_control_settings(req: ControlNudgeRequest) -> Dict[str, Any]:
    mgr = get_rl_manager()
    if req.reset_to_context:
        res = mgr.reset_control_to_context()
        delta = res.get("delta", {})
    else:
        res = mgr.apply_control_override_nudge(
            throttle=req.throttle,
            pitch=req.pitch,
            roll=req.roll,
            yaw=req.yaw,
            reset_to_context=False,
        )
        delta = res.get("delta", {})
    return {
        "ok": True,
        "delta": delta,
        **_build_control_status_payload(mgr),
    }


@rl_router.post("/api/rl/local-1b-experiment", status_code=202)
async def start_local_1b_experiment(req: Local1BExperimentRequest) -> Dict[str, str]:
    mgr = get_rl_manager()
    robot, _ = _active_robot_and_env()
    public = is_public_mode()
    raw_mid = (req.model_id or "").strip()

    if public and req.lora_adapter_path:
        _require_private_mode("Local LoRA adapter path loading")

    if not raw_mid or raw_mid.lower() == "auto":
        if req.selection_mode == "explicit":
            raise HTTPException(status_code=400, detail="Explicit selection_mode requires a non-empty model_id")
        sel = resolve_model_selection(
            selection_mode="auto",
            family_hint="hf_llm",
            target_sim_hz=int(mgr.config.target_sim_hz),
            robot=robot,
            force_auto=True,
        )
        resolved_model_id = sel.model_id
    else:
        if public and _looks_like_local_path(raw_mid):
            _require_private_mode("Local filesystem model loading")
        try:
            validate_hf_repo_param_cap(raw_mid, allow_network=not public)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        resolved_model_id = raw_mid

    if public and not _is_hf_model_locally_available(resolved_model_id):
        _require_private_mode("Uncached server-side Hugging Face downloads")

    ctrl_cfg = (
        mgr.adaptive_ctrl.current_config
        if getattr(mgr.config, "adaptive_control_enabled", True) and hasattr(mgr, "adaptive_ctrl")
        else None
    )

    def _work(progress_cb: Callable[[float, str], None]) -> Dict[str, Any]:
        res = run_local_1b_experiment(
            model_id=resolved_model_id,
            preset_id=req.preset_id,
            max_steps=req.max_steps,
            decision_stride=req.decision_stride,
            run_bc_distill=req.run_bc_distill,
            use_control_bridge=req.use_control_bridge,
            lora_adapter_path=req.lora_adapter_path,
            auto_load_lora=bool(req.use_control_bridge),
            seed=req.seed,
            control_config=ctrl_cfg,
            dataset_pipeline=mgr.dataset,
            progress_cb=progress_cb,
        )
        if is_public_mode():
            res = _mask_paths_for_public(res)
        return res

    return _launch_job("local_1b_experiment", f"Queued local ~1B experiment ({resolved_model_id})", _work)


@rl_router.post("/api/rl/evaluate-suite", status_code=202)
async def start_evaluate_suite(req: MultiModelEvalRequest) -> Dict[str, str]:
    mgr = get_rl_manager()
    public = is_public_mode()
    neural_and_decision = {
        "edge_mlp",
        "edge_gru",
        "lidar_cnn",
        "hf_backbone_adapter",
        "decision_transformer",
        "tcn_decision",
    }

    robot, _ = _active_robot_and_env()
    eval_model_ids = (
        [str(m).strip() for m in req.model_ids if str(m).strip()]
        if req.model_ids is not None
        else ["decision_transformer", "tcn_decision", "edge_gru", "edge_mlp"]
    )
    if req.include_hardware_default:
        try:
            hw_sel = resolve_model_selection(
                selection_mode="auto",
                target_sim_hz=int(mgr.config.target_sim_hz),
                robot=robot,
                force_auto=True,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if hw_sel.model_id not in eval_model_ids:
            eval_model_ids.append(hw_sel.model_id)

    for m in eval_model_ids:
        if not m or m.lower() in neural_and_decision:
            continue
        if public and _looks_like_local_path(m):
            _require_private_mode("Local filesystem model evaluation")
        if Path(m).suffix.lower() in (".safetensors", ".pt", ".json", ".onnx"):
            continue
        try:
            validate_hf_repo_param_cap(m, allow_network=not public)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if public and not _is_hf_model_locally_available(m):
            _require_private_mode("Uncached server-side Hugging Face downloads")

    ctrl_cfg = (
        mgr.adaptive_ctrl.current_config
        if getattr(mgr.config, "adaptive_control_enabled", True) and hasattr(mgr, "adaptive_ctrl")
        else None
    )
    task_name = str(mgr.config.task)
    reward_config = mgr.config.reward.model_copy(deep=True)

    def _work(progress_cb: Callable[[float, str], None]) -> Dict[str, Any]:
        res = run_multi_model_eval_suite(
            model_ids=eval_model_ids,
            preset_id=req.preset_id,
            task=task_name,
            max_steps=req.max_steps,
            decision_stride=req.decision_stride,
            seed=req.seed,
            control_config=ctrl_cfg,
            include_hardware_default=False,
            save_to_workspace=req.save_to_workspace,
            progress_cb=progress_cb,
            robot=robot,
            reward_config=reward_config if reward_config.case_id else None,
        )
        if is_public_mode():
            res = _mask_paths_for_public(res)
        return res

    return _launch_job("evaluate_suite", "Queued multi-model closed-loop evaluation suite", _work)


@rl_router.get("/api/rl/eval-reports")
async def get_eval_reports() -> Dict[str, Any]:
    public = is_public_mode()
    report_specs = [
        ("multi_model_eval.json", "multi_model_eval"),
        ("local_1b_control_eval.json", "local_1b_control_eval"),
    ]
    reports: List[Dict[str, Any]] = []
    parsed_by_kind: Dict[str, Optional[Dict[str, Any]]] = {
        "multi_model_eval": None,
        "local_1b_control_eval": None,
    }

    for filename, kind in report_specs:
        p = RUNS_DIR / filename
        if not p.exists() or not p.is_file():
            continue
        try:
            raw_data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        data = _mask_paths_for_public(raw_data) if public else raw_data
        parsed_by_kind[kind] = data
        summary_obj: Dict[str, Any] = {}
        if kind == "multi_model_eval" and isinstance(data, dict):
            summary_obj = {
                "preset_id": data.get("preset_id"),
                "task": data.get("task"),
                "num_models": data.get("num_models"),
                "summary": data.get("summary"),
                "created_at": data.get("created_at"),
            }
        elif kind == "local_1b_control_eval" and isinstance(data, dict):
            comp = data.get("comparison") or {}
            summary_obj = {
                "model_id": data.get("model_id"),
                "preset_id": data.get("preset_id"),
                "max_steps": data.get("max_steps"),
                "variants": list(comp.keys()) if isinstance(comp, dict) else [],
                "created_at": data.get("created_at"),
            }
        reports.append({
            "name": filename,
            "kind": kind,
            "exists": True,
            "modified_at": int(p.stat().st_mtime),
            "path": None if public else str(p.resolve()),
            "summary": summary_obj,
            "report": data,
        })

    return {
        "reports": reports,
        "count": len(reports),
        "multi_model_eval": parsed_by_kind["multi_model_eval"],
        "local_1b_control_eval": parsed_by_kind["local_1b_control_eval"],
    }


@rl_router.post("/api/rl/evaluate")
async def evaluate_rl_policy(req: PolicyEvalRequest) -> Dict[str, Any]:
    mgr = get_rl_manager()
    robot, env = _active_robot_and_env()

    artifact_path = req.artifact_path
    if artifact_path:
        try:
            policy, obs_rms, _ = load_edge_policy(artifact_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    else:
        if mgr.policy is None:
            raise HTTPException(status_code=400, detail="No active policy loaded to evaluate.")
        policy = mgr.policy
        obs_rms = mgr._obs_rms
        artifact_path = mgr.loaded_policy_path

    eval_res = evaluate_policy(
        policy=policy,
        env_spec=env,
        robot_spec=robot,
        num_episodes=req.num_episodes,
        seed=req.seed,
        task=mgr.config.task,
        reward_cfg=mgr.config.reward,
        obs_rms=obs_rms,
        max_episode_steps=min(int(mgr.config.max_episode_steps), 300),
        deterministic=req.deterministic,
    )
    return {
        "ok": True,
        "artifact_path": artifact_path,
        **eval_res,
    }


@rl_router.post("/api/rl/load-policy")
async def load_rl_policy(req: LoadPolicyRequest) -> Dict[str, Any]:
    mgr = get_rl_manager()
    try:
        loaded = mgr.load_eval_policy(req.artifact_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    status = mgr.start_eval_preview() if req.start_eval_preview else mgr.get_status()
    return {
        "ok": True,
        "artifact_path": loaded["artifact_path"],
        "policy_type": loaded["policy_type"],
        "obs_dim": loaded["obs_dim"],
        "action_dim": loaded["action_dim"],
        "mode": status.get("mode", mgr.mode),
        "eval_policy_active": bool(loaded.get("eval_policy_active", True)),
    }


# --- Local & Hugging Face Models ---

@rl_router.get("/api/models/catalog")
async def get_models_catalog() -> Dict[str, Any]:
    mgr = get_rl_manager()
    robot, _ = _active_robot_and_env()
    public = is_public_mode()
    hw = probe_hardware_capabilities(robot=robot)

    default_sel = resolve_model_selection(
        selection_mode="auto",
        hardware=hw,
        target_sim_hz=int(mgr.config.target_sim_hz),
        robot=robot,
        force_auto=True,
    )
    if mgr.active_model_decision is not None:
        current_sel_dict = mgr.active_model_decision.to_dict()
        current_sel_dict["hardware"] = hw.to_dict()
    else:
        current_sel_dict = resolve_model_selection(
            rl_config=mgr.config,
            hardware=hw,
            target_sim_hz=int(mgr.config.target_sim_hz),
            robot=robot,
        ).to_dict()

    if public and _looks_like_local_path(str(current_sel_dict.get("model_id", ""))):
        current_sel_dict["model_id"] = "local_policy_artifact"

    models_list: List[Dict[str, Any]] = []
    for entry in list_model_catalog():
        item = entry.to_dict()
        if entry.family == "hf_llm":
            item["local_available"] = _is_hf_model_locally_available(entry.model_id)
            if not public:
                local_dir = MODELS_DIR / entry.model_id.replace("/", "__")
                if local_dir.exists():
                    item["local_path"] = str(local_dir)
        else:
            item["local_available"] = True
        models_list.append(item)

    return {
        "models": models_list,
        "hardware": hw.to_dict(),
        "default_selection": default_sel.to_dict(),
        "current_selection": current_sel_dict,
        "max_param_cap": MAX_MODEL_PARAMS,
    }


@rl_router.post("/api/models/select")
async def select_model(req: ModelSelectRequest) -> Dict[str, Any]:
    mgr = get_rl_manager()
    public = is_public_mode()
    raw_mid = (req.model_id or "").strip() or None

    if public and raw_mid and _looks_like_local_path(raw_mid):
        _require_private_mode("Local filesystem model loading")

    try:
        robot, _ = _active_robot_and_env()
        hw = probe_hardware_capabilities(robot=robot)
        decision = resolve_model_selection(
            selection_mode=req.selection_mode,
            model_id=raw_mid,
            family_hint=req.model_family,
            requested_device=req.device,
            hardware=hw,
            target_sim_hz=int(mgr.config.target_sim_hz),
            robot=robot,
            force_auto=(req.selection_mode == "auto" and not raw_mid),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if public:
        if _looks_like_local_path(decision.model_id):
            _require_private_mode("Local filesystem model loading")
        if decision.family == "hf_llm":
            entry = get_model_entry(decision.model_id)
            if entry is None or not _is_hf_model_locally_available(decision.model_id):
                _require_private_mode("Server-side Hugging Face model downloads")

    realism = validate_hardware_model_realism(
        robot=robot,
        rl_config=mgr.config,
        model_id=decision.model_id,
        execution_mode="remote_ssh" if mgr.is_remote_ssh_active() else "local",
    )
    if req.activate and not realism.valid:
        return JSONResponse(status_code=422, content=realism.to_dict())

    mgr_mid = None if (req.selection_mode == "auto" and raw_mid and raw_mid.lower() == "auto") else raw_mid
    try:
        res = mgr.apply_model_selection(
            selection_mode=req.selection_mode,
            model_id=mgr_mid,
            model_family=req.model_family,
            device=req.device,
            activate=req.activate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    res["realism"] = realism.to_dict()
    if public:
        res = _mask_paths_for_public(res)
    return res


@rl_router.get("/api/models/local")
async def list_local_models() -> Dict[str, Any]:
    return get_model_manager().list_local_models()


def _require_private_mode(feature: str) -> None:
    if is_public_mode():
        raise HTTPException(
            status_code=403,
            detail=f"{feature} is disabled in public hosted mode.",
        )


@rl_router.post("/api/models/connect-folder")
async def connect_model_folder(payload: ConnectFolderPayload) -> Dict[str, Any]:
    _require_private_mode("Connecting local folders")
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
    _require_private_mode("Server-side Hugging Face downloads")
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


@rl_router.get("/api/models/checkpoint")
async def get_checkpoint_status() -> Dict[str, Any]:
    return get_rl_manager().checkpoint_status()


@rl_router.post("/api/models/export-edge")
async def export_edge_policy(payload: ExportEdgePayload) -> Dict[str, Any]:
    prec = payload.precision.lower() if payload.precision.lower() in ("fp32", "fp16", "int8") else "fp32"
    mgr = get_rl_manager()
    status = mgr.checkpoint_status()
    trained_live = mgr.policy is not None and (int(mgr.step_count) > 0 or mgr.eval_policy_active)
    if not status.get("available") and not trained_live:
        raise HTTPException(
            status_code=409,
            detail="No trained checkpoint is available yet. Start training or load a saved policy first.",
        )
    try:
        return await asyncio.to_thread(mgr.export_edge, prec)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)[:220])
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
    _require_private_mode("Remote SSH execution")
    return get_ssh_runner().test_connection(cfg)


@rl_router.post("/api/ssh/connect")
async def ssh_connect(cfg: SSHConfig) -> Dict[str, Any]:
    """Req #3: Connect to remote SSH host and activate pure remote execution (0% local compute)."""
    _require_private_mode("Remote SSH execution")
    res = get_ssh_runner().connect_remote_mode(cfg)
    if res.get("ok"):
        mgr = get_rl_manager()
        if mgr.mode in ("training", "preview"):
            mgr.mode = "stopped"
            if mgr._loop_task is not None and not mgr._loop_task.done():
                mgr._loop_task.cancel()
    return res


@rl_router.post("/api/ssh/disconnect")
async def ssh_disconnect() -> Dict[str, Any]:
    """Req #3: Stop remote SSH job and return to local execution mode."""
    _require_private_mode("Remote SSH execution")
    return get_ssh_runner().disconnect_remote_mode()


@rl_router.post("/api/ssh/sync-and-run")
async def ssh_sync_and_run(payload: SSHSyncRunPayload) -> Any:
    _require_private_mode("Remote SSH execution")
    mgr = get_rl_manager()
    robot, env = _active_robot_and_env()
    # Halt any local loop immediately so zero local computation occurs
    if mgr.mode in ("training", "preview"):
        mgr.mode = "stopped"
        if mgr._loop_task is not None and not mgr._loop_task.done():
            mgr._loop_task.cancel()
    try:
        return get_ssh_runner().sync_and_run(
            payload.ssh,
            payload.rl_config or mgr.config,
            robot=robot,
            env=env,
            enforce_realism=True,
        )
    except UnrealisticHardwareConfigError as exc:
        return JSONResponse(status_code=422, content=exc.to_response_dict())


@rl_router.get("/api/ssh/status")
async def ssh_status() -> Dict[str, Any]:
    _require_private_mode("Remote SSH execution")
    return get_ssh_runner().get_status()


@rl_router.post("/api/ssh/stop")
async def ssh_stop() -> Dict[str, Any]:
    _require_private_mode("Remote SSH execution")
    return get_ssh_runner().stop_remote()


@rl_router.post("/api/ssh/pull")
async def ssh_pull() -> Dict[str, Any]:
    _require_private_mode("Remote SSH execution")
    return get_ssh_runner().pull_artifacts(import_dataset=True)


@rl_router.post("/api/ssh/import-data")
async def ssh_import_data() -> Dict[str, Any]:
    """Req #3: Pull and import remote SSH rollout datasets, frames, and checkpoints locally."""
    _require_private_mode("Remote SSH execution")
    return get_ssh_runner().pull_artifacts(import_dataset=True)


# --- Live Dataset Explorer & 5-Format Export ---

@rl_router.get("/api/dataset/summary")
async def get_dataset_summary() -> Dict[str, Any]:
    mgr = get_rl_manager()
    summary = await asyncio.to_thread(mgr.dataset.summary)
    summary["training"] = mgr.training_metrics_snapshot()
    summary["checkpoint"] = mgr.checkpoint_status()
    return summary


@rl_router.get("/api/dataset/integrity")
async def get_dataset_integrity() -> Dict[str, Any]:
    return await asyncio.to_thread(get_rl_manager().dataset.check_integrity)


@rl_router.get("/api/dataset/episodes")
async def get_dataset_episodes() -> Dict[str, Any]:
    eps = await asyncio.to_thread(get_rl_manager().dataset.list_episodes)
    return {"episodes": eps, "count": len(eps)}


@rl_router.get("/api/dataset/transitions")
async def get_dataset_transitions(
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    source: str = Query(default="all"),
    episode: Optional[int] = Query(default=None),
    tail: bool = Query(default=False),
) -> Dict[str, Any]:
    return await asyncio.to_thread(
        get_rl_manager().dataset.query_transitions,
        limit=limit,
        offset=offset,
        source=source,
        episode=episode,
        tail=tail,
    )


@rl_router.get("/api/dataset/analytics")
async def get_dataset_analytics(limit: int = Query(default=240, ge=1, le=300)) -> Dict[str, Any]:
    mgr = get_rl_manager()
    summary, chart_points, episodes, user_datasets, history_count = await asyncio.gather(
        asyncio.to_thread(mgr.dataset.summary),
        asyncio.to_thread(mgr.dataset.get_chart_points, limit),
        asyncio.to_thread(mgr.dataset.list_episodes),
        asyncio.to_thread(mgr.external_data.list_datasets),
        asyncio.to_thread(mgr.history.count),
    )
    mgr._history_count = int(history_count)
    return {
        "summary": summary,
        "training": mgr.training_metrics_snapshot(),
        "checkpoint": mgr.checkpoint_status(),
        "chart_points": chart_points,
        "episodes": episodes,
        "user_datasets": user_datasets,
        "history_count": int(history_count),
    }


# --- BYOD User Datasets ---

@rl_router.post("/api/dataset/user/upload")
async def upload_user_dataset(file: UploadFile = File(...)) -> Dict[str, Any]:
    _require_private_mode("Uploading user datasets")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded dataset file is empty.")
    mgr = get_rl_manager()
    try:
        meta = await asyncio.to_thread(mgr.external_data.ingest_file, file.filename or "dataset.jsonl", content)
        mgr._sync_user_cotrainer()
        return {"ok": True, "dataset": meta}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed parsing dataset: {str(exc)[:240]}")


@rl_router.get("/api/dataset/user")
async def list_user_datasets() -> Dict[str, Any]:
    items = await asyncio.to_thread(get_rl_manager().external_data.list_datasets)
    return {"datasets": items, "count": len(items)}


@rl_router.get("/api/dataset/user/{dataset_id}")
async def get_user_dataset_detail(dataset_id: str, limit: int = Query(default=10, ge=1, le=200)) -> Dict[str, Any]:
    mgr = get_rl_manager()
    try:
        meta = await asyncio.to_thread(mgr.external_data.get_dataset, dataset_id)
        samples = await asyncio.to_thread(mgr.external_data.get_sample_rows, dataset_id, limit)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"User dataset not found: {dataset_id}")
    return {"dataset": meta, "sample_rows": samples}


@rl_router.put("/api/dataset/user/{dataset_id}/config")
async def update_user_dataset_config(dataset_id: str, req: UserDatasetConfigRequest) -> Dict[str, Any]:
    mgr = get_rl_manager()
    patch = req.model_dump(exclude_unset=True)
    try:
        meta = await asyncio.to_thread(mgr.external_data.update_config, dataset_id, patch)
        mgr._sync_user_cotrainer()
        return {"ok": True, "dataset": meta}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"User dataset not found: {dataset_id}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@rl_router.delete("/api/dataset/user/{dataset_id}")
async def delete_user_dataset(dataset_id: str) -> Dict[str, Any]:
    _require_private_mode("Deleting uploaded user datasets")
    mgr = get_rl_manager()
    try:
        res = await asyncio.to_thread(mgr.external_data.delete_dataset, dataset_id)
        mgr._sync_user_cotrainer()
        return res
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"User dataset not found: {dataset_id}")


@rl_router.post("/api/dataset/user/{dataset_id}/export-sim")
async def export_sim_in_user_schema(dataset_id: str, limit: int = Query(default=1000, ge=1, le=50000)) -> Dict[str, Any]:
    mgr = get_rl_manager()
    try:
        sim_q = await asyncio.to_thread(mgr.dataset.query_transitions, limit=min(1000, limit), tail=True)
        sim_rows = sim_q.get("rows") or []
        return await asyncio.to_thread(
            mgr.external_data.export_in_user_schema,
            dataset_id,
            sim_rows,
            exports_dir=mgr.dataset.exports_dir,
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"User dataset not found: {dataset_id}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# --- New Simulation & 5-Slot History ---

@rl_router.post("/api/rl/new-simulation")
async def start_new_simulation_route(req: Optional[NewSimulationRequest] = None) -> Dict[str, Any]:
    mgr = get_rl_manager()
    cfg_req = req or NewSimulationRequest()
    override = cfg_req.rl_config.model_dump(exclude_unset=True) if cfg_req.rl_config is not None else None
    status = await asyncio.to_thread(
        mgr.start_new_simulation,
        archive_current=bool(cfg_req.archive_current),
        clear_dataset=bool(cfg_req.clear_dataset),
        reset_robot_pose=bool(cfg_req.reset_robot_pose),
        override_cfg=override,
    )
    return {"ok": True, "status": status}


@rl_router.get("/api/history")
async def list_simulation_history() -> Dict[str, Any]:
    public = is_public_mode()
    entries = await asyncio.to_thread(get_rl_manager().history.list_entries, public)
    return {"entries": entries, "count": len(entries), "max_entries": int(get_rl_manager().history.max_entries)}


@rl_router.post("/api/history/{run_id}/restore")
async def restore_simulation_history(run_id: str, request: Request) -> Dict[str, Any]:
    mgr = get_rl_manager()
    try:
        res = await asyncio.to_thread(mgr.restore_from_history, run_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"History entry not found: {run_id}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if hasattr(request.app, "state") and mgr.engine is not None:
        request.app.state.active_robot = mgr.engine.robot
        request.app.state.active_env = mgr.engine.env
    return res


@rl_router.delete("/api/history/{run_id}")
async def delete_simulation_history(run_id: str) -> Dict[str, Any]:
    _require_private_mode("Deleting simulation history entries")
    mgr = get_rl_manager()
    try:
        res = await asyncio.to_thread(mgr.history.delete_entry, run_id)
        mgr._history_count = mgr.history.count()
        return res
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"History entry not found: {run_id}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@rl_router.get("/api/history/{run_id}/checkpoint")
async def download_history_checkpoint(run_id: str) -> FileResponse:
    mgr = get_rl_manager()
    try:
        entry = await asyncio.to_thread(mgr.history.load_entry, run_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"History entry not found: {run_id}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    ckpt_path = entry.get("checkpoint_path")
    if not ckpt_path or not Path(ckpt_path).is_file():
        raise HTTPException(status_code=404, detail=f"No checkpoint stored for run: {run_id}")
    return FileResponse(
        Path(ckpt_path),
        filename=f"{run_id}_model_checkpoint.pt",
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{run_id}_model_checkpoint.pt"'},
    )


# --- Sim2Real System Identification ---

@rl_router.post("/api/rl/sysid/fit")
async def fit_sysid_route(req: SysIDFitRequest, request: Request) -> Dict[str, Any]:
    try:
        from backend.rl.sysid import fit_sysid_from_transitions  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(status_code=501, detail=f"SysID module not available yet: {exc}")

    mgr = get_rl_manager()
    robot, env = _active_robot_and_env()
    try:
        if req.dataset_id:
            rows = await asyncio.to_thread(mgr.external_data.get_raw_rows, req.dataset_id, 2000)
        else:
            q = await asyncio.to_thread(mgr.dataset.query_transitions, limit=1000, tail=True)
            rows = q.get("rows") or []
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"User dataset not found: {req.dataset_id}")

    try:
        result = await asyncio.to_thread(fit_sysid_from_transitions, robot, env, rows)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if not req.apply_to_robot:
        return {"ok": True, "applied_to_robot": False, **result}
    if result["validation"]["status"] != "improved":
        raise HTTPException(status_code=409, detail="Calibration requires lower error on held-out telemetry.")
    if _active_robot_and_env() != (robot, env):
        raise HTTPException(status_code=409, detail="The active robot or environment changed during calibration.")

    from backend.sim_state import apply_robot

    patch = result["recommended_robot_patch"]
    acts = [
        act.model_copy(update={k: v for k, v in fitted.items() if k != "id"})
        for act, fitted in zip(robot.actuators, patch["actuators"], strict=True)
    ]
    spec = robot.model_copy(update={
        "actuators": acts,
        "drag_coeffs": patch["drag_coeffs"],
        "linear_drag_n_per_mps": patch["linear_drag_n_per_mps"],
        "structure_profile": patch.get("structure_profile", robot.structure_profile),
    })
    updated_env = env.model_copy(update={
        "physics": env.physics.model_copy(update={"action_delay_ms": patch["action_delay_ms"]}),
    })
    # Delay is read at each step. Applying the robot resets the transport queues
    # and refreshes both training snapshots in a single run change.
    request.app.state.physics_engine.env = updated_env
    request.app.state.active_env = updated_env
    applied_spec = apply_robot(request.app, spec)
    return {
        **result,
        "ok": True,
        "applied_to_robot": True,
        "applied_robot": applied_spec.model_dump(),
        "applied_environment": updated_env.model_dump(),
    }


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
    _require_private_mode("Clearing the shared dataset")
    return get_rl_manager().dataset.clear()
