"""FastAPI router for RL training, local/HF models, remote SSH compute, and dataset exports.

Mounted at root (NO prefix!) so all routes match locked contract:
- /api/rl/*
- /api/models/*
- /api/ssh/*
- /api/dataset/*
"""

from __future__ import annotations

import threading
import uuid
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict

from backend.catalog import get_default_robot
from backend.gis import get_default_environment
from backend.rl.collector import HeadlessDataCollector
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
from backend.rl.policies import load_edge_policy
from backend.rl.ssh_runner import get_ssh_runner
from backend.rl.trainer import get_rl_manager
from backend.rl.vec_env import VectorizedDroneEnv
from backend.schemas.models import (
    ExportConfig,
    HeadlessTrainRequest,
    JobStatusResponse,
    LoadPolicyRequest,
    Local1BExperimentRequest,
    ParallelCollectRequest,
    PolicyEvalRequest,
    RLConfig,
    SSHConfig,
)

rl_router = APIRouter(tags=["rl"])

_JOBS_LOCK = threading.RLock()
_JOBS: Dict[str, Dict[str, Any]] = {}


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
) -> Dict[str, str]:
    job_id = _create_job(kind, initial_message)

    def _progress(pct: float, msg: str) -> None:
        _update_job(job_id, status="running", progress_pct=pct, message=msg)

    def _runner() -> None:
        _update_job(job_id, status="running", progress_pct=2.0, message=initial_message)
        try:
            res = worker_fn(_progress)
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
async def train_headless_rl(req: HeadlessTrainRequest) -> Dict[str, str]:
    robot, env = _active_robot_and_env()

    def _work(progress_cb: Callable[[float, str], None]) -> Dict[str, Any]:
        mgr = get_rl_manager()
        cfg = req.rl_config.model_copy(deep=True) if req.rl_config is not None else mgr.config.model_copy(deep=True)
        bc_data = list(mgr.human_bc.buf) if len(mgr.human_bc) > 0 else None
        trainer = HeadlessRLTrainer(
            robot=robot,
            env=env,
            config=cfg,
            bc_dataset=bc_data,
        )
        return trainer.train(
            total_steps=max(32, int(req.total_steps)),
            eval_episodes=max(1, int(req.eval_episodes)),
            export_precision=req.export_precision,
            progress_cb=progress_cb,
        )

    return _launch_job("train_headless", "Queued headless parallel RL training", _work)


@rl_router.get("/api/rl/control-status")
async def get_control_status() -> Dict[str, Any]:
    mgr = get_rl_manager()
    lora_ready = (DEFAULT_LORA_ADAPTER_DIR / "adapter_config.json").exists()
    eval_path = DEFAULT_LORA_ADAPTER_DIR.parent.parent / "runs" / "local_1b_control_eval.json"
    return {
        "control_prior_active": bool(getattr(mgr, "control_prior_active", False)),
        "use_control_prior": bool(getattr(mgr.config, "use_control_prior", True)),
        "control_mode": mgr.engine.robot.control_mode if mgr.engine is not None else "ctbr",
        "lora_adapter_dir": str(DEFAULT_LORA_ADAPTER_DIR),
        "lora_adapter_ready": lora_ready,
        "eval_report_exists": eval_path.exists(),
        "eval_report_path": str(eval_path) if eval_path.exists() else None,
    }


@rl_router.post("/api/rl/local-1b-experiment", status_code=202)
async def start_local_1b_experiment(req: Local1BExperimentRequest) -> Dict[str, str]:
    def _work(progress_cb: Callable[[float, str], None]) -> Dict[str, Any]:
        mgr = get_rl_manager()
        return run_local_1b_experiment(
            model_id=req.model_id,
            preset_id=req.preset_id,
            max_steps=req.max_steps,
            decision_stride=req.decision_stride,
            run_bc_distill=req.run_bc_distill,
            use_control_bridge=req.use_control_bridge,
            lora_adapter_path=req.lora_adapter_path,
            auto_load_lora=bool(req.use_control_bridge),
            seed=req.seed,
            dataset_pipeline=mgr.dataset,
            progress_cb=progress_cb,
        )

    return _launch_job("local_1b_experiment", f"Queued local ~1B experiment ({req.model_id})", _work)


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
    ds = get_rl_manager().dataset
    summary = ds.summary()
    integrity = ds.check_integrity()
    summary["integrity_ok"] = bool(integrity.get("valid", False))
    summary["env_ids"] = list(integrity.get("env_ids", []))
    return summary


@rl_router.get("/api/dataset/integrity")
async def get_dataset_integrity() -> Dict[str, Any]:
    return get_rl_manager().dataset.check_integrity()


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
