"""HTTP surface for Lucia: chat stream, approvals, plans, undo and attachments."""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from backend.ai.lucia import agent, llm
from backend.ai.lucia.attachments import resolve_many, save_attachment
from backend.ai.model_routes import available_routes, paid_allowed_on_server
from backend.ai.oauth import get_oauth_manager
from backend.ai.router import _enforce_rate_limit
from backend.config import AI_MAX_PROMPT_CHARS, AI_RATE_LIMIT_PER_DAY, AI_RATE_LIMIT_PER_MIN, is_public_mode

lucia_router = APIRouter(prefix="/api/lucia", tags=["lucia"])

MAX_ATTACHMENT_BYTES = 200 * 1024 * 1024
PUBLIC_MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024


class ChatPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    session_id: str = Field(default="default", max_length=64)
    message: str = ""
    mode: str = "auto"
    effort: str = "high"
    attachments: List[str] = Field(default_factory=list, max_length=12)


class ApprovalPayload(BaseModel):
    approval_id: str
    allow: bool


class PlanPayload(BaseModel):
    session_id: str = "default"
    plan_id: str
    effort: str = "high"


class SessionPayload(BaseModel):
    session_id: str = "default"
    run_id: str = ""


def _stream(gen: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(
        gen,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@lucia_router.get("/status")
async def status() -> Dict[str, Any]:
    connection = llm.resolve_connection()
    oauth_connected = (
        []
        if is_public_mode()
        else [p for p, st in get_oauth_manager().get_public_status().items() if st.get("connected")]
    )
    local_llm_detected = False

    if connection.kind == "lucagate":
        health = await llm.check_lucagate_health()
        reachable = bool(health.get("reachable"))
        models = ["Nemotron 3 Ultra Free", "Nemotron 3.5 Super VL Free", "GLM 5.3 Free"]
        active_models = [llm.short_model(m) for m in (health.get("models") or [])] or models
        detail = str(health.get("detail") or "Free Lucia routes through LucaGate.")
    elif connection.kind == "relay":
        health = await llm.check_relay_health()
        reachable = bool(health.get("reachable"))
        if not reachable and not is_public_mode():
            local_conn = await llm.probe_local_llm()
            if local_conn is not None:
                connection = local_conn
                local_llm_detected = True
        if connection.kind == "relay":
            models = ["DeepSeek-V4.1-Flash", "Nemotron 3.5 Super VL", "Nemotron 3.5 Lightning"]
            active_models = [llm.short_model(m) for m in (health.get("models") or [])] or models
            detail = str(health.get("detail") or "")
        else:
            models = [llm.short_model(connection.model or connection.provider)]
            active_models = list(models)
            reachable = True
            detail = f"Using local {connection.provider} ({connection.model})."
    elif connection.kind == "triad":
        models = ["DeepSeek-V4.1-Flash", "Nemotron 3.5 Super VL", "Nemotron 3.5 Lightning"]
        seen_models: List[str] = []
        allow_paid = paid_allowed_on_server()
        for role in ("analyst", "math", "builder"):
            for _, model_id, _ in available_routes(role, allow_paid=allow_paid)[:1]:
                sm = llm.short_model(model_id)
                if sm and sm not in seen_models:
                    seen_models.append(sm)
        active_models = seen_models or models
        reachable = bool(seen_models)
        detail = f"Using configured API keys ({len(active_models)} active model(s))."
    elif connection.kind == "offline":
        if not is_public_mode():
            local_conn = await llm.probe_local_llm()
            if local_conn is not None:
                connection = local_conn
                local_llm_detected = True
        if connection.kind == "local":
            models = [llm.short_model(connection.model or connection.provider)]
            active_models = list(models)
            reachable = True
            detail = f"Using local {connection.provider} ({connection.model})."
        else:
            models = []
            active_models = []
            reachable = False
            detail = "Built-in local assistant is active. Connect an API key, OAuth sign-in, or local Ollama in Settings for full AI."
    elif connection.kind == "local":
        local_llm_detected = True
        models = [llm.short_model(connection.model or connection.provider)]
        active_models = list(models)
        reachable = True
        detail = f"Using local {connection.provider} ({connection.model})."
    else:
        models = [llm.short_model(connection.model or connection.provider)]
        active_models = list(models)
        reachable = True
        detail = f"Using {connection.kind} ({connection.provider})."
    return {
        "name": "Lucia",
        "connection": connection.kind,
        "provider": connection.provider,
        "models": models,
        "active_models": active_models,
        "reachable": reachable,
        "builtin_ready": True,
        "local_llm_detected": local_llm_detected,
        "detail": detail,
        "oauth_connected": oauth_connected,
        "modes": list(agent.MODES),
        "efforts": list(agent.EFFORTS),
        "public_mode": is_public_mode(),
    }


@lucia_router.post("/chat")
async def chat(payload: ChatPayload, request: Request) -> StreamingResponse:
    message = payload.message.strip()
    attachments = resolve_many(payload.attachments)
    if not message and not attachments:
        raise HTTPException(status_code=400, detail="Say what Lucia should do.")
    if is_public_mode() and len(message) > AI_MAX_PROMPT_CHARS:
        raise HTTPException(status_code=413, detail=f"Message is longer than {AI_MAX_PROMPT_CHARS} characters.")
    _enforce_rate_limit(request, "lucia", AI_RATE_LIMIT_PER_MIN, AI_RATE_LIMIT_PER_DAY)
    run = agent.LuciaRun(request.app, agent.get_session(payload.session_id), mode=payload.mode, effort=payload.effort)
    return _stream(run.run(message or "Import the attached file.", attachments))


@lucia_router.post("/approve")
async def approve(payload: ApprovalPayload) -> Dict[str, Any]:
    if not agent.resolve_approval(payload.approval_id, payload.allow):
        raise HTTPException(status_code=404, detail="That approval request has expired.")
    return {"ok": True}


@lucia_router.post("/plan/execute")
async def execute_plan(payload: PlanPayload, request: Request) -> StreamingResponse:
    session = agent.get_session(payload.session_id)
    if payload.plan_id not in session.plans:
        raise HTTPException(status_code=404, detail="That plan is no longer available.")
    run = agent.LuciaRun(request.app, session, mode="bypass", effort=payload.effort)
    return _stream(run.run_plan(payload.plan_id))


@lucia_router.post("/undo")
async def undo(payload: SessionPayload, request: Request) -> Dict[str, Any]:
    try:
        changes = agent.undo_run(request.app, agent.get_session(payload.session_id), payload.run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Nothing to undo for that run.")
    return {"ok": True, "changes": changes}


@lucia_router.post("/reset")
async def reset(payload: SessionPayload) -> Dict[str, Any]:
    agent.reset_session(payload.session_id)
    return {"ok": True}


@lucia_router.post("/attachments")
async def upload(request: Request, file: UploadFile = File(...)) -> Dict[str, Any]:
    _enforce_rate_limit(request, "lucia_upload", AI_RATE_LIMIT_PER_MIN, AI_RATE_LIMIT_PER_DAY)
    limit = PUBLIC_MAX_ATTACHMENT_BYTES if is_public_mode() else MAX_ATTACHMENT_BYTES
    content = await file.read(limit + 1)
    if not content:
        raise HTTPException(status_code=400, detail="The file is empty.")
    if len(content) > limit:
        raise HTTPException(status_code=413, detail=f"Files up to {limit // (1024 * 1024)} MB are supported.")
    try:
        return save_attachment(file.filename or "model.stl", content).public()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
