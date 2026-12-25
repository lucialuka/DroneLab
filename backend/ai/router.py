"""FastAPI router for DroneLab AI Triad, BYOK, OAuth PKCE, and SSE copilot."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Any, Deque, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from backend.ai.model_routes import call_role
from backend.ai.oauth import get_oauth_manager
from backend.ai.orchestrator import stream_ai_assist
from backend.ai.providers import chat_completion, get_provider_store
from backend.config import (
    AI_MAX_PROMPT_CHARS,
    AI_RATE_LIMIT_PER_DAY,
    AI_RATE_LIMIT_PER_MIN,
    AI_TEST_RATE_LIMIT_PER_MIN,
    is_public_mode,
)

ai_router = APIRouter(prefix="/api/ai", tags=["ai"])

# Bounded in-memory sliding-window rate limiter used only in DRONELAB_PUBLIC_MODE.
_RATE_BUCKETS: Dict[str, Deque[float]] = defaultdict(deque)
_MAX_TRACKED_IPS = 4096


def _client_ip(request: Request) -> str:
    cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
    if cf_ip:
        return cf_ip[:64]
    xff = (request.headers.get("x-forwarded-for") or "").strip()
    if xff:
        return xff.split(",", 1)[0].strip()[:64]
    if request.client and request.client.host:
        return request.client.host[:64]
    return "unknown"


def _enforce_rate_limit(request: Request, bucket: str, per_min: int, per_day: Optional[int] = None) -> None:
    if not is_public_mode():
        return
    now = time.monotonic()
    ip = _client_ip(request)
    key = f"{bucket}:{ip}"
    if key not in _RATE_BUCKETS and len(_RATE_BUCKETS) >= _MAX_TRACKED_IPS:
        # Evict oldest entry to keep memory strictly bounded
        oldest_key = next(iter(_RATE_BUCKETS))
        _RATE_BUCKETS.pop(oldest_key, None)
    dq = _RATE_BUCKETS[key]
    day_cutoff = now - 86400.0
    while dq and dq[0] < day_cutoff:
        dq.popleft()
    min_cutoff = now - 60.0
    recent_min = sum(1 for ts in dq if ts >= min_cutoff)
    if recent_min >= per_min:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({per_min}/min). Please wait a moment and try again.",
        )
    if per_day is not None and len(dq) >= per_day:
        raise HTTPException(
            status_code=429,
            detail=f"Daily free AI quota reached ({per_day}/day). Please try again tomorrow.",
        )
    dq.append(now)


def reset_rate_limits() -> None:
    """Clear in-memory rate-limit counters (used by tests)."""
    _RATE_BUCKETS.clear()


class AIConfigPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mode: Optional[str] = None
    provider: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None
    active_provider: Optional[str] = None


class AITestPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    provider: Optional[str] = None
    model: Optional[str] = None


class OAuthCompletePayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    callback_url: Optional[str] = None
    code: Optional[str] = None
    import_local: bool = False


class OAuthClientConfigPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    google_client_id: Optional[str] = None
    google_client_secret: Optional[str] = None
    google_project_id: Optional[str] = None


class AIAssistPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    task: str = "chat"
    prompt: str = ""
    robot: Optional[Dict[str, Any]] = None
    environment: Optional[Dict[str, Any]] = None
    rl_config: Optional[Dict[str, Any]] = None
    provider: Optional[str] = None
    model: Optional[str] = None


@ai_router.get("/status")
async def get_ai_status() -> Dict[str, Any]:
    store = get_provider_store()
    oauth = get_oauth_manager()
    return store.get_public_status(oauth_status=oauth.get_public_status())


@ai_router.put("/config")
async def update_ai_config(payload: AIConfigPayload) -> Dict[str, Any]:
    if is_public_mode():
        raise HTTPException(
            status_code=403,
            detail="AI provider configuration is locked in public hosted mode.",
        )
    store = get_provider_store()
    oauth = get_oauth_manager()
    store.update(
        mode=payload.mode,
        provider=payload.provider,
        api_key=payload.api_key,
        model=payload.model,
        base_url=payload.base_url,
        active_provider=payload.active_provider,
    )
    return store.get_public_status(oauth_status=oauth.get_public_status())


@ai_router.post("/test")
async def test_ai_connection(payload: AITestPayload, request: Request) -> Dict[str, Any]:
    _enforce_rate_limit(request, "ai_test", AI_TEST_RATE_LIMIT_PER_MIN)
    store = get_provider_store()
    oauth = get_oauth_manager()
    public = is_public_mode()
    p = "triad" if public else (payload.provider or store.get_active_provider() or "triad").lower()

    if p == "triad":
        routes = store.build_triad_routes()
        any_cfg = any(v["configured"] for v in routes.values())
        if not any_cfg:
            return {
                "ok": True,
                "provider": "triad",
                "model": "dronelab-smart-fallback",
                "latency_ms": 0.5,
                "fallback_mode": True,
                "message": "No external API keys detected; deterministic Smart Fallback ready.",
            }
        # Test triad via call_role so dead 404/empty routes fail over and cool down
        res = await call_role(
            "analyst",
            system_prompt="Reply strictly with OK.",
            user_prompt="Ping",
            max_tokens=128,
            timeout_s=20.0,
        )
        return {
            "ok": res["ok"],
            "provider": res.get("provider") or "triad",
            "model": res.get("model", ""),
            "latency_ms": res.get("latency_ms", 0.0),
            "fallback_mode": not res["ok"],
            "message": "Connected" if res["ok"] else "",
            "error": store.redact(res.get("error", "")) if not res["ok"] else "",
        }

    oauth_bearer: Optional[str] = None
    oauth_provider: Optional[str] = None
    oauth_meta: Optional[Dict[str, Any]] = None
    call_provider = p
    if p in ("openai_codex", "google_gemini"):
        oauth_bearer = await oauth.get_access_token(p)
        if not oauth_bearer:
            return {"ok": False, "provider": p, "error": f"{p} is not connected via OAuth yet."}
        oauth_provider = p
        oauth_meta = oauth.get_oauth_metadata(p)
        call_provider = "openai" if p == "openai_codex" else "gemini"

    res = await chat_completion(
        provider=call_provider,
        model=payload.model,
        oauth_bearer=oauth_bearer,
        oauth_provider=oauth_provider,
        oauth_meta=oauth_meta,
        system_prompt="Reply strictly with OK.",
        user_prompt="Ping",
        max_tokens=128,
        timeout_s=20.0,
    )
    return {
        "ok": res["ok"],
        "provider": p,
        "model": res["model"],
        "latency_ms": res["latency_ms"],
        "fallback_mode": False,
        "message": "Connected" if res["ok"] else "",
        "error": store.redact(res["error"]) if not res["ok"] else "",
    }


@ai_router.get("/oauth/{provider}/status")
async def oauth_status(provider: str) -> Dict[str, Any]:
    if is_public_mode():
        raise HTTPException(status_code=403, detail="OAuth is disabled in public hosted mode.")
    if provider not in ("openai_codex", "google_gemini"):
        raise HTTPException(status_code=400, detail=f"Unsupported OAuth provider: {provider}")
    return get_oauth_manager().get_provider_status(provider)


@ai_router.put("/oauth/{provider}/client")
async def oauth_client_config(provider: str, payload: OAuthClientConfigPayload) -> Dict[str, Any]:
    if is_public_mode():
        raise HTTPException(status_code=403, detail="OAuth is disabled in public hosted mode.")
    if provider != "google_gemini":
        raise HTTPException(status_code=400, detail=f"Custom client config is only supported for google_gemini, got: {provider}")
    return get_oauth_manager().set_google_client_config(
        client_id=payload.google_client_id,
        client_secret=payload.google_client_secret,
        project_id=payload.google_project_id,
    )


@ai_router.post("/oauth/{provider}/start")
async def oauth_start(provider: str) -> Dict[str, Any]:
    if is_public_mode():
        raise HTTPException(status_code=403, detail="OAuth is disabled in public hosted mode.")
    if provider not in ("openai_codex", "google_gemini"):
        raise HTTPException(status_code=400, detail=f"Unsupported OAuth provider: {provider}")
    return get_oauth_manager().start_flow(provider)


@ai_router.post("/oauth/{provider}/complete")
async def oauth_complete(provider: str, payload: OAuthCompletePayload) -> Dict[str, Any]:
    if is_public_mode():
        raise HTTPException(status_code=403, detail="OAuth is disabled in public hosted mode.")
    if provider not in ("openai_codex", "google_gemini"):
        raise HTTPException(status_code=400, detail=f"Unsupported OAuth provider: {provider}")
    res = await get_oauth_manager().complete_flow(
        provider,
        callback_url=payload.callback_url,
        code=payload.code,
        import_local=payload.import_local,
    )
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error", "OAuth completion failed"))
    return res


@ai_router.post("/oauth/{provider}/disconnect")
async def oauth_disconnect(provider: str) -> Dict[str, Any]:
    if is_public_mode():
        raise HTTPException(status_code=403, detail="OAuth is disabled in public hosted mode.")
    if provider not in ("openai_codex", "google_gemini"):
        raise HTTPException(status_code=400, detail=f"Unsupported OAuth provider: {provider}")
    return get_oauth_manager().disconnect(provider)


@ai_router.post("/assist")
async def ai_assist_sse(payload: AIAssistPayload, request: Request) -> StreamingResponse:
    prompt_text = payload.prompt.strip()
    if not prompt_text:
        raise HTTPException(status_code=400, detail="Prompt must not be empty.")
    public = is_public_mode()
    if public and len(prompt_text) > AI_MAX_PROMPT_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Prompt exceeds maximum allowed length ({AI_MAX_PROMPT_CHARS} chars).",
        )
    _enforce_rate_limit(request, "ai_assist", AI_RATE_LIMIT_PER_MIN, AI_RATE_LIMIT_PER_DAY)
    gen = stream_ai_assist(
        task=payload.task,
        prompt=prompt_text,
        robot=payload.robot,
        environment=payload.environment,
        rl_config=payload.rl_config,
        # In public mode, lock strictly to the owner's configured free Triad models.
        provider_override="triad" if public else payload.provider,
        model_override=None if public else payload.model,
    )
    return StreamingResponse(
        gen,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
