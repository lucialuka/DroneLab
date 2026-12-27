"""FastAPI router for DroneLab AI (Default via LucaGate, BYOK, and SSE copilot)."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Any, Deque, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from backend.ai.lucia import llm as lucia_llm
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
    return get_provider_store().get_public_status()


@ai_router.put("/config")
async def update_ai_config(payload: AIConfigPayload) -> Dict[str, Any]:
    if is_public_mode():
        raise HTTPException(
            status_code=403,
            detail="AI provider configuration is locked in public hosted mode.",
        )
    if payload.mode and payload.mode.strip().lower() == "oauth":
        raise HTTPException(
            status_code=400,
            detail="OAuth sign-in has been removed. Use Default (LucaGate) or BYOK.",
        )
    store = get_provider_store()
    store.update(
        mode=payload.mode,
        provider=payload.provider,
        api_key=payload.api_key,
        model=payload.model,
        base_url=payload.base_url,
        active_provider=payload.active_provider,
    )
    return store.get_public_status()


@ai_router.post("/test")
async def test_ai_connection(payload: AITestPayload, request: Request) -> Dict[str, Any]:
    _enforce_rate_limit(request, "ai_test", AI_TEST_RATE_LIMIT_PER_MIN)
    store = get_provider_store()
    public = is_public_mode()
    p = "lucagate" if public else (payload.provider or store.get_active_provider() or "lucagate").strip().lower()

    if p in ("lucagate", "triad", ""):
        # If the user configured a private BYOK LucaGate key & base URL locally, test that endpoint directly.
        if p == "lucagate" and not public and store.resolve_api_key("lucagate")[0]:
            res = await chat_completion(
                provider="lucagate",
                model=payload.model,
                system_prompt="Reply strictly with OK.",
                user_prompt="Ping",
                max_tokens=256,
                timeout_s=25.0,
            )
            return {
                "ok": bool(res.get("ok")),
                "provider": "lucagate",
                "model": res.get("model") or "lucia",
                "latency_ms": res.get("latency_ms", 0.0),
                "fallback_mode": False,
                "message": "Connected" if res.get("ok") else "",
                "error": store.redact(str(res.get("error") or "")) if not res.get("ok") else "",
            }

        t0 = time.perf_counter()
        health = await lucia_llm.check_lucagate_health(force=True)
        if not health.get("reachable"):
            return {
                "ok": False,
                "provider": "lucagate",
                "model": "lucia",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "fallback_mode": True,
                "message": "",
                "error": store.redact(str(health.get("detail") or "LucaGate is unreachable.")),
            }
        res = await lucia_llm._lucagate_complete(
            "analyst",
            "Reply strictly with OK.",
            "Ping",
            [],
            None,
            256,
            25.0,
        )
        latency = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "ok": bool(res.get("ok")),
            "provider": "lucagate",
            "model": str(res.get("model") or "lucia"),
            "latency_ms": latency,
            "fallback_mode": not bool(res.get("ok")),
            "message": "Connected" if res.get("ok") else "",
            "error": store.redact(str(res.get("error") or "")) if not res.get("ok") else "",
        }

    res = await chat_completion(
        provider=p,
        model=payload.model,
        system_prompt="Reply strictly with OK.",
        user_prompt="Ping",
        max_tokens=256,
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
