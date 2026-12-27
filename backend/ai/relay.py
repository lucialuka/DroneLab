"""Free-tier relay: older desktop builds still call this host.

Requests are forwarded to LucaGate. Provider keys stay on LucaGate. Callers pick
a role, never a paid model, and get back only text.
"""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from typing import Any, Deque, Dict, List, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from backend.ai.lucia import llm
from backend.ai.providers import get_provider_store
from backend.config import is_public_mode

relay_router = APIRouter(prefix="/api/relay/v1", tags=["relay"])

MAX_INPUT_CHARS = 60_000
MAX_OUTPUT_TOKENS = 6000

_PER_IP: Dict[str, Deque[float]] = defaultdict(deque)
_GLOBAL: Deque[float] = deque()


def relay_enabled() -> bool:
    flag = os.getenv("LUCIA_RELAY_ENABLED", "").strip()
    if flag:
        return flag == "1"
    return is_public_mode()


def _limit(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def _client_ip(request: Request) -> str:
    # Only trust values the edge proxy writes: Fly-Client-IP, or the right-most X-Forwarded-For hop.
    fly = (request.headers.get("fly-client-ip") or "").strip()
    if fly:
        return fly[:64]
    xff = (request.headers.get("x-forwarded-for") or "").strip()
    if xff:
        return xff.rsplit(",", 1)[-1].strip()[:64]
    return (request.client.host if request.client else "unknown")[:64]


def _trim(queue: Deque[float], cutoff: float) -> None:
    while queue and queue[0] < cutoff:
        queue.popleft()


def _enforce_limits(request: Request) -> None:
    now = time.monotonic()
    day_ago = now - 86400.0
    _trim(_GLOBAL, day_ago)
    if len(_GLOBAL) >= _limit("LUCIA_RELAY_GLOBAL_PER_DAY", 3000):
        raise HTTPException(status_code=429, detail="The free service has used today's quota.")
    ip = _client_ip(request)
    if ip not in _PER_IP and len(_PER_IP) >= 8192:
        _PER_IP.pop(next(iter(_PER_IP)), None)
    queue = _PER_IP[ip]
    _trim(queue, day_ago)
    if len(queue) >= _limit("LUCIA_RELAY_PER_DAY", 300):
        raise HTTPException(status_code=429, detail="Daily free quota reached.")
    if sum(1 for t in queue if t >= now - 60.0) >= _limit("LUCIA_RELAY_PER_MIN", 30):
        raise HTTPException(status_code=429, detail="Too many requests. Wait a minute.")
    queue.append(now)
    _GLOBAL.append(now)


def reset_limits() -> None:
    _PER_IP.clear()
    _GLOBAL.clear()


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class RelayPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["analyst", "math", "builder", "critic"] = "builder"
    system: str = ""
    messages: List[Message] = Field(min_length=1, max_length=64)
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    max_tokens: int = Field(default=2000, ge=16, le=20000)


@relay_router.get("/info")
async def info() -> Dict[str, Any]:
    if not relay_enabled():
        raise HTTPException(status_code=404, detail="Relay is not enabled on this server.")
    health = await llm.check_lucagate_health()
    return {
        "enabled": True,
        "available": bool(health.get("reachable")),
        "models": health.get("models") or ["lucia"],
        "via": "lucagate",
    }


@relay_router.post("/chat")
async def chat(payload: RelayPayload, request: Request) -> Dict[str, Any]:
    if not relay_enabled():
        raise HTTPException(status_code=404, detail="Relay is not enabled on this server.")
    if payload.messages[-1].role != "user":
        raise HTTPException(status_code=400, detail="The last message must be from the user.")
    size = len(payload.system) + sum(len(m.content) for m in payload.messages)
    if size > MAX_INPUT_CHARS:
        raise HTTPException(status_code=413, detail="Request is too large for the free service.")
    _enforce_limits(request)
    result = await llm._lucagate_complete(
        payload.role,
        payload.system,
        payload.messages[-1].content,
        [m.model_dump() for m in payload.messages[:-1]],
        payload.effort,
        min(payload.max_tokens, MAX_OUTPUT_TOKENS),
        120.0,
    )
    store = get_provider_store()
    if not result["ok"]:
        return {"ok": False, "text": "", "model": "", "error": "The upstream model is unavailable right now."}
    return {"ok": True, "text": store.redact(result["text"]), "model": str(result.get("model") or "lucia").split("/")[-1], "error": ""}
