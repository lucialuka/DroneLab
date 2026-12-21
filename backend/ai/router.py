"""FastAPI router for DroneLab AI Triad, BYOK, OAuth PKCE, and SSE copilot."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from backend.ai.oauth import get_oauth_manager
from backend.ai.orchestrator import stream_ai_assist
from backend.ai.providers import chat_completion, get_provider_store

ai_router = APIRouter(prefix="/api/ai", tags=["ai"])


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
async def test_ai_connection(payload: AITestPayload) -> Dict[str, Any]:
    store = get_provider_store()
    oauth = get_oauth_manager()
    p = (payload.provider or store.get_active_provider() or "triad").lower()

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
        # Test the first configured triad route
        target = next(v for v in routes.values() if v["configured"])
        res = await chat_completion(
            provider=target["provider"],
            model=payload.model or target["model"],
            base_url=target["base_url"],
            system_prompt="Reply strictly with OK.",
            user_prompt="Ping",
            max_tokens=8,
            timeout_s=15.0,
        )
        return {
            "ok": res["ok"],
            "provider": target["provider"],
            "model": res["model"],
            "latency_ms": res["latency_ms"],
            "fallback_mode": not res["ok"],
            "message": "Connected" if res["ok"] else "",
            "error": store.redact(res["error"]) if not res["ok"] else "",
        }

    oauth_bearer: Optional[str] = None
    call_provider = p
    if p in ("openai_codex", "google_gemini"):
        oauth_bearer = await oauth.get_access_token(p)
        if not oauth_bearer:
            return {"ok": False, "provider": p, "error": f"{p} is not connected via OAuth yet."}
        call_provider = "openai" if p == "openai_codex" else "gemini"

    res = await chat_completion(
        provider=call_provider,
        model=payload.model,
        oauth_bearer=oauth_bearer,
        system_prompt="Reply strictly with OK.",
        user_prompt="Ping",
        max_tokens=8,
        timeout_s=15.0,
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


@ai_router.post("/oauth/{provider}/start")
async def oauth_start(provider: str) -> Dict[str, Any]:
    if provider not in ("openai_codex", "google_gemini"):
        raise HTTPException(status_code=400, detail=f"Unsupported OAuth provider: {provider}")
    return get_oauth_manager().start_flow(provider)


@ai_router.post("/oauth/{provider}/complete")
async def oauth_complete(provider: str, payload: OAuthCompletePayload) -> Dict[str, Any]:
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
    if provider not in ("openai_codex", "google_gemini"):
        raise HTTPException(status_code=400, detail=f"Unsupported OAuth provider: {provider}")
    return get_oauth_manager().disconnect(provider)


@ai_router.post("/assist")
async def ai_assist_sse(payload: AIAssistPayload) -> StreamingResponse:
    if not payload.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt must not be empty.")
    gen = stream_ai_assist(
        task=payload.task,
        prompt=payload.prompt,
        robot=payload.robot,
        environment=payload.environment,
        rl_config=payload.rl_config,
        provider_override=payload.provider,
        model_override=payload.model,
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
