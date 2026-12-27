"""Lucia uses Default (LucaGate) or the selected BYOK provider.

The built-in assistant can still handle local commands when a model is unavailable.
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from backend.ai.providers import chat_completion, get_provider_store
from backend.config import is_public_mode

DEFAULT_LUCAGATE_URL = "https://lucialuka-lucagate.hf.space"
LUCAGATE_ROLE_MODELS = {
    "analyst": "lucia-analyst",
    "math": "lucia-math",
    "builder": "lucia-builder",
    "critic": "lucia-math",
}

ROLE_NAMES = {
    "analyst": "DeepSeek-V4.1-Flash",
    "math": "Nemotron 3.5 Super VL",
    "builder": "DeepSeek-V4.1-Flash",
    "critic": "Nemotron 3.5 Super VL",
}

_DISABLED_VALUES = {"", "off", "none", "0", "false", "disabled"}
_LUCAGATE_REACHABLE_TTL_S = 60.0
_LUCAGATE_UNREACHABLE_TTL_S = 8.0
_LUCAGATE_HEALTH_CACHE: Optional[Tuple[str, float, float, Dict[str, Any]]] = None

def _create_async_client(timeout: httpx.Timeout | float) -> httpx.AsyncClient:
    """Create an async HTTP client that follows redirects, uses certifi if present,
    and falls back to trust_env=False if proxy env vars fail (e.g. socks5 without socksio)."""
    kwargs: Dict[str, Any] = {"timeout": timeout, "follow_redirects": True}
    try:
        import certifi

        kwargs["verify"] = certifi.where()
    except Exception:
        pass
    try:
        return httpx.AsyncClient(**kwargs)
    except (ImportError, ValueError):
        kwargs["trust_env"] = False
        return httpx.AsyncClient(**kwargs)


def clear_lucagate_health_cache() -> None:
    """Clear cached LucaGate reachability probe (used by tests)."""
    global _LUCAGATE_HEALTH_CACHE
    _LUCAGATE_HEALTH_CACHE = None


def _mark_lucagate_reachable(base: str, models: Optional[List[str]] = None) -> None:
    """Record LucaGate as reachable after a successful live completion."""
    global _LUCAGATE_HEALTH_CACHE
    if not base:
        return
    prev_models = (
        _LUCAGATE_HEALTH_CACHE[3].get("models")
        if _LUCAGATE_HEALTH_CACHE is not None and _LUCAGATE_HEALTH_CACHE[0] == base
        else None
    )
    resolved_models = models or prev_models or ["lucia", "lucia-builder", "lucia-analyst", "lucia-math"]
    _LUCAGATE_HEALTH_CACHE = (
        base,
        time.monotonic(),
        _LUCAGATE_REACHABLE_TTL_S,
        {
            "configured": True,
            "reachable": True,
            "url": base,
            "detail": "Free LucaGate is reachable.",
            "models": list(resolved_models),
        },
    )


def short_model(model: str) -> str:
    return (model or "").split("/")[-1].replace(":free", "")


@dataclass
class Connection:
    kind: str
    provider: str = ""
    model: str = ""
    base_url: str = ""

def lucagate_url() -> str:
    raw = os.getenv("DRONELAB_LUCAGATE_URL")
    if raw is not None and raw.strip().lower() in _DISABLED_VALUES:
        return ""
    cleaned = (raw or DEFAULT_LUCAGATE_URL).strip().rstrip("/")
    low = cleaned.lower()
    for suffix in ("/api/free/v1/chat/completions", "/api/free/v1/info", "/api/free/v1", "/v1/chat/completions", "/v1"):
        if low.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].rstrip("/")
            break
    parsed = urlparse(cleaned)
    return cleaned if parsed.scheme in ("http", "https") and parsed.hostname else ""


def lucagate_api_key() -> str:
    if lucagate_url() == DEFAULT_LUCAGATE_URL:
        return ""
    return (os.getenv("LUCAGATE_API_KEY") or os.getenv("GATEWAY_API_KEY") or "").strip()


def free_lucagate_connection() -> Connection:
    return Connection("lucagate", "lucagate", "lucia", base_url=lucagate_url())


def resolve_connection() -> Connection:
    """Only two active AI pathways: explicit BYOK or default LucaGate (plus offline fallback)."""
    store = get_provider_store()
    if is_public_mode():
        return free_lucagate_connection() if lucagate_url() else Connection("offline")
    mode = store.get_mode()
    active = store.get_active_provider()
    if mode == "byok" and active and active != "triad":
        key, _ = store.resolve_api_key(active)
        if active == "lucagate" and not key:
            return free_lucagate_connection() if lucagate_url() else Connection("offline")
        if key or active in ("ollama", "custom"):
            entry = store.get_provider_entry(active)
            return Connection(
                "byok",
                active,
                store.get_active_model() or entry["model"],
                base_url=entry["base_url"] if active in ("ollama", "custom", "lucagate") else "",
            )
    if lucagate_url():
        return free_lucagate_connection()
    return Connection("offline")


_TRANSIENT_RETRY_DELAYS = (0.3, 0.8)
_TRANSIENT_HTTP_ERRORS = (httpx.ConnectError, httpx.ReadError, httpx.TimeoutException, httpx.RemoteProtocolError)


async def _get_with_transient_retry(url: str, timeout: httpx.Timeout) -> httpx.Response:
    """GET helper retrying up to 3 attempts on transient connect/read/timeout errors or 502/503/504."""
    last_exc: Optional[Exception] = None
    max_attempts = len(_TRANSIENT_RETRY_DELAYS) + 1
    for attempt in range(max_attempts):
        try:
            async with _create_async_client(timeout) as client:
                resp = await client.get(url)
            if resp.status_code in (502, 503, 504) and attempt < max_attempts - 1:
                await asyncio.sleep(_TRANSIENT_RETRY_DELAYS[attempt])
                continue
            return resp
        except _TRANSIENT_HTTP_ERRORS as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                await asyncio.sleep(_TRANSIENT_RETRY_DELAYS[attempt])
                continue
            raise
    assert last_exc is not None
    raise last_exc


async def check_lucagate_health(force: bool = False) -> Dict[str, Any]:
    global _LUCAGATE_HEALTH_CACHE
    base = lucagate_url()
    if not base:
        return {"configured": False, "reachable": False, "url": "", "detail": "LucaGate is disabled.", "models": []}
    now = time.monotonic()
    if not force and _LUCAGATE_HEALTH_CACHE is not None:
        cached_base, cached_at, ttl_s, cached_res = _LUCAGATE_HEALTH_CACHE
        if cached_base == base and (now - cached_at) < ttl_s:
            return dict(cached_res)

    timeout = httpx.Timeout(4.0, connect=2.5)
    info_url = f"{base}/api/free/v1/info"
    info_error = ""
    has_key = bool(lucagate_api_key())
    result: Optional[Dict[str, Any]] = None

    try:
        resp = await _get_with_transient_retry(info_url, timeout)
        if resp.status_code == 200:
            data = resp.json() if resp.content else {}
            models = [str(m) for m in (data.get("models") or []) if isinstance(m, str)] if isinstance(data, dict) else []
            available = isinstance(data, dict) and data.get("available") is True
            if available:
                result = {
                    "configured": True,
                    "reachable": True,
                    "url": base,
                    "detail": "Free LucaGate is reachable.",
                    "models": models or ["lucia"],
                }
            elif not has_key:
                result = {
                    "configured": True,
                    "reachable": False,
                    "url": base,
                    "detail": "LucaGate is online but has no free providers.",
                    "models": models or ["lucia"],
                }
            else:
                info_error = "Free info unavailable; checking /health."
        else:
            info_error = f"HTTP {resp.status_code} from /api/free/v1/info"
    except (httpx.HTTPError, ValueError, OSError, RuntimeError, ImportError) as exc:
        info_error = f"{type(exc).__name__} on /api/free/v1/info"

    if result is None:
        health_url = f"{base}/health"
        try:
            hresp = await _get_with_transient_retry(health_url, timeout)
            if hresp.status_code == 200:
                hdata = hresp.json() if hresp.content else {}
                ok = isinstance(hdata, dict) and hdata.get("ok") is True
                # A process can be healthy while the unkeyed completion route
                # is disabled. Its free-info response is the source of truth.
                reachable = ok and has_key
                raw_models = hdata.get("models") if isinstance(hdata, dict) else None
                models = (
                    [str(m) for m in raw_models if isinstance(m, str)]
                    if isinstance(raw_models, list) and raw_models
                    else ["lucia", "lucia-builder", "lucia-analyst", "lucia-math"]
                )
                result = {
                    "configured": True,
                    "reachable": bool(reachable),
                    "url": base,
                    "detail": (
                        "Free LucaGate is reachable."
                        if reachable
                        else f"LucaGate health check did not report free access ({info_error or 'unavailable'})."
                    ),
                    "models": models if reachable else [],
                }
            else:
                result = {
                    "configured": True,
                    "reachable": False,
                    "url": base,
                    "detail": f"LucaGate returned HTTP {hresp.status_code} ({info_error}).",
                    "models": [],
                }
        except (httpx.HTTPError, ValueError, OSError, RuntimeError, ImportError) as exc:
            detail_err = f"{type(exc).__name__}"
            if info_error:
                detail_err = f"{detail_err}; {info_error}"
            result = {
                "configured": True,
                "reachable": False,
                "url": base,
                "detail": f"Free LucaGate is unreachable ({detail_err}).",
                "models": [],
            }

    ttl = _LUCAGATE_REACHABLE_TTL_S if result.get("reachable") else _LUCAGATE_UNREACHABLE_TTL_S
    _LUCAGATE_HEALTH_CACHE = (base, time.monotonic(), ttl, dict(result))
    return dict(result)


def _extract_choice_text(msg: Dict[str, Any]) -> str:
    text = str(msg.get("content") or "").strip()
    if text:
        return text
    rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    if rc:
        return rc
    details = msg.get("reasoning_details")
    if isinstance(details, list):
        return " ".join(
            str(item.get("text") or "")
            for item in details
            if isinstance(item, dict)
        ).strip()
    return ""


async def _lucagate_complete(
    role: str,
    system: str,
    user: str,
    history: List[Dict[str, str]],
    effort: Optional[str],
    max_tokens: int,
    timeout_s: float,
) -> Dict[str, Any]:
    del effort
    base = lucagate_url()
    if not base:
        return {"ok": False, "text": "", "model": "", "error": "LucaGate is disabled.", "error_kind": "disabled"}
    model = LUCAGATE_ROLE_MODELS.get(role, "lucia")
    messages = [{"role": "system", "content": system}]
    messages.extend(
        {"role": t["role"], "content": str(t.get("content") or "")}
        for t in history
        if t.get("role") in ("user", "assistant") and t.get("content")
    )
    messages.append({"role": "user", "content": user})
    raw_max_tokens = int(max_tokens)
    eff_max_tokens = max(256, raw_max_tokens) if raw_max_tokens <= 256 else max(1024, raw_max_tokens)
    payload = {"model": model, "messages": messages, "temperature": 0.25, "max_tokens": eff_max_tokens}
    key = lucagate_api_key()
    url = f"{base}/v1/chat/completions" if key else f"{base}/api/free/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    timeout = httpx.Timeout(timeout_s + 15.0, connect=10.0)
    last_err: Dict[str, Any] = {
        "ok": False,
        "text": "",
        "model": model,
        "error": "LucaGate is unreachable.",
        "error_kind": "lucagate_unreachable",
        "status_code": None,
    }
    max_attempts = len(_TRANSIENT_RETRY_DELAYS) + 1
    for attempt in range(max_attempts):
        try:
            async with _create_async_client(timeout) as client:
                resp = await client.post(url, json=payload, headers=headers)
            if resp.status_code == 429:
                return {
                    "ok": False,
                    "text": "",
                    "model": model,
                    "error": "Free Lucia is at the 1,000,000 token per minute limit. Try again shortly.",
                    "error_kind": "quota",
                    "status_code": 429,
                }
            if resp.status_code in (502, 503, 504) and attempt < max_attempts - 1:
                await asyncio.sleep(_TRANSIENT_RETRY_DELAYS[attempt])
                continue
            if resp.status_code >= 400:
                return {
                    "ok": False,
                    "text": "",
                    "model": model,
                    "error": f"LucaGate returned HTTP {resp.status_code}.",
                    "error_kind": "lucagate_http_error",
                    "status_code": resp.status_code,
                }
            data = resp.json()
            choices = data.get("choices") or []
            msg = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
            text = _extract_choice_text(msg if isinstance(msg, dict) else {})
            resolved = resp.headers.get("X-LucaGate-Model") or (data.get("lucagate") or {}).get("resolved_model") or model
            if text:
                _mark_lucagate_reachable(base)
            return {
                "ok": bool(text),
                "text": text,
                "model": str(resolved),
                "error": "" if text else "Empty reply",
                "error_kind": "" if text else "upstream",
                "status_code": resp.status_code,
            }
        except _TRANSIENT_HTTP_ERRORS as exc:
            last_err = {
                "ok": False,
                "text": "",
                "model": model,
                "error": f"LucaGate is unreachable ({type(exc).__name__}).",
                "error_kind": "lucagate_unreachable",
                "status_code": None,
            }
            if attempt < max_attempts - 1:
                await asyncio.sleep(_TRANSIENT_RETRY_DELAYS[attempt])
                continue
        except (httpx.HTTPError, ValueError, OSError, RuntimeError, ImportError) as exc:
            return {
                "ok": False,
                "text": "",
                "model": model,
                "error": f"LucaGate is unreachable ({type(exc).__name__}).",
                "error_kind": "lucagate_unreachable",
                "status_code": None,
            }
    return last_err


async def complete(
    connection: Connection,
    role: str,
    *,
    system_prompt: str,
    user_prompt: str,
    history: Optional[List[Dict[str, str]]] = None,
    effort: Optional[str] = None,
    max_tokens: int = 2000,
    timeout_s: float = 60.0,
) -> Dict[str, Any]:
    history = history or []
    if connection.kind == "lucagate":
        return await _lucagate_complete(role, system_prompt, user_prompt, history, effort, max_tokens, timeout_s)
    return await chat_completion(
        provider=connection.provider,
        model=connection.model or None,
        base_url=connection.base_url or None,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        history=history,
        reasoning_effort=effort,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )
