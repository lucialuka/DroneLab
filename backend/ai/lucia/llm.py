"""Where Lucia's reasoning comes from.

triad    the user's own NVIDIA / OpenRouter keys (or server keys when hosted)
byok     one provider the user chose with their own key
oauth    ChatGPT or Gemini sign-in
relay    the hosted DroneLab relay: free, no key on this machine
offline  no model reachable; Lucia falls back to deterministic commands
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from backend.ai.model_routes import available_routes, call_role, paid_allowed_on_server
from backend.ai.oauth import get_oauth_manager
from backend.ai.providers import chat_completion, get_provider_store
from backend.config import is_public_mode

DEFAULT_RELAY_URL = "https://dronelab-web.lucaf.me"
RELAY_URL_FILE = Path(__file__).with_name("relay_url.txt")

ROLE_NAMES = {
    "analyst": "DeepSeek-V4.1-Flash",
    "math": "Nemotron 3.5 Super VL",
    "builder": "DeepSeek-V4.1-Flash",
    "critic": "Nemotron 3.5 Super VL",
}

_RELAY_HEALTH_TTL_S = 60.0
_RELAY_HEALTH_CACHE: Optional[Tuple[str, float, Dict[str, Any]]] = None


def clear_relay_health_cache() -> None:
    """Clear cached relay reachability probe (used by tests)."""
    global _RELAY_HEALTH_CACHE
    _RELAY_HEALTH_CACHE = None


def relay_url() -> str:
    """Env var wins, then a URL baked in at build time, then the default host."""
    raw = os.getenv("DRONELAB_LUCIA_RELAY_URL")
    if raw is None:
        try:
            raw = RELAY_URL_FILE.read_text(encoding="utf-8")
        except OSError:
            raw = ""
        raw = raw.strip() or DEFAULT_RELAY_URL
    raw = raw.strip().rstrip("/")
    if raw.lower() in ("", "off", "none", "0"):
        return ""
    return raw


async def check_relay_health(force: bool = False) -> Dict[str, Any]:
    """Cached async probe of GET {relay_url}/api/relay/v1/info (3s timeout, 60s TTL)."""
    global _RELAY_HEALTH_CACHE
    url = relay_url()
    if not url:
        return {
            "configured": False,
            "reachable": False,
            "url": "",
            "detail": "Relay is disabled.",
            "models": [],
        }
    now = time.monotonic()
    if not force and _RELAY_HEALTH_CACHE is not None:
        cached_url, cached_at, cached_res = _RELAY_HEALTH_CACHE
        if cached_url == url and (now - cached_at) < _RELAY_HEALTH_TTL_S:
            return dict(cached_res)

    info_url = f"{url}/api/relay/v1/info"
    result: Dict[str, Any]
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(info_url)
        if resp.status_code == 200:
            data = resp.json() if resp.content else {}
            enabled = bool(data.get("enabled", True))
            available = bool(data.get("available", True))
            models = [str(m) for m in (data.get("models") or []) if isinstance(m, str)]
            if enabled and available:
                result = {
                    "configured": True,
                    "reachable": True,
                    "url": url,
                    "detail": "Hosted relay is reachable.",
                    "models": models,
                }
            else:
                result = {
                    "configured": True,
                    "reachable": False,
                    "url": url,
                    "detail": "Hosted relay is online but has no available models.",
                    "models": models,
                }
        elif resp.status_code == 404:
            result = {
                "configured": True,
                "reachable": False,
                "url": url,
                "detail": f"Hosted relay returned HTTP 404 at {info_url}. Configure local API keys, OAuth, or DRONELAB_LUCIA_RELAY_URL.",
                "models": [],
            }
        else:
            result = {
                "configured": True,
                "reachable": False,
                "url": url,
                "detail": f"Hosted relay returned HTTP {resp.status_code} at {info_url}.",
                "models": [],
            }
    except (httpx.HTTPError, ValueError) as exc:
        result = {
            "configured": True,
            "reachable": False,
            "url": url,
            "detail": f"Hosted relay is unreachable ({type(exc).__name__}).",
            "models": [],
        }

    _RELAY_HEALTH_CACHE = (url, now, result)
    return dict(result)


def short_model(model: str) -> str:
    return (model or "").split("/")[-1].replace(":free", "")


@dataclass
class Connection:
    kind: str
    provider: str = ""
    model: str = ""

    @property
    def uses_triad(self) -> bool:
        return self.kind in ("triad", "relay")


def _connected_oauth_providers() -> List[str]:
    if is_public_mode():
        return []
    status = get_oauth_manager().get_public_status()
    return [p for p in ("openai_codex", "google_gemini") if status.get(p, {}).get("connected")]


def resolve_connection() -> Connection:
    """Priority: BYOK -> OAuth -> Triad keys -> connected OAuth fallback -> Relay -> Offline."""
    store = get_provider_store()
    has_triad_keys = bool(available_routes("builder", allow_paid=paid_allowed_on_server()))
    if is_public_mode():
        return Connection("triad" if has_triad_keys else "offline")
    mode = store.get_mode()
    active = store.get_active_provider()
    if mode == "byok" and active != "triad":
        key, _ = store.resolve_api_key(active)
        if key or active in ("ollama", "custom"):
            return Connection("byok", active, store.get_active_model() or store.get_provider_entry(active)["model"])
    if mode == "oauth" and active in ("openai_codex", "google_gemini"):
        status = get_oauth_manager().get_public_status().get(active, {})
        if status.get("connected"):
            return Connection("oauth", active, store.get_active_model())
    if has_triad_keys:
        return Connection("triad")
    connected_oauth = _connected_oauth_providers()
    if connected_oauth:
        return Connection("oauth", connected_oauth[0], "")
    if relay_url():
        return Connection("relay")
    return Connection("offline")


def resolve_fallback_connections(exclude: Optional[Connection] = None) -> List[Connection]:
    """Return locally configured non-relay fallback connections (BYOK, OAuth, Triad)."""
    if is_public_mode():
        return []
    store = get_provider_store()
    candidates: List[Connection] = []
    seen = set()

    def _add(conn: Connection) -> None:
        key = (conn.kind, conn.provider, conn.model)
        if exclude and (conn.kind, conn.provider) == (exclude.kind, exclude.provider):
            return
        if key not in seen:
            seen.add(key)
            candidates.append(conn)

    active = store.get_active_provider()
    if active and active not in ("triad", "openai_codex", "google_gemini"):
        api_key, _ = store.resolve_api_key(active)
        if api_key or active in ("ollama", "custom"):
            _add(Connection("byok", active, store.get_active_model() or store.get_provider_entry(active)["model"]))

    for oauth_p in _connected_oauth_providers():
        _add(Connection("oauth", oauth_p, store.get_active_model() if active == oauth_p else ""))

    if available_routes("builder", allow_paid=paid_allowed_on_server()):
        _add(Connection("triad"))

    return candidates


async def _relay_complete(role: str, system: str, user: str, history: List[Dict[str, str]], effort: Optional[str], max_tokens: int, timeout_s: float) -> Dict[str, Any]:
    url = f"{relay_url()}/api/relay/v1/chat"
    payload = {
        "role": role,
        "system": system,
        "messages": [*history, {"role": "user", "content": user}],
        "effort": effort or "medium",
        "max_tokens": max_tokens,
    }
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s + 10, connect=8.0)) as client:
            resp = await client.post(url, json=payload)
        if resp.status_code == 429:
            return {"ok": False, "text": "", "model": "", "error": "The free Lucia quota is used up for now. Try again later or add your own key."}
        if resp.status_code == 404:
            return {"ok": False, "text": "", "model": "", "error": "The free Lucia relay returned HTTP 404 (not found / unreachable)."}
        resp.raise_for_status()
        data = resp.json()
        text = str(data.get("text") or "")
        return {"ok": bool(data.get("ok") and text), "text": text, "model": str(data.get("model") or ""), "error": str(data.get("error") or "Empty reply")}
    except (httpx.HTTPError, ValueError) as exc:
        return {"ok": False, "text": "", "model": "", "error": f"The free Lucia service is unreachable ({type(exc).__name__})."}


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
    if connection.kind == "relay":
        return await _relay_complete(role, system_prompt, user_prompt, history, effort, max_tokens, timeout_s)
    if connection.kind == "triad":
        return await call_role(
            role,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            history=history,
            effort=effort,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            allow_paid=paid_allowed_on_server(),
        )
    provider, bearer = connection.provider, None
    oauth_provider: Optional[str] = None
    oauth_meta: Optional[Dict[str, Any]] = None
    if connection.kind == "oauth":
        oauth_provider = provider
        try:
            oauth = get_oauth_manager()
            bearer = await oauth.get_access_token(provider)
            oauth_meta = oauth.get_oauth_metadata(provider)
        except Exception as exc:
            return {"ok": False, "text": "", "model": "", "error": f"Sign-in expired ({type(exc).__name__}). Sign in again."}
        if not bearer:
            return {"ok": False, "text": "", "model": "", "error": f"{provider} sign-in has no valid token. Sign in again."}
        provider = "openai" if provider == "openai_codex" else "gemini"
    return await chat_completion(
        provider=provider,
        model=connection.model or None,
        oauth_bearer=bearer,
        oauth_provider=oauth_provider,
        oauth_meta=oauth_meta,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        history=history,
        reasoning_effort=effort,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )
