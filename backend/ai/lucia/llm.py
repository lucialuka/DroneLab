"""Where Lucia's reasoning comes from.

triad    the user's own NVIDIA / OpenRouter keys (or server keys when hosted)
byok     one provider the user chose with their own key
oauth    ChatGPT or Gemini sign-in
relay    the hosted DroneLab relay: free, no key on this machine
offline  no model reachable; Lucia falls back to deterministic commands
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from backend.ai.model_routes import available_routes, call_role, paid_allowed_on_server
from backend.ai.oauth import get_oauth_manager
from backend.ai.providers import chat_completion, get_provider_store
from backend.config import is_public_mode

DEFAULT_RELAY_URL = "https://api.dronelab.lucaf.me"
RELAY_URL_FILE = Path(__file__).with_name("relay_url.txt")

ROLE_NAMES = {
    "analyst": "DeepSeek-V4.1-Flash",
    "math": "Nemotron 3 Ultra",
    "builder": "Meta Muse Ember 1.1",
    "critic": "Nemotron 3 Ultra",
}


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


def resolve_connection() -> Connection:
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
    if relay_url():
        return Connection("relay")
    return Connection("offline")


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
    if connection.kind == "oauth":
        try:
            bearer = await get_oauth_manager().get_access_token(provider)
        except Exception as exc:
            return {"ok": False, "text": "", "model": "", "error": f"Sign-in expired ({type(exc).__name__}). Sign in again."}
        provider = "openai" if provider == "openai_codex" else "gemini"
    return await chat_completion(
        provider=provider,
        model=connection.model or None,
        oauth_bearer=bearer,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        history=history,
        reasoning_effort=effort,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )
