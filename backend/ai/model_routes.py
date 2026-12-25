"""Which models play which role in Lucia's synthesis, with failover.

Shared by the in-app agent (user's own keys) and the hosted relay (owner's keys).
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

from backend.ai.providers import chat_completion, get_provider_store
from backend.config import (
    DEFAULT_NVIDIA_MODEL,
    OPENROUTER_DEEPSEEK_MODEL,
    OPENROUTER_MUSE_MODEL,
    OPENROUTER_NEMOTRON_FALLBACK,
    is_public_mode,
)

NIM = "https://integrate.api.nvidia.com/v1"
OPENROUTER = "https://openrouter.ai/api/v1"

Route = Tuple[str, str, str]

_SUPER: Route = ("nvidia", DEFAULT_NVIDIA_MODEL, NIM)
_SUPER_OR: Route = ("openrouter", OPENROUTER_NEMOTRON_FALLBACK, OPENROUTER)
_LIGHT: Route = ("nvidia", "nvidia/nemotron-3.5-lightning-30b-a3b", NIM)
_LIGHT_OR: Route = ("openrouter", "nvidia/nemotron-3.5-lightning:free", OPENROUTER)
_DEEPSEEK: Route = ("openrouter", OPENROUTER_DEEPSEEK_MODEL, OPENROUTER)
_MUSE: Route = ("openrouter", OPENROUTER_MUSE_MODEL, OPENROUTER)

# Backwards-compatible aliases
_ULTRA: Route = _SUPER
_ULTRA_OR: Route = _SUPER_OR

ROLE_ROUTES: Dict[str, List[Route]] = {
    "analyst": [_DEEPSEEK, _LIGHT, _LIGHT_OR, _SUPER, _SUPER_OR],
    "math": [_SUPER, _SUPER_OR, _LIGHT, _LIGHT_OR, _DEEPSEEK],
    "builder": [_DEEPSEEK, _SUPER, _SUPER_OR, _LIGHT, _LIGHT_OR, _MUSE],
    "critic": [_SUPER, _SUPER_OR, _LIGHT, _LIGHT_OR, _DEEPSEEK],
}

_COOLDOWN_SECONDS = 300.0
_ROUTE_COOLDOWNS: Dict[Route, float] = {}


def clear_route_cooldowns() -> None:
    """Clear the in-memory dead-route failure cooldown cache."""
    _ROUTE_COOLDOWNS.clear()


def _is_on_cooldown(route: Route) -> bool:
    until = _ROUTE_COOLDOWNS.get(route)
    if until is None:
        return False
    if time.monotonic() >= until:
        _ROUTE_COOLDOWNS.pop(route, None)
        return False
    return True


def _should_cooldown(error: str) -> bool:
    low = (error or "").lower()
    return any(tok in low for tok in ("404", "410", "empty", "degraded", "not found", "no endpoints"))


def is_paid(route: Route) -> bool:
    return route in (_DEEPSEEK, _MUSE) and not route[1].endswith(":free")


def paid_allowed_on_server() -> bool:
    """A hosted server spends its owner's money, so paid models are opt-in there."""
    return not is_public_mode() or os.getenv("LUCIA_RELAY_ALLOW_PAID", "0").strip() == "1"


def available_routes(role: str, *, allow_paid: bool = True) -> List[Route]:
    store = get_provider_store()
    out: List[Route] = []
    for route in ROLE_ROUTES.get(role, ROLE_ROUTES["builder"]):
        if not allow_paid and is_paid(route):
            continue
        key, _ = store.resolve_api_key(route[0])
        if key and route not in out:
            out.append(route)
    return out


async def call_role(
    role: str,
    *,
    system_prompt: str,
    user_prompt: str,
    history: Optional[List[Dict[str, str]]] = None,
    effort: Optional[str] = None,
    max_tokens: int = 2000,
    timeout_s: float = 60.0,
    allow_paid: bool = True,
    max_attempts: int = 3,
) -> Dict[str, Any]:
    routes = available_routes(role, allow_paid=allow_paid)
    if not routes:
        return {"ok": False, "text": "", "model": "", "provider": "", "error": "No model is configured."}
    active_routes = [route for route in routes if not _is_on_cooldown(route)]
    if not active_routes:
        return {
            "ok": False,
            "text": "",
            "model": "",
            "provider": "",
            "error": "All configured model routes are temporarily in cooldown after recent errors.",
        }
    attempts = max(max_attempts, len(routes))
    last: Dict[str, Any] = {"ok": False, "text": "", "model": "", "provider": "", "error": "No model is configured."}
    for provider, model, base_url in active_routes[:attempts]:
        route: Route = (provider, model, base_url)
        last = await chat_completion(
            provider=provider,
            model=model,
            base_url=base_url,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            history=history,
            reasoning_effort=effort,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
        if last["ok"]:
            _ROUTE_COOLDOWNS.pop(route, None)
            return last
        if _should_cooldown(str(last.get("error") or "")):
            _ROUTE_COOLDOWNS[route] = time.monotonic() + _COOLDOWN_SECONDS
    return last
