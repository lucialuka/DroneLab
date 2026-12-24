"""Which models play which role in Lucia's synthesis, with failover.

Shared by the in-app agent (user's own keys) and the hosted relay (owner's keys).
"""

from __future__ import annotations

import os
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

_ULTRA: Route = ("nvidia", DEFAULT_NVIDIA_MODEL, NIM)
_ULTRA_OR: Route = ("openrouter", OPENROUTER_NEMOTRON_FALLBACK, OPENROUTER)
_LIGHT: Route = ("nvidia", "nvidia/nemotron-3.5-lightning-30b-a3b", NIM)
_LIGHT_OR: Route = ("openrouter", "nvidia/nemotron-3.5-lightning:free", OPENROUTER)
_SUPER: Route = ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b", NIM)
_SUPER_OR: Route = ("openrouter", "nvidia/nemotron-3.5-super-vl:free", OPENROUTER)
_DEEPSEEK: Route = ("openrouter", OPENROUTER_DEEPSEEK_MODEL, OPENROUTER)
_MUSE: Route = ("openrouter", OPENROUTER_MUSE_MODEL, OPENROUTER)

ROLE_ROUTES: Dict[str, List[Route]] = {
    "analyst": [_DEEPSEEK, _LIGHT, _LIGHT_OR, _ULTRA, _ULTRA_OR],
    "math": [_ULTRA, _ULTRA_OR, _SUPER, _LIGHT, _LIGHT_OR],
    "builder": [_MUSE, _DEEPSEEK, _ULTRA, _ULTRA_OR, _SUPER, _SUPER_OR],
    "critic": [_ULTRA, _ULTRA_OR, _SUPER, _LIGHT, _LIGHT_OR],
}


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
    last: Dict[str, Any] = {"ok": False, "text": "", "model": "", "provider": "", "error": "No model is configured."}
    for provider, model, base_url in routes[:max_attempts]:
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
            return last
    return last
