"""Where Lucia's reasoning comes from.

lucagate the default: LucaGate spends the owner's free-tier keys (both local/desktop and hosted)
byok     one provider the user chose with their own key (or local Ollama / custom endpoint)
triad    legacy multi-key NVIDIA / OpenRouter fallback when configured
local    auto-detected local Ollama / LM Studio OpenAI-compatible runtime
relay    legacy hosted relay, now a LucaGate proxy for older desktop builds
offline  no model reachable; Lucia runs its built-in local assistant & commands
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from backend.ai.model_routes import available_routes, call_role, paid_allowed_on_server
from backend.ai.providers import chat_completion, get_provider_store
from backend.config import is_public_mode

DEFAULT_RELAY_URL = "https://dronelab-web.lucaf.me"
DEFAULT_LUCAGATE_URL = "https://lucialuka-lucagate.hf.space"
RELAY_URL_FILE = Path(__file__).with_name("relay_url.txt")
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
_RELAY_STRIP_SUFFIXES = (
    "/api/relay/v1/chat",
    "/api/relay/v1/info",
    "/api/relay/v1",
    "/api/ai/relay/chat",
    "/api/ai/relay/info",
    "/api/ai/relay",
    "/v1/chat/completions",
)

_OTHER_BYOK_ORDER = ("anthropic", "openai", "gemini", "deepseek", "qwen")

_RELAY_HEALTH_TTL_S = 60.0
_RELAY_DEAD_TTL_S = 180.0
_RELAY_HEALTH_CACHE: Optional[Tuple[str, float, float, Dict[str, Any]]] = None

_LUCAGATE_REACHABLE_TTL_S = 60.0
_LUCAGATE_UNREACHABLE_TTL_S = 8.0
_LUCAGATE_HEALTH_CACHE: Optional[Tuple[str, float, float, Dict[str, Any]]] = None

_LOCAL_LLM_TTL_S = 60.0
_LOCAL_LLM_CACHE: Optional[Tuple[float, Optional["Connection"]]] = None
_RAW_ASYNC_CLIENT = httpx.AsyncClient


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


def _local_async_client(timeout: httpx.Timeout) -> httpx.AsyncClient:
    """Loopback-only HTTP client with trust_env=False so system proxies never hijack localhost."""
    return _RAW_ASYNC_CLIENT(timeout=timeout, trust_env=False)

_EMBED_TOKENS = ("embed", "bge-", "e5-", "minilm", "rerank", "text-embedding")
_PREFERRED_CHAT_TOKENS = ("qwen", "deepseek", "llama", "gemma", "mistral", "codestral", "phi", "nemotron", "gpt", "claude")


def clear_relay_health_cache() -> None:
    """Clear cached relay reachability probe (used by tests)."""
    global _RELAY_HEALTH_CACHE
    _RELAY_HEALTH_CACHE = None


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


def clear_local_llm_cache() -> None:
    """Clear cached local Ollama/LM Studio discovery result (used by tests)."""
    global _LOCAL_LLM_CACHE
    _LOCAL_LLM_CACHE = None


def normalize_relay_url(raw: str) -> str:
    """Normalize a relay base URL and strip accidentally appended endpoint paths."""
    cleaned = (raw or "").strip().rstrip("/")
    if cleaned.lower() in _DISABLED_VALUES:
        return ""
    low = cleaned.lower()
    for suffix in _RELAY_STRIP_SUFFIXES:
        if low.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].rstrip("/")
            break
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    return cleaned


def relay_urls() -> List[str]:
    """Return ordered normalized relay base URLs (empty if relay is disabled)."""
    raw_env = os.getenv("DRONELAB_LUCIA_RELAY_URL")
    if raw_env is not None:
        stripped = raw_env.strip()
        if stripped.lower() in _DISABLED_VALUES:
            return []
        raw_items = [part for part in stripped.split(",") if part.strip()]
    else:
        try:
            baked = RELAY_URL_FILE.read_text(encoding="utf-8").strip()
        except OSError:
            baked = ""
        if baked.lower() in ("off", "none", "0", "false", "disabled"):
            return []
        base = baked or DEFAULT_RELAY_URL
        raw_items = [part for part in base.split(",") if part.strip()]

    extra = os.getenv("DRONELAB_LUCIA_RELAY_FALLBACK_URLS", "").strip()
    if extra and extra.lower() not in _DISABLED_VALUES:
        raw_items.extend(part for part in extra.split(",") if part.strip())

    out: List[str] = []
    for item in raw_items:
        norm = normalize_relay_url(item)
        if norm and norm not in out:
            out.append(norm)
    return out


def relay_url() -> str:
    """Env var wins, then a URL baked in at build time, then the default host."""
    urls = relay_urls()
    return urls[0] if urls else ""


def _relay_cache_key(urls: List[str]) -> str:
    return ",".join(urls)


def cached_relay_health() -> Optional[Dict[str, Any]]:
    """Non-blocking read of cached relay health for the current relay URL(s)."""
    urls = relay_urls()
    if not urls or _RELAY_HEALTH_CACHE is None:
        return None
    cached_key, cached_at, ttl_s, cached_res = _RELAY_HEALTH_CACHE
    if cached_key == _relay_cache_key(urls) and (time.monotonic() - cached_at) < ttl_s:
        return dict(cached_res)
    return None


def mark_relay_unhealthy(
    url: str,
    detail: str,
    *,
    status_code: Optional[int] = None,
    error_kind: str = "relay_unreachable",
) -> None:
    """Cache an observed relay failure immediately so subsequent turns don't hammer a dead host."""
    global _RELAY_HEALTH_CACHE
    urls = relay_urls()
    key = _relay_cache_key(urls) if urls else normalize_relay_url(url)
    if not key:
        return
    ttl = _RELAY_DEAD_TTL_S if status_code == 404 else _RELAY_HEALTH_TTL_S
    _RELAY_HEALTH_CACHE = (
        key,
        time.monotonic(),
        ttl,
        {
            "configured": True,
            "reachable": False,
            "url": url or (urls[0] if urls else ""),
            "detail": detail,
            "models": [],
            "status_code": status_code,
            "error_kind": error_kind,
        },
    )


async def check_relay_health(force: bool = False) -> Dict[str, Any]:
    """Cached async probe of GET {relay_url}/api/relay/v1/info (3s timeout, TTL cached)."""
    global _RELAY_HEALTH_CACHE
    urls = relay_urls()
    if not urls:
        return {
            "configured": False,
            "reachable": False,
            "url": "",
            "detail": "Relay is disabled.",
            "models": [],
            "status_code": None,
            "error_kind": "disabled",
        }
    key = _relay_cache_key(urls)
    now = time.monotonic()
    if not force and _RELAY_HEALTH_CACHE is not None:
        cached_key, cached_at, ttl_s, cached_res = _RELAY_HEALTH_CACHE
        if cached_key == key and (now - cached_at) < ttl_s:
            return dict(cached_res)

    last_result: Optional[Dict[str, Any]] = None
    ttl = _RELAY_HEALTH_TTL_S

    for url in urls:
        info_url = f"{url}/api/relay/v1/info"
        try:
            async with _create_async_client(3.0) as client:
                resp = await client.get(info_url)
            if resp.status_code == 200:
                data = resp.json() if resp.content else {}
                enabled = isinstance(data, dict) and data.get("enabled") is True
                available = isinstance(data, dict) and bool(data.get("available", False))
                models = [str(m) for m in (data.get("models") or []) if isinstance(m, str)] if isinstance(data, dict) else []
                if enabled and available:
                    result: Dict[str, Any] = {
                        "configured": True,
                        "reachable": True,
                        "url": url,
                        "detail": "Hosted relay is reachable.",
                        "models": models,
                        "status_code": 200,
                        "error_kind": "",
                    }
                    _RELAY_HEALTH_CACHE = (key, now, _RELAY_HEALTH_TTL_S, result)
                    return dict(result)
                last_result = {
                    "configured": True,
                    "reachable": False,
                    "url": url,
                    "detail": "Hosted relay is online but has no available models.",
                    "models": models,
                    "status_code": 200,
                    "error_kind": "relay_no_models",
                }
            elif resp.status_code == 404:
                ttl = _RELAY_DEAD_TTL_S
                last_result = {
                    "configured": True,
                    "reachable": False,
                    "url": url,
                    "detail": (
                        f"Hosted relay returned HTTP 404 at {info_url}. "
                        "Built-in local assistant is active; use Default (LucaGate), add a BYOK API key, or run local Ollama for full AI."
                    ),
                    "models": [],
                    "status_code": 404,
                    "error_kind": "relay_404",
                }
            else:
                last_result = {
                    "configured": True,
                    "reachable": False,
                    "url": url,
                    "detail": f"Hosted relay returned HTTP {resp.status_code} at {info_url}.",
                    "models": [],
                    "status_code": resp.status_code,
                    "error_kind": "relay_http_error",
                }
        except (httpx.HTTPError, ValueError, OSError, RuntimeError, ImportError) as exc:
            last_result = {
                "configured": True,
                "reachable": False,
                "url": url,
                "detail": f"Hosted relay is unreachable ({type(exc).__name__}).",
                "models": [],
                "status_code": None,
                "error_kind": "relay_network_error",
            }

    assert last_result is not None
    _RELAY_HEALTH_CACHE = (key, now, ttl, last_result)
    return dict(last_result)


def short_model(model: str) -> str:
    return (model or "").split("/")[-1].replace(":free", "")


@dataclass
class Connection:
    kind: str
    provider: str = ""
    model: str = ""
    base_url: str = ""

    @property
    def uses_triad(self) -> bool:
        return self.kind in ("triad", "relay", "lucagate")


def local_llm_autodetect_enabled() -> bool:
    if is_public_mode():
        return False
    raw = os.getenv("DRONELAB_LOCAL_LLM_AUTODETECT", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def _pick_chat_model(names: List[str]) -> str:
    usable = [n.strip() for n in names if isinstance(n, str) and n.strip()]
    non_embed = [n for n in usable if not any(tok in n.lower() for tok in _EMBED_TOKENS)]
    pool = non_embed or usable
    if not pool:
        return ""
    for pref in _PREFERRED_CHAT_TOKENS:
        for name in pool:
            if pref in name.lower():
                return name
    return pool[0]


async def probe_local_llm(force: bool = False) -> Optional[Connection]:
    """Fast loopback auto-discovery for running local Ollama or LM Studio servers."""
    global _LOCAL_LLM_CACHE
    if not local_llm_autodetect_enabled():
        return None
    now = time.monotonic()
    if not force and _LOCAL_LLM_CACHE is not None:
        cached_at, cached_conn = _LOCAL_LLM_CACHE
        if (now - cached_at) < _LOCAL_LLM_TTL_S:
            return cached_conn

    found: Optional[Connection] = None
    timeout = httpx.Timeout(0.6, connect=0.35)
    try:
        async with _local_async_client(timeout) as client:
            # 1. Explicit DRONELAB_LOCAL_LLM_URL override (OpenAI-compatible)
            custom_local = (os.getenv("DRONELAB_LOCAL_LLM_URL") or "").strip().rstrip("/")
            if custom_local:
                models_url = f"{custom_local}/models" if custom_local.endswith("/v1") else f"{custom_local}/v1/models"
                base = custom_local if custom_local.endswith("/v1") else f"{custom_local}/v1"
                try:
                    resp = await client.get(models_url)
                    if resp.status_code == 200:
                        data = resp.json()
                        ids = [str(m.get("id") or "") for m in (data.get("data") or []) if isinstance(m, dict)]
                        model_id = _pick_chat_model(ids)
                        if model_id:
                            found = Connection("local", "custom", model_id, base_url=base)
                except (httpx.HTTPError, ValueError):
                    pass

            # 2. Ollama default loopback (127.0.0.1:11434)
            if found is None:
                try:
                    resp = await client.get("http://127.0.0.1:11434/api/tags")
                    if resp.status_code == 200:
                        data = resp.json()
                        names = [str(m.get("name") or "") for m in (data.get("models") or []) if isinstance(m, dict)]
                        model_name = _pick_chat_model(names)
                        if model_name:
                            found = Connection("local", "ollama", model_name, base_url="http://127.0.0.1:11434/v1")
                except (httpx.HTTPError, ValueError):
                    pass

            # 3. LM Studio / local OpenAI-compatible server (127.0.0.1:1234)
            if found is None:
                try:
                    resp = await client.get("http://127.0.0.1:1234/v1/models")
                    if resp.status_code == 200:
                        data = resp.json()
                        ids = [str(m.get("id") or "") for m in (data.get("data") or []) if isinstance(m, dict)]
                        model_id = _pick_chat_model(ids)
                        if model_id:
                            found = Connection("local", "custom", model_id, base_url="http://127.0.0.1:1234/v1")
                except (httpx.HTTPError, ValueError):
                    pass
    except Exception:
        found = None

    _LOCAL_LLM_CACHE = (now, found)
    return found


def _configured_other_byok_connections() -> List[Connection]:
    """Find non-triad providers with an API key (saved or env) or explicitly saved local endpoint."""
    store = get_provider_store()
    out: List[Connection] = []
    for p in _OTHER_BYOK_ORDER:
        key, _ = store.resolve_api_key(p)
        if key:
            entry = store.get_provider_entry(p)
            out.append(Connection("byok", p, entry["model"]))
    saved_map = store._state.get("providers", {}) if isinstance(store._state, dict) else {}
    for p in ("ollama", "custom"):
        saved = saved_map.get(p) if isinstance(saved_map, dict) else None
        if isinstance(saved, dict) and (saved.get("base_url") or saved.get("model")):
            entry = store.get_provider_entry(p)
            out.append(Connection("byok", p, entry["model"], base_url=entry["base_url"]))
    return out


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
    return cleaned


def lucagate_api_key() -> str:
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
    if relay_url():
        return Connection("relay")
    return Connection("offline")


def resolve_fallback_connections(exclude: Optional[Connection] = None) -> List[Connection]:
    """Return locally configured fallback connections after an explicit BYOK choice."""
    if is_public_mode():
        return []
    store = get_provider_store()
    if store.get_mode() != "byok":
        return []
    candidates: List[Connection] = []
    seen = set()

    def _add(conn: Connection) -> None:
        key = (conn.kind, conn.provider)
        if exclude and (conn.kind, conn.provider) == (exclude.kind, exclude.provider):
            return
        if key not in seen:
            seen.add(key)
            candidates.append(conn)

    active = store.get_active_provider()
    if active and active not in ("triad", "lucagate"):
        api_key, _ = store.resolve_api_key(active)
        if api_key or active in ("ollama", "custom"):
            entry = store.get_provider_entry(active)
            _add(
                Connection(
                    "byok",
                    active,
                    store.get_active_model() or entry["model"],
                    base_url=entry["base_url"] if active in ("ollama", "custom") else "",
                )
            )

    if available_routes("builder", allow_paid=paid_allowed_on_server()):
        _add(Connection("triad"))

    for conn in _configured_other_byok_connections():
        _add(conn)

    # If the user was on a single NVIDIA or OpenRouter BYOK key and it failed, also allow the sibling provider directly.
    for p in ("openrouter", "nvidia"):
        api_key, _ = store.resolve_api_key(p)
        if api_key:
            _add(Connection("byok", p, store.get_provider_entry(p)["model"]))

    return candidates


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

    timeout = httpx.Timeout(10.0, connect=6.0)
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
                free_ok = isinstance(hdata, dict) and (
                    hdata.get("free_lucia") is True or hdata.get("gateway_key_configured") is True
                )
                reachable = ok and (has_key or free_ok)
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


async def _relay_complete(
    role: str,
    system: str,
    user: str,
    history: List[Dict[str, str]],
    effort: Optional[str],
    max_tokens: int,
    timeout_s: float,
) -> Dict[str, Any]:
    urls = relay_urls()
    if not urls:
        return {
            "ok": False,
            "text": "",
            "model": "",
            "error": "The free Lucia relay is disabled.",
            "error_kind": "disabled",
            "status_code": None,
        }

    payload = {
        "role": role,
        "system": system,
        "messages": [*history, {"role": "user", "content": user}],
        "effort": effort or "medium",
        "max_tokens": max_tokens,
    }
    last_err: Dict[str, Any] = {
        "ok": False,
        "text": "",
        "model": "",
        "error": "The free Lucia service is unreachable.",
        "error_kind": "relay_unreachable",
        "status_code": None,
    }

    for base in urls:
        url = f"{base}/api/relay/v1/chat"
        # Retry once ONLY on transient 502/503/504 or timeout; never retry permanent 404/429.
        for attempt in range(2):
            try:
                async with _create_async_client(httpx.Timeout(timeout_s + 10, connect=6.0)) as client:
                    resp = await client.post(url, json=payload)
                if resp.status_code == 429:
                    return {
                        "ok": False,
                        "text": "",
                        "model": "",
                        "error": "The free Lucia quota is used up for now. Try again later or add your own key.",
                        "error_kind": "quota",
                        "status_code": 429,
                    }
                if resp.status_code == 404:
                    detail = "The free Lucia relay returned HTTP 404 (not found / unreachable)."
                    mark_relay_unhealthy(base, detail, status_code=404, error_kind="relay_404")
                    last_err = {
                        "ok": False,
                        "text": "",
                        "model": "",
                        "error": detail,
                        "error_kind": "relay_404",
                        "status_code": 404,
                    }
                    break
                if resp.status_code in (502, 503, 504) and attempt == 0:
                    await asyncio.sleep(0.3)
                    continue
                resp.raise_for_status()
                data = resp.json()
                text = str(data.get("text") or "")
                return {
                    "ok": bool(data.get("ok") and text),
                    "text": text,
                    "model": str(data.get("model") or ""),
                    "error": str(data.get("error") or "Empty reply"),
                    "error_kind": "" if (data.get("ok") and text) else "upstream",
                    "status_code": resp.status_code,
                }
            except (httpx.TimeoutException, httpx.RemoteProtocolError) as exc:
                if attempt == 0:
                    await asyncio.sleep(0.3)
                    continue
                detail = f"The free Lucia service timed out ({type(exc).__name__})."
                mark_relay_unhealthy(base, detail, status_code=None, error_kind="relay_unreachable")
                last_err = {
                    "ok": False,
                    "text": "",
                    "model": "",
                    "error": detail,
                    "error_kind": "relay_unreachable",
                    "status_code": None,
                }
            except (httpx.HTTPError, ValueError) as exc:
                status_code = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                detail = f"The free Lucia service is unreachable ({type(exc).__name__})."
                mark_relay_unhealthy(base, detail, status_code=status_code, error_kind="relay_unreachable")
                last_err = {
                    "ok": False,
                    "text": "",
                    "model": "",
                    "error": detail,
                    "error_kind": "relay_unreachable",
                    "status_code": status_code,
                }
                break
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
    if connection.kind == "local":
        return await chat_completion(
            provider=connection.provider or "ollama",
            model=connection.model or None,
            base_url=connection.base_url or None,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            history=history,
            reasoning_effort=None,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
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
