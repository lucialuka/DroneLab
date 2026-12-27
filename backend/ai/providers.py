"""Unified async LLM provider registry, BYOK persistence, and smart fallbacks.

Security invariant:
- Raw API keys and OAuth tokens are read/used strictly server-side inside HTTP headers.
- Status payloads and error messages NEVER contain raw secret values.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from backend.config import (
    AUTH_DIR,
    DEFAULT_NVIDIA_MODEL,
    OPENROUTER_DEEPSEEK_MODEL,
    OPENROUTER_MUSE_MODEL,
    OPENROUTER_NEMOTRON_FALLBACK,
    get_env_api_key,
    get_env_key_status,
    mask_secret,
)
from backend.schemas.models import (
    ActuatorSpec,
    BatterySpec,
    BuildingSpec,
    EdgeHardwareTarget,
    EnvironmentSpec,
    IncidentSpec,
    PhysicsParams,
    RewardConfig,
    RobotSpec,
    SensorSuiteSpec,
    TerrainData,
    TreeSpec,
    WaterZoneSpec,
)

PROVIDERS_FILE = AUTH_DIR / "providers.json"

BYOK_DEFAULTS: Dict[str, Dict[str, str]] = {
    "nvidia": {
        "label": "NVIDIA NIM",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "model": DEFAULT_NVIDIA_MODEL,
        "protocol": "openai",
    },
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "model": OPENROUTER_MUSE_MODEL,
        "protocol": "openai",
    },
    "anthropic": {
        "label": "Anthropic Claude",
        "base_url": "https://api.anthropic.com/v1",
        "model": "claude-sonnet-4-20250514",
        "protocol": "anthropic",
    },
    "gemini": {
        "label": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "model": "gemini-2.5-flash",
        "protocol": "gemini",
    },
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4.1-mini",
        "protocol": "openai",
    },
    "deepseek": {
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "protocol": "openai",
    },
    "qwen": {
        "label": "Qwen (DashScope)",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
        "protocol": "openai",
    },
    "lucagate": {
        "label": "LucaGate",
        "base_url": "https://lucialuka-lucagate.hf.space/v1",
        "model": "lucia",
        "protocol": "openai",
    },
    "ollama": {
        "label": "Ollama / Custom OpenAI",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5:14b",
        "protocol": "openai",
    },
}

# Alias "custom" to "ollama" OpenAI-compatible protocol
BYOK_DEFAULTS["custom"] = {
    "label": "Custom OpenAI Endpoint",
    "base_url": "http://127.0.0.1:11434/v1",
    "model": "local-model",
    "protocol": "openai",
}


def _write_secure_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _read_json_safe(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


class AIProviderStore:
    """Thread/async-safe persistence wrapper for AI mode and BYOK credentials."""

    def __init__(self, config_path: Optional[Path] = None) -> None:
        self.config_path = config_path or PROVIDERS_FILE
        self._state: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        raw = _read_json_safe(self.config_path)
        return {
            "mode": raw.get("mode", "triad"),
            "active_provider": raw.get("active_provider", "triad"),
            "active_model": raw.get("active_model", ""),
            "providers": raw.get("providers", {}),
        }

    def _save(self) -> None:
        _write_secure_json(self.config_path, self._state)

    def reload(self) -> None:
        self._state = self._load()

    def get_mode(self) -> str:
        m = str(self._state.get("mode", "triad")).lower()
        return m if m in ("triad", "byok", "oauth") else "triad"

    def get_active_provider(self) -> str:
        return str(self._state.get("active_provider") or ("triad" if self.get_mode() == "triad" else "openrouter"))

    def get_active_model(self) -> str:
        return str(self._state.get("active_model") or "")

    def get_provider_entry(self, provider: str) -> Dict[str, str]:
        p = provider.lower()
        saved = self._state.get("providers", {}).get(p, {})
        if not isinstance(saved, dict):
            saved = {}
        defaults = BYOK_DEFAULTS.get(p, BYOK_DEFAULTS["custom"])
        return {
            "api_key": str(saved.get("api_key") or "").strip(),
            "model": str(saved.get("model") or defaults["model"]).strip(),
            "base_url": str(saved.get("base_url") or defaults["base_url"]).strip().rstrip("/"),
            "protocol": defaults["protocol"],
        }

    def resolve_api_key(self, provider: str) -> Tuple[str, str]:
        """Return (raw_key, source) server-side ONLY. source is 'byok', 'env', or 'none'."""
        from backend.config import is_public_mode

        p = provider.lower()
        if not is_public_mode():
            entry = self.get_provider_entry(p)
            if entry["api_key"]:
                return entry["api_key"], "byok"
        env_key = get_env_api_key(p)
        if env_key:
            return env_key, "env"
        return "", "none"

    def collect_all_secrets(self) -> List[str]:
        """Collect all known secret strings solely for output redaction."""
        secrets_list: List[str] = []
        for p in BYOK_DEFAULTS:
            k, _ = self.resolve_api_key(p)
            if len(k) >= 6:
                secrets_list.append(k)
        return secrets_list

    def redact(self, text: str) -> str:
        if not text:
            return text
        out = text
        for secret in self.collect_all_secrets():
            if secret in out:
                out = out.replace(secret, mask_secret(secret))
        # Also scrub common API key patterns if echoed by upstream errors
        out = re.sub(r"(nvapi-|sk-or-|sk-ant-|sk-|AIza)[A-Za-z0-9_\-]{8,}", r"\1***", out)
        return out

    def update(
        self,
        *,
        mode: Optional[str] = None,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        active_provider: Optional[str] = None,
    ) -> None:
        previous_provider = self.get_active_provider()
        if mode and mode in ("triad", "byok", "oauth"):
            self._state["mode"] = mode
        if provider:
            p = provider.lower()
            provs = self._state.setdefault("providers", {})
            cur = provs.get(p, {}) if isinstance(provs.get(p), dict) else {}
            if api_key is not None:
                cleaned = api_key.strip()
                if cleaned == "":
                    cur.pop("api_key", None)
                elif "***" not in cleaned:
                    # Only update when user provides an actual new key (not masked placeholder)
                    cur["api_key"] = cleaned
            if model is not None and model.strip():
                cur["model"] = model.strip()
            if base_url is not None and base_url.strip():
                cur["base_url"] = base_url.strip().rstrip("/")
            provs[p] = cur
            if self._state.get("mode") == "byok" and active_provider is None:
                self._state["active_provider"] = p
            if model is not None and model.strip() and (active_provider == p or self._state.get("active_provider") == p):
                self._state["active_model"] = model.strip()
        if active_provider:
            self._state["active_provider"] = active_provider.lower()
        if model and not provider:
            self._state["active_model"] = model.strip()
        elif self.get_mode() == "byok" and self.get_active_provider() != previous_provider:
            self._state["active_model"] = self.get_provider_entry(self.get_active_provider())["model"]
        self._save()

    def build_triad_routes(self) -> Dict[str, Dict[str, Any]]:
        """Resolve the 3 Free Collaborative Triad agent routes cleanly."""
        nv_key, nv_src = self.resolve_api_key("nvidia")
        or_key, or_src = self.resolve_api_key("openrouter")

        if nv_key:
            nemotron = {
                "role": "Physics & Control Math Solver",
                "label": "Nemotron 3.5 Super VL",
                "provider": "nvidia",
                "model": DEFAULT_NVIDIA_MODEL,
                "base_url": "https://integrate.api.nvidia.com/v1",
                "configured": True,
                "fallback": False,
                "status": "ready",
                "source": nv_src,
            }
        elif or_key:
            nemotron = {
                "role": "Physics & Control Math Solver",
                "label": "Nemotron 3.5 Super VL (OR Free)",
                "provider": "openrouter",
                "model": OPENROUTER_NEMOTRON_FALLBACK,
                "base_url": "https://openrouter.ai/api/v1",
                "configured": True,
                "fallback": True,
                "status": "ready_fallback",
                "source": or_src,
            }
        else:
            nemotron = {
                "role": "Physics & Control Math Solver",
                "label": "Nemotron 3.5 Super VL",
                "provider": "nvidia",
                "model": DEFAULT_NVIDIA_MODEL,
                "base_url": "https://integrate.api.nvidia.com/v1",
                "configured": False,
                "fallback": True,
                "status": "offline_smart_fallback",
                "source": "none",
            }

        muse = {
            "role": "3D Geometry, World & Incident Builder",
            "label": "Nemotron 3.5 Lightning (OR Free)" if "nemotron" in OPENROUTER_MUSE_MODEL else "Meta Muse Ember 1.1",
            "provider": "openrouter",
            "model": OPENROUTER_MUSE_MODEL,
            "base_url": "https://openrouter.ai/api/v1",
            "configured": bool(or_key),
            "fallback": not bool(or_key),
            "status": "ready" if or_key else "offline_smart_fallback",
            "source": or_src,
        }

        deepseek = {
            "role": "Spec Analyst & Mission Planner",
            "label": "DeepSeek-V4.1-Flash",
            "provider": "openrouter",
            "model": OPENROUTER_DEEPSEEK_MODEL,
            "base_url": "https://openrouter.ai/api/v1",
            "configured": bool(or_key),
            "fallback": not bool(or_key),
            "status": "ready" if or_key else "offline_smart_fallback",
            "source": or_src,
        }

        return {
            "nemotron_ultra": nemotron,
            "muse_ember": muse,
            "deepseek_flash": deepseek,
        }

    def get_public_status(self, oauth_status: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Return safe status payload containing ONLY booleans and masked hints."""
        from backend.config import is_public_mode

        public = is_public_mode()
        env_status = get_env_key_status()
        providers_out: Dict[str, Dict[str, Any]] = {}
        for p, defaults in BYOK_DEFAULTS.items():
            raw_key, src = self.resolve_api_key(p)
            entry = self.get_provider_entry(p)
            saved_p = self._state.get("providers", {}).get(p, {})
            has_saved_local = isinstance(saved_p, dict) and bool(saved_p.get("base_url") or saved_p.get("model"))
            configured = bool(raw_key) or (p in ("ollama", "custom") and has_saved_local)
            providers_out[p] = {
                "configured": configured if not public else bool(get_env_api_key(p)),
                "masked": "" if public else (mask_secret(raw_key) if raw_key else ""),
                "model": entry["model"],
                "base_url": defaults["base_url"] if public else entry["base_url"],
                "source": ("env" if get_env_api_key(p) else "none") if public else (src if src != "none" else env_status.get(p, {}).get("source", "none")),
                "label": defaults["label"],
            }

        mode = "lucagate" if public else self.get_mode()
        return {
            "mode": mode,
            "public_mode": public,
            "active_provider": "lucagate" if public else self.get_active_provider(),
            "active_model": (
                "lucia"
                if public
                else (
                    DEFAULT_NVIDIA_MODEL
                    if mode == "triad"
                    else (self.get_active_model() or providers_out.get(self.get_active_provider(), {}).get("model"))
                )
            ),
            "triad": self.build_triad_routes(),
            "providers": providers_out,
            "oauth": {} if public else (oauth_status or {}),
            "fallback_available": True,
        }


_store_singleton: Optional[AIProviderStore] = None


def get_provider_store() -> AIProviderStore:
    global _store_singleton
    if _store_singleton is None:
        _store_singleton = AIProviderStore()
    return _store_singleton


_THINKING_BUDGET = {"medium": 2048, "high": 6144, "xhigh": 12288, "max": 24576}

# Effort levels each OpenRouter model accepts (from /api/v1/models). Others accept all four.
_MODEL_EFFORTS = {
    "deepseek/deepseek-v4.1-flash": ("low", "high", "max"),
    "nvidia/nemotron-3-ultra-550b-a55b": ("medium", "high"),
    "nvidia/nemotron-3-ultra-550b-a55b:free": ("medium", "high"),
}


def clamp_effort(model: str, effort: str) -> str:
    supported = _MODEL_EFFORTS.get(model)
    if not supported or effort in supported:
        return effort
    order = ["low", "medium", "high", "xhigh", "max"]
    want = order.index(effort) if effort in order else 2
    higher = [e for e in supported if order.index(e) >= want]
    return higher[0] if higher else supported[-1]


_CODEX_RESPONSES_URL = "https://chatgpt.com/backend-api/codex/responses"
_CODEX_DEFAULT_MODELS = ("gpt-5.1-codex-mini", "gpt-5.1-codex", "codex-mini-latest")
_CLOUDCODE_BASE_URL = "https://cloudcode-pa.googleapis.com/v1internal"
_GEMINI_PROJECT_CACHE: Dict[str, str] = {}


def clear_gemini_project_cache() -> None:
    """Clear the cached Cloud Code Assist project lookup map (used by tests)."""
    _GEMINI_PROJECT_CACHE.clear()


def _decode_jwt_claims(token: str) -> Dict[str, Any]:
    if not token or token.count(".") < 2:
        return {}
    try:
        part = token.split(".")[1]
        padded = part + "=" * (-len(part) % 4)
        claims = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        return claims if isinstance(claims, dict) else {}
    except Exception:
        return {}


def _extract_chatgpt_account_id(token: str, oauth_meta: Optional[Dict[str, Any]] = None) -> str:
    if oauth_meta and oauth_meta.get("account_id"):
        return str(oauth_meta["account_id"]).strip()
    claims = _decode_jwt_claims(token)
    auth_claim = claims.get("https://api.openai.com/auth")
    if isinstance(auth_claim, dict) and auth_claim.get("chatgpt_account_id"):
        return str(auth_claim["chatgpt_account_id"]).strip()
    if claims.get("chatgpt_account_id"):
        return str(claims["chatgpt_account_id"]).strip()
    return ""


def _parse_codex_sse(body: str) -> Tuple[str, str]:
    """Parse Codex Responses API SSE payload into (text, error)."""
    deltas: List[str] = []
    completed_text = ""
    error_msg = ""
    saw_sse_data = False

    def _extract_output_text(obj: Any) -> str:
        if not isinstance(obj, dict):
            return ""
        if isinstance(obj.get("output_text"), str) and obj["output_text"].strip():
            return obj["output_text"]
        parts: List[str] = []
        for item in obj.get("output") or []:
            if not isinstance(item, dict):
                continue
            for block in item.get("content") or []:
                if isinstance(block, dict) and block.get("type") in ("output_text", "text"):
                    txt = block.get("text")
                    if isinstance(txt, str):
                        parts.append(txt)
        return "".join(parts)

    for raw_line in (body or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith(":") or line.startswith("event:"):
            continue
        if not line.startswith("data:"):
            continue
        saw_sse_data = True
        data_str = line[5:].strip()
        if not data_str or data_str == "[DONE]":
            continue
        try:
            evt = json.loads(data_str)
        except Exception:
            continue
        if not isinstance(evt, dict):
            continue
        etype = evt.get("type")
        if etype == "response.output_text.delta":
            delta = evt.get("delta")
            if isinstance(delta, str):
                deltas.append(delta)
        elif etype == "response.output_text.done":
            if isinstance(evt.get("text"), str) and evt["text"]:
                completed_text = evt["text"]
        elif etype == "response.completed":
            extracted = _extract_output_text(evt.get("response"))
            if extracted:
                completed_text = extracted
        elif etype == "response.failed":
            err = (evt.get("response") or {}).get("error") or {}
            if isinstance(err, dict) and err.get("message"):
                error_msg = str(err["message"])
            else:
                error_msg = "Codex response failed."
        elif etype == "error":
            err = evt.get("error") or evt
            error_msg = str(err.get("message") if isinstance(err, dict) else err)

    text = "".join(deltas).strip() or completed_text.strip()
    if not text and not saw_sse_data and (body or "").lstrip().startswith("{"):
        try:
            parsed = json.loads(body)
            text = _extract_output_text(parsed).strip()
        except Exception:
            pass
    return text, error_msg


def _extract_gemini_text(data: Dict[str, Any]) -> str:
    resp_obj = data.get("response") if isinstance(data.get("response"), dict) else None
    cands = (resp_obj.get("candidates") if resp_obj else None) or data.get("candidates") or []
    parts = cands[0].get("content", {}).get("parts", []) if cands and isinstance(cands[0], dict) else []
    return "".join(pt.get("text", "") for pt in parts if isinstance(pt, dict))


def _redact_local(store: AIProviderStore, text: str, extra_secret: Optional[str] = None) -> str:
    out = store.redact(text)
    if extra_secret and len(extra_secret) >= 8 and extra_secret in out:
        out = out.replace(extra_secret, mask_secret(extra_secret))
    return out


async def chat_completion(
    *,
    provider: str,
    model: Optional[str],
    system_prompt: str,
    user_prompt: str,
    base_url: Optional[str] = None,
    oauth_bearer: Optional[str] = None,
    oauth_provider: Optional[str] = None,
    oauth_meta: Optional[Dict[str, Any]] = None,
    temperature: float = 0.25,
    max_tokens: int = 1800,
    timeout_s: float = 35.0,
    history: Optional[List[Dict[str, str]]] = None,
    reasoning_effort: Optional[str] = None,
) -> Dict[str, Any]:
    """Perform a single unified async chat call via httpx.

    `history` is earlier {"role": "user"|"assistant", "content"} turns. `reasoning_effort`
    (medium|high|xhigh|max) is sent in each provider's own shape and dropped on a 400.

    Returns dict: {"ok": bool, "text": str, "model": str, "provider": str, "latency_ms": float, "error": str}
    """
    store = get_provider_store()
    p = provider.lower()
    entry = store.get_provider_entry(p)
    defaults = BYOK_DEFAULTS.get(p, BYOK_DEFAULTS["custom"])

    from backend.config import is_public_mode

    eff_model = (model or entry["model"] or defaults["model"]).strip()
    if is_public_mode() and p in ("nvidia", "openrouter"):
        eff_base = defaults["base_url"].rstrip("/")
    else:
        eff_base = (base_url or entry["base_url"] or defaults["base_url"]).strip().rstrip("/")
    # Normalize Ollama/LM Studio bare host URLs (e.g. http://127.0.0.1:11434 -> .../v1) to prevent 404s
    if p in ("ollama", "custom") and eff_base:
        parsed_base = urlparse(eff_base)
        if parsed_base.path in ("", "/") and parsed_base.port in (11434, 1234):
            eff_base = f"{eff_base}/v1"
    protocol = defaults["protocol"]

    if oauth_bearer:
        api_key = oauth_bearer
    else:
        api_key, _ = store.resolve_api_key(p)

    # Ollama / custom local endpoint can run without an API key.
    # Free LucaGate also accepts unauthenticated desktop traffic on /api/free.
    if not api_key and p not in ("ollama", "custom", "lucagate"):
        return {
            "ok": False,
            "text": "",
            "model": eff_model,
            "provider": p,
            "latency_ms": 0.0,
            "error": f"No API key or OAuth token configured for {p}.",
        }

    turns = [
        {"role": t["role"], "content": str(t.get("content") or "")}
        for t in (history or [])
        if t.get("role") in ("user", "assistant") and t.get("content")
    ]
    turns.append({"role": "user", "content": user_prompt})

    async def _post(client: httpx.AsyncClient, url: str, payload: Dict[str, Any], extra: Dict[str, Any], **kwargs: Any) -> httpx.Response:
        resp = await client.post(url, json={**payload, **extra}, **kwargs)
        if extra and resp.status_code in (400, 422):
            resp = await client.post(url, json=payload, **kwargs)
        resp.raise_for_status()
        return resp

    t0 = time.perf_counter()
    codex_error = ""
    parsed_host = (urlparse(eff_base).hostname or "").lower()
    is_loopback = parsed_host in ("127.0.0.1", "localhost", "::1")
    client_kwargs: Dict[str, Any] = {"timeout": timeout_s}
    if is_loopback:
        # Never route loopback local LLM calls (Ollama/LM Studio) through system HTTP proxies.
        client_kwargs["trust_env"] = False
    try:
        async with httpx.AsyncClient(**client_kwargs) as client:
            if protocol == "anthropic":
                url = f"{eff_base}/messages" if not eff_base.endswith("/messages") else eff_base
                headers = {
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                }
                payload = {
                    "model": eff_model,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "system": system_prompt,
                    "messages": turns,
                }
                extra: Dict[str, Any] = {}
                if reasoning_effort:
                    budget = min(_THINKING_BUDGET.get(reasoning_effort, 4096), max(1024, max_tokens - 1024))
                    extra = {"thinking": {"type": "enabled", "budget_tokens": budget}, "temperature": 1}
                resp = await _post(client, url, payload, extra, headers=headers)
                data = resp.json()
                blocks = data.get("content", [])
                text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict))

            elif protocol == "gemini":
                inner_payload: Dict[str, Any] = {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [
                        {"role": "model" if t["role"] == "assistant" else "user", "parts": [{"text": t["content"]}]}
                        for t in turns
                    ],
                    "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
                }
                thinking_extra: Dict[str, Any] = {}
                if reasoning_effort:
                    thinking_extra = {
                        "generationConfig": {
                            **inner_payload["generationConfig"],
                            "thinkingConfig": {"thinkingBudget": _THINKING_BUDGET.get(reasoning_effort, 4096)},
                        }
                    }

                if oauth_bearer:
                    meta_project = str((oauth_meta or {}).get("project_id") or "").strip()
                    oauth_headers = {
                        "Authorization": f"Bearer {oauth_bearer}",
                        "Content-Type": "application/json",
                    }
                    token_hash = hashlib.sha256(oauth_bearer.encode("utf-8")).hexdigest()[:24]
                    project_id = _GEMINI_PROJECT_CACHE.get(token_hash, "")
                    cloudcode_unavailable = False

                    if not project_id:
                        try:
                            lca_resp = await client.post(
                                f"{_CLOUDCODE_BASE_URL}:loadCodeAssist",
                                headers=oauth_headers,
                                json={
                                    "metadata": {
                                        "ideType": "IDE_UNSPECIFIED",
                                        "platform": "PLATFORM_UNSPECIFIED",
                                        "pluginType": "GEMINI",
                                    }
                                },
                            )
                            if lca_resp.status_code in (403, 404):
                                cloudcode_unavailable = True
                            else:
                                lca_resp.raise_for_status()
                                lca_data = lca_resp.json()
                                raw_proj = lca_data.get("cloudaicompanionProject")
                                if isinstance(raw_proj, dict):
                                    project_id = str(raw_proj.get("id") or "").strip()
                                elif isinstance(raw_proj, str):
                                    project_id = raw_proj.strip()
                                if not project_id and meta_project:
                                    project_id = meta_project
                                if project_id:
                                    _GEMINI_PROJECT_CACHE[token_hash] = project_id
                                else:
                                    cloudcode_unavailable = True
                        except httpx.HTTPError:
                            cloudcode_unavailable = True

                    text = ""
                    if not cloudcode_unavailable and project_id:
                        cc_req = {**inner_payload, **thinking_extra}
                        cc_body = {"project": project_id, "model": eff_model, "request": cc_req}
                        cc_resp = await client.post(
                            f"{_CLOUDCODE_BASE_URL}:generateContent",
                            headers=oauth_headers,
                            json=cc_body,
                        )
                        if thinking_extra and cc_resp.status_code in (400, 422):
                            cc_body["request"] = inner_payload
                            cc_resp = await client.post(
                                f"{_CLOUDCODE_BASE_URL}:generateContent",
                                headers=oauth_headers,
                                json=cc_body,
                            )
                        if cc_resp.status_code in (403, 404):
                            cloudcode_unavailable = True
                        else:
                            cc_resp.raise_for_status()
                            text = _extract_gemini_text(cc_resp.json())

                    if cloudcode_unavailable:
                        gl_headers = dict(oauth_headers)
                        if meta_project:
                            gl_headers["x-goog-user-project"] = meta_project
                        url = f"{eff_base}/models/{eff_model}:generateContent"
                        resp = await _post(client, url, inner_payload, thinking_extra, headers=gl_headers)
                        text = _extract_gemini_text(resp.json())
                else:
                    url = f"{eff_base}/models/{eff_model}:generateContent"
                    headers = {"Content-Type": "application/json"}
                    params = {"key": api_key}
                    resp = await _post(client, url, inner_payload, thinking_extra, headers=headers, params=params)
                    text = _extract_gemini_text(resp.json())

            elif oauth_bearer and p == "openai" and not oauth_bearer.startswith("sk-"):
                # ChatGPT / Codex OAuth JWT -> Responses API SSE transport
                account_id = _extract_chatgpt_account_id(oauth_bearer, oauth_meta)
                codex_headers = {
                    "Authorization": f"Bearer {oauth_bearer}",
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                    "originator": "codex_cli_rs",
                    "OpenAI-Beta": "responses=experimental",
                }
                if account_id:
                    codex_headers["ChatGPT-Account-Id"] = account_id

                requested = (model or "").strip()
                codex_models: List[str] = []
                if requested and requested != BYOK_DEFAULTS["openai"]["model"]:
                    codex_models.append(requested)
                for m in _CODEX_DEFAULT_MODELS:
                    if m not in codex_models:
                        codex_models.append(m)

                codex_input = [
                    {
                        "role": t["role"],
                        "content": [
                            {
                                "type": "output_text" if t["role"] == "assistant" else "input_text",
                                "text": t["content"],
                            }
                        ],
                    }
                    for t in turns
                ]

                text = ""
                last_resp: Optional[httpx.Response] = None
                for idx, cand_model in enumerate(codex_models):
                    eff_model = cand_model
                    codex_payload = {
                        "model": cand_model,
                        "instructions": system_prompt or "You are Lucia, the DroneLab engineering assistant.",
                        "input": codex_input,
                        "store": False,
                        "stream": True,
                    }
                    resp = await client.post(_CODEX_RESPONSES_URL, json=codex_payload, headers=codex_headers)
                    last_resp = resp
                    if resp.status_code in (400, 404, 422) and idx < len(codex_models) - 1:
                        continue
                    resp.raise_for_status()
                    text, codex_error = _parse_codex_sse(resp.text)
                    break
                if last_resp is not None and not last_resp.is_success:
                    last_resp.raise_for_status()

            else:
                # OpenAI-compatible protocol (NVIDIA NIM, OpenRouter, OpenAI, DeepSeek, Qwen, Ollama/Custom)
                url = f"{eff_base}/chat/completions" if not eff_base.endswith("/chat/completions") else eff_base
                headers = {"Content-Type": "application/json"}
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"
                if p == "openrouter":
                    headers["HTTP-Referer"] = "https://dronelab.local"
                    headers["X-Title"] = "DroneLab Robotics Workbench"
                payload = {
                    "model": eff_model,
                    "messages": [{"role": "system", "content": system_prompt}, *turns],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                extra = {}
                if reasoning_effort:
                    if p == "openrouter":
                        extra = {"reasoning": {"effort": clamp_effort(eff_model, reasoning_effort)}}
                    elif p in ("openai", "deepseek"):
                        extra = {"reasoning_effort": "high" if reasoning_effort in ("xhigh", "max") else reasoning_effort}
                resp = await _post(client, url, payload, extra, headers=headers)
                data = resp.json()
                choices = data.get("choices", [])
                msg = choices[0].get("message", {}) if choices else {}
                text = str(msg.get("content") or "").strip()
                if p == "lucagate":
                    eff_model = resp.headers.get("X-LucaGate-Model") or eff_model
                if not text:
                    # Handle reasoning models (DeepSeek-V4.1-Flash uses `reasoning`, NVIDIA uses `reasoning_content`)
                    rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
                    if not rc and isinstance(msg.get("reasoning_details"), list):
                        rc = " ".join(
                            str(item.get("text") or "")
                            for item in msg["reasoning_details"]
                            if isinstance(item, dict)
                        ).strip()
                    text = rc

        latency = round((time.perf_counter() - t0) * 1000.0, 1)
        err_out = ""
        if not text.strip():
            err_out = _redact_local(store, codex_error or "Empty response from provider.", oauth_bearer)
        return {
            "ok": bool(text.strip()),
            "text": text.strip(),
            "model": eff_model,
            "provider": oauth_provider or p,
            "latency_ms": latency,
            "error": err_out,
        }
    except httpx.HTTPStatusError as exc:
        latency = round((time.perf_counter() - t0) * 1000.0, 1)
        detail = _redact_local(store, f"HTTP {exc.response.status_code}: {exc.response.text[:220]}", oauth_bearer)
        return {
            "ok": False,
            "text": "",
            "model": eff_model,
            "provider": oauth_provider or p,
            "latency_ms": latency,
            "error": detail,
        }
    except Exception as exc:
        latency = round((time.perf_counter() - t0) * 1000.0, 1)
        msg = str(exc).strip() or type(exc).__name__
        return {
            "ok": False,
            "text": "",
            "model": eff_model,
            "provider": oauth_provider or p,
            "latency_ms": latency,
            "error": _redact_local(store, f"{type(exc).__name__}: {msg}"[:240] if type(exc).__name__ not in msg else msg[:240], oauth_bearer),
        }


# ---------------------------------------------------------------------------
# Deterministic Smart Fallback Generators (physically valid, fallback_mode=True)
# ---------------------------------------------------------------------------

def _calc_box_inertia(mass_kg: float, dx: float, dy: float, dz: float) -> List[List[float]]:
    ixx = round(max(1e-4, mass_kg * (dy * dy + dz * dz) / 10.0), 5)
    iyy = round(max(1e-4, mass_kg * (dx * dx + dz * dz) / 10.0), 5)
    izz = round(max(1e-4, mass_kg * (dx * dx + dy * dy) / 8.0), 5)
    return [[ixx, 0.0, 0.0], [0.0, iyy, 0.0], [0.0, 0.0, izz]]


def build_fallback_patch(
    task: str,
    prompt: str,
    robot: Optional[Dict[str, Any]] = None,
    environment: Optional[Dict[str, Any]] = None,
    rl_config: Optional[Dict[str, Any]] = None,
    fallback_reason: str = "",
) -> Tuple[str, Dict[str, Any], str]:
    """Generate a physically valid RobotSpec / EnvironmentSpec / IncidentSpec / RewardConfig patch."""
    pl = (prompt or "").lower()

    if task == "design_robot":
        if any(k in pl for k in ("hexa", "6", "six")):
            category = "hexarotor"
            n_rotors = 6
            wb = 0.72
            mass = 3.2
            cells = 6
            kv = 380.0
            prop = 0.38
            name = "AI Hexarotor Survey Platform"
        elif any(k in pl for k in ("octo", "heavy", "lift", "cargo", "agri", "payload")):
            category = "octorotor"
            n_rotors = 8
            wb = 1.15
            mass = 7.8
            cells = 12
            kv = 170.0
            prop = 0.56
            name = "AI Heavy-Lift Octocopter"
        elif any(k in pl for k in ("rover", "ugv", "car", "ground", "wheel", "ackermann")):
            category = "ugv_rover"
            n_rotors = 0
            wb = 0.55
            mass = 12.0
            cells = 6
            kv = 400.0
            prop = 0.22
            name = "AI Field UGV Rover"
        elif any(k in pl for k in ("dog", "quadruped", "go2", "spot", "legged")):
            category = "quadruped"
            n_rotors = 0
            wb = 0.62
            mass = 15.0
            cells = 8
            kv = 280.0
            prop = 0.1
            name = "AI Agile Quadruped"
        elif any(k in pl for k in ("underwater", "auv", "sub", "rov", "marine")):
            category = "auv_underwater"
            n_rotors = 0
            wb = 0.48
            mass = 11.5
            cells = 4
            kv = 500.0
            prop = 0.12
            name = "AI Heavy ROV / AUV"
        elif any(k in pl for k in ("wing", "plane", "fixed")):
            category = "fixed_wing"
            n_rotors = 1
            wb = 1.4
            mass = 2.6
            cells = 4
            kv = 900.0
            prop = 0.30
            name = "AI Long-Range Fixed Wing"
        elif any(k in pl for k in ("fpv", "racing", "acro", "5\"", "5 inch", "tiny", "fast")):
            category = "quadrotor_x"
            n_rotors = 4
            wb = 0.225
            mass = 0.68
            cells = 6
            kv = 1950.0
            prop = 0.129
            name = "AI 5-inch 6S FPV Interceptor"
        else:
            category = "quadrotor_x"
            n_rotors = 4
            wb = 0.52
            mass = 1.85
            cells = 4
            kv = 880.0
            prop = 0.28
            name = "AI Autonomous Research Quad"

        # Parse custom mass if user wrote e.g. "2.5 kg"
        m_match = re.search(r"(\d+(?:\.\d+)?)\s*kg", pl)
        if m_match:
            mass = max(0.05, min(250.0, float(m_match.group(1))))

        actuators: List[ActuatorSpec] = []
        if category in ("quadrotor_x", "hexarotor", "octorotor"):
            arm = wb * 0.5
            target_twr = 2.6 if "fpv" in pl or "fast" in pl else 2.2
            hover_t = (mass * 9.81 * target_twr) / n_rotors
            max_rpm = 22000.0 if wb < 0.3 else (11000.0 if wb < 0.65 else 6800.0)
            w_max = max_rpm * (2.0 * math.pi / 60.0)
            kt = hover_t / max(1.0, w_max * w_max)
            kq = kt * prop * 0.08
            for i in range(n_rotors):
                ang = (math.pi / 4.0 if n_rotors == 4 else 0.0) + (2.0 * math.pi * i) / n_rotors
                spin: Any = 1 if i % 2 == 0 else -1
                actuators.append(
                    ActuatorSpec(
                        id=f"m{i+1}",
                        name=f"Rotor {i+1}",
                        type="rotor",
                        position=[round(arm * math.cos(ang), 3), round(arm * math.sin(ang), 3), 0.03],
                        axis=[0.0, 0.0, 1.0],
                        spin_direction=spin,
                        kv_rpm_per_v=kv,
                        prop_diameter_m=prop,
                        thrust_coeff_kt=round(kt, 9),
                        torque_coeff_kq=round(kq, 10),
                        max_rpm=max_rpm,
                    )
                )
            control_mode: Any = "ctbr"
            dims = [round(wb + prop * 0.6, 3), round(wb + prop * 0.6, 3), round(max(0.14, wb * 0.42), 3)]
        elif category == "ugv_rover":
            for i, (px, py) in enumerate([(0.24, 0.22), (0.24, -0.22), (-0.24, 0.22), (-0.24, -0.22)]):
                actuators.append(
                    ActuatorSpec(
                        id=f"w{i+1}",
                        name=f"Drive Wheel {i+1}",
                        type="wheel",
                        position=[px, py, -0.08],
                        axis=[1.0, 0.0, 0.0],
                        spin_direction=0,
                        prop_diameter_m=0.20,
                        max_current_a=22.0,
                    )
                )
            actuators.append(
                ActuatorSpec(id="steer", name="Ackermann Steer", type="steering", position=[0.24, 0.0, -0.05], axis=[0.0, 0.0, 1.0], spin_direction=0, min_cmd=-1.0, max_cmd=1.0)
            )
            control_mode = "rover_ackermann"
            dims = [0.68, 0.52, 0.30]
        elif category == "quadruped":
            for i, (px, py) in enumerate([(0.24, 0.14), (0.24, -0.14), (-0.24, 0.14), (-0.24, -0.14)]):
                actuators.append(
                    ActuatorSpec(id=f"leg{i+1}", name=f"Leg Actuator {i+1}", type="joint", position=[px, py, -0.14], axis=[1.0, 0.0, 0.0], spin_direction=0, min_cmd=-1.0, max_cmd=1.0)
                )
            control_mode = "quadruped_vel"
            dims = [0.70, 0.34, 0.42]
        elif category == "auv_underwater":
            for i, (px, py, pz, ax) in enumerate([
                (0.2, 0.16, 0.0, [1.0, 0.0, 0.0]),
                (0.2, -0.16, 0.0, [1.0, 0.0, 0.0]),
                (-0.2, 0.16, 0.0, [1.0, 0.0, 0.0]),
                (-0.2, -0.16, 0.0, [1.0, 0.0, 0.0]),
                (0.0, 0.18, 0.0, [0.0, 0.0, 1.0]),
                (0.0, -0.18, 0.0, [0.0, 0.0, 1.0]),
            ]):
                actuators.append(
                    ActuatorSpec(id=f"t{i+1}", name=f"Thruster {i+1}", type="thruster", position=[px, py, pz], axis=ax, spin_direction=(1 if i % 2 == 0 else -1), thrust_coeff_kt=6.5e-5, max_rpm=3600.0)
                )
            control_mode = "auv_wrench"
            dims = [0.46, 0.57, 0.25]
        else:
            actuators = [
                ActuatorSpec(id="prop_main", name="Pusher Motor", type="rotor", position=[-0.42, 0.0, 0.0], axis=[1.0, 0.0, 0.0], spin_direction=1, kv_rpm_per_v=kv, thrust_coeff_kt=1.5e-5, max_rpm=12000.0),
                ActuatorSpec(id="ail_l", name="Left Aileron", type="control_surface", position=[-0.1, 0.45, 0.0], axis=[1.0, 0.0, 0.0], spin_direction=0, min_cmd=-1.0, max_cmd=1.0),
                ActuatorSpec(id="ail_r", name="Right Aileron", type="control_surface", position=[-0.1, -0.45, 0.0], axis=[1.0, 0.0, 0.0], spin_direction=0, min_cmd=-1.0, max_cmd=1.0),
                ActuatorSpec(id="elev", name="Elevator", type="control_surface", position=[-0.55, 0.0, 0.05], axis=[0.0, 1.0, 0.0], spin_direction=0, min_cmd=-1.0, max_cmd=1.0),
            ]
            control_mode = "attitude"
            dims = [1.4, 0.85, 0.22]

        spec = RobotSpec(
            id=f"ai_{category}_{int(time.time()) % 10000}",
            name=name,
            manufacturer="DroneLab AI Triad (Fallback)",
            category=category,  # type: ignore[arg-type]
            description=f"Synthesized from prompt: {prompt.strip()[:160]}",
            open_source_repo=None,
            mass_kg=round(mass, 3),
            payload_kg=round(mass * 0.25, 3),
            dimensions_m=dims,
            wheelbase_m=wb,
            com_offset_m=[0.0, 0.0, 0.0],
            inertia_matrix=_calc_box_inertia(mass, dims[0] * 0.7, dims[1] * 0.7, dims[2]),
            control_mode=control_mode,
            actuators=actuators,
            battery=BatterySpec(
                chemistry="LiPo",
                cells_s=cells,
                nominal_voltage_v=round(cells * 3.7, 2),
                max_voltage_v=round(cells * 4.2, 2),
                cutoff_voltage_v=round(cells * 3.3, 2),
                capacity_mah=4500.0 if mass < 2.5 else 10000.0,
            ),
            sensors=SensorSuiteSpec(lidar_enabled=True, lidar_rays=32, lidar_max_range_m=28.0),
            edge_target=EdgeHardwareTarget(device_name="Jetson Orin Nano", tops=40.0, vram_mb=8192, target_hz=50, precision="fp16"),
            buoyancy_volume_m3=round(mass / 990.0 if category == "auv_underwater" else mass * 0.0012, 5),
        )
        return "robot", spec.model_dump(), f"Synthesized **{spec.name}** ({spec.category}, {spec.mass_kg} kg, {len(spec.actuators)} actuators, {cells}S LiPo) using deterministic physics sizing."

    if task == "design_environment":
        g = 33
        size_m = 200.0
        has_water = any(k in pl for k in ("water", "river", "ocean", "sea", "coast", "harbor", "lake", "flood"))
        urban = any(k in pl for k in ("city", "urban", "building", "tower", "skyscraper", "warehouse", "corridor"))
        forest = any(k in pl for k in ("forest", "tree", "pine", "jungle", "wood"))
        wind_x = 6.5 if any(k in pl for k in ("wind", "storm", "gust", "hurricane", "gale")) else 2.2

        heights: List[float] = []
        for r in range(g):
            y = -size_m * 0.5 + (r / (g - 1)) * size_m
            for c in range(g):
                x = -size_m * 0.5 + (c / (g - 1)) * size_m
                if urban:
                    h = 0.4 * math.sin(x * 0.04) * math.cos(y * 0.04)
                elif has_water:
                    river = -3.8 * math.exp(-((y - 8.0 * math.sin(x * 0.04)) ** 2) / 420.0)
                    h = river + 4.5 * math.sin(x * 0.03) * math.sin(y * 0.025)
                else:
                    h = 5.5 * math.sin(x * 0.035) * math.cos(y * 0.03) + 2.2 * math.cos((x + y) * 0.05)
                heights.append(round(h, 2))

        buildings: List[BuildingSpec] = []
        if urban:
            for i, (bx, by, sx, sy, sz) in enumerate([
                (20, 14, 10, 12, 24), (-18, 16, 12, 10, 19), (26, -18, 14, 12, 28),
                (-24, -14, 11, 14, 22), (48, 8, 14, 16, 32), (8, 36, 16, 10, 18),
            ]):
                buildings.append(BuildingSpec(id=f"ai_b{i+1}", position=[float(bx), float(by), 0.0], size=[float(sx), float(sy), float(sz)], color="#3f4a5a", kind="tower"))
        else:
            buildings.append(BuildingSpec(id="ai_outpost", position=[28.0, 16.0, 0.0], size=[8.0, 10.0, 9.0], color="#4a5568", kind="hangar"))

        trees: List[TreeSpec] = []
        if forest or not urban:
            count = 28 if forest else 12
            for i in range(count):
                ang = i * 2.39996
                rad = 14.0 + (i * 2.1) % 45.0
                trees.append(TreeSpec(id=f"ai_t{i+1}", position=[round(rad * math.cos(ang), 1), round(rad * math.sin(ang), 1), 0.0], height_m=round(7.0 + (i % 5) * 1.6, 1), radius_m=2.6, kind="pine"))

        water_zones = [WaterZoneSpec(id="ai_water", center=[0.0, 0.0], size=[200.0, 34.0], level_m=-0.4, kind="river", flow_mps=[1.2, 0.0, 0.0])] if has_water else []
        incidents = [
            IncidentSpec(id="ai_gust_1", name="Shear Wind Gust", type="wind_gust", trigger_mode="random_interval", trigger_value=8.0, gust_mps=[wind_x * 1.4, -2.5, -1.0], duration_s=3.0),
            IncidentSpec(id="ai_bird_1", name="Intercept Bird Strike", type="bird_strike", trigger_mode="manual", spawn_offset_m=[14.0, 4.0, 1.5], velocity_mps=[-11.0, -3.0, -0.4], mass_kg=0.45, radius_m=0.4),
        ]

        env = EnvironmentSpec(
            id=f"ai_world_{int(time.time()) % 10000}",
            name="AI Tactical Test Arena",
            source="ai_generated",
            description=f"AI-synthesized environment: {prompt.strip()[:160]}",
            bounds_m=[size_m, size_m, 80.0],
            physics=PhysicsParams(
                wind_mps=[wind_x, 1.2, 0.0],
                turbulence_intensity=0.42 if wind_x > 4 else 0.18,
                water_enabled=has_water,
                water_level_m=-0.4 if has_water else -10.0,
                ground_material="concrete" if urban else "alpine_soil",
            ),
            terrain=TerrainData(grid_size=g, size_m=size_m, min_height_m=min(heights), max_height_m=max(heights), heights=heights),
            buildings=buildings,
            trees=trees,
            water_zones=water_zones,
            waypoints=[[0.0, 0.0, 6.0], [22.0, 10.0, 10.0], [38.0, -14.0, 12.0], [8.0, -24.0, 8.0]],
            spawn_position=[0.0, 0.0, 4.0],
            incidents=incidents,
            weather="rain" if "rain" in pl else ("fog" if "fog" in pl else ("night" if "night" in pl else ("overcast" if wind_x > 4 else "clear"))),
            source_metadata={"generator": "dronelab_smart_fallback", "fallback_mode": True},
        )
        return "environment", env.model_dump(), f"Generated **{env.name}** ({len(buildings)} buildings, {len(trees)} trees, water={'on' if has_water else 'off'}, wind={wind_x:.1f} m/s)."

    if task == "design_incidents":
        incs: List[Dict[str, Any]] = []
        ts = int(time.time()) % 1000
        if "bird" in pl or "flock" in pl or not any(k in pl for k in ("bottle", "drop", "bullet", "proj", "gust", "motor", "gps")):
            incs.append(IncidentSpec(id=f"inc_bird_{ts}", name="Bird Strike Intercept", type="bird_strike", trigger_mode="manual", spawn_offset_m=[14.0, 3.0, 1.5], velocity_mps=[-12.0, -2.5, -0.4], mass_kg=0.55, radius_m=0.45, target_drone=True, duration_s=4.0).model_dump())
        if "bottle" in pl or "drop" in pl or "object" in pl:
            incs.append(IncidentSpec(id=f"inc_drop_{ts}", name="Dropped Water Bottle", type="dropped_object", trigger_mode="manual", spawn_offset_m=[2.0, 0.5, 11.0], velocity_mps=[-1.0, 0.0, -2.0], mass_kg=0.6, radius_m=0.22, target_drone=True, duration_s=5.0).model_dump())
        if "bullet" in pl or "projectile" in pl or "shot" in pl or "sniper" in pl:
            incs.append(IncidentSpec(id=f"inc_proj_{ts}", name="Ballistic Projectile", type="projectile_bullet", trigger_mode="manual", spawn_offset_m=[20.0, 4.0, 0.5], velocity_mps=[-38.0, -7.0, 0.0], mass_kg=0.04, radius_m=0.14, target_drone=True, duration_s=2.0).model_dump())
        if "wind" in pl or "gust" in pl or "shear" in pl:
            incs.append(IncidentSpec(id=f"inc_gust_{ts}", name="Crosswind Microburst", type="wind_gust", trigger_mode="random_interval", trigger_value=7.0, gust_mps=[11.0, -5.0, -2.0], duration_s=2.8).model_dump())
        if "motor" in pl or "fail" in pl or "esc" in pl:
            incs.append(IncidentSpec(id=f"inc_mfail_{ts}", name="Motor #1 Failure", type="motor_failure", trigger_mode="manual", motor_index=0, duration_s=5.0).model_dump())
        if "gps" in pl or "jam" in pl or "spoof" in pl:
            incs.append(IncidentSpec(id=f"inc_gps_{ts}", name="GPS Jamming Zone", type="gps_jamming", trigger_mode="manual", duration_s=6.0).model_dump())
        return "incidents", {"incidents": incs}, f"Configured **{len(incs)}** dynamic physics incident scenario(s)."

    if task == "design_reward":
        aggressive = any(k in pl for k in ("fast", "speed", "race", "agile", "aggressive"))
        safe = any(k in pl for k in ("safe", "avoid", "smooth", "stable", "gentle", "indoor"))
        energy = any(k in pl for k in ("battery", "energy", "efficient", "endurance", "eco"))
        rw = RewardConfig(
            goal_progress_weight=6.5 if aggressive else 4.0,
            goal_reached_bonus=35.0 if aggressive else 25.0,
            obstacle_clearance_weight=1.6 if safe else 0.85,
            stability_weight=1.1 if safe else 0.45,
            energy_weight=0.22 if energy else 0.06,
            jerk_weight=0.25 if safe else 0.08,
            crash_penalty=-55.0 if safe else -35.0,
            out_of_bounds_penalty=-25.0,
            incident_survival_bonus=15.0,
            human_bc_weight=2.0 if "human" in pl or "bc" in pl or "dagger" in pl else 1.5,
            custom_expression="0.4 * max(0.0, min_lidar - 2.0) - 0.12 * abs(tilt_rad)" if safe else ("0.15 * speed + 0.8 * progress" if aggressive else ""),
            preset_name="safety_first" if safe else ("high_speed_racing" if aggressive else ("eco_endurance" if energy else "balanced_flight")),
        )
        return "reward", rw.model_dump(), f"Tuned **{rw.preset_name}** reward weights (progress={rw.goal_progress_weight}, clearance={rw.obstacle_clearance_weight}, stability={rw.stability_weight}, crash={rw.crash_penalty})."

    # General chat / parse_manual fallback
    r_name = (robot or {}).get("name", "Active Robot")
    e_name = (environment or {}).get("name", "Active World")
    if fallback_reason:
        header = f"Upstream AI returned an error ({fallback_reason[:180]}), so local Smart Fallback responded instead."
    else:
        header = (
            "Local Smart Copilot active (no live LLM API key detected — configure `NVIDIA_API_KEY` / `OPENROUTER_API_KEY` "
            "in `.env`, or add BYOK / OAuth sign-in in the AI Service panel to upgrade to live Triad reasoning)."
        )
    summary = (
        f"{header}\n\n"
        f"- **Robot**: {r_name}\n"
        f"- **World**: {e_name}\n"
        f"- Try quick actions: **Design Drone**, **Build World**, **Add Incidents**, or **Tune Reward** for instant validated spec patches."
    )
    return "chat", {"message": summary}, summary
