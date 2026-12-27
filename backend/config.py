"""DroneLab backend configuration and secret-safe env status helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

if ENV_FILE.exists():
    load_dotenv(dotenv_path=ENV_FILE, override=False)

DRONELAB_HOME = Path(
    os.getenv("DRONELAB_HOME", str(Path.home() / "DroneLab_Workspace"))
).expanduser().resolve()

HOME_ENV_FILE = DRONELAB_HOME / ".env"
if HOME_ENV_FILE.is_file() and HOME_ENV_FILE != ENV_FILE:
    load_dotenv(dotenv_path=HOME_ENV_FILE, override=False)

MODELS_DIR = DRONELAB_HOME / "models"
DATASETS_DIR = DRONELAB_HOME / "datasets"
ASSETS_DIR = DRONELAB_HOME / "assets"
ROBOT_ASSETS_DIR = ASSETS_DIR / "robots"
ENV_ASSETS_DIR = ASSETS_DIR / "environments"
REALWORLD_SCENES_DIR = ENV_ASSETS_DIR / "realworld"
CACHE_DIR = DRONELAB_HOME / "cache"
TILES_CACHE_DIR = CACHE_DIR / "tiles"
GEOCODE_CACHE_DIR = CACHE_DIR / "geocode"
OVERPASS_CACHE_DIR = CACHE_DIR / "overpass"
RUNS_DIR = DRONELAB_HOME / "runs"
AUTH_DIR = DRONELAB_HOME / "auth"

for _d in (
    DRONELAB_HOME,
    MODELS_DIR,
    DATASETS_DIR,
    ASSETS_DIR,
    ROBOT_ASSETS_DIR,
    ENV_ASSETS_DIR,
    REALWORLD_SCENES_DIR,
    CACHE_DIR,
    TILES_CACHE_DIR,
    GEOCODE_CACHE_DIR,
    OVERPASS_CACHE_DIR,
    RUNS_DIR,
    AUTH_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# Server settings
BACKEND_HOST = os.getenv("BACKEND_HOST", "127.0.0.1")
BACKEND_PORT = int(os.getenv("PORT") or os.getenv("BACKEND_PORT") or "8420")

# Public hosted mode (e.g. Railway at https://dronelab-web.lucaf.me)
# Locks down admin/key-mutating/SSH/filesystem endpoints and adds AI rate limiting.
PUBLIC_MODE = os.getenv("DRONELAB_PUBLIC_MODE", "0").strip().lower() in ("1", "true", "yes", "on")

_DEFAULT_PUBLIC_CORS_ORIGINS = [
    "https://dronelab-web.lucaf.me",
    "https://dronelab.lucaf.me",
    "https://lucaf.me",
    "https://lucialuka.github.io",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
]


def get_cors_origins() -> list[str]:
    """Return allowed CORS origins; restricted in PUBLIC_MODE unless overridden."""
    raw = (os.getenv("CORS_ORIGINS") or "").strip()
    if raw:
        items = [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
        if items:
            return items
    return list(_DEFAULT_PUBLIC_CORS_ORIGINS) if is_public_mode() else ["*"]


def is_public_mode() -> bool:
    """Dynamically evaluate DRONELAB_PUBLIC_MODE so tests can toggle it safely."""
    return os.getenv("DRONELAB_PUBLIC_MODE", "0").strip().lower() in ("1", "true", "yes", "on")


# AI public-mode guardrails (per client IP)
AI_RATE_LIMIT_PER_MIN = max(1, int(os.getenv("AI_RATE_LIMIT_PER_MIN", "12")))
AI_RATE_LIMIT_PER_DAY = max(1, int(os.getenv("AI_RATE_LIMIT_PER_DAY", "120")))
AI_TEST_RATE_LIMIT_PER_MIN = max(1, int(os.getenv("AI_TEST_RATE_LIMIT_PER_MIN", "6")))
AI_MAX_PROMPT_CHARS = max(256, int(os.getenv("AI_MAX_PROMPT_CHARS", "6000")))

# Default AI Triad models (free collaborative triad)
DEFAULT_NVIDIA_MODEL = os.getenv(
    "DEFAULT_NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"
)
OPENROUTER_MUSE_MODEL = os.getenv(
    "OPENROUTER_MUSE_MODEL", "nvidia/nemotron-3.5-lightning:free"
)
OPENROUTER_DEEPSEEK_MODEL = os.getenv(
    "OPENROUTER_DEEPSEEK_MODEL", "deepseek/deepseek-v4.1-flash"
)
OPENROUTER_NEMOTRON_FALLBACK = os.getenv(
    "OPENROUTER_NEMOTRON_FALLBACK", "nvidia/nemotron-3.5-super-vl:free"
)

# Env key names (internal read only — never expose raw values over HTTP/WS!)
_KEY_ENV_MAP: Dict[str, str] = {
    "nvidia": "NVIDIA_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "qwen": "QWEN_API_KEY",
    "lucagate": "LUCAGATE_API_KEY",
    "google_maps": "GOOGLE_MAPS_API_KEY",
}


def get_google_maps_api_key() -> str:
    """Internal helper returning GOOGLE_MAPS_API_KEY for server-side proxy ONLY."""
    return (os.getenv("GOOGLE_MAPS_API_KEY") or "").strip()


def get_env_api_key(provider: str) -> str:
    """Internal helper returning the raw API key for server-side HTTP calls ONLY."""
    env_name = _KEY_ENV_MAP.get(provider.lower())
    if not env_name:
        return ""
    return (os.getenv(env_name) or "").strip()


def mask_secret(value: str | None) -> str:
    """Return a non-reversible masked indicator for a secret string."""
    if not value:
        return ""
    v = value.strip()
    if len(v) <= 6:
        return "***"
    prefix = v[:4]
    if "-" in prefix:
        prefix = v.split("-", 1)[0] + "-"
    return f"{prefix}***"


def get_env_key_status() -> Dict[str, Dict[str, object]]:
    """Return boolean/masked status of env API keys without exposing raw secrets."""
    public = is_public_mode()
    status: Dict[str, Dict[str, object]] = {}
    for provider, env_name in _KEY_ENV_MAP.items():
        val = (os.getenv(env_name) or "").strip()
        status[provider] = {
            "env_var": env_name,
            "configured": bool(val),
            "masked": "" if public else (mask_secret(val) if val else ""),
            "source": "env" if val else "none",
        }
    return status


def get_workspace_paths() -> Dict[str, str]:
    """Return DroneLab workspace directory paths."""
    return {
        "home": str(DRONELAB_HOME),
        "models": str(MODELS_DIR),
        "datasets": str(DATASETS_DIR),
        "assets_robots": str(ROBOT_ASSETS_DIR),
        "assets_environments": str(ENV_ASSETS_DIR),
        "runs": str(RUNS_DIR),
        "auth": str(AUTH_DIR),
    }
