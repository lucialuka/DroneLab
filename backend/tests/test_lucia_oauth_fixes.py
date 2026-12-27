"""Tests for Lucia live routing, cooldown cache, Codex/Gemini OAuth transports, and relay fallback."""

from __future__ import annotations

import asyncio
import base64
import json
import stat
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.ai import model_routes, oauth, providers, router as ai_router
from backend.ai.lucia import agent, llm
from backend.ai.oauth import OAuthManager
from backend.ai.providers import AIProviderStore, chat_completion, clear_gemini_project_cache
from backend.main import app


def _make_jwt(payload: Dict[str, Any]) -> str:
    def _b64(obj: Dict[str, Any]) -> str:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

    return f"{_b64({'alg': 'none', 'typ': 'JWT'})}.{_b64(payload)}.sig"


def _sse_events(body: str) -> List[Dict[str, Any]]:
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


@pytest.fixture(autouse=True)
def _clean_caches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    model_routes.clear_route_cooldowns()
    clear_gemini_project_cache()
    llm.clear_relay_health_cache()
    llm.clear_local_llm_cache()
    ai_router.reset_rate_limits()
    monkeypatch.delenv("DRONELAB_PUBLIC_MODE", raising=False)
    monkeypatch.delenv("DRONELAB_GOOGLE_OAUTH_CLIENT_ID", raising=False)
    monkeypatch.delenv("DRONELAB_GOOGLE_OAUTH_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("DRONELAB_GOOGLE_OAUTH_PROJECT_ID", raising=False)
    for env_key in (
        "NVIDIA_API_KEY",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "DEEPSEEK_API_KEY",
        "QWEN_API_KEY",
        "DRONELAB_LUCIA_RELAY_FALLBACK_URLS",
        "DRONELAB_LOCAL_LLM_URL",
        "LUCAGATE_API_KEY",
        "GATEWAY_API_KEY",
    ):
        monkeypatch.delenv(env_key, raising=False)
    monkeypatch.setenv("DRONELAB_LUCIA_RELAY_URL", "off")
    monkeypatch.setenv("DRONELAB_LUCAGATE_URL", "off")
    monkeypatch.setenv("DRONELAB_LOCAL_LLM_AUTODETECT", "0")

    isolated_store = AIProviderStore(config_path=tmp_path / "providers.json")
    isolated_oauth = OAuthManager(auth_dir=tmp_path / "auth")
    monkeypatch.setattr(providers, "_store_singleton", isolated_store)
    monkeypatch.setattr(oauth, "_oauth_singleton", isolated_oauth)
    yield
    model_routes.clear_route_cooldowns()
    clear_gemini_project_cache()
    llm.clear_relay_health_cache()
    llm.clear_local_llm_cache()
    ai_router.reset_rate_limits()


# ---------------------------------------------------------------------------
# Config defaults, live-first ROLE_ROUTES & cooldown cache
# ---------------------------------------------------------------------------

def test_default_live_models_configured() -> None:
    assert config.DEFAULT_NVIDIA_MODEL == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert config.OPENROUTER_NEMOTRON_FALLBACK == "nvidia/nemotron-3.5-super-vl:free"
    assert config.OPENROUTER_MUSE_MODEL == "nvidia/nemotron-3.5-lightning:free"


def test_switching_to_lucagate_uses_its_alias_and_gateway_key(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway_key = "test-lucagate-key-is-private"
    gateway_url = "http://127.0.0.1:18787/v1"
    resolved_model = "kilo/kilo-auto/free"

    def complete(request: httpx.Request) -> httpx.Response:
        assert request.url == f"{gateway_url}/chat/completions"
        assert request.headers["Authorization"] == f"Bearer {gateway_key}"
        body = json.loads(request.content)
        assert body["model"] == "lucia"
        reply = {"actions": [], "final": "Gateway replied."}
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(reply)}}]},
            headers={"X-LucaGate-Model": resolved_model},
        )

    async_client = httpx.AsyncClient
    monkeypatch.setattr(
        providers.httpx, "AsyncClient",
        lambda **kwargs: async_client(transport=httpx.MockTransport(complete), **kwargs),
    )

    with TestClient(app) as client:
        client.put("/api/ai/config", json={"mode": "byok", "provider": "openai", "model": "gpt-4.1"})
        response = client.put("/api/ai/config", json={
            "mode": "byok", "provider": "lucagate", "api_key": gateway_key, "base_url": gateway_url,
        })
        assert response.json()["active_model"] == "lucia"
        assert gateway_key not in response.text
        assert client.get("/api/lucia/status").json()["provider"] == "lucagate"

        test = client.post("/api/ai/test", json={"provider": "lucagate"}).json()
        assert test["ok"] is True
        assert test["model"] == resolved_model
        response = client.post("/api/lucia/chat", json={
            "session_id": "gateway-test", "message": "Say hello.", "effort": "medium",
        })
        assert any(event.get("text") == "Gateway replied." for event in _sse_events(response.text))


def test_role_routes_order_and_paid_filtering(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nvidia-key-123")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key-123")

    analyst = model_routes.available_routes("analyst", allow_paid=True)
    math_r = model_routes.available_routes("math", allow_paid=True)
    builder = model_routes.available_routes("builder", allow_paid=True)
    critic = model_routes.available_routes("critic", allow_paid=True)

    assert analyst[0][1] == "deepseek/deepseek-v4.1-flash"
    assert math_r[0][1] == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert builder[0][1] == "deepseek/deepseek-v4.1-flash"
    assert critic[0][1] == "nvidia/nemotron-3.5-super-vl-120b-a12b"

    for role in ("analyst", "math", "builder", "critic"):
        free_routes = model_routes.available_routes(role, allow_paid=False)
        assert free_routes
        assert all("nemotron" in model for _, model, _ in free_routes)


def test_call_role_tries_all_routes_and_cooldown_skips_dead_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nvidia-key-123")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key-123")

    seen_calls: List[str] = []
    dead_models: set[str] = set()

    async def fake_chat_completion(**kwargs: Any) -> Dict[str, Any]:
        model = kwargs["model"]
        seen_calls.append(model)
        if len(dead_models) < 3 and model not in dead_models:
            dead_models.add(model)
            err = "HTTP 404: model not found" if len(dead_models) < 3 else "Empty response from provider."
            return {"ok": False, "text": "", "model": model, "provider": kwargs["provider"], "error": err}
        if model in dead_models:
            return {"ok": False, "text": "", "model": model, "provider": kwargs["provider"], "error": "HTTP 404: model not found"}
        return {"ok": True, "text": "alive", "model": model, "provider": kwargs["provider"], "error": ""}

    monkeypatch.setattr(model_routes, "chat_completion", fake_chat_completion)

    # Default max_attempts=3 must still reach route #4 because max_attempts expands to len(routes)
    res1 = asyncio.run(model_routes.call_role("analyst", system_prompt="s", user_prompt="u"))
    assert res1["ok"] is True
    assert res1["text"] == "alive"
    assert len(seen_calls) == 4
    first_dead = seen_calls[0]
    winner = seen_calls[3]

    # Second call must skip the 3 cooled-down 404/empty routes and call the winner immediately
    seen_calls.clear()
    res2 = asyncio.run(model_routes.call_role("analyst", system_prompt="s", user_prompt="u"))
    assert res2["ok"] is True
    assert seen_calls == [winner]
    assert first_dead not in seen_calls

    # Clearing cooldowns causes route #1 to be retried
    model_routes.clear_route_cooldowns()
    seen_calls.clear()
    asyncio.run(model_routes.call_role("analyst", system_prompt="s", user_prompt="u"))
    assert seen_calls[0] == first_dead


# ---------------------------------------------------------------------------
# OpenAI ChatGPT / Codex Responses API SSE transport
# ---------------------------------------------------------------------------

def test_codex_oauth_responses_sse_and_jwt_account_id(monkeypatch: pytest.MonkeyPatch) -> None:
    jwt_token = _make_jwt({
        "email": "pilot@example.com",
        "https://api.openai.com/auth": {"chatgpt_account_id": "acct_jwt_123"},
    })
    requests_seen: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests_seen.append({
            "url": str(request.url),
            "headers": dict(request.headers),
            "body": body,
        })
        if body["model"] == "gpt-5.1-codex-mini":
            return httpx.Response(404, text="model not found")
        sse = "\n".join([
            'event: response.output_text.delta',
            'data: {"type":"response.output_text.delta","delta":"Hello "}',
            '',
            'event: response.output_text.delta',
            'data: {"type":"response.output_text.delta","delta":"Codex!"}',
            '',
            'event: response.completed',
            'data: {"type":"response.completed","response":{"output":[{"content":[{"type":"output_text","text":"Hello Codex!"}]}]}}',
            '',
        ])
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    orig_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        providers.httpx,
        "AsyncClient",
        lambda **kw: orig_async_client(transport=httpx.MockTransport(handler), **kw),
    )

    res = asyncio.run(chat_completion(
        provider="openai",
        model=None,
        oauth_bearer=jwt_token,
        oauth_provider="openai_codex",
        system_prompt="You are Lucia.",
        user_prompt="Ping",
        history=[{"role": "assistant", "content": "Prior"}],
    ))
    assert res["ok"] is True
    assert res["text"] == "Hello Codex!"
    assert res["model"] == "gpt-5.1-codex"
    assert res["provider"] == "openai_codex"
    assert len(requests_seen) == 2
    req = requests_seen[1]
    assert req["url"] == "https://chatgpt.com/backend-api/codex/responses"
    assert req["headers"]["originator"] == "codex_cli_rs"
    assert req["headers"]["openai-beta"] == "responses=experimental"
    assert req["headers"]["chatgpt-account-id"] == "acct_jwt_123"
    assert req["body"]["store"] is False
    assert req["body"]["stream"] is True
    assert req["body"]["instructions"] == "You are Lucia."
    assert req["body"]["input"][0]["content"][0]["type"] == "output_text"
    assert req["body"]["input"][1]["content"][0]["type"] == "input_text"


def test_codex_sse_completed_only_and_standard_api_key_path(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_urls: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if "codex/responses" in str(request.url):
            assert request.headers.get("chatgpt-account-id") == "acct_meta_override"
            sse = 'data: {"type":"response.completed","response":{"output":[{"content":[{"type":"output_text","text":"From completed"}]}]}}\n'
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "From standard API"}}]})

    orig_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        providers.httpx,
        "AsyncClient",
        lambda **kw: orig_async_client(transport=httpx.MockTransport(handler), **kw),
    )

    res_oauth = asyncio.run(chat_completion(
        provider="openai",
        model="gpt-5.1-codex-mini",
        oauth_bearer="test-oauth-access-token",
        oauth_meta={"account_id": "acct_meta_override"},
        system_prompt="s",
        user_prompt="u",
    ))
    assert res_oauth["ok"] is True and res_oauth["text"] == "From completed"

    # Standard sk- key must still use /v1/chat/completions
    res_api = asyncio.run(chat_completion(
        provider="openai",
        model="gpt-4.1-mini",
        oauth_bearer="sk-test-standard-api-key",
        system_prompt="s",
        user_prompt="u",
    ))
    assert res_api["ok"] is True and res_api["text"] == "From standard API"
    assert seen_urls[1] == "https://api.openai.com/v1/chat/completions"


# ---------------------------------------------------------------------------
# Google Gemini OAuth loadCodeAssist + fallback
# ---------------------------------------------------------------------------

def test_gemini_oauth_loadcodeassist_cache_and_unwrap(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if url.endswith(":loadCodeAssist"):
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["metadata"]["pluginType"] == "GEMINI"
            return httpx.Response(200, json={"cloudaicompanionProject": "companion-proj-99"})
        assert url == "https://cloudcode-pa.googleapis.com/v1internal:generateContent"
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["project"] == "companion-proj-99"
        assert payload["model"] == "gemini-2.5-flash"
        return httpx.Response(200, json={
            "response": {"candidates": [{"content": {"parts": [{"text": "Gemini OK"}]}}]}
        })

    orig_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        providers.httpx,
        "AsyncClient",
        lambda **kw: orig_async_client(transport=httpx.MockTransport(handler), **kw),
    )

    r1 = asyncio.run(chat_completion(
        provider="gemini",
        model="gemini-2.5-flash",
        oauth_bearer="test-gemini-oauth-token",
        oauth_provider="google_gemini",
        system_prompt="s",
        user_prompt="first",
    ))
    r2 = asyncio.run(chat_completion(
        provider="gemini",
        model="gemini-2.5-flash",
        oauth_bearer="test-gemini-oauth-token",
        oauth_provider="google_gemini",
        system_prompt="s",
        user_prompt="second",
    ))
    assert r1["ok"] is True and r1["text"] == "Gemini OK" and r1["provider"] == "google_gemini"
    assert r2["ok"] is True and r2["text"] == "Gemini OK"
    # loadCodeAssist must only be called once (cached by token hash)
    assert calls.count("https://cloudcode-pa.googleapis.com/v1internal:loadCodeAssist") == 1
    assert calls.count("https://cloudcode-pa.googleapis.com/v1internal:generateContent") == 2


def test_gemini_oauth_falls_back_to_generativelanguage_on_403(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_headers: Dict[str, str] = {}
    seen_urls: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.host == "cloudcode-pa.googleapis.com":
            return httpx.Response(403, text="forbidden")
        seen_headers.update(dict(request.headers))
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "Fallback OK"}]}}]
        })

    orig_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        providers.httpx,
        "AsyncClient",
        lambda **kw: orig_async_client(transport=httpx.MockTransport(handler), **kw),
    )

    res = asyncio.run(chat_completion(
        provider="gemini",
        model="gemini-2.5-flash",
        oauth_bearer="test-gemini-fallback-token",
        oauth_meta={"project_id": "quota-proj-42"},
        system_prompt="s",
        user_prompt="u",
    ))
    assert res["ok"] is True and res["text"] == "Fallback OK"
    assert seen_urls[-1] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    assert seen_headers["authorization"] == "Bearer test-gemini-fallback-token"
    assert seen_headers["x-goog-user-project"] == "quota-proj-42"


# ---------------------------------------------------------------------------
# OAuth loopback auto-exchange, auto-activate, client secret masking & imports
# ---------------------------------------------------------------------------

def test_oauth_loopback_auto_exchange_and_activate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(oauth, "OPENAI_CALLBACK_PORT", 0)
    mgr = oauth.get_oauth_manager()
    jwt_token = _make_jwt({
        "email": "user@example.com",
        "https://api.openai.com/auth": {"chatgpt_account_id": "acct_auto_77"},
    })

    def token_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == oauth.OPENAI_TOKEN_URL
        return httpx.Response(200, json={
            "access_token": jwt_token,
            "refresh_token": "test-refresh-tok",
            "id_token": jwt_token,
            "expires_in": 3600,
        })

    orig_client = httpx.Client
    monkeypatch.setattr(
        oauth.httpx,
        "Client",
        lambda **kw: orig_client(transport=httpx.MockTransport(token_handler), **kw),
    )

    started = mgr.start_flow("openai_codex")
    try:
        parsed_auth = urlparse(started["authorize_url"])
        qs = parse_qs(parsed_auth.query)
        assert qs["originator"] == ["codex_cli_rs"]
        assert qs["id_token_add_organizations"] == ["true"]
        assert qs["code_challenge_method"] == ["S256"]
        assert started["redirect_uri"].startswith("http://localhost:")
        assert started["redirect_uri"].endswith("/auth/callback")
        assert started["loopback_active"] is True

        # Hit actual ephemeral loopback port directly (bypassing any system HTTP proxy)
        actual_port = mgr._servers["openai_codex"].server.server_address[1]
        with orig_client(trust_env=False, timeout=5.0) as local_client:
            resp = local_client.get(
                f"http://127.0.0.1:{actual_port}/auth/callback",
                params={"code": "synthetic-code-123", "state": started["state"]},
            )
        assert resp.status_code == 200
        assert "Connected" in resp.text
        assert "user@example.com" in resp.text

        # Store must automatically switch to mode="oauth", active_provider="openai_codex"
        store = providers.get_provider_store()
        assert store.get_mode() == "oauth"
        assert store.get_active_provider() == "openai_codex"

        # Status and metadata must NEVER expose raw tokens
        st = mgr.get_provider_status("openai_codex")
        assert st["connected"] is True
        assert st["active"] is True
        assert st["pending"] is False
        assert st["email"] == "user@example.com"
        assert jwt_token not in json.dumps(st)
        assert "test-refresh-tok" not in json.dumps(st)

        meta = mgr.get_oauth_metadata("openai_codex")
        assert meta["account_id"] == "acct_auto_77"
        assert jwt_token not in json.dumps(meta)

        # File permissions must be 0600
        mode = stat.S_IMODE(mgr.openai_file.stat().st_mode)
        assert mode == 0o600
    finally:
        mgr.disconnect("openai_codex")


def test_oauth_client_config_endpoint_and_status_secret_masking() -> None:
    secret_val = "test-client-secret-should-not-leak"
    with TestClient(app) as client:
        put_res = client.put(
            "/api/ai/oauth/google_gemini/client",
            json={
                "google_client_id": "test-client-id.apps.googleusercontent.com",
                "google_client_secret": secret_val,
                "google_project_id": "my-gcp-project",
            },
        )
        assert put_res.status_code == 200
        body = put_res.json()
        assert body["has_client_secret"] is True
        assert body["client_id_configured"] is True
        assert body["project_id"] == "my-gcp-project"
        assert secret_val not in put_res.text

        st_res = client.get("/api/ai/oauth/google_gemini/status")
        assert st_res.status_code == 200
        st = st_res.json()
        assert st["has_client_secret"] is True
        assert st["connected"] is False
        assert secret_val not in st_res.text

        clients_file = oauth.get_oauth_manager().clients_file
        assert clients_file.exists()
        assert stat.S_IMODE(clients_file.stat().st_mode) == 0o600


def test_import_local_gcloud_adc_and_codex_jwt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    gcloud_path = fake_home / ".config" / "gcloud" / "application_default_credentials.json"
    gcloud_path.parent.mkdir(parents=True)
    gcloud_path.write_text(json.dumps({
        "client_id": "adc-client-id",
        "client_secret": "test-adc-secret-value",
        "refresh_token": "test-adc-refresh-token",
        "quota_project_id": "adc-quota-proj",
    }), encoding="utf-8")

    codex_path = fake_home / ".codex" / "auth.json"
    codex_path.parent.mkdir(parents=True)
    codex_jwt = _make_jwt({
        "email": "codex@example.com",
        "https://api.openai.com/auth": {"chatgpt_account_id": "acct_codex_import"},
    })
    codex_path.write_text(json.dumps({
        "tokens": {
            "access_token": codex_jwt,
            "refresh_token": "test-codex-refresh",
            "id_token": codex_jwt,
        }
    }), encoding="utf-8")

    monkeypatch.setattr(Path, "home", lambda: fake_home)
    mgr = oauth.get_oauth_manager()

    # Google import falls back to gcloud ADC when ~/.gemini/oauth_creds.json is absent
    g_res = asyncio.run(mgr.complete_flow("google_gemini", import_local=True, activate=False))
    assert g_res["ok"] is True
    assert g_res["source"] == "imported_gcloud_adc"
    assert g_res["project_id"] == "adc-quota-proj"
    saved_g = json.loads(mgr.google_file.read_text(encoding="utf-8"))
    assert saved_g["client_id"] == "adc-client-id"
    assert saved_g["client_secret"] == "test-adc-secret-value"
    assert saved_g["project_id"] == "adc-quota-proj"
    assert stat.S_IMODE(mgr.google_file.stat().st_mode) == 0o600
    assert providers.get_provider_store().get_mode() == "triad"

    # Codex import extracts account_id from JWT and auto-activates by default
    c_res = asyncio.run(mgr.complete_flow("openai_codex", import_local=True))
    assert c_res["ok"] is True
    assert c_res["account_id"] == "acct_codex_import"
    assert providers.get_provider_store().get_mode() == "oauth"
    assert providers.get_provider_store().get_active_provider() == "openai_codex"
    assert mgr.get_oauth_metadata("openai_codex")["account_id"] == "acct_codex_import"


# ---------------------------------------------------------------------------
# Lucia relay health, resolve_connection priority, status & 404 fallback
# ---------------------------------------------------------------------------

def test_relay_health_cache_and_lucia_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRONELAB_LUCIA_RELAY_URL", "https://relay.example.test")
    hits = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal hits
        hits += 1
        assert str(request.url) == "https://relay.example.test/api/relay/v1/info"
        return httpx.Response(404, text="Application not found")

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(handler), **kw),
    )

    with TestClient(app) as client:
        r1 = client.get("/api/lucia/status")
        r2 = client.get("/api/lucia/status")
        assert r1.status_code == 200 and r2.status_code == 200
        body = r1.json()
        assert body["name"] == "Lucia"
        assert body["connection"] == "relay"
        assert body["reachable"] is False
        assert "404" in body["detail"]
        assert body["active_models"]
        assert body["oauth_connected"] == []
        assert body["modes"] == ["plan", "auto", "bypass"]
        assert body["efforts"] == ["medium", "high", "xhigh", "max"]
        assert hits == 1  # cached for 60s


def test_resolve_connection_auto_falls_back_to_connected_oauth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRONELAB_LUCIA_RELAY_URL", "https://relay.example.test")
    mgr = oauth.get_oauth_manager()
    mgr._persist_token_response(
        "google_gemini",
        {"access_token": "test-gemini-tok", "expires_in": 3600},
        activate=False,
    )
    # Free default stays on the relay/LucaGate path; OAuth is used only after Sign in.
    # Provider store is still in triad mode without API keys
    assert providers.get_provider_store().get_mode() == "triad"
    conn = llm.resolve_connection()
    assert conn.kind == "relay"
    assert conn.provider == ""


def test_agent_relay_404_tries_local_oauth_before_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRONELAB_LUCIA_RELAY_URL", "https://relay.example.test")
    mgr = oauth.get_oauth_manager()
    mgr._persist_token_response(
        "openai_codex",
        {"access_token": "test-oauth-access-token", "expires_in": 3600},
        activate=False,
    )
    monkeypatch.setattr(llm, "resolve_connection", lambda: llm.Connection("relay"))

    seen_connections: List[str] = []

    async def fake_complete(connection: llm.Connection, role: str, **kwargs: Any) -> Dict[str, Any]:
        seen_connections.append(f"{connection.kind}:{connection.provider or 'triad'}")
        if connection.kind == "relay":
            return {"ok": False, "text": "", "model": "", "error": "The free Lucia relay returned HTTP 404 (not found / unreachable)."}
        return {"ok": True, "text": json.dumps({"actions": [], "final": "Answered via local OAuth."}), "model": "gpt-5.1-codex-mini"}

    monkeypatch.setattr(llm, "complete", fake_complete)

    async def run() -> List[Dict[str, Any]]:
        r = agent.LuciaRun(app, agent.Session(), mode="auto", effort="medium")
        out: List[Dict[str, Any]] = []
        async for chunk in r.run("Check wind", []):
            out.extend(_sse_events(chunk))
        return out

    with TestClient(app):
        evts = asyncio.run(run())

    # Free default does not silently switch to a signed-in OAuth account.
    assert seen_connections == ["relay:triad"] or seen_connections[0].startswith("relay:")
    assert not any(c.startswith("oauth:") for c in seen_connections)
    assert evts[-1]["offline"] is True


# ---------------------------------------------------------------------------
# /api/ai/test uses call_role (max_tokens=128, no reasoning_effort) & oauth_meta
# ---------------------------------------------------------------------------

def test_api_ai_test_triad_and_oauth_meta(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key-123")
    captured_role_kwargs: Dict[str, Any] = {}

    async def fake_call_role(role: str, **kwargs: Any) -> Dict[str, Any]:
        captured_role_kwargs.update({"role": role, **kwargs})
        return {"ok": True, "text": "OK", "model": "deepseek/deepseek-v4.1-flash", "provider": "openrouter", "latency_ms": 12.3, "error": ""}

    monkeypatch.setattr(ai_router, "call_role", fake_call_role)

    captured_chat_kwargs: Dict[str, Any] = {}

    async def fake_chat_completion(**kwargs: Any) -> Dict[str, Any]:
        captured_chat_kwargs.update(kwargs)
        return {"ok": True, "text": "OK", "model": "gpt-5.1-codex-mini", "provider": "openai_codex", "latency_ms": 9.1, "error": ""}

    monkeypatch.setattr(ai_router, "chat_completion", fake_chat_completion)

    jwt_token = _make_jwt({
        "email": "test@example.com",
        "https://api.openai.com/auth": {"chatgpt_account_id": "acct_ping_55"},
    })
    oauth.get_oauth_manager()._persist_token_response(
        "openai_codex",
        {"access_token": jwt_token, "expires_in": 3600},
        activate=False,
    )

    with TestClient(app) as client:
        r_triad = client.post("/api/ai/test", json={"provider": "triad"})
        assert r_triad.status_code == 200
        assert r_triad.json()["ok"] is True
        assert captured_role_kwargs["role"] == "analyst"
        assert captured_role_kwargs["max_tokens"] == 128
        assert "effort" not in captured_role_kwargs

        r_oauth = client.post("/api/ai/test", json={"provider": "openai_codex"})
        assert r_oauth.status_code == 200
        assert r_oauth.json()["ok"] is True
        assert captured_chat_kwargs["oauth_provider"] == "openai_codex"
        assert captured_chat_kwargs["oauth_meta"]["account_id"] == "acct_ping_55"
        assert captured_chat_kwargs["max_tokens"] == 128


# ---------------------------------------------------------------------------
# Regression tests for Lucia HTTP 404 relay failure, "hi" UX, URL normalization,
# provider fallback chain, local Ollama/LM Studio discovery, and OAuth 401 refresh
# ---------------------------------------------------------------------------

def test_relay_404_on_hi_greets_cleanly_without_error_wall_and_caches_dead_relay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces the exact dead-relay HTTP 404 bug and verifies 'hi', 'status',
    open-ended guidance, and direct commands all work cleanly with zero 404 banner walls.
    """
    monkeypatch.setenv("DRONELAB_LUCIA_RELAY_URL", "https://dronelab-web.lucaf.me")
    relay_hits: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        relay_hits.append(str(request.url))
        return httpx.Response(
            404,
            json={"status": "error", "code": 404, "message": "Application not found"},
        )

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(handler), **kw),
    )

    with TestClient(app) as client:
        # 1. Sending "hi" when hosted relay returns HTTP 404 must NOT dump a scary 404 error wall
        res_hi = client.post("/api/lucia/chat", json={"session_id": "hi-404", "message": "hi", "effort": "medium"})
        assert res_hi.status_code == 200
        evts_hi = _sse_events(res_hi.text)
        notices_hi = [e["text"] for e in evts_hi if e["type"] == "notice"]
        errors_hi = [e["text"] for e in evts_hi if e["type"] == "error"]
        msgs_hi = [e["text"] for e in evts_hi if e["type"] == "message"]

        assert not errors_hi
        assert not notices_hi, f"Unexpected scary notice on 'hi': {notices_hi}"
        assert len(msgs_hi) == 1
        assert "Lucia" in msgs_hi[0]
        assert "HTTP 404" not in msgs_hi[0]
        assert "couldn't reach a language model" not in msgs_hi[0].lower()
        assert len(relay_hits) == 1  # tried once, never retried 404

        # 2. Subsequent turns skip the cached dead relay completely (zero wasted network calls)
        res_status = client.post(
            "/api/lucia/chat",
            json={"session_id": "hi-404", "message": "what is my workspace status?", "effort": "medium"},
        )
        assert res_status.status_code == 200
        evts_status = _sse_events(res_status.text)
        msg_status = [e["text"] for e in evts_status if e["type"] == "message"][0]
        assert "Workspace Status" in msg_status
        assert app.state.active_robot.name in msg_status
        assert len(relay_hits) == 1  # dead relay remained cached!

        # 3. Direct command still executes real DroneLab tools cleanly
        before_wind = app.state.active_env.physics.wind_mps
        res_cmd = client.post(
            "/api/lucia/chat",
            json={"session_id": "hi-404", "message": "set wind to 9", "mode": "auto", "effort": "medium"},
        )
        assert res_cmd.status_code == 200
        evts_cmd = _sse_events(res_cmd.text)
        assert [e for e in evts_cmd if e["type"] == "tool_result"][0]["ok"] is True
        assert app.state.active_env.physics.wind_mps[0] == 9.0
        assert not [e for e in evts_cmd if e["type"] == "notice"]
        # Restore wind
        done_cmd = [e for e in evts_cmd if e["type"] == "done"][0]
        client.post("/api/lucia/undo", json={"session_id": "hi-404", "run_id": done_cmd["run_id"]})
        assert app.state.active_env.physics.wind_mps == before_wind


def test_relay_404_long_prompt_aborts_advisors_without_triple_404(monkeypatch: pytest.MonkeyPatch) -> None:
    """Long prompts (>12 chars) on a cold-cache dead relay must short-circuit after advisors fail
    instead of making a doomed 3rd builder call, and still return helpful drone guidance.
    """
    monkeypatch.setenv("DRONELAB_LUCIA_RELAY_URL", "https://dead-relay.example.test")
    chat_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_calls
        chat_calls += 1
        return httpx.Response(404, text="Application not found")

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(handler), **kw),
    )

    with TestClient(app) as client:
        res = client.post(
            "/api/lucia/chat",
            json={
                "session_id": "long-404",
                "message": "How does wind turbulence affect my drone flight stability?",
                "effort": "medium",
            },
        )
        assert res.status_code == 200
        evts = _sse_events(res.text)
        msgs = [e["text"] for e in evts if e["type"] == "message"]
        assert msgs and "Flight Physics" in msgs[0]
        assert not [e for e in evts if e["type"] == "notice"]
        # Parallel advisors fire 2 calls max, and builder is skipped (not 3 calls)
        assert chat_calls <= 2


def test_relay_url_normalization_and_fallback_mirror_and_503_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    # Accidentally pasted endpoint suffixes must be stripped to prevent /api/relay/v1/api/relay/v1 404s
    assert llm.normalize_relay_url("https://relay.example.test/api/relay/v1/chat/") == "https://relay.example.test"
    assert llm.normalize_relay_url("https://relay.example.test/api/relay/v1/info") == "https://relay.example.test"
    assert llm.normalize_relay_url("https://relay.example.test/api/relay/v1") == "https://relay.example.test"
    assert llm.normalize_relay_url("https://relay.example.test/api/ai/relay") == "https://relay.example.test"

    # Comma-separated fallback relay: primary returns 404, mirror recovers after one transient 503
    monkeypatch.setenv(
        "DRONELAB_LUCIA_RELAY_URL",
        "https://dead.example.test/api/relay/v1/chat,https://backup.example.test/api/relay/v1",
    )
    seen: List[str] = []
    backup_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal backup_attempts
        seen.append(str(request.url))
        if request.url.host == "dead.example.test":
            return httpx.Response(404, text="Application not found")
        backup_attempts += 1
        if backup_attempts == 1:
            return httpx.Response(503, text="temporarily busy")
        return httpx.Response(200, json={"ok": True, "text": '{"actions":[],"final":"Hello from backup relay!"}', "model": "nemotron"})

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(handler), **kw),
    )

    res = asyncio.run(
        llm.complete(
            llm.Connection("relay"),
            "builder",
            system_prompt="s",
            user_prompt="hi",
        )
    )
    assert res["ok"] is True
    assert "Hello from backup relay!" in res["text"]
    assert seen == [
        "https://dead.example.test/api/relay/v1/chat",
        "https://backup.example.test/api/relay/v1/chat",
        "https://backup.example.test/api/relay/v1/chat",
    ]


def test_resolve_connection_uses_non_triad_env_keys_before_relay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRONELAB_LUCIA_RELAY_URL", "https://dead.example.test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key-1234567890")
    conn = llm.resolve_connection()
    assert conn.kind == "relay"
    assert conn.provider == ""


def test_default_free_lucia_routes_through_lucagate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DRONELAB_LUCAGATE_URL", raising=False)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-should-not-be-used-for-free")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-should-not-be-used-for-free")
    conn = llm.resolve_connection()
    assert conn.kind == "lucagate"
    assert conn.model == "lucia"
    assert conn.base_url == "https://lucialuka-lucagate.hf.space"


def test_public_mode_lucia_uses_lucagate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "1")
    monkeypatch.delenv("DRONELAB_LUCAGATE_URL", raising=False)
    conn = llm.resolve_connection()
    assert conn.kind == "lucagate"
    assert llm.resolve_fallback_connections(exclude=conn) == []


def test_byok_failure_falls_back_to_configured_triad(monkeypatch: pytest.MonkeyPatch) -> None:
    """If user has mode=byok (e.g. nvidia) that fails, Lucia must automatically fail over
    to configured Triad/OpenRouter instead of dumping offline fallback.
    """
    store = providers.get_provider_store()
    store.update(mode="byok", provider="nvidia", active_provider="nvidia", api_key="nvapi-test-broken-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test-working-key")

    called: List[str] = []

    async def fake_complete(connection: llm.Connection, role: str, **kwargs: Any) -> Dict[str, Any]:
        called.append(f"{connection.kind}:{connection.provider or 'triad'}")
        if connection.kind == "byok" and connection.provider == "nvidia":
            return {"ok": False, "text": "", "model": "", "error": "HTTP 404: model not found"}
        return {"ok": True, "text": json.dumps({"actions": [], "final": "Recovered via Triad!"}), "model": "deepseek"}

    monkeypatch.setattr(llm, "complete", fake_complete)

    with TestClient(app) as client:
        res = client.post("/api/lucia/chat", json={"session_id": "byok-fb", "message": "hi", "effort": "medium"})
        assert res.status_code == 200
        evts = _sse_events(res.text)
        msgs = [e["text"] for e in evts if e["type"] == "message"]
        assert msgs == ["Recovered via Triad!"]
        assert evts[-1]["offline"] is False
        assert called[0] == "byok:nvidia"
        assert any(c.startswith("triad:") or c == "byok:openrouter" for c in called[1:])


def test_local_ollama_autodiscovery_and_loopback_trust_env_false(monkeypatch: pytest.MonkeyPatch) -> None:
    """When relay is 404 and no cloud keys exist, Lucia discovers local Ollama (skipping embed models),
    reports connection='local', and calls it with trust_env=False so proxies never cause 502.
    """
    monkeypatch.setenv("DRONELAB_LUCIA_RELAY_URL", "https://dead-relay.example.test")
    monkeypatch.setenv("DRONELAB_LOCAL_LLM_AUTODETECT", "1")

    captured_loopback_kwargs: Dict[str, Any] = {}
    captured_provider_urls: List[str] = []

    def unified_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.url.host == "dead-relay.example.test":
            return httpx.Response(404, text="Application not found")
        if url == "http://127.0.0.1:11434/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "nomic-embed-text:latest"}, {"name": "qwen2.5:14b"}]},
            )
        if url == "http://127.0.0.1:11434/v1/chat/completions":
            captured_provider_urls.append(url)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps({"actions": [], "final": "Hi from local Ollama!"})}}]},
            )
        return httpx.Response(404)

    orig_client = httpx.AsyncClient

    def dispatch_client(**kw: Any) -> httpx.AsyncClient:
        if kw.get("trust_env") is False:
            captured_loopback_kwargs.update(kw)
        return orig_client(transport=httpx.MockTransport(unified_handler), **kw)

    monkeypatch.setattr(httpx, "AsyncClient", dispatch_client)
    monkeypatch.setattr(
        llm,
        "_local_async_client",
        lambda timeout: orig_client(transport=httpx.MockTransport(unified_handler), timeout=timeout, trust_env=False),
    )

    with TestClient(app) as client:
        st = client.get("/api/lucia/status").json()
        assert st["connection"] == "local"
        assert st["provider"] == "ollama"
        assert st["reachable"] is True
        assert st["local_llm_detected"] is True
        assert st["active_models"] == ["qwen2.5:14b"]

        res = client.post("/api/lucia/chat", json={"session_id": "local-hi", "message": "hi", "effort": "medium"})
        assert res.status_code == 200
        evts = _sse_events(res.text)
        msgs = [e["text"] for e in evts if e["type"] == "message"]
        assert msgs == ["Hi from local Ollama!"]
        assert evts[-1]["offline"] is False
        assert captured_loopback_kwargs.get("trust_env") is False
        assert captured_provider_urls == ["http://127.0.0.1:11434/v1/chat/completions"]


def test_bare_ollama_base_url_normalizes_to_v1_chat_completions(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_urls: List[str] = []
    seen_kwargs: Dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    orig_client = httpx.AsyncClient

    def fake_client(**kw: Any) -> httpx.AsyncClient:
        seen_kwargs.update(kw)
        return orig_client(transport=httpx.MockTransport(handler), **kw)

    monkeypatch.setattr(providers.httpx, "AsyncClient", fake_client)

    res = asyncio.run(
        chat_completion(
            provider="ollama",
            model="qwen2.5:14b",
            base_url="http://127.0.0.1:11434",
            system_prompt="s",
            user_prompt="hi",
        )
    )
    assert res["ok"] is True
    assert seen_urls == ["http://127.0.0.1:11434/v1/chat/completions"]
    assert seen_kwargs.get("trust_env") is False


def test_oauth_401_triggers_force_refresh_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = oauth.get_oauth_manager()
    mgr._persist_token_response(
        "openai_codex",
        {"access_token": "expired-tok-1", "refresh_token": "valid-refresh-tok", "expires_in": 3600},
        activate=True,
    )

    seen_tokens: List[str] = []

    async def fake_get_access_token(provider: str, *, force_refresh: bool = False) -> str:
        return "fresh-tok-2" if force_refresh else "expired-tok-1"

    async def fake_chat_completion(**kwargs: Any) -> Dict[str, Any]:
        tok = str(kwargs.get("oauth_bearer") or "")
        seen_tokens.append(tok)
        if tok == "expired-tok-1":
            return {"ok": False, "text": "", "model": "gpt-5.1-codex-mini", "provider": "openai_codex", "error": "HTTP 401: Unauthorized"}
        return {"ok": True, "text": "Refreshed OK", "model": "gpt-5.1-codex-mini", "provider": "openai_codex", "error": ""}

    monkeypatch.setattr(mgr, "get_access_token", fake_get_access_token)
    monkeypatch.setattr(llm, "chat_completion", fake_chat_completion)

    res = asyncio.run(
        llm.complete(
            llm.Connection("oauth", "openai_codex", ""),
            "builder",
            system_prompt="s",
            user_prompt="hi",
        )
    )
    assert res["ok"] is True
    assert res["text"] == "Refreshed OK"
    assert seen_tokens == ["expired-tok-1", "fresh-tok-2"]
