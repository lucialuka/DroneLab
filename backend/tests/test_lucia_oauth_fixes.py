"""Tests for Lucia live routing, cooldown cache, LucaGate resilience, OAuth removal, and relay fallback."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.ai import model_routes, providers, router as ai_router
from backend.ai.lucia import agent, llm
from backend.ai.providers import AIProviderStore, chat_completion
from backend.main import app


def _sse_events(body: str) -> List[Dict[str, Any]]:
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


@pytest.fixture(autouse=True)
def _clean_caches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    model_routes.clear_route_cooldowns()
    llm.clear_relay_health_cache()
    llm.clear_lucagate_health_cache()
    llm.clear_local_llm_cache()
    ai_router.reset_rate_limits()
    monkeypatch.delenv("DRONELAB_PUBLIC_MODE", raising=False)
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
    monkeypatch.setattr(providers, "_store_singleton", isolated_store)
    yield
    model_routes.clear_route_cooldowns()
    llm.clear_relay_health_cache()
    llm.clear_lucagate_health_cache()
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
        assert body["max_tokens"] >= 256
        reply = {"actions": [], "final": "Gateway replied."}
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(reply)}}]},
            headers={"X-LucaGate-Model": resolved_model},
        )

    async_client = httpx.AsyncClient
    monkeypatch.setattr(
        providers.httpx,
        "AsyncClient",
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


def test_lucagate_byok_without_key_uses_free_url(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_urls: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        providers.httpx,
        "AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(handler), **kw),
    )

    res = asyncio.run(chat_completion(
        provider="lucagate",
        model="lucia",
        base_url="https://lucialuka-lucagate.hf.space/v1",
        system_prompt="s",
        user_prompt="ping",
        max_tokens=32,
    ))
    assert res["ok"] is True
    assert seen_urls == ["https://lucialuka-lucagate.hf.space/api/free/v1/chat/completions"]


def test_legacy_providers_json_normalizes_to_lucagate_and_oauth_removed(tmp_path: Path) -> None:
    for legacy_mode, legacy_provider in (("triad", "triad"), ("oauth", "openai_codex")):
        cfg = tmp_path / f"{legacy_mode}.json"
        cfg.write_text(json.dumps({
            "mode": legacy_mode,
            "active_provider": legacy_provider,
            "active_model": "gpt-5.1-codex-mini",
            "providers": {"nvidia": {"api_key": "nvapi-keep-me"}},
        }), encoding="utf-8")
        st = AIProviderStore(config_path=cfg)
        assert st.get_mode() == "lucagate"
        assert st.get_active_provider() == "lucagate"
        assert st.get_provider_entry("nvidia")["api_key"] == "nvapi-keep-me"

        # update(mode="oauth") is ignored; update(mode="triad") maps to "lucagate"
        st.update(mode="oauth")
        assert st.get_mode() == "lucagate"
        st.update(mode="byok", active_provider="nvidia")
        assert st.get_mode() == "byok"
        st.update(mode="triad")
        assert st.get_mode() == "lucagate"
        assert st.get_active_provider() == "lucagate"

    with TestClient(app) as client:
        for method, path in (
            ("get", "/api/ai/oauth/openai_codex/status"),
            ("get", "/api/ai/oauth/google_gemini/status"),
            ("put", "/api/ai/oauth/google_gemini/client"),
            ("post", "/api/ai/oauth/openai_codex/start"),
            ("post", "/api/ai/oauth/openai_codex/complete"),
            ("post", "/api/ai/oauth/openai_codex/disconnect"),
        ):
            resp = getattr(client, method)(path, json={}) if method in ("post", "put") else getattr(client, method)(path)
            assert resp.status_code == 404, f"Expected 404 for {method.upper()} {path}, got {resp.status_code}"

        bad = client.put("/api/ai/config", json={"mode": "oauth", "active_provider": "openai_codex"})
        assert bad.status_code == 400
        status = client.get("/api/ai/status").json()
        assert "oauth" not in status
        assert status["mode"] == "lucagate"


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

    res1 = asyncio.run(model_routes.call_role("analyst", system_prompt="s", user_prompt="u"))
    assert res1["ok"] is True
    assert res1["text"] == "alive"
    assert len(seen_calls) == 4
    first_dead = seen_calls[0]
    winner = seen_calls[3]

    seen_calls.clear()
    res2 = asyncio.run(model_routes.call_role("analyst", system_prompt="s", user_prompt="u"))
    assert res2["ok"] is True
    assert seen_calls == [winner]
    assert first_dead not in seen_calls

    model_routes.clear_route_cooldowns()
    seen_calls.clear()
    asyncio.run(model_routes.call_role("analyst", system_prompt="s", user_prompt="u"))
    assert seen_calls[0] == first_dead


# ---------------------------------------------------------------------------
# LucaGate health caching, /health fallback, proxy resilience & completions
# ---------------------------------------------------------------------------

def test_lucagate_health_fallback_and_ttl_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRONELAB_LUCAGATE_URL", "https://lucagate.example.test")
    hits: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.path)
        if request.url.path == "/api/free/v1/info":
            return httpx.Response(503, text="busy") if hits.count("/api/free/v1/info") == 1 else httpx.Response(404)
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True, "gateway_key_configured": True})
        return httpx.Response(404)

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(handler), **kw),
    )

    h1 = asyncio.run(llm.check_lucagate_health())
    assert h1["reachable"] is True
    assert hits == ["/api/free/v1/info", "/api/free/v1/info", "/health"]

    # Cached for 60s when reachable
    hits.clear()
    h2 = asyncio.run(llm.check_lucagate_health())
    assert h2["reachable"] is True
    assert hits == []

    # force=True bypasses cache
    h3 = asyncio.run(llm.check_lucagate_health(force=True))
    assert h3["reachable"] is True
    assert "/health" in hits


def test_lucagate_proxy_importerror_fallback_and_status_no_500(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRONELAB_LUCAGATE_URL", "https://lucagate.example.test")
    seen_kwargs: List[Dict[str, Any]] = []
    orig_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"available": True, "models": ["lucia"]})

    def proxy_broken_client(**kw: Any) -> httpx.AsyncClient:
        seen_kwargs.append(dict(kw))
        if kw.get("trust_env") is not False:
            raise ImportError("Using SOCKS proxy, but the 'socksio' package is not installed.")
        return orig_client(transport=httpx.MockTransport(handler), **kw)

    monkeypatch.setattr(llm.httpx, "AsyncClient", proxy_broken_client)

    with TestClient(app) as client:
        r = client.get("/api/lucia/status?refresh=1")
        assert r.status_code == 200
        assert r.json()["reachable"] is True
        assert seen_kwargs[0].get("follow_redirects") is True
        assert seen_kwargs[1].get("trust_env") is False

    # Even if client constructor throws RuntimeError, /api/lucia/status still returns HTTP 200
    def always_boom(**kw: Any) -> httpx.AsyncClient:
        raise RuntimeError("ssl context error")

    monkeypatch.setattr(llm.httpx, "AsyncClient", always_boom)
    with TestClient(app) as client:
        r2 = client.get("/api/lucia/status?refresh=1")
        assert r2.status_code == 200
        assert r2.json()["reachable"] is False
        assert "RuntimeError" in r2.json()["detail"]


def test_lucagate_complete_min_tokens_reasoning_retry_and_cache_update(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRONELAB_LUCAGATE_URL", "https://lucagate.example.test")
    attempts = 0
    captured_max_tokens: List[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        body = json.loads(request.content)
        captured_max_tokens.append(body["max_tokens"])
        if attempts == 1:
            return httpx.Response(503, text="cold start")
        return httpx.Response(
            200,
            json={
                "choices": [{
                    "message": {
                        "content": "",
                        "reasoning_details": [{"type": "reasoning.text", "text": "OK from reasoning"}],
                    }
                }]
            },
            headers={"X-LucaGate-Model": "openrouter/nvidia/nemotron-3.5-super-vl:free"},
        )

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(handler), **kw),
    )

    res = asyncio.run(llm._lucagate_complete("analyst", "sys", "ping", [], None, 64, 10.0))
    assert res["ok"] is True
    assert res["text"] == "OK from reasoning"
    assert res["model"] == "openrouter/nvidia/nemotron-3.5-super-vl:free"
    assert captured_max_tokens == [256, 256]

    # Cache must now report reachable=True without calling /api/free/v1/info
    cached = asyncio.run(llm.check_lucagate_health())
    assert cached["reachable"] is True


def test_lucagate_complete_retries_connect_and_read_errors_and_floors_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRONELAB_LUCAGATE_URL", "https://lucagate.example.test")
    attempts = 0
    seen_max_tokens: List[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        seen_max_tokens.append(json.loads(request.content)["max_tokens"])
        if attempts == 1:
            raise httpx.ConnectError("transient connect reset", request=request)
        if attempts == 2:
            raise httpx.ReadError("transient read reset", request=request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "I am online."}}]})

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(handler), **kw),
    )

    res = asyncio.run(llm._lucagate_complete("builder", "sys", "hi", [], None, 600, 10.0))
    assert res["ok"] is True
    assert res["text"] == "I am online."
    assert attempts == 3
    assert seen_max_tokens == [1024, 1024, 1024]


def test_agent_advisor_strips_raw_thinking_monologue(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRONELAB_LUCAGATE_URL", "https://lucagate.example.test")

    async def fake_complete(connection: llm.Connection, role: str, **kwargs: Any):
        if role in ("analyst", "math"):
            return {
                "ok": True,
                "text": "Here's a thinking process:\n\n1. **Analyze User Input:** blah blah",
                "model": "nvidia/nemotron-3.5-lightning:free",
            }
        return {
            "ok": True,
            "text": json.dumps({"actions": [], "final": "I am online."}),
            "model": "nvidia/nemotron-3.5-super-vl:free",
        }

    monkeypatch.setattr(llm, "complete", fake_complete)

    with TestClient(app) as client:
        res = client.post(
            "/api/lucia/chat",
            json={"session_id": "advisor-filter", "message": "Reply confirming you are online.", "effort": "medium"},
        )
        assert res.status_code == 200
        evts = _sse_events(res.text)
        advisors = [e for e in evts if e["type"] == "advisor" and e["status"] != "running"]
        assert advisors
        for adv in advisors:
            assert "thinking process" not in adv["text"].lower()
            assert adv["text"] == ""
            assert adv["status"] == "failed"
        assert any(e.get("type") == "message" and e.get("text") == "I am online." for e in evts)


def test_agent_lucagate_attempts_complete_directly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRONELAB_LUCAGATE_URL", "https://lucagate.example.test")
    health_called = False
    complete_called = False

    async def fake_health(force: bool = False):
        nonlocal health_called
        health_called = True
        return {"configured": True, "reachable": False, "detail": "stale"}

    async def fake_complete(connection: llm.Connection, role: str, **kwargs: Any):
        nonlocal complete_called
        complete_called = True
        return {"ok": True, "text": json.dumps({"actions": [], "final": "Direct LucaGate OK."}), "model": "lucia"}

    monkeypatch.setattr(llm, "check_lucagate_health", fake_health)
    monkeypatch.setattr(llm, "complete", fake_complete)

    with TestClient(app) as client:
        res = client.post("/api/lucia/chat", json={"session_id": "lg-direct", "message": "hi", "effort": "medium"})
        assert res.status_code == 200
        evts = _sse_events(res.text)
        assert complete_called is True
        assert health_called is False
        assert any(e.get("text") == "Direct LucaGate OK." for e in evts)


def test_api_ai_test_lucagate_and_byok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRONELAB_LUCAGATE_URL", "https://lucagate.example.test")
    captured: Dict[str, Any] = {}

    async def fake_health(force: bool = False):
        captured["force"] = force
        return {"configured": True, "reachable": True, "url": "https://lucagate.example.test", "models": ["lucia"]}

    async def fake_lg_complete(role, system, user, history, effort, max_tokens, timeout_s):
        captured["max_tokens"] = max_tokens
        return {"ok": True, "text": "OK", "model": "openrouter/nvidia/nemotron-3.5-super-vl:free", "error": ""}

    monkeypatch.setattr(llm, "check_lucagate_health", fake_health)
    monkeypatch.setattr(llm, "_lucagate_complete", fake_lg_complete)

    with TestClient(app) as client:
        r_lg = client.post("/api/ai/test", json={"provider": "lucagate"})
        assert r_lg.status_code == 200
        assert r_lg.json()["ok"] is True
        assert r_lg.json()["provider"] == "lucagate"
        assert captured["force"] is True
        assert captured["max_tokens"] == 256

        r_legacy = client.post("/api/ai/test", json={"provider": "triad"})
        assert r_legacy.status_code == 200
        assert r_legacy.json()["ok"] is True
        assert r_legacy.json()["provider"] == "lucagate"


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
        assert "oauth_connected" not in body
        assert body["modes"] == ["plan", "auto", "bypass"]
        assert body["efforts"] == ["medium", "high", "xhigh", "max"]
        assert hits == 1  # cached for 60s


def test_relay_404_on_hi_greets_cleanly_without_error_wall_and_caches_dead_relay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DRONELAB_LUCIA_RELAY_URL", "https://dronelab-web.lucaf.me")
    relay_hits: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        relay_hits.append(str(request.url))
        return httpx.Response(404, json={"status": "error", "code": 404, "message": "Application not found"})

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(handler), **kw),
    )

    with TestClient(app) as client:
        res_hi = client.post("/api/lucia/chat", json={"session_id": "hi-404", "message": "hi", "effort": "medium"})
        assert res_hi.status_code == 200
        evts_hi = _sse_events(res_hi.text)
        assert not [e["text"] for e in evts_hi if e["type"] == "error"]
        assert not [e["text"] for e in evts_hi if e["type"] == "notice"]
        msgs_hi = [e["text"] for e in evts_hi if e["type"] == "message"]
        assert len(msgs_hi) == 1
        assert "Lucia" in msgs_hi[0]
        assert "HTTP 404" not in msgs_hi[0]
        assert "OAuth" not in msgs_hi[0]
        assert len(relay_hits) == 1

        res_status = client.post(
            "/api/lucia/chat",
            json={"session_id": "hi-404", "message": "what is my workspace status?", "effort": "medium"},
        )
        assert res_status.status_code == 200
        msg_status = [e["text"] for e in _sse_events(res_status.text) if e["type"] == "message"][0]
        assert "Workspace Status" in msg_status
        assert len(relay_hits) == 1

        before_wind = app.state.active_env.physics.wind_mps
        res_cmd = client.post(
            "/api/lucia/chat",
            json={"session_id": "hi-404", "message": "set wind to 9", "mode": "auto", "effort": "medium"},
        )
        evts_cmd = _sse_events(res_cmd.text)
        assert [e for e in evts_cmd if e["type"] == "tool_result"][0]["ok"] is True
        assert app.state.active_env.physics.wind_mps[0] == 9.0
        done_cmd = [e for e in evts_cmd if e["type"] == "done"][0]
        client.post("/api/lucia/undo", json={"session_id": "hi-404", "run_id": done_cmd["run_id"]})
        assert app.state.active_env.physics.wind_mps == before_wind


def test_relay_404_long_prompt_aborts_advisors_without_triple_404(monkeypatch: pytest.MonkeyPatch) -> None:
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
        assert chat_calls <= 2


def test_relay_url_normalization_and_fallback_mirror_and_503_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    assert llm.normalize_relay_url("https://relay.example.test/api/relay/v1/chat/") == "https://relay.example.test"
    assert llm.normalize_relay_url("https://relay.example.test/api/relay/v1/info") == "https://relay.example.test"
    assert llm.normalize_relay_url("https://relay.example.test/api/relay/v1") == "https://relay.example.test"
    assert llm.normalize_relay_url("https://relay.example.test/api/ai/relay") == "https://relay.example.test"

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

    res = asyncio.run(llm.complete(llm.Connection("relay"), "builder", system_prompt="s", user_prompt="hi"))
    assert res["ok"] is True
    assert "Hello from backup relay!" in res["text"]
    assert seen == [
        "https://dead.example.test/api/relay/v1/chat",
        "https://backup.example.test/api/relay/v1/chat",
        "https://backup.example.test/api/relay/v1/chat",
    ]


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
        assert [e["text"] for e in evts if e["type"] == "message"] == ["Recovered via Triad!"]
        assert evts[-1]["offline"] is False
        assert called[0] == "byok:nvidia"
        assert any(c.startswith("triad:") or c == "byok:openrouter" for c in called[1:])


def test_local_ollama_autodiscovery_and_loopback_trust_env_false(monkeypatch: pytest.MonkeyPatch) -> None:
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
        assert [e["text"] for e in evts if e["type"] == "message"] == ["Hi from local Ollama!"]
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
