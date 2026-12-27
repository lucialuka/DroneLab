"""Security and functionality tests for DRONELAB_PUBLIC_MODE=1."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.ai.router import reset_rate_limits
from backend.config import get_cors_origins, get_env_key_status
from backend.main import app


@pytest.fixture(autouse=True)
def _clean_rate_limits():
    reset_rate_limits()
    yield
    reset_rate_limits()


def test_public_mode_health_hides_paths_and_key_prefixes(monkeypatch):
    fake_nv = "nvapi-SUPERSECRET_TEST_KEY_9999999999"
    fake_or = "sk-or-v1-SUPERSECRET_OR_KEY_8888888888"
    monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "1")
    monkeypatch.setenv("NVIDIA_API_KEY", fake_nv)
    monkeypatch.setenv("OPENROUTER_API_KEY", fake_or)

    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        raw = res.text

        assert body["public_mode"] is True
        assert "dronelab_home" not in body
        assert "workspace" not in body
        assert body["env_keys"]["nvidia"]["configured"] is True
        assert body["env_keys"]["nvidia"]["masked"] == ""
        assert body["env_keys"]["openrouter"]["configured"] is True
        assert body["env_keys"]["openrouter"]["masked"] == ""
        assert fake_nv not in raw
        assert fake_or not in raw
        assert "nvapi-" not in raw
        assert "sk-or-" not in raw
        assert res.headers.get("x-content-type-options") == "nosniff"


def test_public_mode_ai_status_shows_lucagate_without_secrets(monkeypatch):
    fake_nv = "nvapi-PUBLIC_STATUS_SECRET_1234567890"
    fake_or = "sk-or-v1-PUBLIC_STATUS_SECRET_0987654321"
    monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "1")
    monkeypatch.setenv("NVIDIA_API_KEY", fake_nv)
    monkeypatch.setenv("OPENROUTER_API_KEY", fake_or)

    with TestClient(app) as client:
        res = client.get("/api/ai/status")
        assert res.status_code == 200
        data = res.json()
        raw = res.text

        assert data["public_mode"] is True
        assert data["mode"] == "lucagate"
        assert data["active_provider"] == "lucagate"
        assert "oauth" not in data
        assert data["triad"]["nemotron_ultra"]["configured"] is True
        assert data["triad"]["muse_ember"]["configured"] is True
        assert data["triad"]["deepseek_flash"]["configured"] is True
        assert data["providers"]["nvidia"]["masked"] == ""
        assert data["providers"]["openrouter"]["masked"] == ""
        assert fake_nv not in raw
        assert fake_or not in raw


def test_public_mode_blocks_key_mutating_and_admin_endpoints(monkeypatch):
    monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "1")

    with TestClient(app) as client:
        assert client.put("/api/ai/config", json={"base_url": "https://evil.example"}).status_code == 403
        assert client.get("/api/ai/oauth/openai_codex/status").status_code == 404
        assert client.post("/api/ai/oauth/openai_codex/start").status_code == 404
        assert client.post("/api/ai/oauth/openai_codex/complete", json={}).status_code == 404
        assert client.post("/api/ai/oauth/openai_codex/disconnect").status_code == 404
        assert client.put("/api/ai/oauth/google_gemini/client", json={}).status_code == 404
        assert client.post("/api/models/connect-folder", json={"path": "/etc"}).status_code == 403
        assert client.post("/api/models/hf/download", json={"repo_id": "foo/bar"}).status_code == 403
        assert client.post("/api/ssh/test", json={"host": "127.0.0.1", "username": "root"}).status_code == 403
        assert client.get("/api/ssh/status").status_code == 403
        assert client.post("/api/ssh/stop").status_code == 403
        assert client.post("/api/ssh/pull").status_code == 403
        assert client.delete("/api/dataset/clear").status_code == 403


def test_public_mode_prompt_length_and_rate_limit(monkeypatch):
    monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "1")
    monkeypatch.setenv("AI_MAX_PROMPT_CHARS", "6000")
    monkeypatch.setattr("backend.ai.router.AI_RATE_LIMIT_PER_MIN", 2)
    monkeypatch.setattr("backend.ai.router.AI_MAX_PROMPT_CHARS", 500)

    async def _fake_stream(**_kwargs):
        yield 'data: {"done": true, "thought": "ok"}\n\n'

    monkeypatch.setattr("backend.ai.router.stream_ai_assist", _fake_stream)

    with TestClient(app) as client:
        too_long = client.post("/api/ai/assist", json={"task": "chat", "prompt": "x" * 501})
        assert too_long.status_code == 413

        headers = {"CF-Connecting-IP": "203.0.113.10"}
        assert client.post("/api/ai/assist", json={"task": "chat", "prompt": "hi"}, headers=headers).status_code == 200
        assert client.post("/api/ai/assist", json={"task": "chat", "prompt": "hi"}, headers=headers).status_code == 200
        limited = client.post("/api/ai/assist", json={"task": "chat", "prompt": "hi"}, headers=headers)
        assert limited.status_code == 429

        # Different IP still gets its own quota
        other = client.post(
            "/api/ai/assist",
            json={"task": "chat", "prompt": "hi"},
            headers={"CF-Connecting-IP": "203.0.113.11"},
        )
        assert other.status_code == 200


def test_public_mode_forces_triad_routing_in_assist(monkeypatch):
    monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "1")
    captured = {}

    async def _capture_stream(**kwargs):
        captured.update(kwargs)
        yield 'data: {"done": true, "thought": "ok"}\n\n'

    monkeypatch.setattr("backend.ai.router.stream_ai_assist", _capture_stream)

    with TestClient(app) as client:
        res = client.post(
            "/api/ai/assist",
            json={
                "task": "chat",
                "prompt": "hello",
                "provider": "openai",
                "model": "gpt-5-expensive",
            },
        )
        assert res.status_code == 200
        assert captured["provider_override"] == "triad"
        assert captured["model_override"] is None


def test_cors_origins_and_private_mode_compatibility(monkeypatch):
    monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "1")
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    origins = get_cors_origins()
    assert "https://dronelab-web.lucaf.me" in origins
    assert "https://dronelab.lucaf.me" in origins
    assert "https://lucaf.me" in origins
    assert "*" not in origins

    monkeypatch.setenv("DRONELAB_PUBLIC_MODE", "0")
    assert get_cors_origins() == ["*"]
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-ABCDEFGH123456")
    st = get_env_key_status()
    assert st["nvidia"]["configured"] is True
    assert st["nvidia"]["masked"] != ""
