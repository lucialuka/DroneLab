"""Lucia agent, free relay and desktop local-server guard."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

import pytest
import trimesh
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.ai import relay
from backend.ai.lucia import agent, llm
from backend.ai.lucia.tools import TOOLS
from backend.ai.model_routes import available_routes
from backend.ai.router import reset_rate_limits
from backend.local_security import LocalAppGuard
from backend.main import app


def events(body: str) -> List[Dict[str, Any]]:
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


def of(evs: List[Dict[str, Any]], kind: str) -> List[Dict[str, Any]]:
    return [e for e in evs if e["type"] == kind]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setenv("DRONELAB_LUCIA_RELAY_URL", "off")
    monkeypatch.setenv("DRONELAB_LUCAGATE_URL", "off")
    monkeypatch.setenv("DRONELAB_LOCAL_LLM_AUTODETECT", "0")
    for name in ("NVIDIA_API_KEY", "OPENROUTER_API_KEY", "DRONELAB_PUBLIC_MODE", "LUCIA_RELAY_ENABLED", "LUCAGATE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    llm.clear_relay_health_cache()
    llm.clear_lucagate_health_cache()
    llm.clear_local_llm_cache()
    monkeypatch.setattr(llm, "resolve_connection", lambda: llm.Connection("offline"))
    reset_rate_limits()
    relay.reset_limits()
    yield
    llm.clear_relay_health_cache()
    llm.clear_lucagate_health_cache()
    llm.clear_local_llm_cache()
    reset_rate_limits()
    relay.reset_limits()


@pytest.fixture()
def client():
    with TestClient(app) as test_client:
        yield test_client


def chat(client: TestClient, message: str, **extra: Any) -> List[Dict[str, Any]]:
    res = client.post("/api/lucia/chat", json={"session_id": "t", "message": message, **extra})
    assert res.status_code == 200, res.text
    return events(res.text)


def script(monkeypatch, replies: List[Any]) -> List[str]:
    """Drive the agent with canned model replies and record what it was asked."""
    seen: List[str] = []

    async def fake_complete(connection, role, **kwargs):
        seen.append(kwargs["user_prompt"])
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {"ok": True, "text": reply if isinstance(reply, str) else json.dumps(reply), "model": "test/model"}

    monkeypatch.setattr(llm, "resolve_connection", lambda: llm.Connection("byok", "openai", "test/model"))
    monkeypatch.setattr(llm, "complete", fake_complete)
    return seen


def test_status_lists_modes_and_efforts(client):
    body = client.get("/api/lucia/status").json()
    assert body["name"] == "Lucia"
    assert body["modes"] == ["plan", "auto", "bypass"]
    assert body["efforts"] == ["medium", "high", "xhigh", "max"]
    assert body["connection"] == "offline"
    assert "oauth_connected" not in body


def test_status_refresh_forces_lucagate_probe_and_never_500s(client, monkeypatch):
    monkeypatch.setenv("DRONELAB_LUCAGATE_URL", "https://lucagate.example.test")
    monkeypatch.setattr(llm, "resolve_connection", llm.free_lucagate_connection)
    calls: List[bool] = []

    async def fake_check(force: bool = False):
        calls.append(force)
        return {
            "configured": True,
            "reachable": True,
            "url": "https://lucagate.example.test",
            "detail": "Free LucaGate is reachable.",
            "models": ["lucia", "lucia-builder"],
        }

    monkeypatch.setattr(llm, "check_lucagate_health", fake_check)
    r1 = client.get("/api/lucia/status")
    r2 = client.get("/api/lucia/status?refresh=1")
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["connection"] == "lucagate"
    assert r1.json()["reachable"] is True
    assert calls == [False, True]


def test_auto_mode_changes_the_world_and_can_be_undone(client):
    before = app.state.active_env.physics.wind_mps
    evs = chat(client, "set wind to 7", mode="auto")
    assert of(evs, "tool_result")[0]["ok"] is True
    assert app.state.active_env.physics.wind_mps[0] == 7.0
    done = of(evs, "done")[0]
    assert done["can_undo"] is True and done["offline"] is True

    res = client.post("/api/lucia/undo", json={"session_id": "t", "run_id": done["run_id"]})
    assert res.status_code == 200
    assert app.state.active_env.physics.wind_mps == before
    assert client.post("/api/lucia/undo", json={"session_id": "t", "run_id": done["run_id"]}).status_code == 404


def test_plan_mode_changes_nothing_until_the_plan_is_run(client):
    before = app.state.active_env.physics.wind_mps
    evs = chat(client, "set wind to 11", mode="plan")
    assert app.state.active_env.physics.wind_mps == before
    assert of(evs, "tool_result")[0]["planned"] is True
    plan = of(evs, "plan")[0]

    res = client.post("/api/lucia/plan/execute", json={"session_id": "t", "plan_id": plan["plan_id"]})
    assert res.status_code == 200
    assert app.state.active_env.physics.wind_mps[0] == 11.0
    again = client.post("/api/lucia/plan/execute", json={"session_id": "t", "plan_id": plan["plan_id"]})
    assert again.status_code == 404


def _drive_clear(mode: str, decision: bool | None, monkeypatch) -> tuple[List[Dict[str, Any]], List[bool]]:
    ran: List[bool] = []

    async def fake_clear(ctx, args):
        ran.append(True)
        return {"summary": "cleared"}

    monkeypatch.setattr(TOOLS["clear_dataset"], "handler", fake_clear)

    async def drive() -> List[Dict[str, Any]]:
        run = agent.LuciaRun(app, agent.Session(), mode=mode, effort="medium")
        out: List[Dict[str, Any]] = []
        async for chunk in run.run("delete the dataset", []):
            for event in events(chunk):
                out.append(event)
                if event["type"] == "approval_required":
                    assert decision is not None
                    assert agent.resolve_approval(event["approval_id"], decision)
        return out

    with TestClient(app):
        return asyncio.run(drive()), ran


@pytest.mark.parametrize("decision", [True, False])
def test_auto_mode_asks_before_destructive_actions(decision, monkeypatch):
    evs, ran = _drive_clear("auto", decision, monkeypatch)
    assert of(evs, "approval_required")
    assert bool(ran) is decision
    assert of(evs, "tool_result")[0]["ok"] is decision


def test_without_permission_mode_never_asks(monkeypatch):
    evs, ran = _drive_clear("bypass", None, monkeypatch)
    assert not of(evs, "approval_required")
    assert ran == [True]


def test_model_tool_loop_runs_tools_and_reports(client, monkeypatch):
    seen = script(monkeypatch, [
        {"thought": "windy", "actions": [{"tool": "set_physics", "args": {"wind_mps": [3, 0, 0]}}], "final": None},
        {"actions": [], "final": "Wind is now 3 m/s."},
    ])
    evs = chat(client, "a breeze please", effort="medium")
    assert of(evs, "message")[0]["text"] == "Wind is now 3 m/s."
    assert app.state.active_env.physics.wind_mps[0] == 3.0
    assert "Tool results" in seen[1]


def test_failed_tool_is_fed_back_not_reported_as_done(client, monkeypatch):
    seen = script(monkeypatch, [
        {"actions": [{"tool": "set_physics", "args": {"gravity_mps2": 9999}}], "final": "All set."},
        {"actions": [], "final": "Gravity is out of range."},
    ])
    evs = chat(client, "gravity 9999", effort="medium")
    assert of(evs, "tool_result")[0]["ok"] is False
    assert of(evs, "message")[0]["text"] == "Gravity is out of range."
    assert len(seen) == 2


def test_unexpected_errors_end_the_stream_cleanly(client, monkeypatch):
    script(monkeypatch, [RuntimeError("boom")])
    evs = chat(client, "anything", effort="medium")
    assert "boom" in of(evs, "error")[0]["text"]
    assert evs[-1]["type"] == "done"


def test_keys_are_redacted_from_replies(client, monkeypatch):
    secret = "nvapi-LUCIA_TEST_SECRET_123456789"
    monkeypatch.setenv("NVIDIA_API_KEY", secret)
    script(monkeypatch, [{"actions": [], "final": f"your key is {secret}"}])
    res = client.post("/api/lucia/chat", json={"session_id": "r", "message": "hi", "effort": "medium"})
    assert secret not in res.text


def test_cad_file_from_other_software_becomes_the_robot(client):
    stl = trimesh.creation.box(extents=(350, 350, 80)).export(file_type="stl")
    res = client.post("/api/lucia/attachments", files={"file": ("frame.stl", stl, "model/stl")})
    assert res.status_code == 200, res.text
    original = app.state.active_robot.model_copy(deep=True)
    try:
        evs = chat(client, "import this in mm", attachments=[res.json()["id"]])
        results = of(evs, "tool_result")
        assert results and results[0]["ok"], results
        assert "robot" in results[0]["changes"]
    finally:
        app.state.active_robot = original


def test_unsupported_attachment_is_rejected(client):
    res = client.post("/api/lucia/attachments", files={"file": ("virus.exe", b"MZ", "application/octet-stream")})
    assert res.status_code == 400


def test_expired_plan_is_rejected(client):
    res = client.post("/api/lucia/plan/execute", json={"session_id": "missing", "plan_id": "gone", "effort": "medium"})
    assert res.status_code == 404
    assert "no longer available" in res.json()["detail"]


def test_plan_removed_during_execute_still_finishes(client):
    session = agent.get_session("race")
    session.plans["gone"] = []
    run = agent.LuciaRun(app, session, mode="bypass", effort="medium")
    session.plans.pop("gone")

    async def collect():
        return [event async for event in run.run_plan("gone")]

    kinds = [json.loads(frame[6:])["type"] for frame in asyncio.run(collect()) if frame.startswith("data: ")]
    assert "error" in kinds
    assert kinds[-1] == "done"


def test_yaml_manual_is_accepted_and_survives_a_registry_reset(client):
    from backend.ai.lucia import attachments

    res = client.post("/api/lucia/attachments", files={"file": ("motors.yaml", b"kv: 920\n", "text/yaml")})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["kind"] == "manual"
    attachments._REGISTRY.clear()
    restored = attachments.get_attachment(body["id"])
    assert restored is not None
    assert restored.name == "motors.yaml"
    assert restored.path.read_bytes() == b"kv: 920\n"


def test_relay_is_off_unless_this_is_a_server(client):
    body = {"role": "builder", "messages": [{"role": "user", "content": "hi"}]}
    assert client.post("/api/relay/v1/chat", json=body).status_code == 404


def test_relay_answers_without_exposing_keys_and_is_rate_limited(client, monkeypatch):
    secret = "sk-or-v1-LUCIA_RELAY_SECRET_1234567890"
    monkeypatch.setenv("LUCIA_RELAY_ENABLED", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    monkeypatch.setenv("LUCIA_RELAY_PER_MIN", "2")
    calls: List[Dict[str, Any]] = []

    async def fake_lucagate(role, system, user, history, effort, max_tokens, timeout_s):
        calls.append({"role": role, "user": user, "allow_paid": False})
        return {"ok": True, "text": f"echo {secret}", "model": "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free"}

    monkeypatch.setattr(llm, "_lucagate_complete", fake_lucagate)
    body = {"role": "builder", "model": "openai/expensive", "messages": [{"role": "user", "content": "hi"}]}
    first = client.post("/api/relay/v1/chat", json=body)
    assert first.status_code == 200
    assert secret not in first.text
    assert calls[0]["allow_paid"] is False and "model" not in calls[0]
    assert client.post("/api/relay/v1/chat", json=body).status_code == 200
    assert client.post("/api/relay/v1/chat", json=body).status_code == 429


def test_relay_rejects_oversized_requests(client, monkeypatch):
    monkeypatch.setenv("LUCIA_RELAY_ENABLED", "1")
    body = {"role": "builder", "messages": [{"role": "user", "content": "x" * 70_000}]}
    assert client.post("/api/relay/v1/chat", json=body).status_code == 413


def test_free_routes_never_include_paid_models(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-x")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-x")
    for role in ("analyst", "math", "builder", "critic"):
        routes = available_routes(role, allow_paid=False)
        assert routes
        assert all("nemotron" in model for _, model, _ in routes)


def test_local_guard_blocks_other_sites():
    inner = FastAPI()

    @inner.get("/api/ping")
    def ping():
        return {"ok": True}

    inner.add_middleware(LocalAppGuard, token="secret", port=47821)
    guarded = TestClient(inner, base_url="http://127.0.0.1:47821")
    ok = {"X-DroneLab-Token": "secret"}
    assert guarded.get("/api/ping", headers=ok).status_code == 200
    assert guarded.get("/api/ping", cookies={"dronelab_token": "secret"}).status_code == 200
    guarded.cookies.clear()
    assert guarded.get("/api/ping").status_code == 401
    assert guarded.get("/api/ping", headers={"X-DroneLab-Token": "wrong"}).status_code == 401
    assert guarded.get("/api/ping", headers={**ok, "Origin": "https://evil.example"}).status_code == 403
    assert guarded.get("/api/ping", headers={**ok, "Host": "evil.example"}).status_code == 403
