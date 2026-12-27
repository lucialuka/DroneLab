"""Tests for component-level robot customization engine, REST endpoints, and Lucia integration."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from backend.ai.lucia import llm
from backend.ai.lucia.tools import robot_summary
from backend.catalog import get_robot_by_id
from backend.catalog.customizer import (
    apply_component_customization,
    get_base_robot_id,
    get_component_overrides,
    get_robot_components,
    is_robot_customized,
    reset_robot_customization,
)
from backend.main import app


def _events(body: str) -> List[Dict[str, Any]]:
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


def _of(evs: List[Dict[str, Any]], kind: str) -> List[Dict[str, Any]]:
    return [e for e in evs if e["type"] == kind]


@pytest.fixture(autouse=True)
def _isolated_lucia(monkeypatch):
    monkeypatch.setenv("DRONELAB_LUCIA_RELAY_URL", "off")
    monkeypatch.setenv("DRONELAB_LUCAGATE_URL", "off")
    monkeypatch.setenv("DRONELAB_LOCAL_LLM_AUTODETECT", "0")
    for name in ("NVIDIA_API_KEY", "OPENROUTER_API_KEY", "DRONELAB_PUBLIC_MODE", "LUCIA_RELAY_ENABLED"):
        monkeypatch.delenv(name, raising=False)
    llm.clear_relay_health_cache()
    llm.clear_local_llm_cache()
    monkeypatch.setattr(llm, "resolve_connection", lambda: llm.Connection("offline"))
    yield
    llm.clear_relay_health_cache()
    llm.clear_local_llm_cache()


@pytest.fixture()
def client():
    with TestClient(app) as test_client:
        original_robot = app.state.active_robot.model_copy(deep=True)
        try:
            yield test_client
        finally:
            app.state.active_robot = original_robot
            app.state.physics_engine.set_robot(original_robot)


def _chat(client: TestClient, message: str, session_id: str = "cust", **extra: Any) -> List[Dict[str, Any]]:
    res = client.post("/api/lucia/chat", json={"session_id": session_id, "message": message, **extra})
    assert res.status_code == 200, res.text
    return _events(res.text)


# ---------------------------------------------------------------------------
# Component descriptors & physics across all major robot categories
# ---------------------------------------------------------------------------

def test_multirotor_holybro_x500_components_and_customizations():
    robot = get_robot_by_id("holybro_x500_v2")
    assert robot is not None
    comps = get_robot_components(robot)
    ids = [c["id"] for c in comps]
    assert ids == ["frame", "arms", "motors", "propellers", "battery", "payload_gimbal", "sensors", "landing_gear"]

    # Arms +30%: wheelbase scales, rotors keep angle, inertia scales r^2
    old_angles = [math.atan2(a.position[1], a.position[0]) for a in robot.actuators]
    old_izz = robot.inertia_matrix[2][2]
    updated, diff = apply_component_customization(
        robot, "arms", {"arm_length_m": 0.325, "prop_guard": True}, variant_name="X500 Long-Arm"
    )
    assert updated.name == "X500 Long-Arm"
    assert get_base_robot_id(updated) == "holybro_x500_v2"
    assert is_robot_customized(updated) is True
    assert updated.wheelbase_m == pytest.approx(0.65, rel=1e-3)
    assert updated.structure_profile["prop_guard"] is True
    new_angles = [math.atan2(a.position[1], a.position[0]) for a in updated.actuators]
    for a0, a1 in zip(old_angles, new_angles):
        assert a1 == pytest.approx(a0, abs=1e-3)
    assert updated.inertia_matrix[2][2] / old_izz == pytest.approx((0.325 / 0.25) ** 2, rel=0.02)
    assert diff["component_id"] == "arms"
    assert diff["changes"]["wheelbase_m"]["after"] == pytest.approx(0.65, rel=1e-3)

    # Propellers via prop_diameter_in + 3-blade: scales kt, kq, inertia
    old_kt = updated.actuators[0].thrust_coeff_kt
    old_kq = updated.actuators[0].torque_coeff_kq
    old_j = updated.actuators[0].rotor_inertia_kgm2
    updated, _ = apply_component_customization(updated, "propellers", {"prop_diameter_in": 11.0, "blade_count": 3})
    a0 = updated.actuators[0]
    assert a0.prop_diameter_m == pytest.approx(11.0 * 0.0254, rel=1e-3)
    assert a0.blade_count == 3
    assert a0.thrust_coeff_kt > old_kt
    assert a0.torque_coeff_kq > old_kq
    assert a0.rotor_inertia_kgm2 > old_j

    # Per-actuator motor tuning
    old_m2_kv = updated.actuators[1].kv_rpm_per_v
    updated, _ = apply_component_customization(updated, "motors", {"kv_rpm_per_v": 1150.0, "bell_scale": 1.2}, actuator_ids=["m1"])
    assert updated.actuators[0].kv_rpm_per_v == pytest.approx(1150.0)
    assert updated.actuators[1].kv_rpm_per_v == pytest.approx(old_m2_kv)
    assert get_component_overrides(updated)["motors"]["per_actuator"]["m1"]["bell_scale"] == pytest.approx(1.2)

    # Battery cells + mount z offset shifts CoM Z
    updated, _ = apply_component_customization(updated, "battery", {"cells_s": 6, "capacity_mah": 6000, "mount_z_offset_m": -0.05})
    assert updated.battery.cells_s == 6
    assert updated.battery.nominal_voltage_v == pytest.approx(22.2)
    assert updated.battery.max_voltage_v == pytest.approx(25.2)
    assert updated.battery.cutoff_voltage_v == pytest.approx(19.8)
    assert updated.com_offset_m[2] < 0.0

    # Payload & gimbal shifts CoM X proportionally and updates camera FOV
    updated, _ = apply_component_customization(
        updated, "payload_gimbal", {"payload_kg": 0.8, "mount_x_offset_m": 0.06, "camera_fov_deg": 110.0}
    )
    assert updated.payload_kg == pytest.approx(0.8)
    assert updated.com_offset_m[0] == pytest.approx(0.8 * 0.06 / (updated.mass_kg + 0.8), rel=1e-3)
    assert updated.sensors.camera_fov_deg == pytest.approx(110.0)

    # Landing gear updates total height
    old_h = updated.dimensions_m[2]
    updated, _ = apply_component_customization(updated, "landing_gear", {"skid_height_m": 0.25})
    assert updated.dimensions_m[2] > old_h

    # Frame updates dimensions, mass, frontal areas, inertia
    old_area_x = updated.frontal_areas_m2[0]
    updated, _ = apply_component_customization(updated, "frame", {"length_m": 0.7, "mass_kg": 2.1})
    assert updated.dimensions_m[0] == pytest.approx(0.7)
    assert updated.mass_kg == pytest.approx(2.1)
    assert updated.frontal_areas_m2[0] == pytest.approx(old_area_x)
    assert updated.derived_metrics is not None

    # Sensors update LiDAR & camera
    updated, _ = apply_component_customization(updated, "sensors", {"lidar_rays": 64, "mast_height_m": 0.12, "camera_enabled": False})
    assert updated.sensors.lidar_rays == 64
    assert updated.sensors.camera_enabled is False

    # Reset restores exact stock spec
    restored = reset_robot_customization(updated)
    assert restored.id == "holybro_x500_v2"
    assert restored.name == robot.name
    assert restored.wheelbase_m == pytest.approx(robot.wheelbase_m)
    assert restored.mass_kg == pytest.approx(robot.mass_kg)
    assert is_robot_customized(restored) is False
    assert restored.derived_metrics is not None


def test_coaxial_arms_preserve_vertical_stacking():
    robot = get_robot_by_id("coaxial_bicopter")
    assert robot is not None
    dz_before = robot.actuators[0].position[2] - robot.actuators[1].position[2]
    updated, _ = apply_component_customization(robot, "arms", {"arm_length_m": 0.25, "arm_z_offset_m": 0.08})
    # Upper and lower rotors stay perfectly aligned in XY and preserve Z spacing
    assert updated.actuators[0].position[0] == pytest.approx(updated.actuators[1].position[0])
    assert updated.actuators[0].position[1] == pytest.approx(updated.actuators[1].position[1])
    assert updated.actuators[0].position[2] - updated.actuators[1].position[2] == pytest.approx(dz_before, abs=1e-4)


def test_marine_auv_bluerov2_heavy():
    robot = get_robot_by_id("bluerov2_heavy")
    assert robot is not None
    ids = [c["id"] for c in get_robot_components(robot)]
    assert ids == ["hull", "thrusters", "propellers", "battery", "payload_gimbal", "sensors"]

    updated, _ = apply_component_customization(
        robot, "hull", {"length_m": 0.60, "mass_kg": 13.0, "buoyancy_volume_m3": 0.0155}
    )
    assert updated.dimensions_m[0] == pytest.approx(0.60)
    assert updated.mass_kg == pytest.approx(13.0)
    assert updated.buoyancy_volume_m3 == pytest.approx(0.0155)

    updated, _ = apply_component_customization(updated, "thrusters", {"max_current_a": 30.0}, actuator_ids=["t1", "t2"])
    assert updated.actuators[0].max_current_a == pytest.approx(30.0)
    assert updated.actuators[2].max_current_a == pytest.approx(robot.actuators[2].max_current_a)

    updated, _ = apply_component_customization(updated, "propellers", {"prop_diameter_in": 4.0, "blade_count": 4})
    assert updated.actuators[0].blade_count == 4
    assert updated.actuators[0].prop_diameter_m == pytest.approx(4.0 * 0.0254, rel=1e-3)


def test_av_rover_clearpath_husky_a200():
    robot = get_robot_by_id("clearpath_husky_a200")
    assert robot is not None
    ids = [c["id"] for c in get_robot_components(robot)]
    assert ids == ["chassis", "wheels", "motors", "battery", "payload_gimbal", "sensors"]

    updated, _ = apply_component_customization(robot, "chassis", {"width_m": 0.78})
    assert updated.dimensions_m[1] == pytest.approx(0.78)

    updated, _ = apply_component_customization(
        updated, "wheels", {"wheel_radius_m": 0.20, "wheelbase_m": 0.85, "track_width_m": 0.70, "ground_friction": 0.95}
    )
    assert updated.wheelbase_m == pytest.approx(0.85)
    assert updated.ground_friction == pytest.approx(0.95)
    assert updated.structure_profile["wheel_radius_m"] == pytest.approx(0.20)
    assert updated.structure_profile["track_width_m"] == pytest.approx(0.70)
    assert abs(updated.actuators[0].position[0]) == pytest.approx(0.85 / 2.0, rel=0.05)
    assert abs(updated.actuators[0].position[1]) == pytest.approx(0.70 / 2.0, rel=0.05)


def test_humanoid_unitree_g1():
    robot = get_robot_by_id("unitree_g1")
    assert robot is not None
    ids = [c["id"] for c in get_robot_components(robot)]
    assert ids == ["torso", "legs", "motors", "battery", "payload_gimbal", "sensors"]

    old_h = robot.dimensions_m[2]
    updated, _ = apply_component_customization(robot, "torso", {"mass_kg": 38.0})
    assert updated.mass_kg == pytest.approx(38.0)

    updated, _ = apply_component_customization(
        updated, "legs", {"leg_height_m": 0.95, "stance_width_m": 0.46, "max_speed_mps": 3.2, "foot_length_m": 0.26}
    )
    assert updated.dimensions_m[2] > old_h
    assert updated.structure_profile["max_speed_mps"] == pytest.approx(3.2)
    assert updated.structure_profile["track_width_m"] == pytest.approx(0.46)
    assert updated.structure_profile["foot_length_m"] == pytest.approx(0.26)


def test_fixed_wing_and_vtol_descriptors():
    for rid in ("eth_techpod", "px4_standard_vtol"):
        robot = get_robot_by_id(rid)
        assert robot is not None
        ids = [c["id"] for c in get_robot_components(robot)]
        assert ids == ["fuselage", "wings", "motors", "propellers", "battery", "payload_gimbal", "sensors"]
        old_span = robot.structure_profile["wing_span_m"]
        updated, _ = apply_component_customization(robot, "wings", {"wingspan_m": old_span * 1.2})
        assert updated.dimensions_m[1] == pytest.approx(old_span * 1.2, rel=1e-3)


# ---------------------------------------------------------------------------
# REST endpoints
# ---------------------------------------------------------------------------

def test_rest_components_customize_errors_and_reset(client):
    assert client.put("/api/robots/active", json={"robot_id": "holybro_x500_v2"}).status_code == 200

    res = client.get("/api/robots/active/components")
    assert res.status_code == 200
    body = res.json()
    assert body["robot_id"] == "holybro_x500_v2"
    assert body["base_robot_id"] == "holybro_x500_v2"
    assert body["customized"] is False
    assert len(body["components"]) >= 7
    assert body["derived_metrics"]["hover_twr"] > 1.0

    # Valid patch
    patch_res = client.patch(
        "/api/robots/active/components/arms",
        json={"params": {"arm_length_m": 0.35, "prop_guard": True}, "variant_name": "X500 Wide"},
    )
    assert patch_res.status_code == 200, patch_res.text
    pbody = patch_res.json()
    assert pbody["robot"]["wheelbase_m"] == pytest.approx(0.70, rel=1e-3)
    assert pbody["robot"]["name"] == "X500 Wide"
    assert pbody["diff"]["component_id"] == "arms"
    assert app.state.physics_engine.robot.wheelbase_m == pytest.approx(0.70, rel=1e-3)

    # GET reflects customized state
    after = client.get("/api/robots/active/components").json()
    assert after["customized"] is True
    assert after["base_robot_id"] == "holybro_x500_v2"

    # Error handling: unknown component, bad param value, empty params
    assert client.patch("/api/robots/active/components/warp_drive", json={"params": {"power": 9000}}).status_code == 400
    assert client.patch("/api/robots/active/components/arms", json={"params": {"arm_length_m": 99.0}}).status_code == 400
    assert client.patch("/api/robots/active/components/arms", json={"params": {}}).status_code == 400

    # Reset restores stock spec
    reset_res = client.post("/api/robots/active/reset-customization")
    assert reset_res.status_code == 200
    rbody = reset_res.json()
    assert rbody["robot"]["wheelbase_m"] == pytest.approx(0.50, rel=1e-3)
    assert rbody["robot"]["name"] == "PX4 Holybro X500 V2"
    assert client.get("/api/robots/active/components").json()["customized"] is False


# ---------------------------------------------------------------------------
# Lucia chat: scripted LLM tool call + offline NL + undo
# ---------------------------------------------------------------------------

def test_lucia_scripted_tool_call_and_summary(client, monkeypatch):
    assert client.put("/api/robots/active", json={"robot_id": "holybro_x500_v2"}).status_code == 200
    replies = [
        {
            "thought": "Widen arms and add 3-blade props.",
            "actions": [
                {"tool": "customize_robot_component", "args": {"component": "arms", "params": {"arm_length_m": 0.30, "prop_guard": True}}},
                {"tool": "customize_robot_component", "args": {"component": "propellers", "params": {"prop_diameter_in": 11, "blade_count": 3}}},
            ],
            "final": None,
        },
        {"actions": [], "final": "Arms set to 0.30 m with prop guards and 11-inch 3-blade props."},
    ]

    async def fake_complete(connection, role, **kwargs):
        return {"ok": True, "text": json.dumps(replies.pop(0)), "model": "test/model"}

    monkeypatch.setattr(llm, "resolve_connection", lambda: llm.Connection("byok", "openai", "test/model"))
    monkeypatch.setattr(llm, "complete", fake_complete)

    evs = _chat(client, "stretch the arms and fit 11 inch 3-blade props", session_id="llm_cust", effort="medium")
    results = _of(evs, "tool_result")
    assert len(results) == 2 and all(r["ok"] for r in results), results
    assert app.state.active_robot.wheelbase_m == pytest.approx(0.60, rel=1e-3)
    assert app.state.active_robot.actuators[0].blade_count == 3
    summary = robot_summary(app.state.active_robot)
    assert summary["base_robot_id"] == "holybro_x500_v2"
    assert summary["customized"] is True
    assert "arms" in summary["component_overrides"]
    assert "propellers" in summary["component_overrides"]


def test_lucia_offline_natural_language_customization_and_undo(client):
    assert client.put("/api/robots/active", json={"robot_id": "holybro_x500_v2"}).status_code == 200
    stock_wb = app.state.active_robot.wheelbase_m
    stock_h = app.state.active_robot.dimensions_m[2]

    # 1. "make arms 30% longer"
    evs = _chat(client, "make arms 30% longer", session_id="off_1")
    res = _of(evs, "tool_result")
    assert res and res[0]["ok"] and res[0]["tool"] == "customize_robot_component", res
    assert app.state.active_robot.wheelbase_m == pytest.approx(stock_wb * 1.3, rel=0.01)
    done = _of(evs, "done")[0]
    assert done["can_undo"] is True

    # Undo restores stock wheelbase
    assert client.post("/api/lucia/undo", json={"session_id": "off_1", "run_id": done["run_id"]}).status_code == 200
    assert app.state.active_robot.wheelbase_m == pytest.approx(stock_wb, rel=1e-3)

    # 2. Additional multirotor NL commands
    for msg, check in [
        ("set arm length to 0.32m", lambda r: math.isclose(r.wheelbase_m, 0.64, rel_tol=1e-2)),
        ("change propellers to 7 inch 3-blade", lambda r: r.actuators[0].blade_count == 3 and math.isclose(r.actuators[0].prop_diameter_m, 7 * 0.0254, rel_tol=1e-2)),
        ("add prop guards", lambda r: r.structure_profile["prop_guard"] is True),
        ("remove prop guards", lambda r: r.structure_profile["prop_guard"] is False),
        ("set landing gear height to 0.25m", lambda r: r.dimensions_m[2] > stock_h),
        ("make frame 0.55m long", lambda r: math.isclose(r.dimensions_m[0], 0.55, rel_tol=1e-2)),
        ("set payload to 0.8kg", lambda r: math.isclose(r.payload_kg, 0.8, rel_tol=1e-2)),
        ("move payload forward 0.05m", lambda r: r.com_offset_m[0] > 0.0),
    ]:
        evs = _chat(client, msg, session_id="off_multi")
        results = _of(evs, "tool_result")
        assert results and all(x["ok"] for x in results), (msg, results)
        assert check(app.state.active_robot), f"Failed check for '{msg}'"

    # Reset drone to stock
    evs = _chat(client, "reset drone to stock", session_id="off_multi")
    assert _of(evs, "tool_result")[0]["tool"] == "reset_robot_customization"
    assert app.state.active_robot.wheelbase_m == pytest.approx(stock_wb, rel=1e-3)
    assert is_robot_customized(app.state.active_robot) is False

    # 3. Rover NL commands
    assert client.put("/api/robots/active", json={"robot_id": "clearpath_husky_a200"}).status_code == 200
    for msg, check in [
        ("make chassis 0.6m wide", lambda r: math.isclose(r.dimensions_m[1], 0.6, rel_tol=1e-2)),
        ("increase wheel radius to 0.14m", lambda r: math.isclose(r.structure_profile["wheel_radius_m"], 0.14, rel_tol=1e-2)),
    ]:
        evs = _chat(client, msg, session_id="off_rover")
        results = _of(evs, "tool_result")
        assert results and all(x["ok"] for x in results), (msg, results)
        assert check(app.state.active_robot), f"Failed check for '{msg}'"

    # 4. Humanoid NL command
    assert client.put("/api/robots/active", json={"robot_id": "unitree_g1"}).status_code == 200
    old_g1_h = app.state.active_robot.dimensions_m[2]
    evs = _chat(client, "make legs 0.95m tall", session_id="off_hum")
    results = _of(evs, "tool_result")
    assert results and results[0]["ok"], results
    assert app.state.active_robot.dimensions_m[2] > old_g1_h

    # Reset customization on humanoid
    evs = _chat(client, "reset customization", session_id="off_hum")
    assert _of(evs, "tool_result")[0]["ok"] is True
    assert app.state.active_robot.dimensions_m[2] == pytest.approx(old_g1_h, rel=1e-3)
