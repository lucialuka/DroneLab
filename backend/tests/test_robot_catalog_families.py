"""Verification of Warehouse designs and upstream mesh airframes."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest

from backend.catalog.robot_catalog import (
    get_robot_by_id,
    list_robot_families,
    list_robots,
    search_robots,
)
from backend.physics.engine import PhysicsEngine
from backend.schemas.models import EnvironmentSpec, PhysicsParams, TerrainData

LEGACY_IDS = {
    "crazyflie_21",
    "holybro_x500_v2",
    "3dr_iris_plus",
    "asctec_firefly",
    "rotors_pelican",
    "dji_matrice_350_rtk",
    "dji_mavic_3_pro",
    "fpv_5in_6s",
    "agri_octocopter_25kg",
    "coaxial_bicopter",
    "cinewhoop_25_ducted",
    "px4_standard_vtol",
    "tiltrotor_osprey_vtol",
    "skywalker_x8",
    "mini_talon_fw",
    "survey_cessna_uav",
    "unitree_go2",
    "unitree_g1",
    "boston_dynamics_spot",
    "anybotics_anymal_c",
    "turtlebot3_waffle_pi",
    "clearpath_husky_a200",
    "f1tenth_ackermann",
    "bluerov2_heavy",
    "custom_modular_quad",
}

EXPECTED_FAMILIES = {
    "openfpv_quad",
    "betafpv_meteor",
    "cinewhoop_ducted",
    "bitcraze_crazyflie",
    "holybro_px4",
    "modalai_starling",
    "dji_folding",
    "dji_matrice",
    "dji_agras",
    "freefly_systems",
    "parrot_anafi",
    "skydio_uav",
    "research_multirotors",
    "heavy_coaxial",
    "vtol_fleet",
    "fixed_wing_fleet",
    "unitree_quadruped",
    "industrial_quadruped",
    "humanoid_fleet",
    "turtlebot_ros2",
    "clearpath_ugv",
    "rover_fleet",
    "marine_rov", "marine_catamaran", "marine_monohull", "marine_torpedo", "marine_glider", "marine_inspection",
}

REQUIRED_CONTROL_KEYS = {
    "flight_stack",
    "rate_kp",
    "rate_ki",
    "rate_kd",
    "max_rate_rads",
    "max_tilt_rad",
    "d_lpf_hz",
    "airmode_desat",
    "motor_tau_down_ratio",
}

AERIAL_VERTICAL_CATEGORIES = {
    "quadrotor_x",
    "quadrotor_plus",
    "hexarotor",
    "octorotor",
    "coaxial",
    "vtol_tiltrotor",
    "custom",
}


def _make_test_env(water_enabled: bool = False) -> EnvironmentSpec:
    g = 33
    return EnvironmentSpec(
        id="catalog_test_env",
        name="Catalog Test Arena",
        terrain=TerrainData(
            grid_size=g,
            size_m=120.0,
            min_height_m=0.0,
            max_height_m=0.0,
            heights=[0.0] * (g * g),
        ),
        physics=PhysicsParams(
            wind_mps=[0.0, 0.0, 0.0],
            turbulence_intensity=0.0,
            water_enabled=water_enabled,
            water_level_m=10.0 if water_enabled else 0.0,
            ground_effect_enabled=False,
        ),
        buildings=[],
        spawn_position=[0.0, 0.0, 5.0],
        waypoints=[[0.0, 0.0, 5.0], [20.0, 0.0, 5.0]],
        incidents=[],
    )


def test_catalog_size_uniqueness_and_legacy_ids():
    robots = list_robots()
    assert len(robots) == 104
    assert len(list_robots(warehouse_only=True)) == 75

    ids = [r.id for r in robots]
    assert len(ids) == len(set(ids)), "Duplicate robot IDs detected"
    assert LEGACY_IDS.issubset(set(ids)), f"Missing legacy IDs: {LEGACY_IDS - set(ids)}"


def test_families_grouping_sorting_and_filtering():
    families = list_robot_families(warehouse_only=True)
    family_ids = {f["family_id"] for f in families}
    assert EXPECTED_FAMILIES == family_ids

    total_variants = 0
    for fam in families:
        assert set(fam.keys()) >= {
            "family_id",
            "family_name",
            "manufacturer",
            "category",
            "variant_count",
            "variants",
        }
        assert fam["variant_count"] == len(fam["variants"])
        assert fam["variant_count"] >= 2
        ranks = [v["size_rank"] for v in fam["variants"]]
        assert ranks == sorted(ranks), f"Family {fam['family_id']} variants not sorted by size_rank: {ranks}"
        assert all(v["family_id"] == fam["family_id"] for v in fam["variants"])
        assert all(v["family_name"] == fam["family_name"] for v in fam["variants"])
        total_variants += fam["variant_count"]

    assert total_variants == 75

    filtered = list_robot_families("agras")
    assert len(filtered) == 1
    assert filtered[0]["family_id"] == "dji_agras"
    assert [v["id"] for v in filtered[0]["variants"]] == ["dji_agras_t25", "dji_agras_t50"]


def test_search_matches_family_size_and_structure_profile():
    assert any(r.id == "fpv_10in_6s" for r in search_robots("openfpv_quad"))
    assert any(r.id == "fpv_10in_6s" for r in search_robots("cinelifter"))
    assert any(r.id == "wingtra_one_gen2" for r in search_robots("tailsitter"))
    assert any(r.id == "betafpv_meteor65" for r in search_robots("65mm"))
    ip67_ids = {r.id for r in search_robots("IP67")}
    assert {"dji_agras_t25", "dji_agras_t50", "unitree_b2", "anybotics_anymal_c"}.issubset(ip67_ids)
    coax_ids = {r.id for r in search_robots("coaxial_stack")}
    assert {"coaxial_bicopter", "dji_agras_t25", "dji_agras_t50"}.issubset(coax_ids)


def test_profiles_and_propulsion_physics():
    robots = list_robots(warehouse_only=True)
    for r in robots:
        assert r.family_id in EXPECTED_FAMILIES
        assert r.family_name
        assert r.size_label
        assert r.size_rank >= 1
        assert r.derived_metrics is not None

        # Structure profile completeness
        sp = r.structure_profile
        assert isinstance(sp, dict) and len(sp) >= 5
        assert "frame_material" in sp
        assert "ip_rating" in sp

        if r.category in ("fixed_wing", "vtol_tiltrotor"):
            assert "wing_span_m" in sp and "aspect_ratio" in sp
        elif r.category == "ugv_rover":
            assert "wheel_radius_m" in sp and "track_width_m" in sp
        elif r.category in ("quadruped", "humanoid"):
            assert "leg_dof" in sp and "track_width_m" in sp
        elif r.category in ("auv_underwater", "usv_surface"):
            assert "cb_offset_m" in sp and "added_mass_ratio" in sp
        else:
            assert "arm_count" in sp and "wind_rating_mps" in sp

        # Control profile completeness
        cp = r.control_profile
        assert REQUIRED_CONTROL_KEYS.issubset(set(cp.keys())), (
            f"{r.id} missing control_profile keys: {REQUIRED_CONTROL_KEYS - set(cp.keys())}"
        )
        assert isinstance(cp["rate_kp"], list) and len(cp["rate_kp"]) == 3
        assert isinstance(cp["rate_ki"], list) and len(cp["rate_ki"]) == 3
        assert isinstance(cp["rate_kd"], list) and len(cp["rate_kd"]) == 3
        assert cp["motor_tau_down_ratio"] > 1.0

        # Multirotor / VTOL thrust-to-weight and asymmetric motor lag
        if r.category in AERIAL_VERTICAL_CATEGORIES:
            assert r.derived_metrics.hover_twr > 1.3, f"{r.id} hover_twr={r.derived_metrics.hover_twr} <= 1.3"
            rotors = [a for a in r.actuators if a.type == "rotor"]
            assert len(rotors) >= 2
            for act in rotors:
                assert act.motor_tau_down_s is not None
                assert act.motor_tau_down_s > act.motor_time_constant_s
                assert act.blade_flapping_coeff > 0.0

    # Specific coaxial rotor checks
    for coax_id, expected_count in [("coaxial_bicopter", 4), ("dji_agras_t25", 8), ("dji_agras_t50", 8)]:
        r = get_robot_by_id(coax_id)
        assert r is not None
        assert r.structure_profile.get("coaxial_stack") is True
        rotors = [a for a in r.actuators if a.type == "rotor"]
        assert len(rotors) == expected_count
        effs = [a.coaxial_efficiency for a in rotors]
        assert sum(1 for e in effs if e == pytest.approx(1.0)) == expected_count // 2
        assert sum(1 for e in effs if e < 1.0) == expected_count // 2
        assert all(e == pytest.approx(0.84) for e in effs if e < 1.0)

        # Effective hover TWR accounting for lower-rotor coaxial efficiency must stay >= 1.5
        w_max_thrust = sum(
            a.thrust_coeff_kt * ((a.max_rpm * 2.0 * np.pi / 60.0) ** 2) * a.coaxial_efficiency
            for a in rotors
        )
        eff_twr = w_max_thrust / ((r.mass_kg + r.payload_kg) * 9.80665)
        assert eff_twr >= 1.5, f"{coax_id} effective coaxial hover TWR={eff_twr:.3f} < 1.5"


@pytest.mark.parametrize("robot", list_robots(), ids=lambda r: r.id)
def test_every_robot_simulates_30_steps_cleanly(robot):
    is_auv = robot.category in ("auv_underwater", "usv_surface")
    env = _make_test_env(water_enabled=is_auv)
    eng = PhysicsEngine(robot, env)
    act_dim = eng.mixer.action_dim()
    action = np.zeros(act_dim, dtype=np.float32)

    for step_idx in range(30):
        obs, snap = eng.step(action, dt=1.0 / 30.0)
        assert np.all(np.isfinite(obs)), f"{robot.id} produced non-finite obs at step {step_idx}"
        assert np.all(np.isfinite(eng.pos)), f"{robot.id} produced non-finite pos at step {step_idx}"
        assert np.all(np.isfinite(eng.vel)), f"{robot.id} produced non-finite vel at step {step_idx}"
        assert np.all(np.isfinite(eng.quat)), f"{robot.id} produced non-finite quat at step {step_idx}"
        assert np.all(np.isfinite(eng.omega)), f"{robot.id} produced non-finite omega at step {step_idx}"
        assert np.isfinite(snap["battery_voltage_v"]), f"{robot.id} non-finite voltage at step {step_idx}"
        assert np.isfinite(snap["power_w"]), f"{robot.id} non-finite power at step {step_idx}"


def test_meshes_match_catalog_and_glb_manifest():
    directory = ROOT / "frontend/public/models/drones"
    manifest = json.loads((directory / "manifest.json").read_text())
    assets = {row["id"]: row for row in manifest["models"]}
    linked = {robot.model_asset_source.id: robot for robot in list_robots() if robot.model_asset_source}
    assert len(assets) == len(linked) == manifest["model_count"] == 36
    assert set(assets) == set(linked)
    assert len([robot for robot in linked.values() if robot.in_warehouse]) == 7

    for model_id, row in assets.items():
        robot = linked[model_id]
        assert get_robot_by_id(model_id).id == robot.id
        assert robot.model_asset_url == row["url"]
        assert robot.model_format == "glb"
        assert robot.model_asset_source.license == row["license"]
        assert np.linalg.eigvalsh(robot.inertia_matrix).min() > 0
        contents = (directory / row["filename"]).read_bytes()
        assert struct.unpack_from("<4sII", contents) == (b"glTF", 2, len(contents))
        chunk_size, chunk_type = struct.unpack_from("<I4s", contents, 12)
        assert chunk_type == b"JSON"
        model = json.loads(contents[20:20 + chunk_size])
        assert model["meshes"] and model["scenes"]
        assert len(contents) == row["size_bytes"]


def test_warehouse_design_specs_match_catalog():
    inventory_path = ROOT / "warehouse/catalog_inventory.json"
    if not inventory_path.is_file():
        pytest.skip("Local Warehouse exports are optional in a clean checkout")
    from backend.schemas.models import RobotSpec

    inventory = json.loads(inventory_path.read_text())["robots"]
    warehouse = {robot.id: robot for robot in list_robots(warehouse_only=True)}
    assert set(warehouse) == {record["id"] for record in inventory}
    exclusions = {"in_warehouse", "model_asset_source", "model_asset_url", "model_format"}
    for record in inventory:
        original = RobotSpec.model_validate_json((ROOT / record["warehouse_robotspec_json"]).read_text())
        assert original.model_dump(exclude=exclusions) == warehouse[record["id"]].model_dump(exclude=exclusions)
