"""Milestone M2 / R3 verification tests: DomainRandomizer, VectorizedDroneEnv, HeadlessDataCollector, and DatasetPipeline integrity."""

from __future__ import annotations

import csv
import json
import math
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq
import pytest

from backend import config as cfg
from backend.catalog import get_default_robot
from backend.gis import get_default_environment, get_preset_by_id
from backend.gis.realworld.builder import scene_to_environment_spec
from backend.gis.realworld.terrain import TerrainSampler
from backend.physics.constants import (
    FIXED_CONTROL_DT,
    FIXED_CONTROL_HZ,
    FIXED_PHYSICS_HZ,
    FIXED_SUBSTEP_DT,
)
from backend.physics.engine import PhysicsEngine
from backend.rl.collector import HeadlessDataCollector
from backend.rl.dataset import DatasetPipeline, validate_dataset_integrity
from backend.rl.domain_rand import DomainRandomizer, _point_to_obb_distance_2d
from backend.rl.vec_env import VectorizedDroneEnv
from backend.schemas.models import (
    BuildingSpec,
    DomainRandomizationConfig,
    EnvironmentSpec,
    ExportConfig,
    PhysicsParams,
    TerrainData,
)


def _simple_env() -> EnvironmentSpec:
    g = 33
    return EnvironmentSpec(
        id="m2_test_env",
        name="M2 Test Env",
        terrain=TerrainData(
            grid_size=g,
            size_m=140.0,
            min_height_m=0.0,
            max_height_m=0.0,
            heights=[0.0] * (g * g),
        ),
        physics=PhysicsParams(
            wind_mps=[1.2, -0.6, 0.0],
            turbulence_intensity=0.15,
            ground_effect_enabled=True,
        ),
        buildings=[
            BuildingSpec(
                id="b1",
                position=[16.0, 0.0, 0.0],
                size=[4.0, 6.0, 14.0],
                rotation_y=0.35,
            )
        ],
        spawn_position=[0.0, 0.0, 5.0],
        waypoints=[[0.0, 0.0, 5.0], [22.0, 10.0, 8.0], [25.0, -12.0, 7.0]],
    )


def test_headless_fixed_dt_constants_and_faster_than_wall_clock() -> None:
    robot = get_default_robot()
    env = _simple_env()

    with VectorizedDroneEnv(
        robot,
        env,
        num_envs=1,
        max_episode_steps=200,
        domain_rand=DomainRandomizationConfig(enabled=False),
        backend="serial",
        render_vision=False,
    ) as venv:
        assert venv.dt == pytest.approx(FIXED_CONTROL_DT, abs=1e-12)
        assert venv.control_hz == FIXED_CONTROL_HZ
        assert venv.physics_hz == FIXED_PHYSICS_HZ
        assert venv.substep_dt == pytest.approx(FIXED_SUBSTEP_DT, abs=1e-12)

        obs, infos = venv.reset(seed=42)
        assert obs.shape == (1, venv.obs_dim)
        assert len(infos) == 1

        n_steps = 120  # 4.0 s of simulated time
        acts = np.zeros((1, venv.action_dim), dtype=np.float32)
        t0 = time.perf_counter()
        for k in range(n_steps):
            acts[0, 0] = 0.05 * math.sin(k * 0.1)
            obs, rew, term, trunc, infos = venv.step(acts)
            assert np.all(np.isfinite(obs))
            assert np.all(np.isfinite(rew))
        elapsed = time.perf_counter() - t0

        sim_duration = n_steps * FIXED_CONTROL_DT
        assert infos[0]["sim_time_s"] == pytest.approx(sim_duration, abs=1e-3)
        assert elapsed < sim_duration * 0.5, (
            f"Headless sim should run much faster than wall-clock ({elapsed:.3f}s vs {sim_duration:.3f}s)"
        )


@pytest.mark.parametrize("backend_mode", ["serial", "multiprocess"])
def test_vec_env_physics_equivalence_with_standalone(backend_mode: str) -> None:
    robot = get_default_robot()
    env = _simple_env()
    seed = 777
    n_envs = 2 if backend_mode == "multiprocess" else 1

    standalone = PhysicsEngine(robot.model_copy(deep=True), env.model_copy(deep=True))
    obs_ref = standalone.reset(seed=seed)

    with VectorizedDroneEnv(
        robot,
        env,
        num_envs=n_envs,
        max_episode_steps=200,
        domain_rand=DomainRandomizationConfig(enabled=False),
        base_seed=seed,
        backend=backend_mode,
        render_vision=False,
    ) as venv:
        if backend_mode == "multiprocess":
            diags = venv.get_worker_diagnostics()
            assert len(diags) == n_envs
            assert all(d["torch_loaded"] is False for d in diags)

        obs_vec, _ = venv.reset(seed=seed)
        assert np.array_equal(obs_vec[0], obs_ref)

        for k in range(35):
            act = np.array(
                [0.1 * math.sin(k * 0.2), 0.15 * math.cos(k * 0.15), -0.05, 0.08],
                dtype=np.float32,
            )
            obs_ref, sd_ref = standalone.step(act, dt=FIXED_CONTROL_DT, fixed_step=True)
            acts_batch = np.tile(act, (n_envs, 1))
            obs_vec, _, term, trunc, infos = venv.step(acts_batch)
            assert not term[0] and not trunc[0]
            assert np.array_equal(obs_vec[0], obs_ref)
            assert infos[0]["state"] == sd_ref


def test_multiprocess_throughput_exceeds_single_env() -> None:
    robot = get_default_robot()
    env = get_preset_by_id("urban_corridor") or get_default_environment()
    steps = 160

    rng = np.random.default_rng(12)
    with VectorizedDroneEnv(
        robot,
        env,
        num_envs=1,
        max_episode_steps=500,
        domain_rand=DomainRandomizationConfig(enabled=False),
        backend="serial",
    ) as env1:
        env1.reset(seed=10)
        acts1 = rng.uniform(-0.3, 0.3, size=(steps, 1, env1.action_dim)).astype(np.float32)
        # Warm-up 1 step
        env1.step(acts1[0])
        t0 = time.perf_counter()
        for k in range(steps):
            env1.step(acts1[k])
        dt1 = max(1e-6, time.perf_counter() - t0)
        tps_1 = steps / dt1

    n_par = 4
    with VectorizedDroneEnv(
        robot,
        env,
        num_envs=n_par,
        max_episode_steps=500,
        domain_rand=DomainRandomizationConfig(enabled=False),
        backend="multiprocess",
    ) as env_n:
        env_n.reset(seed=10)
        acts_n = rng.uniform(-0.3, 0.3, size=(steps, n_par, env_n.action_dim)).astype(np.float32)
        # Warm-up 1 step
        env_n.step(acts_n[0])
        t0 = time.perf_counter()
        for k in range(steps):
            env_n.step(acts_n[k])
        dt_n = max(1e-6, time.perf_counter() - t0)
        tps_n = (steps * n_par) / dt_n

    assert tps_n > tps_1 * 1.25, (
        f"Expected N={n_par} multiprocess throughput ({tps_n:.1f} steps/s) > N=1 ({tps_1:.1f} steps/s)"
    )


def test_domain_randomizer_varies_all_axes_and_realworld_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    robot = get_default_robot()
    env = _simple_env()
    dr_cfg = DomainRandomizationConfig(
        enabled=True,
        seed=99,
        wind_range_mps=[-5.0, 5.0],
        turbulence_range=[0.1, 0.6],
        mass_scale_range=[0.8, 1.25],
        battery_sag_scale_range=[0.7, 1.8],
        initial_soc_range=[0.55, 0.95],
        spawn_jitter_m=2.0,
        obstacle_jitter_m=1.5,
        extra_obstacles=5,
    )
    randomizer = DomainRandomizer(dr_cfg)

    r_snap = robot.model_dump()
    e_snap = env.model_dump()

    r0, e0, p0 = randomizer.randomize_instance(robot, env, dr_cfg, env_id=0, episode_idx=0)
    r0_dup, e0_dup, p0_dup = randomizer.randomize_instance(robot, env, dr_cfg, env_id=0, episode_idx=0)
    r1, e1, p1 = randomizer.randomize_instance(robot, env, dr_cfg, env_id=1, episode_idx=2)

    # Inputs not mutated
    assert robot.model_dump() == r_snap
    assert env.model_dump() == e_snap

    # Determinism for identical (seed, env_id, episode_idx)
    assert p0 == p0_dup
    assert r0.model_dump() == r0_dup.model_dump()
    assert e0.model_dump() == e0_dup.model_dump()

    # Variation across instances
    assert p0["wind_mps"] != p1["wind_mps"]
    assert p0["turbulence_intensity"] != p1["turbulence_intensity"]
    assert p0["mass_kg"] != p1["mass_kg"]
    assert p0["internal_resistance_ohm"] != p1["internal_resistance_ohm"]
    assert p0["initial_soc"] != p1["initial_soc"]
    assert p0["spawn_position"] != p1["spawn_position"]
    assert p0["extra_obstacles_added"] == 5
    assert len(e0.buildings) == len(env.buildings) + 5

    # All randomized/extra obstacles stay >= 2.5 m away from spawn and all waypoints
    protected = [e0.spawn_position] + list(e0.waypoints)
    for b in e0.buildings:
        theta = float(getattr(b, "rotation_y", 0.0) or 0.0)
        for pt in protected:
            d = _point_to_obb_distance_2d(
                pt[0], pt[1], b.position[0], b.position[1], b.size[0], b.size[1], theta
            )
            assert d >= 2.5 - 1e-6

    # Real-world scene additive overlay test
    monkeypatch.setattr(cfg, "REALWORLD_SCENES_DIR", tmp_path / "rw_scenes")
    scene_id = "m2_rw_dr"
    sdir = tmp_path / "rw_scenes" / scene_id
    sdir.mkdir(parents=True, exist_ok=True)
    sampler = TerrainSampler(np.zeros((21, 21), dtype=np.float32), (120.0, 120.0))
    (sdir / "terrain.f32").write_bytes(sampler.to_f32_bytes())
    scene = {
        "version": 1,
        "id": scene_id,
        "name": "RW DR Test",
        "created_at": "2026-12-22T00:00:00Z",
        "bbox": {"south": 35.65, "west": 139.70, "north": 35.651, "east": 139.701},
        "origin": {"lat": 35.6505, "lon": 139.7005, "alt_m": 0.0},
        "size_m": [120.0, 120.0],
        "terrain": {"cols": 21, "rows": 21, "cell_m": [6.0, 6.0], "min_z": 0.0, "max_z": 0.0},
        "imagery": {"url": "", "width": 64, "height": 64, "zoom": 18},
        "buildings": [
            {
                "id": "rw_tower",
                "footprint": [[25.0, -4.0], [32.0, -4.0], [32.0, 4.0], [25.0, 4.0]],
                "holes": [],
                "base_z": 0.0,
                "min_height": 0.0,
                "height": 20.0,
                "roof": {"shape": "flat", "height": 0.0},
            }
        ],
        "water": [],
        "trees": [],
        "furniture": [],
    }
    (sdir / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
    rw_env = scene_to_environment_spec(scene)
    r_rw, e_rw, p_rw = randomizer.randomize_instance(robot, rw_env, dr_cfg, env_id=0, episode_idx=1)
    assert e_rw.real_world_scene_id == scene_id
    assert len(e_rw.buildings) == 5
    assert p_rw["extra_obstacles_added"] == 5

    # Verify PhysicsEngine loads real-world + overlay obstacles cleanly
    eng_rw = PhysicsEngine(r_rw, e_rw)
    eng_rw.battery_soc = p_rw["initial_soc"]
    obs_rw, sd_rw = eng_rw.step([0.0, 0.0, 0.0, 0.0])
    assert np.all(np.isfinite(obs_rw))
    assert sd_rw["battery_soc"] <= p_rw["initial_soc"]


def test_on_demand_vision_rendering_only_when_requested() -> None:
    robot = get_default_robot()
    env = _simple_env()

    with VectorizedDroneEnv(
        robot,
        env,
        num_envs=4,
        max_episode_steps=50,
        backend="multiprocess",
        render_vision=False,
    ) as venv:
        venv.reset(seed=5)
        acts = np.zeros((4, venv.action_dim), dtype=np.float32)

        # Default: render_vision=False, no vision_indices -> absent everywhere
        _, _, _, _, infos_none = venv.step(acts)
        for inf in infos_none:
            assert "camera_frame" not in inf
            assert inf["sensors"]["camera_frame"] is None
            assert inf["sensors"]["camera_frame_shape"] is None

        # Selective: only indices [1, 3]
        _, _, _, _, infos_sel = venv.step(acts, vision_indices=[1, 3])
        assert "camera_frame" not in infos_sel[0]
        assert "camera_frame" not in infos_sel[2]
        for idx in (1, 3):
            frame = infos_sel[idx]["camera_frame"]
            assert isinstance(frame, np.ndarray)
            assert frame.dtype == np.uint8
            assert frame.ndim == 3 and frame.shape[2] == 3
            assert infos_sel[idx]["sensors"]["camera_frame_shape"] == list(frame.shape)

    with VectorizedDroneEnv(
        robot,
        env,
        num_envs=2,
        max_episode_steps=50,
        backend="serial",
        render_vision=True,
    ) as venv_all:
        venv_all.reset(seed=5)
        _, _, _, _, infos_all = venv_all.step(np.zeros((2, venv_all.action_dim), dtype=np.float32))
        for inf in infos_all:
            assert isinstance(inf["camera_frame"], np.ndarray)
            assert inf["camera_frame"].shape == (48, 64, 3)


def test_headless_collector_v2_integrity_and_5_format_export(tmp_path: Path) -> None:
    robot = get_default_robot()
    env = _simple_env()
    dr_cfg = DomainRandomizationConfig(
        enabled=True,
        seed=21,
        wind_range_mps=[-3.0, 3.0],
        turbulence_range=[0.05, 0.3],
        mass_scale_range=[0.9, 1.1],
        battery_sag_scale_range=[0.9, 1.2],
        initial_soc_range=[0.75, 1.0],
        spawn_jitter_m=1.0,
        extra_obstacles=2,
    )

    ds = DatasetPipeline(
        jsonl_path=tmp_path / "parallel_v2.jsonl",
        exports_dir=tmp_path / "exports",
    )

    def scripted_policy(obs_batch: np.ndarray) -> np.ndarray:
        n = obs_batch.shape[0]
        acts = np.zeros((n, 4), dtype=np.float32)
        acts[:, 0] = 0.05
        acts[:, 2] = 0.12
        return acts

    with VectorizedDroneEnv(
        robot,
        env,
        num_envs=3,
        max_episode_steps=12,  # force multiple episode auto-resets across parallel workers
        task="obstacle_avoidance",
        domain_rand=dr_cfg,
        base_seed=42,
        backend="multiprocess",
        render_vision=False,
    ) as venv:
        report = HeadlessDataCollector.collect(
            venv,
            scripted_policy,
            num_steps_per_env=30,
            dataset_pipeline=ds,
            clear_existing=True,
            seed=42,
        )

    assert report["ok"] is True
    assert report["total_collected"] == 90
    assert report["dt_s"] == pytest.approx(FIXED_CONTROL_DT, abs=1e-9)
    assert report["episodes_completed"] >= 6
    assert report["integrity"]["valid"] is True
    assert report["integrity"]["total_transitions"] == 90
    assert report["integrity"]["env_ids"] == [0, 1, 2]
    assert report["integrity"]["schema_versions"] == ["2.0"]

    # Validate directly from JSONL file on disk
    disk_integrity = validate_dataset_integrity(tmp_path / "parallel_v2.jsonl")
    assert disk_integrity["valid"] is True
    assert disk_integrity["total_transitions"] == 90

    # Verify episodes indexed by (env_id, episode) with unique global episode IDs
    eps = ds.list_episodes()
    assert len(eps) == report["integrity"]["episodes"]
    ep_ids = [e["episode"] for e in eps]
    assert len(ep_ids) == len(set(ep_ids)), "Parallel workers must never collide on episode ID"
    assert all("env_id" in e for e in eps)

    # Verify all 5 export formats succeed on v2 dataset
    res_j = ds.export(ExportConfig(format="jsonl", filename_prefix="v2_j"))
    assert Path(res_j["path"]).exists() and res_j["rows"] == 90

    res_c = ds.export(ExportConfig(format="csv", filename_prefix="v2_c"))
    with Path(res_c["path"]).open("r", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 90 and "env_id" in csv_rows[0]

    res_p = ds.export(ExportConfig(format="parquet", filename_prefix="v2_p"))
    tbl = pq.read_table(res_p["path"])
    assert tbl.num_rows == 90

    res_n = ds.export(ExportConfig(format="npz", filename_prefix="v2_n"))
    npz = np.load(res_n["path"], allow_pickle=False)
    assert npz["obs"].shape == (90, 50)
    assert npz["next_obs"].shape == (90, 50)
    assert npz["action"].shape == (90, 4)

    res_z = ds.export(ExportConfig(format="lerobot_zip", filename_prefix="v2_z"))
    with zipfile.ZipFile(res_z["path"], "r") as zf:
        names = set(zf.namelist())
        assert {"meta/info.json", "meta/episodes.jsonl", "data/transitions.parquet", "data/transitions.jsonl"}.issubset(names)


def test_validate_dataset_integrity_catches_corruption() -> None:
    empty_res = validate_dataset_integrity([])
    assert empty_res["valid"] is False

    valid_rows: List[Dict[str, object]] = [
        {
            "schema_version": "2.0",
            "env_id": 0,
            "step": 1,
            "episode": 0,
            "episode_step": 1,
            "sim_time_s": 0.0333,
            "dt_s": FIXED_CONTROL_DT,
            "timestamp": 1.0,
            "control_source": "ai_policy",
            "task": "obstacle_avoidance",
            "obs": [0.1, 0.2],
            "action": [0.0, 0.0],
            "reward": 1.0,
            "next_obs": [0.3, 0.4],
            "done": False,
            "terminated": False,
            "truncated": False,
            "position": [0.0, 0.0, 5.0],
            "velocity": [0.0, 0.0, 0.0],
            "quaternion": [1.0, 0.0, 0.0, 0.0],
            "angular_velocity": [0.0, 0.0, 0.0],
            "actuator_outputs": [0.5],
            "motor_rpms": [5000.0],
            "lidar_ranges": [10.0],
            "min_lidar_m": 10.0,
            "dist_goal_m": 5.0,
            "power_w": 100.0,
            "sensors": {},
            "contacts": {"count": 0, "impulse_n_s": 0.0},
            "events": [],
            "domain_randomization": {"enabled": False},
        },
        {
            "schema_version": "2.0",
            "env_id": 0,
            "step": 2,
            "episode": 0,
            "episode_step": 2,
            "sim_time_s": 0.0667,
            "dt_s": FIXED_CONTROL_DT,
            "timestamp": 1.1,
            "control_source": "ai_policy",
            "task": "obstacle_avoidance",
            "obs": [0.3, 0.4],
            "action": [0.0, 0.0],
            "reward": 1.0,
            "next_obs": [0.5, 0.6],
            "done": True,
            "terminated": False,
            "truncated": True,
            "position": [0.0, 0.0, 5.0],
            "velocity": [0.0, 0.0, 0.0],
            "quaternion": [1.0, 0.0, 0.0, 0.0],
            "angular_velocity": [0.0, 0.0, 0.0],
            "actuator_outputs": [0.5],
            "motor_rpms": [5000.0],
            "lidar_ranges": [10.0],
            "min_lidar_m": 10.0,
            "dist_goal_m": 5.0,
            "power_w": 100.0,
            "sensors": {},
            "contacts": {"count": 0, "impulse_n_s": 0.0},
            "events": [],
            "domain_randomization": {"enabled": False},
        },
    ]
    assert validate_dataset_integrity(valid_rows)["valid"] is True

    # Break next_obs[0] != obs[1]
    bad_cont = [dict(valid_rows[0]), dict(valid_rows[1])]
    bad_cont[1]["obs"] = [0.99, 0.4]
    res_cont = validate_dataset_integrity(bad_cont)
    assert res_cont["valid"] is False
    assert any("next_obs != next obs" in e for e in res_cont["errors"])

    # Break episode_step contiguity
    bad_step = [dict(valid_rows[0]), dict(valid_rows[1])]
    bad_step[1]["episode_step"] = 4
    res_step = validate_dataset_integrity(bad_step)
    assert res_step["valid"] is False
    assert any("non-contiguous episode_step" in e for e in res_step["errors"])
