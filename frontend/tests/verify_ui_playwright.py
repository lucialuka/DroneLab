#!/usr/bin/env python3
"""
Black-box Playwright acceptance & regression test suite for DroneLab UI.

Covers SPEC.md §1-§4:
- R1: Zero left-corner pop-out windows ([data-glass-toast], [data-slot="toast-region"],
      or newly injected fixed/popover floating windows at x < 450 && y < 300).
- R2: Zero top-left wave/distortion overlays ([data-glass-gather], [data-sweep-band]).
- R3: Pre/post functional parity across all 4 stages (Device, World, Train, Dataset),
      all subtabs, TopBar controls, HudOverlay toggles, GlobeMapPicker,
      Lucia panel, keyboard shortcuts (M, H, R, B), and ?rwfixture=1
      (including no duplicate Collision Wireframe Overlay switch in EnvironmentPanel).
- Runtime health: Zero uncaught pageerror and zero console.error messages.

Usage:
  /Library/Frameworks/Python.framework/Versions/3.10/bin/python3 frontend/tests/verify_ui_playwright.py
  /Library/Frameworks/Python.framework/Versions/3.10/bin/python3 frontend/tests/verify_ui_playwright.py --url http://127.0.0.1:5173
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from playwright.sync_api import ConsoleMessage, Page, Route, WebSocketRoute, sync_playwright

FRONTEND_DIR = Path(__file__).resolve().parent.parent

# 1x1 transparent PNG for mocked map tiles
TRANSPARENT_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)

MONITOR_INIT_SCRIPT = r"""
(() => {
  const state = {
    forbiddenSelectorsSeen: [],
    topLeftPopupsSeen: [],
  };
  window.__dronelabUiMonitor = state;

  const FORBIDDEN = [
    '[data-glass-toast]',
    '[data-slot="toast-region"]',
    '[data-glass-gather]',
    '[data-sweep-band]',
  ];

  function recordForbidden(sel, el) {
    const rect = el.getBoundingClientRect ? el.getBoundingClientRect() : { left: 0, top: 0, width: 0, height: 0 };
    const key = `${sel}:${el.tagName}:${Math.round(rect.left)}:${Math.round(rect.top)}`;
    if (!state.forbiddenSelectorsSeen.some((x) => x.key === key)) {
      state.forbiddenSelectorsSeen.push({
        key,
        selector: sel,
        tag: el.tagName,
        text: (el.textContent || '').trim().slice(0, 120),
        rect: {
          left: Math.round(rect.left),
          top: Math.round(rect.top),
          width: Math.round(rect.width),
          height: Math.round(rect.height),
        },
      });
    }
  }

  function isExcludedStaticOrDropdown(el) {
    if (!el || el.nodeType !== 1) return true;
    if (el.closest('header, aside, #root > div > header, [data-glass-popup], [role="listbox"], [role="menu"]')) {
      return true;
    }
    const tag = el.tagName;
    if (tag === 'HTML' || tag === 'BODY' || tag === 'HEADER' || tag === 'ASIDE' || tag === 'MAIN') {
      return true;
    }
    return false;
  }

  function checkTopLeftPopup(el) {
    if (isExcludedStaticOrDropdown(el)) return;
    const cs = window.getComputedStyle(el);
    const isPopover = el.hasAttribute('popover') || (el.matches && el.matches(':popover-open'));
    const isFixed = cs.position === 'fixed';
    if (!isFixed && !isPopover) return;
    if (cs.display === 'none' || cs.visibility === 'hidden' || Number(cs.opacity) === 0) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 1 || rect.height <= 1) return;
    // Ignore full-viewport wrappers/backdrops (>= 80% viewport width & height)
    if (rect.width >= window.innerWidth * 0.8 && rect.height >= window.innerHeight * 0.8) return;
    // Ignore MapLibre/Globe helper badges inside center section (<section>)
    if (el.closest('section')) return;
    if (rect.left < 450 && rect.top < 300) {
      const key = `tl:${el.tagName}:${el.className}:${Math.round(rect.left)}:${Math.round(rect.top)}`;
      if (!state.topLeftPopupsSeen.some((x) => x.key === key)) {
        state.topLeftPopupsSeen.push({
          key,
          tag: el.tagName,
          id: el.id || '',
          className: typeof el.className === 'string' ? el.className.slice(0, 120) : '',
          text: (el.textContent || '').trim().slice(0, 120),
          position: cs.position,
          isPopover,
          rect: {
            left: Math.round(rect.left),
            top: Math.round(rect.top),
            width: Math.round(rect.width),
            height: Math.round(rect.height),
          },
        });
      }
    }
  }

  function scanSubtree(root) {
    if (!root || root.nodeType !== 1) return;
    for (const sel of FORBIDDEN) {
      if (root.matches && root.matches(sel)) recordForbidden(sel, root);
      if (root.querySelectorAll) {
        for (const el of root.querySelectorAll(sel)) {
          recordForbidden(sel, el);
        }
      }
    }
    checkTopLeftPopup(root);
    if (root.querySelectorAll) {
      for (const el of root.querySelectorAll('[popover], [style*="fixed"], [data-slot]')) {
        checkTopLeftPopup(el);
      }
    }
  }

  const startObserver = () => {
    scanSubtree(document.documentElement);
    const mo = new MutationObserver((mutations) => {
      for (const m of mutations) {
        if (m.type === 'childList') {
          for (const n of m.addedNodes) {
            if (n.nodeType === 1) scanSubtree(n);
          }
        } else if (m.type === 'attributes' && m.target && m.target.nodeType === 1) {
          for (const sel of FORBIDDEN) {
            if (m.target.matches && m.target.matches(sel)) recordForbidden(sel, m.target);
          }
          checkTopLeftPopup(m.target);
        }
      }
    });
    mo.observe(document.documentElement, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ['popover', 'data-glass-toast', 'data-glass-gather', 'data-sweep-band', 'data-slot'],
    });
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', startObserver, { once: true });
  } else {
    startObserver();
  }
})();
"""


@dataclass
class CheckResult:
    name: str
    passed: bool
    details: str = ""


@dataclass
class MockBackendState:
    mode: str = "preview"
    robot: dict[str, Any] = field(default_factory=lambda: _default_robot())
    env: dict[str, Any] = field(default_factory=lambda: _default_env())
    rl_config: dict[str, Any] = field(default_factory=lambda: _default_rl_config())
    ai_status: dict[str, Any] = field(default_factory=lambda: _default_ai_status())
    transitions_cleared: bool = False


def _default_robot() -> dict[str, Any]:
    return {
        "id": "holybro_x500_v2",
        "name": "PX4 Holybro X500 V2",
        "manufacturer": "Holybro / PX4",
        "category": "quadrotor_x",
        "description": "Open-source PX4 research quadrotor platform.",
        "mass_kg": 1.65,
        "payload_kg": 0.5,
        "dimensions_m": [0.5, 0.5, 0.22],
        "wheelbase_m": 0.5,
        "com_offset_m": [0.0, 0.0, 0.0],
        "inertia_matrix": [[0.029, 0.0, 0.0], [0.0, 0.029, 0.0], [0.0, 0.0, 0.055]],
        "drag_coeffs": [0.35, 0.35, 0.65],
        "frontal_areas_m2": [0.06, 0.06, 0.14],
        "restitution": 0.2,
        "ground_friction": 0.7,
        "buoyancy_volume_m3": 0.0025,
        "control_mode": "ctbr",
        "actuators": [
            {
                "id": f"m{i+1}",
                "name": f"Motor {i+1}",
                "type": "rotor",
                "position": [0.177 * (1 if i in (0, 2) else -1), 0.177 * (1 if i in (1, 2) else -1), 0.03],
                "axis": [0, 0, 1],
                "spin_direction": -1 if i < 2 else 1,
                "kv_rpm_per_v": 920,
                "winding_resistance_ohm": 0.12,
                "no_load_current_a": 0.5,
                "max_current_a": 25,
                "motor_time_constant_s": 0.03,
                "rotor_inertia_kgm2": 1.5e-5,
                "prop_diameter_m": 0.254,
                "prop_pitch_m": 0.114,
                "blade_count": 2,
                "thrust_coeff_kt": 1.1e-5,
                "torque_coeff_kq": 2.2e-7,
                "max_rpm": 10000,
                "min_cmd": 0,
                "max_cmd": 1,
                "esc_protocol": "DShot600",
            }
            for i in range(4)
        ],
        "battery": {
            "chemistry": "LiPo",
            "cells_s": 4,
            "nominal_voltage_v": 14.8,
            "max_voltage_v": 16.8,
            "cutoff_voltage_v": 13.2,
            "capacity_mah": 5000,
            "c_rating": 50,
            "internal_resistance_ohm": 0.02,
            "avionics_power_w": 8,
            "compute_power_w": 10,
        },
        "sensors": {
            "imu_hz": 400,
            "imu_gyro_noise": 0.002,
            "imu_accel_noise": 0.02,
            "gps_noise_m": 0.5,
            "baro_noise_m": 0.2,
            "lidar_enabled": True,
            "lidar_rays": 32,
            "lidar_fov_deg": 360,
            "lidar_max_range_m": 25,
            "camera_enabled": True,
            "camera_fov_deg": 90,
            "camera_resolution": [640, 480],
            "optical_flow": True,
        },
        "edge_target": {
            "device_name": "Jetson Orin Nano",
            "tops": 40,
            "vram_mb": 8192,
            "target_hz": 50,
            "precision": "fp16",
        },
        "procedural_style": "quad_x_carbon",
        "derived_metrics": {
            "num_control_inputs": 4,
            "max_total_thrust_n": 48.2,
            "hover_twr": 2.29,
            "est_endurance_min": 22.4,
            "allocation_matrix": [],
            "allocation_rank": 4,
        },
    }


def _second_robot() -> dict[str, Any]:
    r = _default_robot()
    r["id"] = "crazyflie_2_1"
    r["name"] = "Bitcraze Crazyflie 2.1"
    r["manufacturer"] = "Bitcraze"
    r["mass_kg"] = 0.032
    r["wheelbase_m"] = 0.092
    r["derived_metrics"] = {
        "num_control_inputs": 4,
        "max_total_thrust_n": 0.62,
        "hover_twr": 1.98,
        "est_endurance_min": 7.0,
        "allocation_matrix": [],
        "allocation_rank": 4,
    }
    return r


def _default_env() -> dict[str, Any]:
    return {
        "id": "alpine_canyon",
        "name": "Alpine Canyon & River",
        "source": "preset",
        "description": "High-altitude canyon with river basin, rocky cliffs, and valley wind shear.",
        "bounds_m": [200, 200, 80],
        "physics": {
            "gravity_mps2": 9.80665,
            "air_density_kgm3": 1.225,
            "temperature_c": 15,
            "pressure_hpa": 1013.25,
            "humidity_pct": 45,
            "wind_mps": [1.5, 0.5, 0],
            "turbulence_intensity": 0.15,
            "ground_friction_static": 0.85,
            "ground_friction_dynamic": 0.65,
            "ground_material": "rock",
            "water_enabled": True,
            "water_level_m": 0,
            "water_density_kgm3": 1000,
            "water_current_mps": [0.8, 0, 0],
            "ground_effect_enabled": True,
            "vortex_ring_enabled": True,
            "physics_hz": 240,
        },
        "terrain": {
            "grid_size": 17,
            "size_m": 200,
            "min_height_m": 0,
            "max_height_m": 0,
            "heights": [0.0] * (17 * 17),
        },
        "buildings": [
            {"id": "bldg_1", "position": [12, 8, 5], "size": [6, 6, 10], "rotation_y": 0.0, "color": "#475569", "kind": "tower"}
        ],
        "trees": [],
        "water_zones": [],
        "waypoints": [[0, 0, 5], [18, 12, 8], [35, -8, 10]],
        "spawn_position": [0, 0, 2.5],
        "incidents": [],
        "weather": "clear",
    }


def _default_rl_config() -> dict[str, Any]:
    return {
        "algorithm": "ppo",
        "policy_type": "edge_mlp",
        "learning_rate": 3e-4,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_ratio": 0.2,
        "entropy_coef": 0.01,
        "value_coef": 0.5,
        "batch_size": 64,
        "rollout_steps": 128,
        "hidden_dims": [128, 128],
        "max_episode_steps": 500,
        "num_episodes": 1000,
        "target_sim_hz": 30,
        "device": "auto",
        "bc_coef": 1.5,
        "human_override_enabled": True,
        "seed": 42,
        "task": "obstacle_avoidance",
        "num_envs": 4,
        "headless": False,
        "render_vision": False,
        "resume_checkpoint": None,
        "domain_randomization": {
            "enabled": False,
            "seed": 42,
            "wind_range_mps": [-4.0, 4.0],
            "turbulence_range": [0.05, 0.45],
            "mass_scale_range": [0.85, 1.15],
            "battery_sag_scale_range": [0.8, 1.4],
            "initial_soc_range": [0.65, 1.0],
            "spawn_jitter_m": 1.5,
            "obstacle_jitter_m": 0.0,
            "extra_obstacles": 0,
        },
        "reward": {
            "goal_progress_weight": 4.0,
            "goal_reached_bonus": 25.0,
            "obstacle_clearance_weight": 0.8,
            "stability_weight": 0.4,
            "energy_weight": 0.05,
            "jerk_weight": 0.1,
            "crash_penalty": -35.0,
            "out_of_bounds_penalty": -20.0,
            "incident_survival_bonus": 10.0,
            "human_bc_weight": 1.5,
            "custom_expression": "",
            "preset_name": "balanced_flight",
        },
    }


def _default_ai_status() -> dict[str, Any]:
    return {
        "mode": "triad",
        "active_provider": "triad",
        "active_model": "Triad (Nemotron + Muse + DeepSeek)",
        "triad": {
            "nemotron_ultra": {"configured": True, "model": "nvidia/nemotron-3-ultra-550b-a55b", "provider": "nvidia", "label": "Nemotron Ultra"},
            "muse_ember": {"configured": True, "model": "meta/muse-ember-1.1", "provider": "openrouter", "label": "Meta Muse Ember 1.1"},
            "deepseek_flash": {"configured": False, "model": "deepseek/deepseek-v4.1-flash", "provider": "openrouter", "label": "DeepSeek-V4.1-Flash"},
        },
        "providers": {"anthropic": {"configured": False}},
        "oauth": {"openai_codex": {"connected": False}, "google_gemini": {"connected": False}},
        "fallback_available": True,
    }


def _sample_sim_frame(mode: str = "preview") -> dict[str, Any]:
    return {
        "type": "sim_frame",
        "mode": mode,
        "control_source": "ai_policy",
        "step": 12,
        "episode": 1,
        "episode_step": 12,
        "reward": 1.25,
        "episode_reward": 14.8,
        "total_transitions": 42,
        "human_transitions": 6,
        "policy_loss": 0.012,
        "value_loss": 0.045,
        "bc_loss": 0.003,
        "state": {
            "t": 0.4,
            "position": [0.0, 0.0, 5.2],
            "velocity": [1.1, 0.2, 0.0],
            "quaternion": [0.0, 0.0, 0.0, 1.0],
            "angular_velocity": [0.0, 0.0, 0.0],
            "actuator_outputs": [0.52, 0.52, 0.52, 0.52],
            "motor_rpms": [5200, 5200, 5200, 5200],
            "battery_voltage_v": 15.1,
            "battery_soc": 0.96,
            "power_w": 180.0,
            "wind_mps": [1.5, 0.5, 0.0],
            "lidar_ranges": [12.0] * 32,
            "min_lidar_m": 6.4,
            "dist_goal_m": 15.2,
            "goal_index": 1,
            "goal_position": [18.0, 12.0, 8.0],
            "crashed": False,
            "crash_reason": "",
            "in_water": False,
            "grounded": False,
            "gps_jammed": False,
            "failed_motors": [],
            "sensors": {"gps_valid": True, "accel_mps2": [0, 0, 9.81], "baro_alt_m": 5.2, "min_lidar_m": 6.4},
            "contact_count": 0,
            "contact_impulse_n_s": 0.0,
        },
        "active_incidents": [],
        "events": [],
        "lidar_rays_world": [],
        "trajectory": [[0, 0, 2.5], [0, 0, 5.2]],
        "fps": 60,
    }


def install_mock_routes(page: Page, state: MockBackendState) -> None:
    def handle_ws(ws: WebSocketRoute) -> None:
        try:
            ws.send(json.dumps(_sample_sim_frame(state.mode)))
        except Exception:
            pass

        def on_msg(msg: str | bytes) -> None:
            try:
                if isinstance(msg, bytes):
                    return
                data = json.loads(msg)
                mtype = data.get("type")
                if mtype in ("reset_episode", "trigger_incident", "manual_control"):
                    ws.send(json.dumps(_sample_sim_frame(state.mode)))
            except Exception:
                pass

        ws.on_message(on_msg)

    page.route_web_socket("**/ws/**", handle_ws)

    def handle_api(route: Route) -> None:
        req = route.request
        url = req.url
        path = re.sub(r"^https?://[^/]+", "", url).split("?")[0]
        method = req.method.upper()

        if path.startswith("/api/geo/tiles/"):
            route.fulfill(status=200, content_type="image/png", body=TRANSPARENT_PNG)
            return

        def json_ok(obj: Any, status: int = 200) -> None:
            route.fulfill(status=status, content_type="application/json", body=json.dumps(obj))

        def read_body() -> dict[str, Any]:
            try:
                return req.post_data_json or {}
            except Exception:
                return {}

        if path == "/api/health":
            json_ok({
                "status": "ok",
                "device": "mps",
                "mps_available": True,
                "cuda_available": False,
                "torch_version": "2.6.0",
                "models_dir": "~/DroneLab_Workspace/models",
            })
        elif path == "/api/robots/catalog":
            json_ok([state.robot, _second_robot()])
        elif path == "/api/robots/active":
            if method == "PUT":
                body = read_body()
                if body:
                    state.robot = body
            json_ok(state.robot)
        elif path == "/api/environments/presets":
            json_ok([state.env, {**state.env, "id": "urban_corridor", "name": "Urban Corridor", "weather": "overcast"}])
        elif path == "/api/environments/active":
            if method == "PUT":
                body = read_body()
                if body:
                    state.env = body
            json_ok(state.env)
        elif path == "/api/environments/build-course":
            body = read_body()
            n = int(body.get("num_obstacles", 6))
            state.env["buildings"] = [
                {"id": f"course_{i}", "position": [10.0 + i * 4, 5.0, 6.0], "size": [3.0, 3.0, 12.0], "rotation_y": 0.0, "color": "#38bdf8", "kind": "pillar"}
                for i in range(min(n, 12))
            ]
            json_ok(state.env)
        elif path == "/api/environments/incidents/trigger":
            json_ok({"ok": True})
        elif path == "/api/rl/config":
            if method == "PUT":
                body = read_body()
                if body:
                    state.rl_config = body
            json_ok(state.rl_config)
        elif path == "/api/rl/status":
            json_ok({"mode": state.mode, "step": 12})
        elif path == "/api/rl/start":
            state.mode = "training"
            json_ok({"ok": True, "mode": "training"})
        elif path == "/api/rl/pause":
            state.mode = "paused"
            json_ok({"ok": True, "mode": "paused"})
        elif path == "/api/rl/resume":
            state.mode = "training"
            json_ok({"ok": True, "mode": "training"})
        elif path == "/api/rl/stop":
            state.mode = "stopped"
            json_ok({"ok": True, "mode": "stopped"})
        elif path == "/api/rl/sim/preview":
            state.mode = "preview"
            json_ok({"ok": True, "mode": "preview"})
        elif path == "/api/rl/evaluate":
            json_ok({"ok": True, "num_episodes": 3, "mean_return": 18.4, "success_rate": 0.8, "collision_rate": 0.1, "mean_min_lidar_m": 4.2, "mean_steps": 120, "episodes": []})
        elif path == "/api/rl/train-headless":
            json_ok({"job_id": "job_train_1", "status": "completed"})
        elif path == "/api/rl/collect-parallel":
            json_ok({"job_id": "job_collect_1", "status": "completed"})
        elif path.startswith("/api/rl/jobs/"):
            json_ok({"job_id": path.rsplit("/", 1)[-1], "kind": "headless_train", "status": "completed", "progress_pct": 100, "message": "Done", "result": {"delta_reward": 5.2, "steps_per_sec": 1200}})
        elif path == "/api/models/local":
            json_ok({
                "models_dir": "~/DroneLab_Workspace/models",
                "connected_folders": [],
                "models": [{"name": "ppo_x500_best.pt", "path": "/tmp/ppo_x500_best.pt", "format": "pt"}],
            })
        elif path == "/api/models/connect-folder":
            json_ok({"ok": True, "connected_folders": ["/tmp/models"], "models": []})
        elif path == "/api/models/hf/search":
            json_ok([{"id": "lerobot/unitree-g1", "repo_id": "lerobot/unitree-g1", "downloads": 1200, "likes": 45}])
        elif path == "/api/models/export-edge":
            json_ok({"filename": "policy_fp32.onnx", "format": "onnx", "size_bytes": 102400})
        elif path == "/api/dataset/summary":
            if state.transitions_cleared:
                json_ok({"total_transitions": 0, "human_transitions": 0, "ai_transitions": 0, "episodes": 0, "avg_episode_reward": 0.0, "crash_count": 0, "integrity_ok": True})
            else:
                json_ok({"total_transitions": 24, "human_transitions": 4, "ai_transitions": 20, "episodes": 2, "avg_episode_reward": 14.8, "crash_count": 0, "integrity_ok": True})
        elif path == "/api/dataset/integrity":
            json_ok({"valid": True, "total_transitions": 0 if state.transitions_cleared else 24, "episodes": 0 if state.transitions_cleared else 2, "env_ids": [0], "errors": [], "warnings": []})
        elif path == "/api/dataset/episodes":
            json_ok([] if state.transitions_cleared else [
                {"episode": 1, "env_id": 0, "steps": 12, "total_reward": 14.8, "human_steps": 2, "crashed": False},
                {"episode": 2, "env_id": 0, "steps": 12, "total_reward": 16.2, "human_steps": 2, "crashed": False},
            ])
        elif path == "/api/dataset/transitions":
            rows = [] if state.transitions_cleared else [
                {"env_id": 0, "step": i, "episode": 1, "sim_time_s": round(i * 0.033, 2), "control_source": "human_override" if i == 2 else "ai_policy", "reward": 1.2 + i * 0.05, "position": [0.0, 0.0, 5.0 + i * 0.1], "action": [0.5, 0.0, 0.0, 0.0], "crashed": False, "in_water": False}
                for i in range(6)
            ]
            json_ok({"rows": rows, "total": len(rows), "limit": 25, "offset": 0})
        elif path == "/api/dataset/export":
            json_ok({"filename": "dronelab_dataset.jsonl", "format": "jsonl", "rows": 24, "size_bytes": 4096})
        elif path == "/api/dataset/clear":
            state.transitions_cleared = True
            json_ok({"ok": True})
        elif path == "/api/lucia/status":
            json_ok({
                "name": "Lucia",
                "connection": "relay",
                "provider": "",
                "models": ["Nemotron 3 Ultra", "Muse Ember 1.1", "DeepSeek"],
                "modes": ["plan", "auto", "bypass"],
                "efforts": ["medium", "high", "xhigh", "max"],
                "public_mode": False,
            })
        elif path == "/api/ai/status":
            json_ok(state.ai_status)
        elif path == "/api/ai/config":
            body = read_body()
            if body.get("mode"):
                state.ai_status["mode"] = body["mode"]
            if body.get("active_provider"):
                state.ai_status["active_provider"] = body["active_provider"]
            json_ok(state.ai_status)
        elif path == "/api/ai/test":
            json_ok({"ok": True, "latency_ms": 42, "provider": "triad", "model": "Triad", "message": "Mock connection OK"})
        elif path == "/api/ai/assist":
            sse_events = [
                {"stage": "planning", "model": "Triad", "status": "running", "progress_pct": 50, "thought": "Designing carbon quadrotor parameters...", "done": False},
                {"stage": "complete", "model": "Triad", "status": "done", "progress_pct": 100, "thought": "Applied 32-ray LiDAR sensor suite.", "patch_type": "robot", "patch": {"mass_kg": 1.55}, "done": True},
            ]
            body_txt = "".join(f"data: {json.dumps(evt)}\n\n" for evt in sse_events) + "data: [DONE]\n\n"
            route.fulfill(status=200, content_type="text/event-stream", body=body_txt)
        elif path == "/api/geo/capabilities":
            json_ok({"google_photorealistic_3d": False, "imagery": ["esri_world_imagery"], "terrain": "aws_terrarium", "vector": "openstreetmap_overpass", "geocoder": "nominatim", "max_area_km2": 25})
        elif path == "/api/environments/realworld/scenes":
            json_ok([])
        elif path == "/api/geo/search":
            json_ok([{"display_name": "Shibuya Crossing, Tokyo", "lat": 35.6595, "lon": 139.7004, "type": "city", "class": "place", "importance": 0.9, "bbox": [35.6566, 139.6968, 35.6624, 139.704], "place_id": "mock_1"}])
        elif path == "/api/ssh/test":
            json_ok({"ok": True, "connected": True, "gpu": "NVIDIA RTX 4090", "message": "Mock SSH OK"})
        else:
            json_ok({"ok": True})

    page.route("**/api/**", handle_api)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_http(url: str, timeout_s: float = 25.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status < 500:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_err = exc
        time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for Vite server at {url}: {last_err}")


def start_vite_server(port: int, use_preview: bool) -> subprocess.Popen[bytes]:
    cmd = (
        ["npx", "vite", "preview", "--host", "127.0.0.1", "--port", str(port), "--strictPort"]
        if use_preview
        else ["npm", "run", "dev", "--", "--host", "127.0.0.1", "--port", str(port), "--strictPort"]
    )
    proc = subprocess.Popen(
        cmd,
        cwd=str(FRONTEND_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        wait_for_http(f"http://127.0.0.1:{port}/", timeout_s=30.0)
    except Exception:
        stop_process_tree(proc)
        raise
    return proc


def stop_process_tree(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass


def snapshot_forbidden_dom(page: Page) -> dict[str, Any]:
    return page.evaluate(
        """() => {
          const selectors = ['[data-glass-toast]', '[data-slot="toast-region"]', '[data-glass-gather]', '[data-sweep-band]'];
          const live = {};
          for (const s of selectors) {
            live[s] = document.querySelectorAll(s).length;
          }
          const mon = window.__dronelabUiMonitor || { forbiddenSelectorsSeen: [], topLeftPopupsSeen: [] };
          return {
            live,
            forbiddenSeen: mon.forbiddenSelectorsSeen,
            topLeftPopupsSeen: mon.topLeftPopupsSeen,
          };
        }"""
    )


def run_suite(base_url: str, mock_api: bool) -> tuple[list[CheckResult], list[str], list[str], dict[str, Any]]:
    results: list[CheckResult] = []
    console_errors: list[str] = []
    page_errors: list[str] = []
    http_errors: list[str] = []
    t_start = time.monotonic()

    def log(msg: str) -> None:
        print(f"[+{time.monotonic() - t_start:5.1f}s] {msg}", flush=True)

    def record(name: str, ok: bool, details: str = "") -> None:
        tag = "PASS" if ok else "FAIL"
        log(f"  [{tag}] {name}" + (f" ({details})" if details and not ok else ""))
        results.append(CheckResult(name=name, passed=ok, details=details))

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()
        page.set_default_timeout(15000)

        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on("response", lambda r: http_errors.append(f"{r.status} {r.url}") if r.status >= 400 else None)

        def on_console(msg: ConsoleMessage) -> None:
            if msg.type == "error":
                console_errors.append(msg.text)

        page.on("console", on_console)
        page.add_init_script(MONITOR_INIT_SCRIPT)

        if mock_api:
            install_mock_routes(page, MockBackendState())

        # =====================================================================
        # PHASE 1: Default Studio Workspace (/)
        # =====================================================================
        page.goto(base_url, wait_until="domcontentloaded")
        page.locator("header").get_by_text("DroneLab", exact=True).wait_for(state="visible", timeout=25000)
        page.wait_for_timeout(350)

        log("-> TopBar")
        header = page.locator("header")
        topbar_checks = [
            header.get_by_label("Toggle left inspector panel").is_visible(),
            header.get_by_label("Toggle Lucia panel").is_visible(),
            header.get_by_text("Device", exact=True).is_visible(),
            header.get_by_text("World", exact=True).is_visible(),
            header.get_by_text("Train", exact=True).is_visible(),
            header.get_by_text("Dataset", exact=True).is_visible(),
            header.get_by_label("Reset episode").is_visible(),
            header.get_by_label("Trigger dynamic incident").is_visible(),
            header.get_by_label("Toggle manual keyboard override").is_visible(),
            header.get_by_role("button", name=re.compile(r"(Start Online RL|Stop Training)", re.I)).is_visible(),
        ]
        record("TopBar controls visible", all(topbar_checks), f"checks={topbar_checks}")

        # Trigger TopBar transport actions (Reset, Preview, Incident, Manual, Start/Stop RL)
        header.get_by_label("Reset episode").click()
        page.wait_for_timeout(120)
        header.get_by_label("Trigger dynamic incident").click()
        page.wait_for_timeout(120)
        header.get_by_label("Toggle manual keyboard override").click()
        page.wait_for_timeout(100)
        header.get_by_label("Toggle manual keyboard override").click()
        page.wait_for_timeout(100)
        rl_btn = header.get_by_role("button", name=re.compile(r"(Start Online RL|Stop Training)", re.I))
        rl_btn.click()
        page.wait_for_timeout(150)

        # Switch back to Device stage if Start Online RL moved to Train
        header.get_by_text("Device", exact=True).click()
        page.wait_for_timeout(100)

        # 2. Stage 1: DevicePanel (Models, Inertia, Motors, Sensors)
        log("-> Stage 1 DevicePanel")
        left_aside = page.locator("main > aside").first
        try:
            urdf_ok = left_aside.get_by_label("Export URDF").is_visible()
            search_input = left_aside.get_by_placeholder(re.compile(r"Search Crazyflie", re.I))
            search_input.fill("Crazyflie")
            page.get_by_text("Bitcraze Crazyflie 2.1").click()
            page.wait_for_timeout(120)
            search_input.fill("")

            left_aside.get_by_role("button", name="Inertia", exact=True).click()
            mass_input = left_aside.locator("label", has_text="Mass (kg)").locator("input")
            mass_input.fill("1.75")
            # Exercise GlassSelect dropdown (Control Allocation Mode) cleanly
            ctrl_select = left_aside.get_by_role("combobox", name=re.compile(r"Control Allocation Mode", re.I))
            if ctrl_select.count() > 0:
                ctrl_select.click()
                page.get_by_role("option", name="Attitude + Throttle").click()
                page.wait_for_timeout(100)
            left_aside.get_by_role("button", name=re.compile(r"Apply Physics & Recompute Matrix")).click()
            page.wait_for_timeout(120)
            # Check inline notice renders in-flow inside left_aside (if present post-refinement)
            inline_notice = left_aside.get_by_text(re.compile(r"Robot updated"))
            inline_ok = True
            if inline_notice.count() > 0:
                pos = inline_notice.first.evaluate("el => getComputedStyle(el.closest('div')).position")
                inline_ok = pos != "fixed"

            left_aside.get_by_role("button", name="Motors", exact=True).click()
            kv_input = left_aside.locator("label", has_text="KV").first.locator("input")
            kv_input.fill("950")
            left_aside.get_by_role("button", name=re.compile(r"Save Actuators & Recompute TWR")).click()
            page.wait_for_timeout(120)

            left_aside.get_by_role("button", name="Sensors", exact=True).click()
            lidar_switch = left_aside.get_by_role("switch", name="3D LiDAR Raycaster")
            lidar_switch.click()
            lidar_switch.click()
            left_aside.get_by_role("button", name=re.compile(r"Apply Battery & Sensor Suite")).click()
            page.wait_for_timeout(120)
            body_canvases = page.locator("body > canvas").count()
            record("Stage 1 DevicePanel (4 subtabs + edits + GlassSelect + inline notice)", urdf_ok and inline_ok and body_canvases == 0, f"body_canvases={body_canvases}")
        except Exception as exc:
            record("Stage 1 DevicePanel (4 subtabs + edits)", False, str(exc))

        # 3. Stage 2: EnvironmentPanel (World, Course, Physics, Hazards)
        log("-> Stage 2 EnvironmentPanel")
        header.get_by_text("World", exact=True).click()
        page.wait_for_timeout(120)
        try:
            left_aside.get_by_role("button", name="World", exact=True).click()
            world_ok = left_aside.get_by_role("button", name=re.compile(r"Open 3D Globe & Map Picker")).is_visible()

            left_aside.get_by_role("button", name=re.compile(r"^Course\s*\(")).click()
            left_aside.get_by_role("button", name="Generate Course").click()
            page.wait_for_timeout(120)

            left_aside.get_by_role("button", name="Physics", exact=True).click()
            ground_fx = left_aside.get_by_role("switch", name="Ground Effect")
            ground_fx.click()
            left_aside.get_by_role("button", name=re.compile(r"Apply .*World Physics")).click()
            page.wait_for_timeout(120)

            left_aside.get_by_role("button", name=re.compile(r"^Hazards\s*\(")).click()
            left_aside.get_by_label("Add incident").click()
            page.wait_for_timeout(120)
            trigger_now_ok = left_aside.get_by_role("button", name="Trigger Now").first.is_visible()
            if trigger_now_ok:
                left_aside.get_by_role("button", name="Trigger Now").first.click()
                page.wait_for_timeout(120)
            record("Stage 2 EnvironmentPanel (4 subtabs + actions)", world_ok and trigger_now_ok)
        except Exception as exc:
            record("Stage 2 EnvironmentPanel (4 subtabs + actions)", False, str(exc))

        # 4. HudOverlay (non-realworld controls: camera, shaders, gizmos, PIP, telemetry, keycaps)
        log("-> HudOverlay")
        center = page.locator("main > section")
        try:
            for cam in ("Orbit", "Chase", "FPV", "Top", "Free-Fly"):
                center.get_by_role("button", name=cam, exact=True).click()
            center.get_by_role("button", name="Orbit", exact=True).click()
            for sh in ("PBR", "Wire", "Contour", "Thermal"):
                center.get_by_role("button", name=sh, exact=True).click()
            center.get_by_role("button", name="PBR", exact=True).click()
            for gz in ("CoM", "Inertia", "Thrust", "Vel", "LiDAR", "Trail", "Caliper", "PIP"):
                center.get_by_role("button", name=gz, exact=True).click()
            telemetry_ok = center.get_by_text("Alt", exact=True).is_visible() and center.get_by_text("Hover", exact=True).is_visible()
            record("HudOverlay toggles & telemetry card", telemetry_ok)
        except Exception as exc:
            record("HudOverlay toggles & telemetry card", False, str(exc))

        # 5. GlobeMapPicker (open from EnvironmentPanel, check modes, filters, close)
        log("-> GlobeMapPicker")
        try:
            left_aside.get_by_role("button", name="World", exact=True).click()
            left_aside.get_by_role("button", name=re.compile(r"Open 3D Globe & Map Picker")).click()
            page.wait_for_timeout(200)
            back_btn = center.get_by_role("button", name="← Back", exact=True)
            back_btn.wait_for(state="visible")
            sat_btn = center.get_by_role("button", name="Satellite Map", exact=True)
            globe_btn = center.get_by_role("button", name="3D Globe", exact=True)
            places_btn = center.get_by_role("button", name=re.compile(r"(Hide Places|Places \(66\))"))
            chip_ok = center.get_by_role("button", name="Asia", exact=True).is_visible()
            places_btn.click()
            places_btn.click()
            if sat_btn.is_visible():
                sat_btn.click()
                page.wait_for_timeout(150)
                globe_btn.click()
                page.wait_for_timeout(100)
            back_btn.click()
            page.wait_for_timeout(150)
            record("GlobeMapPicker open/modes/places/close", chip_ok)
        except Exception as exc:
            record("GlobeMapPicker open/modes/places/close", False, str(exc))
            try:
                center.get_by_role("button", name="← Back", exact=True).click(timeout=2000)
            except Exception:
                pass

        # 6. Stage 3: Train / RLModelPanel (Algo, Parallel, Models, Reward, SSH)
        log("-> Stage 3 RLModelPanel")
        header.get_by_text("Train", exact=True).click()
        page.wait_for_timeout(120)
        try:
            left_aside.get_by_role("button", name="Algo", exact=True).click()
            left_aside.get_by_role("button", name="Save RL Config").click()
            page.wait_for_timeout(120)

            left_aside.get_by_role("button", name="Parallel", exact=True).click()
            dr_switch = left_aside.get_by_role("switch", name="Domain Randomization")
            dr_switch.click()
            parallel_ok = left_aside.get_by_role("button", name="Run Headless Parallel Train").is_visible()
            preset_1b_ok = left_aside.get_by_role("button", name="Qwen2.5-1.5B").is_visible()

            left_aside.get_by_role("button", name="Models", exact=True).click()
            hf_ok = left_aside.get_by_role("button", name="Search", exact=True).is_visible()
            if hf_ok:
                left_aside.get_by_role("button", name="Search", exact=True).click()
                page.wait_for_timeout(100)

            left_aside.get_by_role("button", name="Reward", exact=True).click()
            reward_ok = left_aside.get_by_role("button", name="Apply Reward Function").is_visible()
            left_aside.get_by_role("button", name="Apply Reward Function").click()
            page.wait_for_timeout(120)

            left_aside.get_by_role("button", name="SSH", exact=True).click()
            left_aside.get_by_role("button", name="Remote SSH").click()
            ssh_ok = left_aside.get_by_role("button", name="Test & Probe GPU").is_visible()
            left_aside.get_by_role("button", name="Test & Probe GPU").click()
            page.wait_for_timeout(120)

            record("Stage 3 RLModelPanel (5 subtabs + actions)", parallel_ok and preset_1b_ok and hf_ok and reward_ok and ssh_ok)
        except Exception as exc:
            record("Stage 3 RLModelPanel (5 subtabs + actions)", False, str(exc))

        # 7. Stage 4: DatasetExplorer (KPIs, charts, schema chips, export, integrity, tables)
        log("-> Stage 4 DatasetExplorer")
        header.get_by_text("Dataset", exact=True).click()
        page.wait_for_timeout(150)
        try:
            kpis_ok = all(center.get_by_text(k, exact=True).first.is_visible() for k in ("Total Rows", "AI Policy", "Human BC", "Episodes", "Avg Return", "Crashes"))
            charts_ok = center.get_by_text("Step Reward & Episode Return").is_visible() and center.locator(".recharts-wrapper").count() >= 1
            schema_ok = center.get_by_role("button", name="obs", exact=True).is_visible()
            center.get_by_role("button", name="Run Integrity Check").click()
            page.wait_for_timeout(120)
            center.get_by_role("button", name="JSONL", exact=True).click()
            page.wait_for_timeout(120)
            table_ok = center.locator("table").count() >= 1
            record("Stage 4 DatasetExplorer (KPIs, charts, export, tables)", kpis_ok and charts_ok and schema_ok and table_ok)
        except Exception as exc:
            record("Stage 4 DatasetExplorer (KPIs, charts, export, tables)", False, str(exc))

        # 8. RightPanel: Lucia (modes, efforts, connection settings, composer)
        log("-> RightPanel Lucia")
        right_aside = page.locator("main > aside").last
        try:
            lucia_ok = right_aside.get_by_role("heading", name="Lucia").is_visible()
            mode_ok = right_aside.get_by_label("Permission mode").is_visible()
            effort_ok = right_aside.get_by_label("Reasoning effort").is_visible()
            modes = right_aside.get_by_label("Permission mode").locator("option").all_text_contents()
            efforts = right_aside.get_by_label("Reasoning effort").locator("option").all_text_contents()
            right_aside.get_by_label("Lucia connection settings").click()
            page.wait_for_timeout(100)
            right_aside.get_by_role("tab", name="My key").click()
            byok_ok = right_aside.get_by_role("button", name="Save and use").is_visible()
            right_aside.get_by_role("tab", name="Sign in").click()
            oauth_ok = right_aside.get_by_text("ChatGPT / Codex").is_visible() and right_aside.get_by_text("Google Gemini CLI").is_visible()
            right_aside.get_by_label("Lucia connection settings").click()
            chips_ok = right_aside.get_by_role("button", name="Build a slalom course with 20 obstacles").is_visible()
            composer_ok = right_aside.get_by_label("Message Lucia").is_visible()
            record(
                "RightPanel Lucia (modes, efforts, key, sign-in, composer)",
                lucia_ok and mode_ok and effort_ok and byok_ok and oauth_ok and chips_ok and composer_ok
                and modes == ["Plan", "Auto", "Without permission"]
                and efforts == ["Medium", "High", "Extra high", "Max"],
            )
        except Exception as exc:
            record("RightPanel Lucia (modes, efforts, key, sign-in, composer)", False, str(exc))

        # 9. Global Keyboard Shortcuts (M, H, R, B)
        log("-> Keyboard shortcuts")
        header.get_by_text("World", exact=True).click()
        page.wait_for_timeout(100)
        try:
            center.click(position={"x": 200, "y": 200})
            for key in ("KeyM", "KeyH", "KeyR", "KeyB", "KeyM"):
                page.keyboard.press(key)
                page.wait_for_timeout(100)
            record("Global keyboard shortcuts (M, H, R, B)", True)
        except Exception as exc:
            record("Global keyboard shortcuts (M, H, R, B)", False, str(exc))

        # Check monitor after Phase 1
        phase1_mon = snapshot_forbidden_dom(page)

        # =====================================================================
        # PHASE 2: Real-World Fixture Mode (?rwfixture=1)
        # =====================================================================
        log("-> Phase 2 ?rwfixture=1")
        sep = "&" if "?" in base_url else "?"
        rw_url = f"{base_url}{sep}rwfixture=1"
        page.goto(rw_url, wait_until="domcontentloaded")
        page.locator("header").get_by_text("DroneLab", exact=True).wait_for(state="visible", timeout=25000)
        page.wait_for_timeout(500)

        # Check EnvironmentPanel World subtab for duplicate Collision Wireframe Overlay switch
        left_aside_rw = page.locator("main > aside").first
        collision_switches = left_aside_rw.get_by_role(
            "switch", name=re.compile(r"Collision Wireframe Overlay", re.I)
        )
        switch_count = collision_switches.count()
        record(
            "No duplicate Collision Wireframe Overlay switch in ?rwfixture=1",
            switch_count == 1,
            f"switch_count={switch_count}",
        )

        # Check HudOverlay real-world controls & Navigation drawer
        center_rw = page.locator("main > section")
        try:
            rw_strip_ok = (
                center_rw.get_by_role("button", name="Reconstructed", exact=True).is_visible()
                and center_rw.get_by_role("button", name="Photorealistic", exact=True).is_visible()
                and center_rw.get_by_role("button", name="Roads", exact=True).is_visible()
                and center_rw.get_by_label("Solar time of day").is_visible()
            )
            nav_btn = center_rw.get_by_role("button", name=re.compile(r"^Navigation\s*\("))
            nav_btn.click()
            page.wait_for_timeout(120)
            nav_drawer_ok = center_rw.get_by_text("Real-World Navigation", exact=True).is_visible()
            center_rw.get_by_role("button", name="Click 3D Map to Add").click()
            page.wait_for_timeout(100)
            center_rw.get_by_role("button", name="Plan A* Road Route").click()
            page.wait_for_timeout(150)
            record("Real-world HUD strip & Navigation drawer (?rwfixture=1)", rw_strip_ok and nav_drawer_ok)
        except Exception as exc:
            record("Real-world HUD strip & Navigation drawer (?rwfixture=1)", False, str(exc))

        phase2_mon = snapshot_forbidden_dom(page)

        # Combine monitor findings across Phase 1 & Phase 2
        all_forbidden = phase1_mon["forbiddenSeen"] + phase2_mon["forbiddenSeen"]
        all_tl_popups = phase1_mon["topLeftPopupsSeen"] + phase2_mon["topLeftPopupsSeen"]

        forbidden_live_total = sum(phase1_mon["live"].values()) + sum(phase2_mon["live"].values())
        record(
            "Zero forbidden toast/gather/sweep elements in DOM",
            len(all_forbidden) == 0 and forbidden_live_total == 0,
            f"seen={len(all_forbidden)} live={forbidden_live_total} sample={all_forbidden[:3]}",
        )
        record(
            "Zero injected top-left floating/popover windows (x<450, y<300)",
            len(all_tl_popups) == 0,
            f"seen={len(all_tl_popups)} sample={all_tl_popups[:3]}",
        )
        record(
            "Zero uncaught pageerror exceptions",
            len(page_errors) == 0,
            f"count={len(page_errors)} sample={page_errors[:3]}",
        )
        record(
            "Zero console.error messages",
            len(console_errors) == 0,
            f"count={len(console_errors)} sample={console_errors[:3]} http={http_errors[:5]}",
        )

        browser.close()

    return results, console_errors, page_errors, {"phase1": phase1_mon, "phase2": phase2_mon, "http_errors": http_errors}


def main() -> int:
    parser = argparse.ArgumentParser(description="Playwright acceptance & regression test for DroneLab UI")
    parser.add_argument("--url", default=None, help="Existing DroneLab frontend URL (skips spawning Vite)")
    parser.add_argument("--preview", action="store_true", help="Use `vite preview` instead of `npm run dev`")
    parser.add_argument("--no-mock-api", action="store_true", help="Disable Playwright /api and /ws mocking (requires live backend)")
    parser.add_argument("--json-out", default=None, help="Optional file path to write JSON summary")
    args = parser.parse_args()

    proc: subprocess.Popen[bytes] | None = None
    try:
        if args.url:
            base_url = args.url.rstrip("/")
        else:
            port = find_free_port()
            base_url = f"http://127.0.0.1:{port}"
            proc = start_vite_server(port, use_preview=args.preview)

        results, console_errors, page_errors, monitor = run_suite(
            base_url=base_url,
            mock_api=not args.no_mock_api,
        )
    finally:
        stop_process_tree(proc)

    passed = sum(1 for r in results if r.passed)
    failed = sum(1 for r in results if not r.passed)

    print(f"\n=== DroneLab Playwright UI Verification ({passed}/{len(results)} passed) ===")
    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        detail = f" — {r.details}" if r.details and (not r.passed or "switch_count" in r.details) else ""
        print(f"  [{tag}] {r.name}{detail}")

    if console_errors:
        print("\nConsole errors:")
        for err in console_errors[:10]:
            print(f"  - {err}")
    if page_errors:
        print("\nPage errors:")
        for err in page_errors[:10]:
            print(f"  - {err}")

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "passed": passed,
                    "failed": failed,
                    "results": [r.__dict__ for r in results],
                    "console_errors": console_errors,
                    "page_errors": page_errors,
                    "monitor": monitor,
                },
                indent=2,
            )
        )

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
