"""Shared marine training defaults and reproducible evaluation conditions."""

from __future__ import annotations

from typing import Any

import numpy as np

from backend.schemas.models import DomainRandomizationConfig, RewardConfig


def marine_reward_default(reward: RewardConfig | None) -> RewardConfig:
    standard = RewardConfig()
    studio_default = standard.model_copy(update={
        "preset_name": "obstacle_avoidance",
        "case_id": "obstacle_avoidance",
        "selected_cases": ["obstacle_avoidance"],
        "case_weights": {"obstacle_avoidance": 1.0},
    })
    if reward is None or reward in (standard, studio_default):
        return RewardConfig(preset_name="marine_bathymetry_nav")
    return reward.model_copy(deep=True)


def marine_episode_conditions(
    cfg: DomainRandomizationConfig, seed: int, env_id: int, episode: int, *, evaluation: bool = False,
) -> dict[str, Any]:
    if not cfg.marine_enabled:
        return {}
    rng = np.random.default_rng(
        np.random.SeedSequence([seed % (2 ** 64), env_id, episode, 1409 if evaluation else 1401]),
    )
    difficulty = 1.0 if evaluation else min(1.0, 0.28 + 0.72 * episode / 12)
    return {
        "difficulty": round(difficulty, 4),
        "drag_scale": round(1.0 + rng.uniform(-0.30, 0.30) * difficulty, 5),
        "added_mass_scale": round(1.0 + rng.uniform(-0.28, 0.28) * difficulty, 5),
        "thrust_scale": round(1.0 + rng.uniform(-0.14, 0.14) * difficulty, 5),
        "buoyancy_scale": round(1.0 + rng.uniform(-0.018, 0.018) * difficulty, 5),
        "sensor_noise_scale": round(1.0 + rng.uniform(-0.30, 0.65) * difficulty, 5),
        "current_delta_mps": (rng.uniform(-1.0, 1.0, 3) * [0.32, 0.32, 0.055] * difficulty).round(5).tolist(),
        "start_yaw_rad": round(rng.uniform(-1.2, 1.2) * difficulty, 5),
        "route_heading_rad": round(rng.uniform(-np.pi, np.pi) * difficulty, 5),
        "action_delay_ms": round(rng.uniform(0.0, 95.0) * difficulty, 2),
        "obs_delay_ms": round(rng.uniform(0.0, 155.0) * difficulty, 2),
    }
