"""API for configuring and previewing per-task and multi-goal rewards."""

from typing import Dict, List

from fastapi import APIRouter, HTTPException, Request

from backend.rl.reward import (
    _clamp_case_weight,
    compute_reward_with_objectives,
    validate_reward_expression,
)
from backend.rl.reward_profiles import (
    REWARD_PROFILES_BY_ID,
    RewardProfileOverride,
    build_reward_config_for_case,
    get_reward_profile,
    list_reward_profiles,
    validate_profile_overrides,
)

reward_router = APIRouter(prefix="/api/rl", tags=["reward profiles"])


@reward_router.get("/reward-profiles")
def reward_profiles():
    return {"profiles": list_reward_profiles()}


@reward_router.get("/reward-profiles/{case_id}")
def reward_profile(case_id: str):
    profile = get_reward_profile(case_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Unknown training case.")
    return profile


def _resolve_override_cases(payload: RewardProfileOverride) -> List[str]:
    ordered: List[str] = []
    seen: set[str] = set()
    for cid in payload.selected_cases or []:
        key = str(cid or "").strip().lower()
        if key and key not in seen:
            seen.add(key)
            ordered.append(key)
    if ordered:
        return ordered
    fallback = payload.case_id or "obstacle_avoidance"
    return [str(fallback).strip().lower()]


@reward_router.post("/reward-preview")
def preview_reward(payload: RewardProfileOverride, request: Request):
    active_cases = _resolve_override_cases(payload)
    merged_weights: Dict[str, float] = {}
    merged_enabled: Dict[str, bool] = {}
    merged_shaping: Dict[str, float] = {}
    warnings: List[str] = []
    profiles = []

    try:
        for cid in active_cases:
            prof_spec = REWARD_PROFILES_BY_ID.get(cid)
            if prof_spec is None:
                raise ValueError(f"Unknown training case_id '{cid}'.")
            if len(active_cases) == 1:
                comp_w = payload.component_weights
                comp_en = payload.component_enabled
                shp = payload.shaping_params
            else:
                valid_cids = set(prof_spec.component_map().keys())
                valid_shaping = set(prof_spec.shaping_params.keys())
                comp_w = {k: v for k, v in payload.component_weights.items() if k in valid_cids}
                comp_en = {k: v for k, v in payload.component_enabled.items() if k in valid_cids}
                shp = {k: v for k, v in payload.shaping_params.items() if k in valid_shaping}
            profile, weights, enabled, shaping, w_list = validate_profile_overrides(
                cid, comp_w, comp_en, shp,
            )
            profiles.append(profile)
            merged_weights.update(weights)
            merged_enabled.update(enabled)
            merged_shaping.update(shaping)
            warnings.extend(w_list)

        if len(active_cases) > 1:
            known_cids = {c.id for p in profiles for c in p.components}
            for k in payload.component_weights:
                if k not in known_cids:
                    warnings.append(f"Unknown component '{k}' across selected profiles (ignored).")
            for k in payload.component_enabled:
                if k not in known_cids:
                    warnings.append(f"Unknown component toggle '{k}' across selected profiles (ignored).")

        if payload.custom_expression.strip():
            validate_reward_expression(payload.custom_expression)
    except (ValueError, SyntaxError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    sanitized_case_weights = {
        cid: round(_clamp_case_weight(payload.case_weights or {}, cid), 4)
        for cid in active_cases
    }
    config = build_reward_config_for_case(
        profiles[0].id, custom_expression=payload.custom_expression
    ).model_copy(
        update={
            "selected_cases": list(active_cases),
            "case_weights": sanitized_case_weights,
            "component_weights": merged_weights,
            "component_enabled": merged_enabled,
            "shaping_params": merged_shaping,
        },
    )
    engine = getattr(request.app.state, "physics_engine", None)
    state = engine.get_state_dict() if engine else {}
    total, components, objective_totals = compute_reward_with_objectives(
        config,
        prev_dist_goal=float(state.get("dist_goal_m", 0.0)),
        state_dict=state,
        events=[],
        bounds_m=engine.env.bounds_m if engine else None,
        robot_category=engine.robot.category if engine else "quadrotor_x",
    )
    if len(profiles) == 1:
        formula_summary = profiles[0].formula_summary
    else:
        parts = [f"{sanitized_case_weights[p.id]:g}*({p.id})" for p in profiles]
        formula_summary = " + ".join(parts) + " + shared_crash_oob"
    return {
        "case_id": profiles[0].id,
        "selected_cases": active_cases,
        "case_weights": sanitized_case_weights,
        "total_reward": round(total, 4),
        "components": components,
        "objective_totals": objective_totals,
        "formula_summary": formula_summary,
        "warnings": warnings,
    }
