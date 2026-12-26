"""API for configuring and previewing per-task rewards."""

from fastapi import APIRouter, HTTPException, Request

from backend.rl.reward import compute_reward, validate_reward_expression
from backend.rl.reward_profiles import (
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


@reward_router.post("/reward-preview")
def preview_reward(payload: RewardProfileOverride, request: Request):
    try:
        profile, weights, enabled, shaping, warnings = validate_profile_overrides(
            payload.case_id, payload.component_weights, payload.component_enabled, payload.shaping_params,
        )
        if payload.custom_expression.strip():
            validate_reward_expression(payload.custom_expression)
    except (ValueError, SyntaxError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    config = build_reward_config_for_case(profile.id, custom_expression=payload.custom_expression).model_copy(
        update={"component_weights": weights, "component_enabled": enabled, "shaping_params": shaping},
    )
    engine = getattr(request.app.state, "physics_engine", None)
    state = engine.get_state_dict() if engine else {}
    total, components = compute_reward(
        config,
        prev_dist_goal=float(state.get("dist_goal_m", 0.0)),
        state_dict=state,
        events=[],
        bounds_m=engine.env.bounds_m if engine else None,
        robot_category=engine.robot.category if engine else "quadrotor_x",
    )
    return {
        "case_id": profile.id,
        "total_reward": round(total, 4),
        "components": components,
        "formula_summary": profile.formula_summary,
        "warnings": warnings,
    }
