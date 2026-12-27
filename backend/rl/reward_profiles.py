"""Physics-grounded, task-specific RL reward profiles for DroneLab (Requirement #12).

Defines 11 tailored training-case profiles whose IDs, component IDs, categories,
and shaping parameters align 100% with the RewardBuilder UI and the BMS /
3-node thermal / multi-domain telemetry emitted by PhysicsEngine.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.models import RewardConfig, TrainingCaseId

RewardComponentCategory = Literal["task", "safety", "energy", "thermal", "smoothness"]
RLTaskType = Literal["waypoint_nav", "obstacle_avoidance", "flight_control", "incident_recovery"]

ALL_TRAINING_CASE_IDS: Tuple[TrainingCaseId, ...] = (
    "hover_stabilize",
    "racing_slalom",
    "waypoint_nav",
    "payload_delivery",
    "inspection_orbit",
    "obstacle_avoidance",
    "fault_wind_recovery",
    "endurance_energy",
    "marine_bathymetry_nav",
    "humanoid_urban_locomotion",
    "av_urban_driving",
)

# Valid physical bounds for common shaping parameters
SHAPING_PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "hover_radius_m": (0.05, 10.0),
    "max_tilt_deg": (2.0, 75.0),
    "target_speed_mps": (0.5, 45.0),
    "clearance_m": (0.2, 20.0),
    "standoff_m": (1.0, 50.0),
    "min_agl_m": (0.2, 30.0),
    "min_soc_reserve_pct": (5.0, 60.0),
    "max_temp_c": (45.0, 140.0),
    "max_compute_temp_c": (45.0, 105.0),
    "max_battery_temp_c": (35.0, 75.0),
    "max_latency_ms": (1.0, 250.0),
    "waypoint_radius_m": (0.3, 15.0),
    "min_depth_m": (0.5, 200.0),
    "max_depth_m": (2.0, 11000.0),
    "min_seabed_clearance_m": (0.5, 50.0),
    "max_lane_offset_m": (0.3, 10.0),
}


class RewardComponentSpec(BaseModel):
    """Specification of a single physics-grounded reward component."""

    model_config = ConfigDict(extra="ignore")

    id: str
    label: str
    description: str
    formula: str
    category: RewardComponentCategory
    default_weight: float
    min_weight: float = 0.0
    max_weight: float = 10.0
    step: float = 0.05
    enabled_by_default: bool = True
    unit: Optional[str] = None


class RewardProfileSpec(BaseModel):
    """Complete tailored reward profile for a specific DroneLab training case."""

    model_config = ConfigDict(extra="ignore")

    id: TrainingCaseId
    name: str
    category: str
    summary: str
    tagline: str
    recommended_task: RLTaskType
    recommended_worlds: List[str] = Field(default_factory=list)
    components: List[RewardComponentSpec] = Field(default_factory=list)
    shaping_params: Dict[str, float] = Field(default_factory=dict)
    formula_summary: str = ""
    legacy_weights: Dict[str, Any] = Field(default_factory=dict)

    def default_weights_map(self) -> Dict[str, float]:
        return {c.id: float(c.default_weight) for c in self.components}

    def default_enabled_map(self) -> Dict[str, bool]:
        return {c.id: bool(c.enabled_by_default) for c in self.components}

    def component_map(self) -> Dict[str, RewardComponentSpec]:
        return {c.id: c for c in self.components}


class RewardProfileOverride(BaseModel):
    """User-supplied customization of a tailored reward profile (single or multi-goal)."""

    model_config = ConfigDict(extra="ignore")

    case_id: Optional[TrainingCaseId] = None
    selected_cases: List[TrainingCaseId] = Field(default_factory=list)
    case_weights: Dict[str, float] = Field(default_factory=dict)
    component_weights: Dict[str, float] = Field(default_factory=dict)
    component_enabled: Dict[str, bool] = Field(default_factory=dict)
    shaping_params: Dict[str, float] = Field(default_factory=dict)
    custom_expression: str = ""


_RAW_PROFILES: List[RewardProfileSpec] = [
    RewardProfileSpec(
        id="hover_stabilize",
        name="Precision Hover",
        category="control",
        summary="Tight station-keeping, attitude hold & whisper-smooth low-jerk hover.",
        tagline="Tight station-keeping, attitude hold & whisper-smooth low-jerk hover.",
        recommended_task="flight_control",
        recommended_worlds=["alpine_canyon", "urban_corridor"],
        formula_summary="+pos_hold +att_level -jerk -hover_power -thermal_excess",
        shaping_params={
            "hover_radius_m": 0.35,
            "max_tilt_deg": 12.0,
            "min_soc_reserve_pct": 20.0,
            "max_temp_c": 85.0,
        },
        legacy_weights={
            "goal_progress_weight": 2.5,
            "obstacle_clearance_weight": 0.5,
            "stability_weight": 1.8,
            "energy_weight": 0.12,
            "jerk_weight": 0.35,
            "crash_penalty": -45.0,
            "preset_name": "hover_stabilize",
        },
        components=[
            RewardComponentSpec(
                id="position_hold",
                label="Position Hold Accuracy",
                description="Exponential reward for staying within target hover radius.",
                formula="exp(-||p - p*|| / r_hover)",
                category="task",
                default_weight=3.5,
                min_weight=0.0,
                max_weight=8.0,
                step=0.2,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="attitude_level",
                label="Attitude & Rate Stability",
                description="Keeps roll/pitch level and suppresses angular oscillation.",
                formula="-(||tilt||^2 + 0.2*||omega||^2)",
                category="smoothness",
                default_weight=1.8,
                min_weight=0.0,
                max_weight=5.0,
                step=0.1,
                enabled_by_default=True,
                unit="rad",
            ),
            RewardComponentSpec(
                id="control_jerk",
                label="Low-Jerk Actuator Penalty",
                description="Penalizes rapid motor command spikes for smooth flight.",
                formula="-||du||^2",
                category="smoothness",
                default_weight=0.45,
                min_weight=0.0,
                max_weight=2.0,
                step=0.05,
                enabled_by_default=True,
            ),
            RewardComponentSpec(
                id="hover_efficiency",
                label="Battery Hover Efficiency",
                description="Minimizes electrical draw & voltage sag during loiter.",
                formula="-P_elec / P_hover",
                category="energy",
                default_weight=0.25,
                min_weight=0.0,
                max_weight=2.0,
                step=0.05,
                enabled_by_default=True,
                unit="W",
            ),
            RewardComponentSpec(
                id="thermal_margin",
                label="Thermal Headroom Guard",
                description="Penalizes motor/battery/compute temps nearing derate limits.",
                formula="-max(0, T - T_lim)",
                category="thermal",
                default_weight=0.3,
                min_weight=0.0,
                max_weight=2.0,
                step=0.05,
                enabled_by_default=True,
                unit="C",
            ),
        ],
    ),
    RewardProfileSpec(
        id="racing_slalom",
        name="High-Speed Racing",
        category="racing",
        summary="Max forward velocity, apex gate clearance & thermal burst headroom.",
        tagline="Max forward velocity, apex gate clearance & thermal burst headroom.",
        recommended_task="waypoint_nav",
        recommended_worlds=["slalom", "pillars"],
        formula_summary="+track_progress +apex_speed +gate_clear -crash -motor_overheat",
        shaping_params={
            "target_speed_mps": 16.0,
            "clearance_m": 1.2,
            "max_temp_c": 105.0,
        },
        legacy_weights={
            "goal_progress_weight": 6.5,
            "goal_reached_bonus": 35.0,
            "obstacle_clearance_weight": 0.9,
            "stability_weight": 0.15,
            "energy_weight": 0.02,
            "jerk_weight": 0.04,
            "crash_penalty": -50.0,
            "preset_name": "racing_slalom",
        },
        components=[
            RewardComponentSpec(
                id="track_progress",
                label="Track Forward Progress",
                description="Strong delta-distance reward toward the next racing gate.",
                formula="delta_d_gate / dt",
                category="task",
                default_weight=6.5,
                min_weight=0.0,
                max_weight=12.0,
                step=0.25,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="apex_speed",
                label="Apex Velocity Bonus",
                description="Rewards velocity aligned with gate centerline up to target speed.",
                formula="min(v . e_gate, v_target)",
                category="task",
                default_weight=2.2,
                min_weight=0.0,
                max_weight=6.0,
                step=0.2,
                enabled_by_default=True,
                unit="m/s",
            ),
            RewardComponentSpec(
                id="gate_clearance",
                label="Tight Gate Clearance",
                description="Barrier penalty only inside tight racing safety halo.",
                formula="-max(0, d_safe - d_lidar)^2",
                category="safety",
                default_weight=1.1,
                min_weight=0.0,
                max_weight=4.0,
                step=0.1,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="thermal_burst",
                label="Motor Winding Thermal Cap",
                description="Prevents high-C burst runs from burning motor windings.",
                formula="-max(0, T_motor - T_max)",
                category="thermal",
                default_weight=0.4,
                min_weight=0.0,
                max_weight=2.0,
                step=0.05,
                enabled_by_default=True,
                unit="C",
            ),
            RewardComponentSpec(
                id="crash_barrier",
                label="Terminal Crash Penalty",
                description="Hard terminal penalty on gate or terrain impact.",
                formula="-50 * 1[crash]",
                category="safety",
                default_weight=5.0,
                min_weight=0.0,
                max_weight=10.0,
                step=0.5,
                enabled_by_default=True,
            ),
        ],
    ),
    RewardProfileSpec(
        id="waypoint_nav",
        name="Waypoint Navigation",
        category="navigation",
        summary="Accurate multi-waypoint path tracking, arrival & Wh/m efficiency.",
        tagline="Accurate multi-waypoint path tracking, arrival & Wh/m efficiency.",
        recommended_task="waypoint_nav",
        recommended_worlds=["alpine_canyon", "real_world_map"],
        formula_summary="+wp_progress +arrival_bonus +clearance -wh_per_meter -stability_err",
        shaping_params={
            "target_speed_mps": 8.0,
            "clearance_m": 2.5,
            "min_soc_reserve_pct": 20.0,
        },
        legacy_weights={
            "goal_progress_weight": 4.5,
            "goal_reached_bonus": 30.0,
            "obstacle_clearance_weight": 1.0,
            "stability_weight": 0.5,
            "energy_weight": 0.12,
            "jerk_weight": 0.12,
            "crash_penalty": -40.0,
            "preset_name": "waypoint_nav",
        },
        components=[
            RewardComponentSpec(
                id="goal_progress",
                label="Waypoint Progress",
                description="Rewards consistent closing distance along active leg.",
                formula="d_prev - d_curr",
                category="task",
                default_weight=4.5,
                min_weight=0.0,
                max_weight=10.0,
                step=0.2,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="arrival_precision",
                label="Waypoint Arrival Bonus",
                description="Discrete completion bonus when entering waypoint sphere.",
                formula="+30 * 1[d < r_wp]",
                category="task",
                default_weight=3.0,
                min_weight=0.0,
                max_weight=8.0,
                step=0.25,
                enabled_by_default=True,
            ),
            RewardComponentSpec(
                id="obstacle_clearance",
                label="Safe Corridor Clearance",
                description="Maintains safe LiDAR standoff around terrain & buildings.",
                formula="clamp(d_lidar / d_safe, 0, 1)",
                category="safety",
                default_weight=1.2,
                min_weight=0.0,
                max_weight=4.0,
                step=0.1,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="energy_per_meter",
                label="Energy per Meter (Wh/m)",
                description="Encourages cruise-optimal speed to stretch route range.",
                formula="-P_w / max(v, 0.5)",
                category="energy",
                default_weight=0.35,
                min_weight=0.0,
                max_weight=2.0,
                step=0.05,
                enabled_by_default=True,
                unit="Wh/m",
            ),
            RewardComponentSpec(
                id="smooth_tracking",
                label="Smooth Attitude & Jerk",
                description="Keeps cruise trajectories steady and sensor-friendly.",
                formula="-0.5*tilt - 0.2*jerk",
                category="smoothness",
                default_weight=0.5,
                min_weight=0.0,
                max_weight=3.0,
                step=0.1,
                enabled_by_default=True,
            ),
        ],
    ),
    RewardProfileSpec(
        id="payload_delivery",
        name="Payload Delivery",
        category="payload",
        summary="Gentle acceleration, sway damping, soft touchdown & battery reserve.",
        tagline="Gentle acceleration, sway damping, soft touchdown & battery reserve.",
        recommended_task="waypoint_nav",
        recommended_worlds=["real_world_map", "urban_corridor"],
        formula_summary="+delivery_progress -accel_jerk -sway_tilt +soft_touchdown -soc_reserve_violation",
        shaping_params={
            "target_speed_mps": 5.5,
            "max_tilt_deg": 18.0,
            "min_soc_reserve_pct": 25.0,
        },
        legacy_weights={
            "goal_progress_weight": 3.5,
            "goal_reached_bonus": 35.0,
            "obstacle_clearance_weight": 1.2,
            "stability_weight": 1.4,
            "energy_weight": 0.15,
            "jerk_weight": 0.45,
            "crash_penalty": -60.0,
            "preset_name": "payload_delivery",
        },
        components=[
            RewardComponentSpec(
                id="delivery_progress",
                label="Drop-Zone Progress",
                description="Guides loaded airframe smoothly to delivery coordinates.",
                formula="d_prev - d_curr",
                category="task",
                default_weight=3.5,
                min_weight=0.0,
                max_weight=8.0,
                step=0.2,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="sway_damping",
                label="Payload Sway & Tilt Damping",
                description="Strictly caps pitch/roll & lateral jerk to prevent cargo swing.",
                formula="-(tilt^2 + ||a_lat||^2)",
                category="smoothness",
                default_weight=1.8,
                min_weight=0.0,
                max_weight=5.0,
                step=0.1,
                enabled_by_default=True,
                unit="rad",
            ),
            RewardComponentSpec(
                id="touchdown_precision",
                label="Gentle Touchdown Velocity",
                description="Rewards low vertical descent rate near landing zone.",
                formula="-|v_z| near ground",
                category="safety",
                default_weight=1.5,
                min_weight=0.0,
                max_weight=4.0,
                step=0.1,
                enabled_by_default=True,
                unit="m/s",
            ),
            RewardComponentSpec(
                id="battery_reserve",
                label="Return-Home Battery Reserve",
                description="Penalizes dipping below mandatory RTL SoC margin under heavy load.",
                formula="-max(0, SoC_rtl - SoC)",
                category="energy",
                default_weight=1.2,
                min_weight=0.0,
                max_weight=4.0,
                step=0.1,
                enabled_by_default=True,
                unit="%",
            ),
            RewardComponentSpec(
                id="motor_thermal",
                label="Heavy-Lift Motor Thermal Safety",
                description="Protects motors/ESCs running at elevated hover throttle.",
                formula="-max(0, T_motor - 90C)",
                category="thermal",
                default_weight=0.5,
                min_weight=0.0,
                max_weight=2.0,
                step=0.05,
                enabled_by_default=True,
                unit="C",
            ),
        ],
    ),
    RewardProfileSpec(
        id="inspection_orbit",
        name="Inspection Orbit",
        category="inspection",
        summary="Constant standoff radius, camera yaw lock & wind-rejected steady rates.",
        tagline="Constant standoff radius, camera yaw lock & wind-rejected steady rates.",
        recommended_task="flight_control",
        recommended_worlds=["urban_corridor", "real_world_map"],
        formula_summary="+standoff_lock +yaw_alignment +orbit_progress -rate_jitter -clearance_risk",
        shaping_params={
            "standoff_m": 6.0,
            "target_speed_mps": 3.0,
            "clearance_m": 2.5,
        },
        legacy_weights={
            "goal_progress_weight": 3.0,
            "obstacle_clearance_weight": 1.5,
            "stability_weight": 1.6,
            "energy_weight": 0.08,
            "jerk_weight": 0.35,
            "crash_penalty": -50.0,
            "preset_name": "inspection_orbit",
        },
        components=[
            RewardComponentSpec(
                id="standoff_accuracy",
                label="Standoff Distance Lock",
                description="Holds consistent radial distance from inspected structure.",
                formula="exp(-|r - r_standoff| / 1.5)",
                category="task",
                default_weight=3.2,
                min_weight=0.0,
                max_weight=8.0,
                step=0.2,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="camera_yaw_lock",
                label="Sensor Heading Alignment",
                description="Keeps nose/gimbal pointed cleanly toward inspection target.",
                formula="cos(psi - psi_target)",
                category="task",
                default_weight=2.0,
                min_weight=0.0,
                max_weight=5.0,
                step=0.1,
                enabled_by_default=True,
                unit="rad",
            ),
            RewardComponentSpec(
                id="gimbal_smoothness",
                label="Steady Angular Rates",
                description="Eliminates motion blur by damping roll/pitch/yaw jitter.",
                formula="-||omega||^2 - ||du||^2",
                category="smoothness",
                default_weight=1.4,
                min_weight=0.0,
                max_weight=4.0,
                step=0.1,
                enabled_by_default=True,
                unit="rad/s",
            ),
            RewardComponentSpec(
                id="structure_buffer",
                label="Structure Collision Barrier",
                description="Hard safety margin against gusts pushing airframe into walls.",
                formula="-max(0, d_safe - d_lidar)^2",
                category="safety",
                default_weight=1.8,
                min_weight=0.0,
                max_weight=5.0,
                step=0.1,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="compute_thermal",
                label="Vision NPU Thermal Guard",
                description="Keeps onboard vision inference below thermal-throttle threshold.",
                formula="-max(0, T_npu - T_thr)",
                category="thermal",
                default_weight=0.35,
                min_weight=0.0,
                max_weight=2.0,
                step=0.05,
                enabled_by_default=True,
                unit="C",
            ),
        ],
    ),
    RewardProfileSpec(
        id="obstacle_avoidance",
        name="Obstacle Avoidance",
        category="safety",
        summary="Cluttered urban/forest navigation with clearance barriers & latency awareness.",
        tagline="Cluttered urban/forest navigation with clearance barriers & latency awareness.",
        recommended_task="obstacle_avoidance",
        recommended_worlds=["pillars", "urban_corridor"],
        formula_summary="+goal_progress +lidar_clearance -collision_barrier -latency_overshoot -jerk",
        shaping_params={
            "clearance_m": 2.8,
            "target_speed_mps": 7.5,
            "max_temp_c": 85.0,
        },
        legacy_weights={
            "goal_progress_weight": 4.0,
            "goal_reached_bonus": 25.0,
            "obstacle_clearance_weight": 1.6,
            "stability_weight": 0.5,
            "energy_weight": 0.05,
            "jerk_weight": 0.15,
            "crash_penalty": -45.0,
            "preset_name": "obstacle_avoidance",
        },
        components=[
            RewardComponentSpec(
                id="goal_progress",
                label="Goal Progress",
                description="Drives forward navigation through dense obstacle fields.",
                formula="d_prev - d_curr",
                category="task",
                default_weight=4.0,
                min_weight=0.0,
                max_weight=10.0,
                step=0.2,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="clearance_shaping",
                label="LiDAR Clearance Margin",
                description="Rewards wide separation from pillars, trees, and facades.",
                formula="min(d_lidar / d_safe, 1)",
                category="safety",
                default_weight=2.0,
                min_weight=0.0,
                max_weight=6.0,
                step=0.1,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="collision_barrier",
                label="Collision & Crash Barrier",
                description="Steep potential barrier before contact plus terminal crash penalty.",
                formula="-1/(d_lidar + 0.1) - 45*1[crash]",
                category="safety",
                default_weight=2.5,
                min_weight=0.0,
                max_weight=6.0,
                step=0.2,
                enabled_by_default=True,
            ),
            RewardComponentSpec(
                id="replan_smoothness",
                label="Smooth Replanning",
                description="Avoids oscillatory weaving around narrow gaps.",
                formula="-||du||^2 - 0.3*||omega||^2",
                category="smoothness",
                default_weight=0.4,
                min_weight=0.0,
                max_weight=2.0,
                step=0.05,
                enabled_by_default=True,
            ),
            RewardComponentSpec(
                id="compute_latency_guard",
                label="Compute Latency Awareness",
                description="Rewards conservative speed when NPU thermal throttle raises latency.",
                formula="-v * throttle_latency_s",
                category="thermal",
                default_weight=0.45,
                min_weight=0.0,
                max_weight=2.0,
                step=0.05,
                enabled_by_default=True,
                unit="ms",
            ),
        ],
    ),
    RewardProfileSpec(
        id="fault_wind_recovery",
        name="Fault & Gust Recovery",
        category="recovery",
        summary="Emergency survival under wind microbursts, impacts & actuator/battery faults.",
        tagline="Emergency survival under wind microbursts, impacts & actuator/battery faults.",
        recommended_task="incident_recovery",
        recommended_worlds=["alpine_canyon", "urban_corridor"],
        formula_summary="+survival +upright_recovery +altitude_floor -degraded_impact -thermal_runaway",
        shaping_params={
            "min_agl_m": 2.0,
            "min_soc_reserve_pct": 15.0,
            "max_temp_c": 105.0,
        },
        legacy_weights={
            "goal_progress_weight": 1.5,
            "obstacle_clearance_weight": 1.2,
            "stability_weight": 2.0,
            "energy_weight": 0.04,
            "jerk_weight": 0.08,
            "crash_penalty": -75.0,
            "incident_survival_bonus": 20.0,
            "preset_name": "fault_wind_recovery",
        },
        components=[
            RewardComponentSpec(
                id="incident_survival",
                label="Fault & Impact Survival",
                description="Continuous alive bonus + milestone bonus after surviving hazard.",
                formula="+1 + 20*1[recovered]",
                category="safety",
                default_weight=3.5,
                min_weight=0.0,
                max_weight=8.0,
                step=0.25,
                enabled_by_default=True,
            ),
            RewardComponentSpec(
                id="upright_recovery",
                label="Upright Attitude Recovery",
                description="Prioritizes arresting tumble and restoring positive lift vector.",
                formula="z_body . z_world - 0.2*||omega||",
                category="task",
                default_weight=2.8,
                min_weight=0.0,
                max_weight=6.0,
                step=0.2,
                enabled_by_default=True,
            ),
            RewardComponentSpec(
                id="safe_altitude_floor",
                label="AGL Floor & Soft Descent",
                description="Prevents ground slam during partial motor loss or brownout.",
                formula="-max(0, h_min - h) - |v_z|",
                category="safety",
                default_weight=2.0,
                min_weight=0.0,
                max_weight=5.0,
                step=0.1,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="thermal_fault_limit",
                label="Remaining Motor Thermal Limit",
                description="Balances asymmetric load on healthy motors to avoid cascading burnout.",
                formula="-max(0, T_motor - T_lim)",
                category="thermal",
                default_weight=0.7,
                min_weight=0.0,
                max_weight=3.0,
                step=0.1,
                enabled_by_default=True,
                unit="C",
            ),
            RewardComponentSpec(
                id="voltage_sag_guard",
                label="Brownout Voltage Guard",
                description="Prevents peak current draw from collapsing pack voltage below cutoff.",
                formula="-max(0, V_cut + 0.5 - V_term)",
                category="energy",
                default_weight=0.9,
                min_weight=0.0,
                max_weight=3.0,
                step=0.1,
                enabled_by_default=True,
                unit="V",
            ),
        ],
    ),
    RewardProfileSpec(
        id="endurance_energy",
        name="Endurance & Thermal",
        category="endurance",
        summary="Long-range Wh/km optimization, low C-rate sag & 3-node thermal safety.",
        tagline="Long-range Wh/km optimization, low C-rate sag & 3-node thermal safety.",
        recommended_task="waypoint_nav",
        recommended_worlds=["alpine_canyon", "real_world_map"],
        formula_summary="+range_progress -wh_per_km -voltage_sag -3node_thermal_excess -jerk",
        shaping_params={
            "target_speed_mps": 9.0,
            "min_soc_reserve_pct": 22.0,
            "max_temp_c": 78.0,
        },
        legacy_weights={
            "goal_progress_weight": 3.5,
            "goal_reached_bonus": 25.0,
            "obstacle_clearance_weight": 0.8,
            "stability_weight": 0.6,
            "energy_weight": 0.45,
            "jerk_weight": 0.25,
            "crash_penalty": -40.0,
            "preset_name": "endurance_energy",
        },
        components=[
            RewardComponentSpec(
                id="range_progress",
                label="Long-Range Progress",
                description="Steady forward progress along long-distance cruise waypoints.",
                formula="delta_d_goal",
                category="task",
                default_weight=3.5,
                min_weight=0.0,
                max_weight=8.0,
                step=0.2,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="wh_per_km",
                label="Wh/km Energy Minimization",
                description="Directly minimizes electrical energy consumed per unit distance.",
                formula="-(P_w * dt) / max(delta_d, 0.05)",
                category="energy",
                default_weight=1.8,
                min_weight=0.0,
                max_weight=5.0,
                step=0.1,
                enabled_by_default=True,
                unit="Wh/km",
            ),
            RewardComponentSpec(
                id="c_rate_sag",
                label="C-Rate & Voltage Sag Smoothing",
                description="Avoids Peukert capacity loss from high-current throttle bursts.",
                formula="-(I / I_nom)^2 - V_sag",
                category="energy",
                default_weight=1.2,
                min_weight=0.0,
                max_weight=4.0,
                step=0.1,
                enabled_by_default=True,
                unit="V",
            ),
            RewardComponentSpec(
                id="multi_node_thermal",
                label="3-Node Thermal Envelope",
                description="Maintains safe motor, battery & compute temperatures across climates.",
                formula="-sum max(0, T_i - T_opt,i)",
                category="thermal",
                default_weight=1.0,
                min_weight=0.0,
                max_weight=3.0,
                step=0.1,
                enabled_by_default=True,
                unit="C",
            ),
            RewardComponentSpec(
                id="cruise_smoothness",
                label="Aerodynamic Smoothness",
                description="Minimizes drag-inducing pitch oscillations and actuator chatter.",
                formula="-||du||^2 - 0.2*|alpha|",
                category="smoothness",
                default_weight=0.5,
                min_weight=0.0,
                max_weight=2.0,
                step=0.05,
                enabled_by_default=True,
            ),
        ],
    ),
    RewardProfileSpec(
        id="marine_bathymetry_nav",
        name="Marine Bathymetry Navigation",
        category="marine",
        summary="Subsea trench & shelf navigation with depth envelope, seabed clearance & current rejection.",
        tagline="Subsea trench & shelf navigation with depth envelope, seabed clearance & current rejection.",
        recommended_task="waypoint_nav",
        recommended_worlds=["deep_sea_trench", "harbor_maritime", "real_world_map"],
        formula_summary="+subsea_progress -depth_violation +seabed_clearance -current_instability -power",
        shaping_params={
            "min_depth_m": 2.0,
            "max_depth_m": 40.0,
            "min_seabed_clearance_m": 2.5,
            "target_speed_mps": 2.5,
        },
        legacy_weights={
            "goal_progress_weight": 4.0,
            "goal_reached_bonus": 25.0,
            "obstacle_clearance_weight": 1.2,
            "stability_weight": 0.8,
            "energy_weight": 0.1,
            "jerk_weight": 0.15,
            "crash_penalty": -45.0,
            "preset_name": "marine_bathymetry_nav",
        },
        components=[
            RewardComponentSpec(
                id="subsea_progress",
                label="Subsea Waypoint Progress",
                description="Rewards closing distance toward underwater bathymetric waypoints.",
                formula="d_prev - d_curr",
                category="task",
                default_weight=4.0,
                min_weight=0.0,
                max_weight=10.0,
                step=0.2,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="depth_envelope",
                label="Operating Depth Envelope",
                description="Keeps AUV submerged inside safe min/max bathymetric depth band.",
                formula="-max(0, d_min - depth) - max(0, depth - d_max)",
                category="safety",
                default_weight=1.5,
                min_weight=0.0,
                max_weight=5.0,
                step=0.1,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="seabed_clearance",
                label="Seabed Altitude Clearance",
                description="Prevents grounding or ridge collisions over uneven seafloor bathymetry.",
                formula="min(alt/h_min, 1) - max(0, h_min - alt)^2",
                category="safety",
                default_weight=1.8,
                min_weight=0.0,
                max_weight=5.0,
                step=0.1,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="current_stability",
                label="Current Attitude Stability",
                description="Damps roll/pitch oscillations induced by subsea currents.",
                formula="-(tilt^2 + 0.25*||omega||^2)",
                category="smoothness",
                default_weight=0.9,
                min_weight=0.0,
                max_weight=4.0,
                step=0.1,
                enabled_by_default=True,
                unit="rad",
            ),
            RewardComponentSpec(
                id="energy_efficiency",
                label="Thruster Energy Efficiency",
                description="Minimizes electrical thruster power draw across long dives.",
                formula="-P_elec / P_ref",
                category="energy",
                default_weight=0.3,
                min_weight=0.0,
                max_weight=2.0,
                step=0.05,
                enabled_by_default=True,
                unit="W",
            ),
        ],
    ),
    RewardProfileSpec(
        id="humanoid_urban_locomotion",
        name="Humanoid Urban Locomotion",
        category="humanoid",
        summary="Bipedal urban walking with upright balance, sidewalk awareness & smooth gait.",
        tagline="Bipedal urban walking with upright balance, sidewalk awareness & smooth gait.",
        recommended_task="obstacle_avoidance",
        recommended_worlds=["metropolis_av_district", "urban_corridor", "real_world_map"],
        formula_summary="+walk_progress +upright_balance +pedestrian_clearance -gait_jerk -energy",
        shaping_params={
            "target_speed_mps": 1.4,
            "clearance_m": 1.8,
            "max_tilt_deg": 18.0,
        },
        legacy_weights={
            "goal_progress_weight": 4.0,
            "goal_reached_bonus": 25.0,
            "obstacle_clearance_weight": 1.5,
            "stability_weight": 1.6,
            "energy_weight": 0.08,
            "jerk_weight": 0.25,
            "crash_penalty": -50.0,
            "preset_name": "humanoid_urban_locomotion",
        },
        components=[
            RewardComponentSpec(
                id="walk_progress",
                label="Walking Progress",
                description="Drives steady forward locomotion toward urban navigation goals.",
                formula="d_prev - d_curr",
                category="task",
                default_weight=4.0,
                min_weight=0.0,
                max_weight=10.0,
                step=0.2,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="upright_balance",
                label="Upright Torso Balance",
                description="Rewards vertical torso posture and penalizes tipping or excess angular rates.",
                formula="cos(tilt) - 0.5*(tilt^2 + 0.2*||omega||^2)",
                category="task",
                default_weight=2.0,
                min_weight=0.0,
                max_weight=6.0,
                step=0.1,
                enabled_by_default=True,
                unit="rad",
            ),
            RewardComponentSpec(
                id="pedestrian_clearance",
                label="Pedestrian & Sidewalk Clearance",
                description="Keeps safe obstacle margin and discourages stepping into vehicle lanes.",
                formula="min(d_lidar/d_safe, 1) - 0.35*1[on_road]",
                category="safety",
                default_weight=1.6,
                min_weight=0.0,
                max_weight=5.0,
                step=0.1,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="gait_smoothness",
                label="Smooth Gait Effort",
                description="Suppresses joint command jerk and torso wobble between strides.",
                formula="-(||du||^2 + 0.2*||omega||^2)",
                category="smoothness",
                default_weight=0.6,
                min_weight=0.0,
                max_weight=3.0,
                step=0.05,
                enabled_by_default=True,
            ),
            RewardComponentSpec(
                id="energy_efficiency",
                label="Actuator Energy Efficiency",
                description="Minimizes electrical actuator power across urban routes.",
                formula="-P_elec / P_ref",
                category="energy",
                default_weight=0.25,
                min_weight=0.0,
                max_weight=2.0,
                step=0.05,
                enabled_by_default=True,
                unit="W",
            ),
        ],
    ),
    RewardProfileSpec(
        id="av_urban_driving",
        name="AV Urban Driving",
        category="autonomous_vehicle",
        summary="Urban road navigation with lane adherence, crosswalk/curb safety & smooth steering.",
        tagline="Urban road navigation with lane adherence, crosswalk/curb safety & smooth steering.",
        recommended_task="obstacle_avoidance",
        recommended_worlds=["metropolis_av_district", "urban_corridor", "real_world_map"],
        formula_summary="+route_progress +lane_adherence +urban_clearance -speed_err -steering_jerk",
        shaping_params={
            "target_speed_mps": 8.5,
            "clearance_m": 2.2,
            "max_lane_offset_m": 1.75,
        },
        legacy_weights={
            "goal_progress_weight": 4.5,
            "goal_reached_bonus": 25.0,
            "obstacle_clearance_weight": 1.6,
            "stability_weight": 0.7,
            "energy_weight": 0.05,
            "jerk_weight": 0.2,
            "crash_penalty": -55.0,
            "preset_name": "av_urban_driving",
        },
        components=[
            RewardComponentSpec(
                id="route_progress",
                label="Urban Route Progress",
                description="Rewards forward progress along urban road waypoints.",
                formula="d_prev - d_curr",
                category="task",
                default_weight=4.5,
                min_weight=0.0,
                max_weight=10.0,
                step=0.2,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="lane_adherence",
                label="Lane Centerline Adherence",
                description="Keeps vehicle centered on drivable road corridors and off curbs.",
                formula="exp(-|lane_offset| / w_lane) * 1[on_road]",
                category="task",
                default_weight=1.8,
                min_weight=0.0,
                max_weight=5.0,
                step=0.1,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="urban_clearance",
                label="Obstacle & Sidewalk Clearance",
                description="Maintains LiDAR margin around traffic/buildings and avoids sidewalks.",
                formula="min(d_lidar/d_safe, 1) - 0.6*1[on_sidewalk]",
                category="safety",
                default_weight=2.0,
                min_weight=0.0,
                max_weight=6.0,
                step=0.1,
                enabled_by_default=True,
                unit="m",
            ),
            RewardComponentSpec(
                id="speed_compliance",
                label="Urban Speed Compliance",
                description="Tracks target city speed and penalizes unsafe speeding.",
                formula="-max(0, v - v_lim) - 0.25*|v - v_lim|",
                category="safety",
                default_weight=0.8,
                min_weight=0.0,
                max_weight=4.0,
                step=0.1,
                enabled_by_default=True,
                unit="m/s",
            ),
            RewardComponentSpec(
                id="steering_smoothness",
                label="Smooth Steering & Braking",
                description="Penalizes abrupt steering jerks and yaw oscillation.",
                formula="-(||du||^2 + 0.2*|a_cmd| + 0.1*||omega||^2)",
                category="smoothness",
                default_weight=0.5,
                min_weight=0.0,
                max_weight=3.0,
                step=0.05,
                enabled_by_default=True,
            ),
        ],
    ),
]

REWARD_PROFILES_BY_ID: Dict[str, RewardProfileSpec] = {p.id: p for p in _RAW_PROFILES}

# Mapping from legacy RLTaskType to default tailored TrainingCaseId
TASK_TO_DEFAULT_CASE_ID: Dict[str, TrainingCaseId] = {
    "flight_control": "hover_stabilize",
    "waypoint_nav": "waypoint_nav",
    "obstacle_avoidance": "obstacle_avoidance",
    "incident_recovery": "fault_wind_recovery",
}

# Only the 6 brand-new case IDs trigger tailored mode automatically via preset_name alone;
# `obstacle_avoidance` and `waypoint_nav` also exist as legacy preset_names so callers
# opting into tailored evaluation pass `case_id` / `profile_id` or use RewardEngine.
NEW_TAILORED_CASE_IDS = frozenset(
    {
        "hover_stabilize",
        "racing_slalom",
        "payload_delivery",
        "inspection_orbit",
        "fault_wind_recovery",
        "endurance_energy",
        "marine_bathymetry_nav",
        "humanoid_urban_locomotion",
        "av_urban_driving",
    }
)


def list_reward_profiles() -> List[RewardProfileSpec]:
    """Return deep copies of all 11 tailored reward profiles in canonical UI order."""
    return [p.model_copy(deep=True) for p in _RAW_PROFILES]


def get_reward_profile(case_id: str) -> Optional[RewardProfileSpec]:
    """Lookup a tailored reward profile by its TrainingCaseId."""
    if not case_id:
        return None
    spec = REWARD_PROFILES_BY_ID.get(str(case_id).strip().lower())
    return spec.model_copy(deep=True) if spec is not None else None


def resolve_profile_id(
    case_or_preset: Optional[str] = None,
    task: Optional[str] = None,
) -> Optional[TrainingCaseId]:
    """Resolve a TrainingCaseId from an explicit case_id, preset_name, or legacy task."""
    if case_or_preset:
        key = str(case_or_preset).strip().lower()
        if key in REWARD_PROFILES_BY_ID:
            return key  # type: ignore[return-value]
        if key in TASK_TO_DEFAULT_CASE_ID:
            return TASK_TO_DEFAULT_CASE_ID[key]
    if task:
        tkey = str(task).strip().lower()
        if tkey in REWARD_PROFILES_BY_ID:
            return tkey  # type: ignore[return-value]
        if tkey in TASK_TO_DEFAULT_CASE_ID:
            return TASK_TO_DEFAULT_CASE_ID[tkey]
    return None


def validate_profile_overrides(
    case_id: str,
    component_weights: Optional[Dict[str, float]] = None,
    component_enabled: Optional[Dict[str, bool]] = None,
    shaping_params: Optional[Dict[str, float]] = None,
    *,
    strict: bool = False,
) -> Tuple[RewardProfileSpec, Dict[str, float], Dict[str, bool], Dict[str, float], List[str]]:
    """Validate and merge user overrides against a tailored RewardProfileSpec.

    Returns:
        (profile, merged_weights, merged_enabled, merged_shaping, warnings)
    Raises:
        ValueError: if case_id is unknown, or if a numeric value is NaN/Inf,
                    or (when strict=True) if unknown keys or out-of-range values are supplied.
    """
    profile = get_reward_profile(case_id)
    if profile is None:
        valid = ", ".join(ALL_TRAINING_CASE_IDS)
        raise ValueError(f"Unknown training case_id '{case_id}'. Expected one of: {valid}")

    warnings: List[str] = []
    comp_map = profile.component_map()
    merged_weights = profile.default_weights_map()
    merged_enabled = profile.default_enabled_map()
    merged_shaping = dict(profile.shaping_params)

    if component_weights:
        for cid, raw_val in component_weights.items():
            if cid not in comp_map:
                msg = f"Unknown component '{cid}' for profile '{profile.id}' (ignored)."
                if strict:
                    raise ValueError(msg)
                warnings.append(msg)
                continue
            val = float(raw_val)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite weight for component '{cid}': {raw_val!r}")
            spec = comp_map[cid]
            if val < spec.min_weight or val > spec.max_weight:
                clamped = max(spec.min_weight, min(spec.max_weight, val))
                msg = (
                    f"Weight for '{cid}' ({val}) outside [{spec.min_weight}, {spec.max_weight}]; "
                    f"clamped to {clamped}."
                )
                if strict:
                    raise ValueError(msg)
                warnings.append(msg)
                val = clamped
            merged_weights[cid] = val

    if component_enabled:
        for cid, flag in component_enabled.items():
            if cid not in comp_map:
                msg = f"Unknown component toggle '{cid}' for profile '{profile.id}' (ignored)."
                if strict:
                    raise ValueError(msg)
                warnings.append(msg)
                continue
            merged_enabled[cid] = bool(flag)

    if shaping_params:
        for pname, raw_val in shaping_params.items():
            val = float(raw_val)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite shaping parameter '{pname}': {raw_val!r}")
            bounds = SHAPING_PARAM_BOUNDS.get(pname)
            if bounds is not None:
                lo, hi = bounds
                if val < lo or val > hi:
                    clamped = max(lo, min(hi, val))
                    msg = f"Shaping param '{pname}' ({val}) outside [{lo}, {hi}]; clamped to {clamped}."
                    if strict:
                        raise ValueError(msg)
                    warnings.append(msg)
                    val = clamped
            elif pname not in merged_shaping:
                warnings.append(f"Custom shaping param '{pname}' added to profile '{profile.id}'.")
            merged_shaping[pname] = val

    if not any(merged_enabled.values()):
        warnings.append(f"All reward components are disabled for profile '{profile.id}'.")

    return profile, merged_weights, merged_enabled, merged_shaping, warnings


def build_reward_config_for_case(
    case_id: str,
    *,
    custom_expression: str = "",
) -> RewardConfig:
    """Create a RewardConfig populated with a tailored profile's legacy weights & preset_name."""
    profile = get_reward_profile(case_id)
    if profile is None:
        raise ValueError(f"Unknown training case_id '{case_id}'")
    kwargs = dict(profile.legacy_weights)
    kwargs["preset_name"] = profile.id
    kwargs["case_id"] = profile.id
    kwargs["selected_cases"] = [profile.id]
    if custom_expression:
        kwargs["custom_expression"] = custom_expression
    return RewardConfig(**kwargs)


__all__ = [
    "ALL_TRAINING_CASE_IDS",
    "NEW_TAILORED_CASE_IDS",
    "REWARD_PROFILES_BY_ID",
    "RLTaskType",
    "RewardComponentCategory",
    "RewardComponentSpec",
    "RewardProfileOverride",
    "RewardProfileSpec",
    "SHAPING_PARAM_BOUNDS",
    "TASK_TO_DEFAULT_CASE_ID",
    "TrainingCaseId",
    "build_reward_config_for_case",
    "get_reward_profile",
    "list_reward_profiles",
    "resolve_profile_id",
    "validate_profile_overrides",
]
