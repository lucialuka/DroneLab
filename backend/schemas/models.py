"""Canonical Pydantic v2 schemas locked across DroneLab backend and frontend."""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.battery_thermal import (
    BatteryConfig,
    BatteryTelemetry,
    EarthThermalConditions,
    OnboardComputeThermalInput,
    ThermalConfig,
    ThermalTelemetry,
)


ActuatorType = Literal[
    "rotor", "thruster", "wheel", "steering", "control_surface", "joint"
]
RobotCategory = Literal[
    "quadrotor_x",
    "quadrotor_plus",
    "hexarotor",
    "octorotor",
    "coaxial",
    "fixed_wing",
    "vtol_tiltrotor",
    "ugv_rover",
    "quadruped",
    "humanoid",
    "auv_underwater",
    "usv_surface",
    "custom",
]
ControlMode = Literal[
    "direct_motor",
    "ctbr",
    "attitude",
    "rover_ackermann",
    "quadruped_vel",
    "auv_wrench",
]
IncidentType = Literal[
    "dropped_object",
    "bird_strike",
    "fish_school",
    "current_surge",
    "projectile_bullet",
    "wind_gust",
    "moving_obstacle",
    "motor_failure",
    "gps_jamming",
]
TriggerMode = Literal["time_s", "proximity_m", "random_interval", "manual"]
EnvSource = Literal["preset", "real_world_map", "imported_3d", "ai_generated"]
WeatherType = Literal["clear", "overcast", "fog", "rain", "night"]
PrecisionType = Literal["fp32", "fp16", "int8"]
RLAlgorithm = Literal["ppo", "sac", "td3", "bc_dagger"]
PolicyType = Literal[
    "edge_mlp",
    "edge_gru",
    "lidar_cnn",
    "hf_backbone_adapter",
    "decision_transformer",
    "tcn_decision",
]
ModelFamily = Literal["hf_llm", "neural_policy", "decision_model"]
ModelSelectionMode = Literal["auto", "explicit"]
ControlSource = Literal["ai_policy", "human_override", "idle"]
TrainingCaseId = Literal[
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
]


class ActuatorSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = "m1"
    name: str = "Motor 1"
    type: ActuatorType = "rotor"
    position: List[float] = Field(default_factory=lambda: [0.18, 0.18, 0.02])
    axis: List[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0])
    spin_direction: Literal[1, -1, 0] = -1
    reaction_torque_direction: Optional[Literal[1, -1, 0]] = None
    kv_rpm_per_v: float = 920.0
    winding_resistance_ohm: float = 0.12
    no_load_current_a: float = 0.5
    max_current_a: float = 25.0
    motor_time_constant_s: float = 0.03
    motor_tau_down_s: Optional[float] = None
    pwm_speed_exponent: Annotated[Optional[float], Field(gt=0, allow_inf_nan=False)] = None
    voltage_speed_exponent: Annotated[Optional[float], Field(gt=0, allow_inf_nan=False)] = None
    coaxial_efficiency: float = 1.0
    blade_flapping_coeff: float = 0.015
    rotor_inertia_kgm2: float = 1.5e-5
    prop_diameter_m: float = 0.254
    prop_pitch_m: float = 0.114
    blade_count: int = 2
    thrust_coeff_kt: float = 1.1e-5
    torque_coeff_kq: float = 2.2e-7
    max_rpm: float = 10000.0
    min_cmd: float = 0.0
    max_cmd: float = 1.0
    esc_protocol: str = "DShot600"

    @property
    def drag_torque_sign(self) -> int:
        """Direction of propeller drag torque on the body; fall back for older profiles."""
        return self.spin_direction if self.reaction_torque_direction is None else self.reaction_torque_direction


class BatterySpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    chemistry: str = "LiPo"
    cells_s: int = 4
    nominal_voltage_v: float = 14.8
    max_voltage_v: float = 16.8
    cutoff_voltage_v: float = 13.2
    capacity_mah: float = 5000.0
    c_rating: float = 50.0
    internal_resistance_ohm: float = 0.02
    avionics_power_w: float = 8.0
    compute_power_w: float = 10.0
    cells_p: Optional[int] = None
    soh_pct: Optional[float] = None
    initial_soc: Optional[float] = None
    peukert_exponent: Optional[float] = None
    low_soc_warning_pct: Optional[float] = None
    rtl_soc_pct: Optional[float] = None
    critical_soc_pct: Optional[float] = None
    battery_mass_kg: Optional[float] = None
    thermal_max_c: Optional[float] = None
    thermal_min_c: Optional[float] = None


CoolingProfile = Literal["passive", "propwash", "heatsink", "active_fan"]


class RobotThermalSettings(BaseModel):
    cooling_profile: Optional[CoolingProfile] = None
    motor_max_temp_c: Optional[float] = None
    motor_derate_start_c: Optional[float] = None
    battery_max_temp_c: Optional[float] = None
    battery_min_temp_c: Optional[float] = None
    compute_tdp_w: Optional[float] = None
    compute_throttle_temp_c: Optional[float] = None
    compute_shutdown_temp_c: Optional[float] = None
    thermal_throttling_enabled: Optional[bool] = None
    solar_heating_enabled: Optional[bool] = None


class SensorSuiteSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    imu_hz: int = 400
    imu_gyro_noise: float = 0.002
    imu_accel_noise: float = 0.02
    gps_noise_m: float = 0.5
    baro_noise_m: float = 0.2
    lidar_enabled: bool = True
    lidar_rays: int = 32
    lidar_fov_deg: float = 360.0
    lidar_max_range_m: float = 25.0
    camera_enabled: bool = True
    camera_fov_deg: float = 90.0
    camera_resolution: List[int] = Field(default_factory=lambda: [640, 480])
    optical_flow: bool = True


class EdgeHardwareTarget(BaseModel):
    model_config = ConfigDict(extra="ignore")

    device_name: str = "Jetson Orin Nano"
    tops: float = 40.0
    vram_mb: int = 8192
    target_hz: int = 50
    precision: PrecisionType = "fp16"
    deployment_platform: Literal["auto", "linux-arm64", "linux-x86_64", "simulation"] = "auto"
    tdp_w: Optional[float] = None
    cooling_profile: Optional[CoolingProfile] = None
    throttle_temp_c: Optional[float] = None


class DerivedMetrics(BaseModel):
    model_config = ConfigDict(extra="ignore")

    num_control_inputs: int = 4
    max_total_thrust_n: float = 40.0
    hover_twr: float = 2.0
    est_endurance_min: float = 20.0
    allocation_matrix: List[List[float]] = Field(default_factory=list)
    allocation_rank: int = 4


class RobotMeshSource(BaseModel):
    id: str
    url: str
    license: str
    has_baked_rotors: bool = False


_DragCoefficient = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class RobotSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = "holybro_x500_v2"
    name: str = "PX4 Holybro X500 V2"
    manufacturer: str = "Holybro / PX4"
    category: RobotCategory = "quadrotor_x"
    family_id: Optional[str] = None
    family_name: Optional[str] = None
    size_label: Optional[str] = None
    size_rank: int = 0
    in_warehouse: bool = False
    description: str = "Open-source PX4 research quadrotor platform."
    open_source_repo: Optional[str] = "https://github.com/PX4/PX4-Autopilot"
    mass_kg: float = 1.65
    payload_kg: float = 0.5
    dimensions_m: List[float] = Field(default_factory=lambda: [0.5, 0.5, 0.22])
    wheelbase_m: float = 0.5
    com_offset_m: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    inertia_matrix: List[List[float]] = Field(
        default_factory=lambda: [
            [0.029, 0.0, 0.0],
            [0.0, 0.029, 0.0],
            [0.0, 0.0, 0.055],
        ]
    )
    drag_coeffs: List[float] = Field(default_factory=lambda: [0.35, 0.35, 0.65])
    linear_drag_n_per_mps: Optional[tuple[_DragCoefficient, _DragCoefficient, _DragCoefficient]] = None
    angular_drag_nm_per_radps: Optional[tuple[_DragCoefficient, _DragCoefficient, _DragCoefficient]] = None
    rotor_flapping_moment_s: Optional[tuple[_DragCoefficient, _DragCoefficient]] = None
    frontal_areas_m2: List[float] = Field(default_factory=lambda: [0.06, 0.06, 0.14])
    restitution: float = 0.2
    ground_friction: float = 0.7
    buoyancy_volume_m3: float = 0.0025
    control_mode: ControlMode = "ctbr"
    actuators: List[ActuatorSpec] = Field(default_factory=list)
    battery: BatterySpec = Field(default_factory=BatterySpec)
    thermal: Optional[RobotThermalSettings] = None
    sensors: SensorSuiteSpec = Field(default_factory=SensorSuiteSpec)
    edge_target: EdgeHardwareTarget = Field(default_factory=EdgeHardwareTarget)
    model_asset_url: Optional[str] = None
    model_format: Optional[str] = None
    model_asset_source: Optional[RobotMeshSource] = None
    procedural_style: Optional[str] = "quad_x_carbon"
    structure_profile: Dict[str, Any] = Field(default_factory=dict)
    control_profile: Dict[str, Any] = Field(default_factory=dict)
    base_robot_id: Optional[str] = None
    component_overrides: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    derived_metrics: Optional[DerivedMetrics] = None


class IncidentSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = "inc_bird_1"
    name: str = "Bird Strike"
    type: IncidentType = "bird_strike"
    enabled: bool = True
    trigger_mode: TriggerMode = "manual"
    trigger_value: float = 5.0
    spawn_offset_m: List[float] = Field(default_factory=lambda: [12.0, 3.0, 2.0])
    velocity_mps: List[float] = Field(default_factory=lambda: [-10.0, -2.0, -0.5])
    mass_kg: float = 0.45
    radius_m: float = 0.35
    target_drone: bool = True
    randomize: bool = True
    motor_index: Optional[int] = None
    gust_mps: Optional[List[float]] = None
    duration_s: float = 4.0


class PhysicsParams(BaseModel):
    model_config = ConfigDict(extra="ignore")

    gravity_mps2: float = 9.80665
    air_density_kgm3: float = 1.225
    temperature_c: float = 15.0
    pressure_hpa: float = 1013.25
    humidity_pct: float = 45.0
    wind_mps: List[float] = Field(default_factory=lambda: [1.5, 0.5, 0.0])
    turbulence_intensity: float = 0.15
    ground_friction_static: float = 0.85
    ground_friction_dynamic: float = 0.65
    ground_material: str = "asphalt"
    wave_height_m: float = Field(0, ge=0, le=8, allow_inf_nan=False)
    wave_period_s: float = Field(6, ge=1, le=30, allow_inf_nan=False)
    wave_heading_deg: float = Field(0, ge=-360, le=360, allow_inf_nan=False)
    water_temperature_c: float = Field(12, ge=-3, le=45, allow_inf_nan=False)
    salinity_psu: float = Field(35, ge=0, le=45, allow_inf_nan=False)
    water_enabled: bool = False
    water_level_m: float = 0.0
    water_density_kgm3: float = 1025.0
    water_current_mps: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    water_visibility_m: Optional[float] = Field(None, ge=0.2, le=100, allow_inf_nan=False)
    acoustic_clutter: Optional[float] = Field(None, ge=0, le=1, allow_inf_nan=False)
    marine_snow: Optional[float] = Field(None, ge=0, le=1, allow_inf_nan=False)
    ground_effect_enabled: bool = True
    vortex_ring_enabled: bool = True
    physics_hz: int = 240
    sim2real_enabled: bool = False
    action_delay_ms: float = 0.0
    obs_delay_ms: float = 0.0
    use_noisy_obs: bool = False
    rotor_gyro_enabled: bool = True
    air_density_thrust_scaling: bool = True
    asymmetric_motor_lag: bool = True


class TerrainData(BaseModel):
    model_config = ConfigDict(extra="ignore")

    grid_size: int = 65
    size_m: float = 200.0
    min_height_m: float = 0.0
    max_height_m: float = 0.0
    heights: List[float] = Field(default_factory=list)


class GeoBBox(BaseModel):
    model_config = ConfigDict(extra="ignore")

    south: float
    west: float
    north: float
    east: float
    center_lat: float
    center_lon: float
    zoom: int = 15
    location_name: str = "Selected Region"


class BuildingSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = "b1"
    position: List[float] = Field(default_factory=lambda: [15.0, 10.0, 0.0])
    size: List[float] = Field(default_factory=lambda: [8.0, 8.0, 14.0])
    rotation_y: float = 0.0
    color: str = "#4a5568"
    kind: str = "building"


class TreeSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = "t1"
    position: List[float] = Field(default_factory=lambda: [-12.0, 8.0, 0.0])
    height_m: float = 9.0
    radius_m: float = 2.4
    trunk_radius_m: float = 0.35
    kind: str = "pine"


class WaterZoneSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = "w1"
    center: List[float] = Field(default_factory=lambda: [0.0, 0.0])
    size: List[float] = Field(default_factory=lambda: [60.0, 20.0])
    level_m: float = 0.0
    kind: str = "river"
    flow_mps: List[float] = Field(default_factory=lambda: [0.8, 0.0, 0.0])


MissionCoordinate = Annotated[float, Field(ge=-100_000, le=100_000, allow_inf_nan=False)]
MissionPoint = Annotated[List[MissionCoordinate], Field(min_length=3, max_length=3)]


class EnvironmentSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = "alpine_canyon"
    name: str = "Alpine Canyon & River"
    source: EnvSource = "preset"
    description: str = "High-altitude canyon with river basin, rocky cliffs, and valley wind shear."
    bounds_m: List[float] = Field(default_factory=lambda: [200.0, 200.0, 80.0])
    geo_bbox: Optional[GeoBBox] = None
    physics: PhysicsParams = Field(default_factory=PhysicsParams)
    terrain: TerrainData = Field(default_factory=TerrainData)
    buildings: List[BuildingSpec] = Field(default_factory=list)
    marine_obstacles: List[BuildingSpec] = Field(default_factory=list)
    trees: List[TreeSpec] = Field(default_factory=list)
    water_zones: List[WaterZoneSpec] = Field(default_factory=list)
    waypoints: List[MissionPoint] = Field(default_factory=list, max_length=128)
    spawn_position: MissionPoint = Field(default_factory=lambda: [0.0, 0.0, 2.5])
    spawn_user_defined: bool = False
    incidents: List[IncidentSpec] = Field(default_factory=list)
    world_asset_url: Optional[str] = None
    real_world_scene_id: Optional[str] = None
    weather: WeatherType = "clear"
    earth_thermal: Optional[EarthThermalConditions] = None
    source_metadata: Dict[str, Any] = Field(default_factory=dict)


class RewardConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    goal_progress_weight: float = 4.0
    goal_reached_bonus: float = 25.0
    obstacle_clearance_weight: float = 0.8
    stability_weight: float = 0.4
    energy_weight: float = 0.05
    jerk_weight: float = 0.1
    crash_penalty: float = -35.0
    out_of_bounds_penalty: float = -20.0
    incident_survival_bonus: float = 10.0
    human_bc_weight: float = 1.5
    custom_expression: str = ""
    preset_name: str = "balanced_flight"
    case_id: Optional[TrainingCaseId] = None
    selected_cases: List[TrainingCaseId] = Field(default_factory=list)
    case_weights: Dict[str, float] = Field(default_factory=dict)
    component_weights: Dict[str, float] = Field(default_factory=dict)
    component_enabled: Dict[str, bool] = Field(default_factory=dict)
    shaping_params: Dict[str, float] = Field(default_factory=dict)


class DomainRandomizationConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = False
    marine_enabled: bool = True
    seed: int = 42
    wind_range_mps: List[float] = Field(default_factory=lambda: [-4.0, 4.0])
    turbulence_range: List[float] = Field(default_factory=lambda: [0.05, 0.45])
    mass_scale_range: List[float] = Field(default_factory=lambda: [0.85, 1.15])
    battery_sag_scale_range: List[float] = Field(default_factory=lambda: [0.8, 1.4])
    initial_soc_range: List[float] = Field(default_factory=lambda: [0.65, 1.0])
    spawn_jitter_m: float = 1.5
    obstacle_jitter_m: float = 0.0
    extra_obstacles: int = 0
    com_offset_jitter_m: float = 0.0
    inertia_scale_range: List[float] = Field(default_factory=lambda: [1.0, 1.0])
    motor_kt_scale_range: List[float] = Field(default_factory=lambda: [1.0, 1.0])
    motor_tau_scale_range: List[float] = Field(default_factory=lambda: [1.0, 1.0])
    drag_scale_range: List[float] = Field(default_factory=lambda: [1.0, 1.0])
    action_delay_ms_range: List[float] = Field(default_factory=lambda: [0.0, 0.0])
    sensor_noise_scale_range: List[float] = Field(default_factory=lambda: [1.0, 1.0])
    friction_scale_range: List[float] = Field(default_factory=lambda: [1.0, 1.0])
    hide_wind_in_obs: bool = False


class RLConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    algorithm: RLAlgorithm = "ppo"
    policy_type: PolicyType = "edge_mlp"
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    batch_size: int = 64
    rollout_steps: int = 128
    hidden_dims: List[int] = Field(default_factory=lambda: [128, 128])
    max_episode_steps: int = 1500
    reset_on_timeout: bool = False
    num_episodes: int = 1000
    target_sim_hz: int = 30
    execution_target: Literal["local", "remote_ssh"] = "local"
    device: str = "auto"
    bc_coef: float = 1.5
    human_override_enabled: bool = True
    seed: int = 42
    reward: RewardConfig = Field(default_factory=RewardConfig)
    task: Literal["waypoint_nav", "obstacle_avoidance", "flight_control", "incident_recovery"] = "obstacle_avoidance"
    num_envs: int = 4
    headless: bool = False
    render_vision: bool = False
    domain_randomization: DomainRandomizationConfig = Field(default_factory=DomainRandomizationConfig)
    resume_checkpoint: Optional[str] = None
    use_control_prior: bool = True
    control_prior_residual_scale: float = 0.65
    model_selection_mode: ModelSelectionMode = "auto"
    selected_model_id: Optional[str] = None
    adaptive_control_enabled: bool = True
    control_config: Optional[Dict[str, float]] = None
    user_data_enabled: bool = True
    user_data_weight: float = 1.0
    user_data_batch_size: int = 32
    fresh_model_on_start: bool = True


class ModelHostConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    provider: str = "local"
    model_id: str = "edge_mlp"
    local_path: Optional[str] = None
    hf_repo_id: Optional[str] = None
    device: str = "auto"
    precision: PrecisionType = "fp32"
    checkpoint_name: Optional[str] = None


class SSHConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    host: str = ""
    port: int = 22
    username: str = ""
    password: Optional[str] = None
    key_path: Optional[str] = None
    private_key: Optional[str] = None
    remote_dir: str = "~/dronelab_runs"
    python_bin: str = "python3"
    gpu_ids: str = "0"


class ExportConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    format: Literal["jsonl", "csv", "parquet", "npz", "lerobot_zip"] = "jsonl"
    fields: Optional[List[str]] = None
    include_lidar: bool = True
    include_human_only: bool = False
    episode: Optional[int] = None
    custom_mapping_json: Optional[str] = None
    filename_prefix: str = "dronelab_dataset"


class SimStateSnapshot(BaseModel):
    model_config = ConfigDict(extra="ignore")

    t: float = 0.0
    position: List[float] = Field(default_factory=lambda: [0.0, 0.0, 2.5])
    velocity: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    acceleration: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    quaternion: List[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    angular_velocity: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    actuator_outputs: List[float] = Field(default_factory=list)
    motor_rpms: List[float] = Field(default_factory=list)
    battery_voltage_v: float = 16.2
    battery_soc: float = 1.0
    power_w: float = 18.0
    wind_mps: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    lidar_ranges: List[float] = Field(default_factory=list)
    min_lidar_m: float = 25.0
    dist_goal_m: float = 10.0
    goal_index: int = 0
    goal_position: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    task_completed: bool = False
    waypoints_completed: int = 0
    total_waypoints: int = 0
    mission_has_goal: bool = False
    mission_error: Optional[str] = None
    crashed: bool = False
    crash_reason: str = ""
    in_water: bool = False
    grounded: bool = False
    gps_jammed: bool = False
    failed_motors: List[int] = Field(default_factory=list)
    sensors: Dict[str, Any] = Field(default_factory=dict)
    contact_count: int = 0
    contact_impulse_n_s: float = 0.0
    min_incident_dist_m: float = 999.0
    jerk: float = 0.0
    domain_context: Dict[str, Any] = Field(default_factory=dict)


class SimFrame(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["sim_frame"] = "sim_frame"
    mode: Literal["training", "preview", "stopped", "paused"] = "preview"
    control_source: ControlSource = "idle"
    step: int = 0
    episode: int = 0
    episode_step: int = 0
    reward: float = 0.0
    reward_components: Dict[str, float] = Field(default_factory=dict)
    episode_reward: float = 0.0
    total_transitions: int = 0
    human_transitions: int = 0
    policy_loss: float = 0.0
    value_loss: float = 0.0
    bc_loss: float = 0.0
    user_data_loss: float = 0.0
    user_data_samples: int = 0
    active_user_datasets: int = 0
    sim2real_latency_ms: float = 0.0
    state: SimStateSnapshot = Field(default_factory=SimStateSnapshot)
    mission_plan: Optional[Dict[str, Any]] = None
    active_incidents: List[Dict[str, Any]] = Field(default_factory=list)
    events: List[Dict[str, Any]] = Field(default_factory=list)
    lidar_rays_world: List[List[float]] = Field(default_factory=list)
    trajectory: List[List[float]] = Field(default_factory=list)
    fps: float = 30.0
    battery: Optional[BatteryTelemetry] = None
    thermal: Optional[ThermalTelemetry] = None
    earth_thermal: Optional[EarthThermalConditions] = None


class CourseBuildRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    preset_id: Optional[str] = None
    course_type: Literal["slalom", "pillars", "corridor", "urban_canyon", "custom"] = "pillars"
    num_obstacles: int = 12
    area_size_m: float = 120.0
    min_height_m: float = 6.0
    max_height_m: float = 24.0
    seed: int = 42
    include_trees: bool = False
    add_waypoints: bool = False


class ParallelCollectRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    num_envs: int = 4
    steps_per_env: int = 250
    task: str = "obstacle_avoidance"
    domain_randomization: DomainRandomizationConfig = Field(default_factory=DomainRandomizationConfig)
    policy_path: Optional[str] = None
    seed: int = 42
    export_format: Optional[Literal["jsonl", "csv", "parquet", "npz", "lerobot_zip"]] = None
    clear_existing: bool = False


class HeadlessTrainRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    rl_config: Optional[RLConfig] = None
    total_steps: int = 8192
    eval_episodes: int = 5
    export_precision: PrecisionType = "fp32"


class PolicyEvalRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    artifact_path: Optional[str] = None
    num_episodes: int = 5
    seed: int = 100
    deterministic: bool = True


class LoadPolicyRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    artifact_path: str
    start_eval_preview: bool = True


class Local1BExperimentRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model_id: Optional[str] = None
    selection_mode: ModelSelectionMode = "auto"
    preset_id: str = "urban_corridor"
    max_steps: int = 120
    decision_stride: int = 10
    run_bc_distill: bool = True
    use_control_bridge: bool = True
    lora_adapter_path: Optional[str] = None
    seed: int = 42


class ModelSelectRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    selection_mode: ModelSelectionMode = "auto"
    model_id: Optional[str] = None
    model_family: Optional[ModelFamily] = None
    device: str = "auto"
    activate: bool = True


class ControlNudgeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    throttle: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    yaw: float = 0.0
    reset_to_context: bool = False


class MultiModelEvalRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model_ids: Optional[List[str]] = None
    include_hardware_default: bool = True
    preset_id: str = "urban_corridor"
    max_steps: int = 90
    decision_stride: int = 15
    seed: int = 42
    save_to_workspace: bool = True


class JobStatusResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    job_id: str
    kind: str
    status: Literal["queued", "running", "completed", "failed"]
    progress_pct: float
    message: str
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class UserDatasetConfigRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    active: Optional[bool] = None
    mix_weight: Optional[float] = None
    training_mode: Optional[Literal["bc_aux", "offline_rl_cql", "hybrid_bc_rl"]] = None
    obs_keys: Optional[List[str]] = None
    action_keys: Optional[List[str]] = None
    reward_key: Optional[str] = None
    next_obs_key: Optional[str] = None
    done_key: Optional[str] = None
    episode_key: Optional[str] = None


class SysIDFitRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    dataset_id: Optional[str] = None
    apply_to_robot: bool = False


class NewSimulationRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    archive_current: bool = True
    clear_dataset: bool = True
    reset_robot_pose: bool = True
    rl_config: Optional[RLConfig] = None
