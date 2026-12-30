export type ActuatorType =
  | 'rotor'
  | 'thruster'
  | 'wheel'
  | 'steering'
  | 'control_surface'
  | 'joint'

export type RobotCategory =
  | 'quadrotor_x'
  | 'quadrotor_plus'
  | 'hexarotor'
  | 'octorotor'
  | 'coaxial'
  | 'fixed_wing'
  | 'vtol_tiltrotor'
  | 'ugv_rover'
  | 'quadruped'
  | 'humanoid'
  | 'auv_underwater'
  | 'usv_surface'
  | 'custom'

export type ControlMode =
  | 'direct_motor'
  | 'ctbr'
  | 'attitude'
  | 'rover_ackermann'
  | 'quadruped_vel'
  | 'auv_wrench'

export type IncidentType =
  | 'dropped_object'
  | 'bird_strike'
  | 'fish_school'
  | 'current_surge'
  | 'projectile_bullet'
  | 'wind_gust'
  | 'moving_obstacle'
  | 'motor_failure'
  | 'gps_jamming'

export type TriggerMode = 'time_s' | 'proximity_m' | 'random_interval' | 'manual'
export type EnvSource = 'preset' | 'real_world_map' | 'imported_3d' | 'ai_generated'
export type WeatherType = 'clear' | 'overcast' | 'fog' | 'rain' | 'night'
export type PrecisionType = 'fp32' | 'fp16' | 'int8'
export type RLAlgorithm = 'ppo' | 'sac' | 'td3' | 'bc_dagger'
export type PolicyType =
  | 'edge_mlp'
  | 'edge_gru'
  | 'lidar_cnn'
  | 'hf_backbone_adapter'
  | 'decision_transformer'
  | 'tcn_decision'
export type ModelFamily = 'hf_llm' | 'neural_policy' | 'decision_model'
export type ModelSelectionMode = 'auto' | 'explicit'
export type RLTaskType = 'waypoint_nav' | 'obstacle_avoidance' | 'flight_control' | 'incident_recovery'
export type CourseType = 'slalom' | 'pillars' | 'corridor' | 'urban_canyon' | 'custom'
export type ControlSource = 'ai_policy' | 'human_override' | 'idle'
export type SimMode = 'training' | 'preview' | 'stopped' | 'paused'

export type StageId = 'device' | 'world' | 'train' | 'dataset'
export type ShaderMode = 'pbr' | 'wireframe' | 'contour' | 'thermal'
export type CameraMode = 'orbit' | 'chase' | 'fpv' | 'topdown' | 'freefly' | 'seafloor'
export type DatasetFormat = 'jsonl' | 'csv' | 'parquet' | 'npz' | 'lerobot_zip'

export interface ActuatorSpec {
  id: string
  name: string
  type: ActuatorType
  position: [number, number, number]
  axis: [number, number, number]
  spin_direction: 1 | -1 | 0
  reaction_torque_direction?: 1 | -1 | 0 | null
  kv_rpm_per_v: number
  winding_resistance_ohm: number
  no_load_current_a: number
  max_current_a: number
  motor_time_constant_s: number
  motor_tau_down_s?: number | null
  pwm_speed_exponent?: number | null
  voltage_speed_exponent?: number | null
  coaxial_efficiency?: number
  blade_flapping_coeff?: number
  rotor_inertia_kgm2: number
  prop_diameter_m: number
  prop_pitch_m: number
  blade_count: number
  thrust_coeff_kt: number
  torque_coeff_kq: number
  max_rpm: number
  min_cmd: number
  max_cmd: number
  esc_protocol: string
}

export type BatteryChemistry =
  | 'LiPo'
  | 'LiHV'
  | 'Li-ion NMC'
  | 'Li-ion NCA'
  | 'LiFePO4'
  | 'Solid-State'

export type BatteryFailsafeState =
  | 'nominal'
  | 'low_warning'
  | 'critical_rtl'
  | 'forced_land'
  | 'cutoff'

export type CoolingProfile = 'passive' | 'propwash' | 'heatsink' | 'active_fan'
export type EarthSeason = 'spring' | 'summer' | 'autumn' | 'winter'
export type ComputeExecutionTarget = 'local' | 'remote_ssh'

export type FitLevel = 'fit' | 'barely_fit' | 'not_fit'

export type ComponentOverrideMap = Record<string, Record<string, unknown>>

export interface RobotComponentParamSpec {
  key: string
  label: string
  value: number | boolean | string
  min?: number
  max?: number
  step?: number
  unit?: string
  kind: 'number' | 'boolean' | 'choice'
  choices?: { value: string; label: string }[]
}

export interface RobotComponentDescriptor {
  id: string
  label: string
  icon?: string
  summary: string
  supports_per_actuator?: boolean
  params: RobotComponentParamSpec[]
}

export interface TrainingReadinessCheck {
  id: string
  group: 'robot' | 'environment' | 'model' | 'parameters'
  label: string
  ok: boolean
  severity: 'error' | 'warning'
  message: string
  code?: string
  fixStage?: StageId
}

export interface TrainingReadinessReport {
  ready: boolean
  checks: TrainingReadinessCheck[]
  blocking_issues: TrainingReadinessCheck[]
  warnings: TrainingReadinessCheck[]
  fit_level: FitLevel
  summary: string
}

export type TrainingCaseId =
  | 'hover_stabilize'
  | 'racing_slalom'
  | 'waypoint_nav'
  | 'payload_delivery'
  | 'inspection_orbit'
  | 'obstacle_avoidance'
  | 'fault_wind_recovery'
  | 'endurance_energy'
  | 'marine_bathymetry_nav'
  | 'humanoid_urban_locomotion'
  | 'av_urban_driving'

export type RewardComponentCategory = 'task' | 'safety' | 'energy' | 'thermal' | 'smoothness'

export interface BatterySpec {
  chemistry: BatteryChemistry | string
  cells_s: number
  cells_p?: number
  nominal_voltage_v: number
  max_voltage_v: number
  cutoff_voltage_v: number
  capacity_mah: number
  c_rating: number
  internal_resistance_ohm: number
  avionics_power_w: number
  compute_power_w: number
  soh_pct?: number
  initial_soc?: number
  peukert_exponent?: number
  low_soc_warning_pct?: number
  rtl_soc_pct?: number
  critical_soc_pct?: number
  battery_mass_kg?: number
  thermal_max_c?: number
  thermal_min_c?: number
}

export interface BatteryTelemetry {
  soc_pct: number
  terminal_voltage_v: number
  ocv_v?: number
  voltage_sag_v?: number
  current_a: number
  power_w: number
  remaining_wh?: number
  temp_c?: number
  internal_resistance_ohm?: number
  c_rate?: number
  soh?: number
  failsafe_state: BatteryFailsafeState | string
  est_remaining_time_s?: number
}

export interface ThermalConfig {
  cooling_profile: CoolingProfile
  motor_max_temp_c: number
  motor_derate_start_c: number
  battery_max_temp_c: number
  battery_min_temp_c: number
  compute_tdp_w: number
  compute_throttle_temp_c: number
  compute_shutdown_temp_c: number
  thermal_throttling_enabled: boolean
  solar_heating_enabled: boolean
}

export interface ThermalTelemetry {
  motor_temp_c: number
  esc_temp_c?: number
  battery_temp_c: number
  compute_junction_temp_c: number
  ambient_temp_c?: number
  compute_throttle_factor: number
  motor_derating_factor?: number
  battery_cold_derating_factor?: number
  compute_power_w?: number
  overheating?: boolean
  warnings?: string[]
}

export interface EarthThermalConditions {
  lat: number
  lon: number
  elevation_m: number
  location_name: string
  biome?: string
  source?: string
  ambient_temp_c: number
  humidity_pct: number
  pressure_hpa: number
  air_density_kgm3: number
  solar_irradiance_wm2: number
  albedo: number
  wind_speed_mps: number
  wind_mps?: [number, number, number]
  wind_direction_deg?: number
  cloud_cover_pct?: number
  time_of_day_hours: number
  local_solar_hour?: number
  season: EarthSeason
}

export interface SensorSuiteSpec {
  imu_hz: number
  imu_gyro_noise: number
  imu_accel_noise: number
  gps_noise_m: number
  baro_noise_m: number
  lidar_enabled: boolean
  lidar_rays: number
  lidar_fov_deg: number
  lidar_max_range_m: number
  camera_enabled: boolean
  camera_fov_deg: number
  camera_resolution: [number, number]
  optical_flow: boolean
}

export interface EdgeHardwareTarget {
  device_name: string
  tops: number
  vram_mb: number
  target_hz: number
  precision: PrecisionType
  deployment_platform?: 'auto' | 'linux-arm64' | 'linux-x86_64' | 'simulation'
  tdp_w?: number
  cooling_profile?: CoolingProfile
  throttle_temp_c?: number
}

export interface DerivedMetrics {
  num_control_inputs: number
  max_total_thrust_n: number
  hover_twr: number
  est_endurance_min: number
  allocation_matrix: number[][]
  allocation_rank: number
}

export interface RobotStructureProfile {
  frame_material?: string
  arm_count?: number
  rotor_count?: number
  prop_guard?: boolean
  coaxial_stack?: boolean
  foldable?: boolean
  wind_rating_mps?: number
  [key: string]: unknown
}

export interface RobotControlProfile {
  flight_stack?: string
  rate_kp?: number[]
  rate_ki?: number[]
  rate_kd?: number[]
  max_rate_rads?: number
  max_tilt_rad?: number
  d_lpf_hz?: number
  airmode_desat?: boolean
  motor_tau_down_ratio?: number
  [key: string]: unknown
}

export interface RobotFamily {
  family_id: string
  family_name: string
  manufacturer: string
  category: RobotCategory
  variant_count: number
  variants: RobotSpec[]
}

export interface RobotSpec {
  id: string
  name: string
  manufacturer: string
  category: RobotCategory
  family_id?: string | null
  family_name?: string | null
  size_label?: string | null
  size_rank?: number
  in_warehouse?: boolean
  description: string
  open_source_repo?: string | null
  mass_kg: number
  payload_kg: number
  dimensions_m: [number, number, number]
  wheelbase_m: number
  com_offset_m: [number, number, number]
  inertia_matrix: [
    [number, number, number],
    [number, number, number],
    [number, number, number],
  ]
  drag_coeffs: [number, number, number]
  linear_drag_n_per_mps?: [number, number, number] | null
  angular_drag_nm_per_radps?: [number, number, number] | null
  rotor_flapping_moment_s?: [number, number] | null
  frontal_areas_m2: [number, number, number]
  restitution: number
  ground_friction: number
  buoyancy_volume_m3: number
  control_mode: ControlMode
  actuators: ActuatorSpec[]
  battery: BatterySpec
  sensors: SensorSuiteSpec
  edge_target: EdgeHardwareTarget
  thermal?: ThermalConfig | null
  model_asset_url?: string | null
  model_format?: string | null
  model_asset_source?: { id: string; url: string; license: string; has_baked_rotors: boolean } | null
  procedural_style?: string | null
  base_robot_id?: string | null
  component_overrides?: ComponentOverrideMap
  structure_profile?: RobotStructureProfile
  control_profile?: RobotControlProfile
  derived_metrics?: DerivedMetrics | null
}

export interface IncidentSpec {
  id: string
  name: string
  type: IncidentType
  enabled: boolean
  trigger_mode: TriggerMode
  trigger_value: number
  spawn_offset_m: [number, number, number]
  velocity_mps: [number, number, number]
  mass_kg: number
  radius_m: number
  target_drone: boolean
  randomize: boolean
  motor_index?: number | null
  gust_mps?: [number, number, number] | null
  duration_s: number
}

export interface PhysicsParams {
  gravity_mps2: number
  air_density_kgm3: number
  temperature_c: number
  pressure_hpa: number
  humidity_pct: number
  wind_mps: [number, number, number]
  turbulence_intensity: number
  ground_friction_static: number
  ground_friction_dynamic: number
  ground_material: string
  wave_height_m?: number
  wave_period_s?: number
  wave_heading_deg?: number
  water_temperature_c?: number
  salinity_psu?: number
  water_enabled: boolean
  water_level_m: number
  water_density_kgm3: number
  water_current_mps: [number, number, number]
  water_visibility_m?: number | null
  acoustic_clutter?: number | null
  marine_snow?: number | null
  ground_effect_enabled: boolean
  vortex_ring_enabled: boolean
  physics_hz: number
  sim2real_enabled?: boolean
  action_delay_ms?: number
  obs_delay_ms?: number
  use_noisy_obs?: boolean
  rotor_gyro_enabled?: boolean
  air_density_thrust_scaling?: boolean
  asymmetric_motor_lag?: boolean
  solar_irradiance_wm2?: number
  albedo?: number
  elevation_m?: number
}

export interface TerrainData {
  grid_size: number
  size_m: number
  min_height_m: number
  max_height_m: number
  heights: number[]
}

export interface GeoBBox {
  south: number
  west: number
  north: number
  east: number
  center_lat: number
  center_lon: number
  zoom: number
  location_name: string
}

export interface BuildingSpec {
  id: string
  position: [number, number, number]
  size: [number, number, number]
  rotation_y: number
  color: string
  kind: string
}

export interface TreeSpec {
  id: string
  position: [number, number, number]
  height_m: number
  radius_m: number
  trunk_radius_m: number
  kind: string
}

export interface WaterZoneSpec {
  id: string
  center: [number, number]
  size: [number, number]
  level_m: number
  kind: string
  flow_mps: [number, number, number]
}

export type MissionPoint = [number, number, number]

export interface MissionPlan {
  spawn_position: MissionPoint
  waypoints: MissionPoint[]
  path: MissionPoint[]
  error: string | null
}

export interface EnvironmentSpec {
  id: string
  name: string
  source: EnvSource
  description: string
  bounds_m: [number, number, number]
  geo_bbox?: GeoBBox | null
  physics: PhysicsParams
  terrain: TerrainData
  buildings: BuildingSpec[]
  marine_obstacles?: BuildingSpec[]
  trees: TreeSpec[]
  water_zones: WaterZoneSpec[]
  waypoints: [number, number, number][]
  spawn_position: [number, number, number]
  spawn_user_defined?: boolean
  resolved_mission?: MissionPlan
  incidents: IncidentSpec[]
  world_asset_url?: string | null
  real_world_scene_id?: string | null
  weather: WeatherType
  earth_thermal?: EarthThermalConditions | null
  source_metadata?: Record<string, unknown>
}

export interface RewardComponentSpec {
  id: string
  label: string
  description: string
  formula: string
  category: RewardComponentCategory
  default_weight: number
  min_weight: number
  max_weight: number
  step?: number
  enabled_by_default: boolean
  unit?: string
}

export interface RewardProfileSpec {
  id: TrainingCaseId
  name: string
  category?: string
  tagline: string
  recommended_task: RLTaskType
  recommended_worlds?: string[]
  components: RewardComponentSpec[]
  shaping_params: Record<string, number>
  formula_summary: string
  legacy_weights?: Partial<RewardConfig>
}

export interface RewardPreviewResponse {
  case_id: string
  total_reward: number
  components: Record<string, number>
  objective_totals?: Record<string, number>
  formula_summary?: string
  warnings?: string[]
}

export interface RewardConfig {
  goal_progress_weight: number
  goal_reached_bonus: number
  obstacle_clearance_weight: number
  stability_weight: number
  energy_weight: number
  jerk_weight: number
  crash_penalty: number
  out_of_bounds_penalty: number
  incident_survival_bonus: number
  human_bc_weight: number
  custom_expression: string
  preset_name: string
  case_id?: TrainingCaseId
  selected_cases?: TrainingCaseId[]
  case_weights?: Record<string, number>
  component_weights?: Record<string, number>
  component_enabled?: Record<string, boolean>
  shaping_params?: Record<string, number>
}

export interface DomainRandomizationConfig {
  enabled: boolean
  marine_enabled?: boolean
  seed: number
  wind_range_mps: [number, number]
  turbulence_range: [number, number]
  mass_scale_range: [number, number]
  battery_sag_scale_range: [number, number]
  initial_soc_range: [number, number]
  spawn_jitter_m: number
  obstacle_jitter_m: number
  extra_obstacles: number
  com_offset_jitter_m?: number
  inertia_scale_range?: [number, number]
  motor_kt_scale_range?: [number, number]
  motor_tau_scale_range?: [number, number]
  drag_scale_range?: [number, number]
  action_delay_ms_range?: [number, number]
  sensor_noise_scale_range?: [number, number]
  friction_scale_range?: [number, number]
  hide_wind_in_obs?: boolean
}

export interface RLConfig {
  algorithm: RLAlgorithm
  policy_type: PolicyType
  learning_rate: number
  gamma: number
  gae_lambda: number
  clip_ratio: number
  entropy_coef: number
  value_coef: number
  batch_size: number
  rollout_steps: number
  hidden_dims: number[]
  max_episode_steps: number
  reset_on_timeout?: boolean
  num_episodes: number
  target_sim_hz: number
  device: string
  bc_coef: number
  human_override_enabled: boolean
  seed: number
  reward: RewardConfig
  task?: RLTaskType
  num_envs?: number
  headless?: boolean
  render_vision?: boolean
  domain_randomization?: DomainRandomizationConfig
  resume_checkpoint?: string | null
  use_control_prior?: boolean
  control_prior_residual_scale?: number
  model_selection_mode?: ModelSelectionMode
  selected_model_id?: string | null
  adaptive_control_enabled?: boolean
  control_config?: Record<string, number> | null
  user_data_enabled?: boolean
  user_data_weight?: number
  user_data_batch_size?: number
  fresh_model_on_start?: boolean
  execution_target?: ComputeExecutionTarget
  enforce_onboard_budget?: boolean
}

export interface HardwareRealismIssue {
  code: string
  severity: 'error' | 'warning'
  metric: string
  message: string
  required?: number | string
  available?: number | string
}

export interface ComputeBudgetSummary {
  device_name: string
  max_tops: number
  effective_tops: number
  vram_mb: number
  required_vram_mb: number
  required_tops: number
  tdp_w: number
  inference_latency_ms: number
  control_period_ms: number
  max_control_hz: number
  target_hz: number
  thermal_throttle_factor: number
  num_parallel_envs: number
  per_task_capped: boolean
  execution_target: ComputeExecutionTarget
}

export interface HardwareRealismValidation {
  valid: boolean
  rejected: boolean
  status: 'compatible' | 'warning' | 'rejected'
  fit_level?: FitLevel
  fit_label?: string
  fit_ratios?: Record<string, number>
  warnings?: string[]
  reason: string
  bottleneck?: string | null
  issues: HardwareRealismIssue[]
  recommended_model_ids: string[]
  budget: ComputeBudgetSummary
  deployment_target?: {
    board: string
    platform: string
    runtime: string | null
    flight_stack: string
    policy_rate_hz: number
    blocking_issue: string | null
  }
}

export interface SSHRemoteStatus {
  connected: boolean
  running: boolean
  pure_remote: boolean
  zero_local_compute: boolean
  host?: string
  remote_gpu?: string
  remote_step?: number
  remote_episode?: number
  streamed_frames?: number
  imported_transitions?: number
  last_sync_at?: number
  message?: string
  error?: string | null
}

export interface ModelHostConfig {
  provider: string
  model_id: string
  local_path?: string | null
  hf_repo_id?: string | null
  device: string
  precision: PrecisionType
  checkpoint_name?: string | null
}

export interface SSHConfig {
  host: string
  port: number
  username: string
  password?: string | null
  key_path?: string | null
  private_key?: string | null
  remote_dir: string
  python_bin: string
  gpu_ids: string
  auth_type?: 'key' | 'password'
}

export interface ExportConfig {
  format: DatasetFormat
  fields?: string[] | null
  include_lidar: boolean
  include_human_only: boolean
  episode?: number | null
  custom_mapping_json?: string | null
  filename_prefix: string
}

export interface ActiveIncidentRuntime {
  id?: string
  type: IncidentType | string
  position?: [number, number, number]
  velocity?: [number, number, number]
  radius_m?: number
  age_s?: number
  duration_s?: number
  motor_index?: number | null
  [key: string]: unknown
}

export interface SimSensorData {
  accel_mps2?: [number, number, number]
  gyro_rads?: [number, number, number]
  baro_alt_m?: number | null
  gps_pos_m?: [number, number, number] | []
  gps_valid?: boolean
  optical_flow_mps?: [number, number]
  min_lidar_m?: number
  pressure_depth_m?: number | null
  pressure_kpa?: number | null
  sounder_depth_m?: number | null
  dvl_bottom_lock?: boolean
  dvl_altitude_m?: number | null
  radar_ranges_m?: number[]
  speed_over_ground_mps?: number[]
  sonar_ranges_m?: number[]
  [key: string]: unknown
}

export interface SimStateSnapshot {
  t: number
  position: [number, number, number]
  velocity: [number, number, number]
  acceleration?: [number, number, number]
  quaternion: [number, number, number, number]
  angular_velocity: [number, number, number]
  actuator_outputs: number[]
  motor_rpms: number[]
  battery_voltage_v: number
  battery_soc: number
  power_w: number
  wind_mps: [number, number, number]
  lidar_ranges: number[]
  min_lidar_m: number
  dist_goal_m: number
  goal_index: number
  goal_position: [number, number, number]
  task_completed?: boolean
  waypoints_completed?: number
  total_waypoints?: number
  crashed: boolean
  crash_reason: string
  in_water: boolean
  grounded: boolean
  gps_jammed: boolean
  failed_motors: number[]
  sensors?: SimSensorData
  contact_count?: number
  contact_impulse_n_s?: number
  min_incident_dist_m?: number
  jerk?: number
  events?: Record<string, unknown>[]
  battery?: BatteryTelemetry
  thermal?: ThermalTelemetry
  compute_budget?: ComputeBudgetSummary
  reward_components?: Record<string, number>
  domain_context?: Record<string, unknown>
}

export interface SimFrame {
  type: 'sim_frame'
  mode: SimMode
  control_source: ControlSource
  step: number
  episode: number
  episode_step: number
  reward: number
  reward_components?: Record<string, number>
  episode_reward: number
  total_transitions: number
  human_transitions: number
  policy_loss: number
  value_loss: number
  bc_loss: number
  user_data_loss?: number
  user_data_samples?: number
  active_user_datasets?: number
  sim2real_latency_ms?: number
  battery?: BatteryTelemetry | null
  thermal?: ThermalTelemetry | null
  state: SimStateSnapshot
  mission_plan?: MissionPlan | null
  active_incidents: ActiveIncidentRuntime[]
  events: Record<string, unknown>[]
  lidar_rays_world: number[][]
  trajectory: number[][]
  fps: number
}

export interface MetricsPoint {
  step: number
  episode: number
  reward: number
  episodeReward: number
  policyLoss: number
  valueLoss: number
  bcLoss: number
  fps: number
}

export interface ManualControlState {
  active: boolean
  sticky: boolean
  throttle: number
  pitch: number
  roll: number
  yaw: number
  hoverHold: boolean
  pressedKeys: string[]
}

export interface DebugGizmos {
  com: boolean
  inertia: boolean
  thrust: boolean
  velocity: boolean
  lidar: boolean
  trail: boolean
  caliper: boolean
}

export interface AIProviderInfo {
  configured: boolean
  masked?: string | null
  model?: string | null
  base_url?: string | null
  source?: string | null
}

export interface AIStatus {
  mode: 'lucagate' | 'byok' | 'triad'
  active_provider: string
  active_model?: string | null
  triad: Record<string, { configured: boolean; model: string; provider: string; label?: string; fallback?: boolean; status?: string }>
  providers: Record<string, AIProviderInfo>
  fallback_available?: boolean
  public_mode?: boolean
}

export interface AIProgressEvent {
  active: boolean
  stage: string
  model: string
  status: string
  progress_pct: number
  thought: string
  patch_type?: string | null
  patch?: Record<string, unknown> | null
  fallback_mode?: boolean
  done?: boolean
  task?: string | null
}

export interface TrainingMetricsSnapshot {
  mode?: string
  step?: number
  episode?: number
  episode_step?: number
  episode_return?: number
  reward?: number
  policy_loss?: number
  value_loss?: number
  bc_loss?: number
  user_data_loss?: number
  user_data_samples?: number
  active_user_datasets?: number
  sim2real_latency_ms?: number
  fps?: number
  completion_pct?: number
  task_completed?: boolean
  success?: boolean
  tracking_error_m?: number
  waypoints_completed?: number
  total_waypoints?: number
  control_effort?: number
  power_w?: number
  min_lidar_m?: number
  violation?: boolean
  crashed?: boolean
}

export interface CheckpointStatus {
  available: boolean
  filename?: string | null
  step?: number
  episode?: number
  policy_ready?: boolean
}

export interface DatasetSummary {
  total_transitions: number
  human_transitions: number
  ai_transitions: number
  episodes: number
  avg_reward?: number
  avg_episode_reward?: number
  crash_count?: number
  success_count?: number
  success_rate?: number
  avg_completion_pct?: number
  avg_tracking_error_m?: number
  avg_control_effort?: number
  violation_count?: number
  current_episode?: EpisodeRow | null
  training?: TrainingMetricsSnapshot
  checkpoint?: CheckpointStatus
  dataset_path?: string
  size_bytes?: number
  available_fields?: string[]
  integrity_ok?: boolean
  env_ids?: number[]
  user_data_rows?: number
  active_user_datasets?: number
  user_data_loss?: number
  [key: string]: unknown
}

export interface EpisodeRow {
  episode: number
  env_id?: number
  steps: number
  total_reward: number
  mean_reward?: number
  crashed?: boolean
  crash_reason?: string
  human_steps?: number
  min_lidar_m?: number
  duration_s?: number
  completion_pct?: number
  success?: boolean
  task_completed?: boolean
  mean_tracking_error_m?: number
  min_dist_goal_m?: number
  mean_control_effort?: number
  mean_power_w?: number
  violation_count?: number
  waypoints_completed?: number
  total_waypoints?: number
  [key: string]: unknown
}

export interface TransitionRow {
  index?: number
  env_id?: number
  step?: number
  episode?: number
  episode_step?: number
  sim_time_s?: number
  dt_s?: number
  schema_version?: string
  control_source?: ControlSource | string
  reward?: number
  action?: number[]
  obs?: number[]
  position?: [number, number, number]
  velocity?: [number, number, number]
  crashed?: boolean
  in_water?: boolean
  min_lidar_m?: number
  dist_goal_m?: number
  power_w?: number
  contacts?: unknown
  [key: string]: unknown
}

export interface CourseBuildRequest {
  preset_id?: string | null
  course_type: CourseType
  num_obstacles: number
  area_size_m: number
  min_height_m: number
  max_height_m: number
  seed: number
  include_trees: boolean
  add_waypoints: boolean
}

export interface ParallelCollectRequest {
  num_envs: number
  steps_per_env: number
  task: string
  domain_randomization: DomainRandomizationConfig
  policy_path?: string | null
  seed: number
  export_format?: DatasetFormat | null
  clear_existing: boolean
}

export interface HeadlessTrainRequest {
  rl_config?: RLConfig | null
  total_steps: number
  eval_episodes: number
  export_precision: PrecisionType
}

export interface PolicyEvalRequest {
  artifact_path?: string | null
  num_episodes: number
  seed: number
  deterministic: boolean
}

export interface PolicyEvalMetrics {
  mean_return: number
  success_rate: number
  collision_rate: number
  mean_min_lidar_m: number
  mean_steps: number
  [key: string]: unknown
}

export interface PolicyEvalEpisode {
  episode?: number
  return?: number
  total_reward?: number
  steps?: number
  success?: boolean
  crashed?: boolean
  min_lidar_m?: number
  [key: string]: unknown
}

export interface PolicyEvalResponse extends PolicyEvalMetrics {
  ok: boolean
  artifact_path?: string | null
  num_episodes: number
  episodes: PolicyEvalEpisode[]
}

export interface LoadPolicyRequest {
  artifact_path: string
  start_eval_preview: boolean
}

export interface LoadPolicyResponse {
  ok: boolean
  artifact_path: string
  policy_type: string
  obs_dim: number
  action_dim: number
  mode: string
  eval_policy_active: boolean
}

export interface Local1BExperimentRequest {
  model_id?: string | null
  selection_mode?: ModelSelectionMode
  preset_id: string
  max_steps: number
  decision_stride: number
  run_bc_distill: boolean
  use_control_bridge?: boolean
  lora_adapter_path?: string | null
  seed: number
}

export interface Local1BExperimentReport {
  model_id: string
  param_count: number
  dtype: string
  device: string
  load_time_s?: number
  rss_before_mb?: number
  rss_after_load_mb?: number
  rss_peak_mb: number
  mps_allocated_mb: number
  mean_latency_ms: number
  p50_latency_ms?: number
  p95_latency_ms?: number
  mean_tokens_per_sec?: number
  valid_json_rate: number
  structured_json_rate?: number
  use_control_bridge?: boolean
  lora_adapter_path?: string | null
  min_agl_m?: number
  mean_agl_m?: number
  goal_progress_m?: number
  sim_steps: number
  total_reward: number
  min_clearance_m: number
  collisions: number
  waypoints_reached: number
  bc_distill_loss?: number | null
  hardware_constraints?: string[] | string | Record<string, unknown>
  report_path?: string
  [key: string]: unknown
}

export interface JobStatusResponse {
  job_id: string
  kind: string
  status: 'queued' | 'running' | 'completed' | 'failed'
  progress_pct: number
  message: string
  result?: Record<string, unknown> | null
  error?: string | null
}

export interface DatasetIntegrityReport {
  valid: boolean
  total_transitions: number
  episodes: number
  env_ids: number[]
  errors: string[]
  warnings: string[]
}

export interface EvalPolicyState {
  active: boolean
  artifact_path: string | null
  policy_type?: string | null
  obs_dim?: number
  action_dim?: number
}

export interface LocalModelItem {
  name: string
  path: string
  size_bytes?: number
  format?: string
  source_folder?: string
  modified_at?: string | number
  [key: string]: unknown
}

export interface HFModelItem {
  id: string
  repo_id?: string
  downloads?: number
  likes?: number
  pipeline_tag?: string
  tags?: string[]
  author?: string
  last_modified?: string
}

export interface HFDownloadJob {
  job_id: string
  repo_id: string
  status: string
  progress_pct?: number
  message?: string
  local_path?: string
  error?: string
}

export interface ManualExtractionResult {
  extracted?: Record<string, unknown>
  citations?: Record<string, string>
  applied_fields?: string[]
  summary?: string
  robot?: RobotSpec
  raw_text_preview?: string
}

export interface HealthResponse {
  status: string
  dronelab_home?: string
  models_dir?: string
  datasets_dir?: string
  device?: string
  mps_available?: boolean
  cuda_available?: boolean
  torch_version?: string
  active_robot_id?: string
  active_env_id?: string
  [key: string]: unknown
}

export interface HardwareCapabilities {
  platform: string
  machine: string
  cpu_brand: string
  cpu_cores: number
  total_ram_gb: number
  available_ram_gb: number
  cuda_available: boolean
  cuda_vram_gb: number
  mps_available: boolean
  npu_available: boolean
  npu_backend: string | null
  gpu_backend: 'cuda' | 'mps' | 'none' | string
  accelerator_tier: string
  effective_device: 'cuda' | 'mps' | 'npu' | 'cpu' | string
  public_mode: boolean
  deployment_target?: string | null
}

export interface ModelCatalogEntry {
  model_id: string
  display_name: string
  family: ModelFamily
  architecture: string
  param_count: number
  size_label?: string
  memory_mb?: number
  flops_per_step?: number
  min_tops_required?: number
  est_latency_ms?: number
  within_2b_cap: boolean
  min_ram_gb: number
  preferred_devices: string[]
  requires_hf_download: boolean
  local_available?: boolean
  description: string
  one_line_summary?: string
  fit_level?: FitLevel
  fit_label?: string
  fit_ratios?: Record<string, number>
  warnings?: string[]
}

export interface ModelSelectionDecision {
  selection_mode: ModelSelectionMode
  model_id: string
  family: ModelFamily
  architecture: string
  device: string
  dtype: string
  reason: string
  within_2b_cap: boolean
  hardware: HardwareCapabilities
}

export interface ModelsCatalogResponse {
  models: ModelCatalogEntry[]
  hardware: HardwareCapabilities
  default_selection: ModelSelectionDecision
  current_selection: ModelSelectionDecision
  max_param_cap: number
}

export interface ModelSelectRequest {
  selection_mode: ModelSelectionMode
  model_id?: string | null
  model_family?: ModelFamily | null
  device?: string
  activate?: boolean
}

export interface ModelSelectResponse {
  ok: boolean
  selection_mode: ModelSelectionMode
  decision: ModelSelectionDecision
  hardware: HardwareCapabilities
  rl_status?: Record<string, unknown>
}

export interface ControlAdaptationStats {
  context_key: string
  rl_update_count: number
  override_nudge_count: number
  last_adaptation_source: string
  last_nudge_delta: Record<string, number>
}

export interface ControlStatusResponse {
  control_prior_active: boolean
  use_control_prior: boolean
  control_mode: string
  lora_adapter_dir: string | null
  lora_adapter_ready: boolean
  eval_report_exists: boolean
  eval_report_path: string | null
  adaptive_control_enabled: boolean
  base_control_config: Record<string, number>
  adapted_control_config: Record<string, number>
  control_bounds: Record<string, [number, number]>
  adaptation_stats: ControlAdaptationStats
}

export interface ControlNudgeRequest {
  throttle?: number
  pitch?: number
  roll?: number
  yaw?: number
  reset_to_context?: boolean
}

export interface ControlNudgeResponse extends ControlStatusResponse {
  ok: boolean
  delta: Record<string, number>
}

export interface MultiModelEvalRequest {
  model_ids?: string[] | null
  include_hardware_default?: boolean
  preset_id?: string
  max_steps?: number
  decision_stride?: number
  seed?: number
  save_to_workspace?: boolean
}

export interface MultiModelEvalEntry {
  model_id: string
  family: ModelFamily | string
  architecture: string
  param_count: number
  within_2b_cap: boolean
  device: string
  dtype: string
  mean_latency_ms: number
  p95_latency_ms: number
  total_reward: number
  collisions: number
  crash_rate: number
  success_rate: number
  min_clearance_m: number
  min_agl_m: number
  goal_progress_m: number
  final_dist_goal_m: number
  error?: string | null
}

export interface MultiModelEvalReport {
  preset_id: string
  task?: string
  seed: number
  max_steps: number
  decision_stride?: number
  max_param_cap?: number
  num_models?: number
  models: MultiModelEvalEntry[]
  summary?: Record<string, unknown>
  hardware?: HardwareCapabilities
  created_at?: number
  report_path?: string | null
  output_path?: string | null
}

export interface EvalReportSummaryItem {
  name: string
  kind: string
  exists?: boolean
  modified_at?: number | string
  path?: string | null
  updated_at?: string
  summary?: Record<string, unknown>
  report?: Record<string, unknown>
  data?: Record<string, unknown>
}

export interface EvalReportsResponse {
  reports: EvalReportSummaryItem[]
  count?: number
  multi_model_eval?: MultiModelEvalReport | null
  local_1b_control_eval?: Record<string, unknown> | null
  latest_multi_model?: MultiModelEvalReport | null
}

// --- Wave 2: O(1) Analytics, BYOD User Datasets, History & SysID ---

export type DatasetSubTab = 'overview' | 'byod' | 'transitions'

export type UserDatasetTrainingMode = 'bc_aux' | 'offline_rl_cql' | 'hybrid_bc_rl'

export interface UserDatasetMeta {
  id: string
  name: string
  source_format: string
  filename: string
  size_bytes: number
  row_count: number
  episode_count: number
  original_columns: string[]
  sample_rows: Record<string, unknown>[]
  obs_keys: string[]
  action_keys: string[]
  reward_key: string | null
  next_obs_key: string | null
  done_key: string | null
  episode_key: string | null
  obs_dim: number
  action_dim: number
  active: boolean
  mix_weight: number
  training_mode: UserDatasetTrainingMode
  created_at: number
  has_rewards: boolean
  has_next_obs: boolean
}

export interface UserDatasetConfigPatch {
  active?: boolean
  mix_weight?: number
  training_mode?: UserDatasetTrainingMode
  obs_keys?: string[]
  action_keys?: string[]
  reward_key?: string | null
  next_obs_key?: string | null
  done_key?: string | null
  episode_key?: string | null
}

export interface UserDatasetDetailResponse {
  dataset: UserDatasetMeta
  sample_rows: Record<string, unknown>[]
}

export interface UserDatasetExportResult {
  ok: boolean
  dataset_id: string
  filename: string
  format: string
  rows: number
  columns: string[]
  size_bytes: number
  download_url: string
  path?: string
}

export interface DatasetChartPoint {
  step: number
  episode: number
  reward: number
  episode_reward?: number
  episodeReward?: number
  policy_loss?: number
  policyLoss?: number
  value_loss?: number
  valueLoss?: number
  bc_loss?: number
  bcLoss?: number
  user_data_loss?: number
  userDataLoss?: number
  fps?: number
  [key: string]: unknown
}

export interface DatasetAnalyticsResponse {
  summary: DatasetSummary
  training: TrainingMetricsSnapshot
  checkpoint: CheckpointStatus
  chart_points: DatasetChartPoint[]
  episodes: EpisodeRow[]
  user_datasets: UserDatasetMeta[]
  history_count: number
}

export interface HistoryMetricPreviewPoint {
  step: number
  reward: number
  user_data_loss: number
}

export interface HistoryEntry {
  run_id: string
  label: string
  robot_id: string
  robot_name: string
  env_id: string
  env_name: string
  algorithm: string
  policy_type: string
  steps: number
  episodes: number
  best_reward: number
  avg_reward: number
  final_reward: number
  has_checkpoint: boolean
  created_at: number
  updated_at: number
  reason: string
  user_datasets_count: number
  metrics_preview: HistoryMetricPreviewPoint[]
}

export interface HistoryListResponse {
  entries: HistoryEntry[]
  count: number
  max_entries: number
}

export interface NewSimulationRequest {
  archive_current?: boolean
  clear_dataset?: boolean
  reset_robot_pose?: boolean
  rl_config?: Partial<RLConfig>
}

export interface NewSimulationResponse {
  ok: boolean
  status: Record<string, unknown>
}

export interface HistoryRestoreResponse {
  ok?: boolean
  run_id?: string
  robot?: RobotSpec
  environment?: EnvironmentSpec
  rl_config?: RLConfig
  status?: Record<string, unknown>
  [key: string]: unknown
}

export interface SysIDFitRequest {
  dataset_id?: string | null
  apply_to_robot?: boolean
}

export interface SysIDGapItem {
  metric?: string
  label?: string
  value?: number
  severity?: string
  note?: string
  [key: string]: unknown
}

export interface SysIDFitResponse {
  ok?: boolean
  sim2real_score: number
  baseline_rmse_vel: number
  fitted_rmse_vel: number
  improvement_pct: number
  estimated_delay_ms: number
  sample_count?: number
  fit_sample_count?: number
  validation?: {
    status: 'improved' | 'no_improvement' | 'insufficient_data'
    split: 'held_out_segments' | 'held_out_tail' | null
    sample_count: number
    baseline_rmse_vel?: number
    fitted_rmse_vel?: number
    improvement_pct?: number | null
  }
  fitted_params: Record<string, number>
  recommended_robot_patch?: Record<string, unknown>
  recommended_dr_config?: Partial<DomainRandomizationConfig>
  gap_breakdown: Record<string, number | string> | SysIDGapItem[]
  robot?: RobotSpec
  patched_robot?: RobotSpec
  applied_to_robot?: boolean
  applied_robot?: RobotSpec
  applied_environment?: EnvironmentSpec
  [key: string]: unknown
}

export interface RobotCatalogResponse {
  robots: RobotSpec[]
  families: RobotFamily[]
  count: number
}
