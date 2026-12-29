import { create } from 'zustand'
import { api, registerStopRLHooks } from '@/lib/api'
import { isFixtureModeEnabled, realworldApi } from '@/lib/realworldApi'
import { API_BASE, apiUrl } from '@/lib/runtimeConfig'
import { FIXTURE_SCENE_ID } from '@/realworld/fixtures/demoScene'
import { buildRoadGraph, findRoadRouteAStar } from '@/realworld/routing'
import {
  DEFAULT_RANKED_RL_MODELS,
  DEFAULT_REWARD_PROFILES,
} from '@/components/LeftPanel/rewardProfilesData'
import {
  computeOfflineEarthThermal,
  evaluateHardwareRealismClient,
  type FitLevel,
  type FitRatios,
  type HardwareRealismValidationWithFit,
} from '@/components/LeftPanel/realismEngine'
import type {
  AIProgressEvent,
  AIStatus,
  BuildingSpec,
  CameraMode,
  ComputeBudgetSummary,
  ComputeExecutionTarget,
  ControlStatusResponse,
  CourseBuildRequest,
  DatasetIntegrityReport,
  DatasetSubTab,
  DatasetSummary,
  DebugGizmos,
  DomainRandomizationConfig,
  EarthSeason,
  EarthThermalConditions,
  EnvironmentSpec,
  EvalPolicyState,
  HardwareRealismValidation,
  HealthResponse,
  IncidentSpec,
  IncidentType,
  JobStatusResponse,
  ManualControlState,
  MetricsPoint,
  ModelCatalogEntry,
  ModelSelectRequest,
  ModelSelectResponse,
  ModelsCatalogResponse,
  NewSimulationRequest,
  PolicyType,
  RewardConfig,
  RewardProfileSpec,
  RLConfig,
  RobotFamily,
  RobotSpec,
  ShaderMode,
  SimFrame,
  SimStateSnapshot,
  SSHConfig,
  SSHRemoteStatus,
  StageId,
  TrainingCaseId,
} from '@/types/dronelab'
import type {
  GeoCapabilities,
  RealWorldBBox,
  RealWorldQuality,
  RealWorldRenderMode,
  RealWorldScene,
  RealWorldSceneSummary,
} from '@/types/realworld'

export type CachedSceneSummary = RealWorldSceneSummary

export interface RealWorldBuildJobState {
  jobId: string | null
  status: string
  stage: string
  progress: number
  message: string
  error: string | null
}

let activeBuildUnsub: (() => void) | null = null

export const DEFAULT_ROBOT: RobotSpec = {
  id: 'holybro_x500_v2',
  name: 'PX4 Holybro X500 V2',
  manufacturer: 'Holybro / PX4',
  category: 'quadrotor_x',
  description: 'Open-source PX4 research quadrotor platform.',
  open_source_repo: 'https://github.com/PX4/PX4-Autopilot',
  mass_kg: 1.65,
  payload_kg: 0.5,
  dimensions_m: [0.5, 0.5, 0.22],
  wheelbase_m: 0.5,
  com_offset_m: [0.0, 0.0, 0.0],
  inertia_matrix: [
    [0.029, 0.0, 0.0],
    [0.0, 0.029, 0.0],
    [0.0, 0.0, 0.055],
  ],
  drag_coeffs: [0.35, 0.35, 0.65],
  frontal_areas_m2: [0.06, 0.06, 0.14],
  restitution: 0.2,
  ground_friction: 0.7,
  buoyancy_volume_m3: 0.0025,
  control_mode: 'ctbr',
  actuators: [
    {
      id: 'm1',
      name: 'Front-Right CW',
      type: 'rotor',
      position: [0.177, -0.177, 0.03],
      axis: [0, 0, 1],
      spin_direction: -1,
      kv_rpm_per_v: 920,
      winding_resistance_ohm: 0.12,
      no_load_current_a: 0.5,
      max_current_a: 25,
      motor_time_constant_s: 0.03,
      rotor_inertia_kgm2: 1.5e-5,
      prop_diameter_m: 0.254,
      prop_pitch_m: 0.114,
      blade_count: 2,
      thrust_coeff_kt: 1.1e-5,
      torque_coeff_kq: 2.2e-7,
      max_rpm: 10000,
      min_cmd: 0,
      max_cmd: 1,
      esc_protocol: 'DShot600',
    },
    {
      id: 'm2',
      name: 'Rear-Left CW',
      type: 'rotor',
      position: [-0.177, 0.177, 0.03],
      axis: [0, 0, 1],
      spin_direction: -1,
      kv_rpm_per_v: 920,
      winding_resistance_ohm: 0.12,
      no_load_current_a: 0.5,
      max_current_a: 25,
      motor_time_constant_s: 0.03,
      rotor_inertia_kgm2: 1.5e-5,
      prop_diameter_m: 0.254,
      prop_pitch_m: 0.114,
      blade_count: 2,
      thrust_coeff_kt: 1.1e-5,
      torque_coeff_kq: 2.2e-7,
      max_rpm: 10000,
      min_cmd: 0,
      max_cmd: 1,
      esc_protocol: 'DShot600',
    },
    {
      id: 'm3',
      name: 'Front-Left CCW',
      type: 'rotor',
      position: [0.177, 0.177, 0.03],
      axis: [0, 0, 1],
      spin_direction: 1,
      kv_rpm_per_v: 920,
      winding_resistance_ohm: 0.12,
      no_load_current_a: 0.5,
      max_current_a: 25,
      motor_time_constant_s: 0.03,
      rotor_inertia_kgm2: 1.5e-5,
      prop_diameter_m: 0.254,
      prop_pitch_m: 0.114,
      blade_count: 2,
      thrust_coeff_kt: 1.1e-5,
      torque_coeff_kq: 2.2e-7,
      max_rpm: 10000,
      min_cmd: 0,
      max_cmd: 1,
      esc_protocol: 'DShot600',
    },
    {
      id: 'm4',
      name: 'Rear-Right CCW',
      type: 'rotor',
      position: [-0.177, -0.177, 0.03],
      axis: [0, 0, 1],
      spin_direction: 1,
      kv_rpm_per_v: 920,
      winding_resistance_ohm: 0.12,
      no_load_current_a: 0.5,
      max_current_a: 25,
      motor_time_constant_s: 0.03,
      rotor_inertia_kgm2: 1.5e-5,
      prop_diameter_m: 0.254,
      prop_pitch_m: 0.114,
      blade_count: 2,
      thrust_coeff_kt: 1.1e-5,
      torque_coeff_kq: 2.2e-7,
      max_rpm: 10000,
      min_cmd: 0,
      max_cmd: 1,
      esc_protocol: 'DShot600',
    },
  ],
  battery: {
    chemistry: 'LiPo',
    cells_s: 4,
    nominal_voltage_v: 14.8,
    max_voltage_v: 16.8,
    cutoff_voltage_v: 13.2,
    capacity_mah: 5000,
    c_rating: 50,
    internal_resistance_ohm: 0.02,
    avionics_power_w: 8,
    compute_power_w: 10,
  },
  sensors: {
    imu_hz: 400,
    imu_gyro_noise: 0.002,
    imu_accel_noise: 0.02,
    gps_noise_m: 0.5,
    baro_noise_m: 0.2,
    lidar_enabled: true,
    lidar_rays: 32,
    lidar_fov_deg: 360,
    lidar_max_range_m: 25,
    camera_enabled: true,
    camera_fov_deg: 90,
    camera_resolution: [640, 480],
    optical_flow: true,
  },
  edge_target: {
    device_name: 'Jetson Orin Nano',
    tops: 40,
    vram_mb: 8192,
    target_hz: 50,
    precision: 'fp16',
  },
  procedural_style: 'quad_x_carbon',
  derived_metrics: {
    num_control_inputs: 4,
    max_total_thrust_n: 48.2,
    hover_twr: 2.29,
    est_endurance_min: 22.4,
    allocation_matrix: [],
    allocation_rank: 4,
  },
}

export const DEFAULT_ENV: EnvironmentSpec = {
  id: 'alpine_canyon',
  name: 'Alpine Canyon & River',
  source: 'preset',
  description: 'High-altitude canyon with river basin, rocky cliffs, and valley wind shear.',
  bounds_m: [200, 200, 80],
  physics: {
    gravity_mps2: 9.80665,
    air_density_kgm3: 1.225,
    temperature_c: 15,
    pressure_hpa: 1013.25,
    humidity_pct: 45,
    wind_mps: [1.5, 0.5, 0],
    turbulence_intensity: 0.15,
    ground_friction_static: 0.85,
    ground_friction_dynamic: 0.65,
    ground_material: 'rock',
    water_enabled: true,
    water_level_m: 0,
    water_density_kgm3: 1000,
    water_current_mps: [0.8, 0, 0],
    ground_effect_enabled: true,
    vortex_ring_enabled: true,
    physics_hz: 240,
  },
  terrain: {
    grid_size: 17,
    size_m: 200,
    min_height_m: 0,
    max_height_m: 0,
    heights: new Array(17 * 17).fill(0),
  },
  buildings: [],
  trees: [],
  water_zones: [],
  waypoints: [
    [0, 0, 5],
    [18, 12, 8],
    [35, -8, 10],
    [10, -20, 7],
  ],
  spawn_position: [0, 0, 2.5],
  incidents: [],
  weather: 'clear',
}

export const DEFAULT_DOMAIN_RANDOMIZATION: DomainRandomizationConfig = {
  enabled: false,
  seed: 42,
  wind_range_mps: [-4.0, 4.0],
  turbulence_range: [0.05, 0.45],
  mass_scale_range: [0.85, 1.15],
  battery_sag_scale_range: [0.8, 1.4],
  initial_soc_range: [0.65, 1.0],
  spawn_jitter_m: 1.5,
  obstacle_jitter_m: 0.0,
  extra_obstacles: 0,
  com_offset_jitter_m: 0.0,
  inertia_scale_range: [1.0, 1.0],
  motor_kt_scale_range: [1.0, 1.0],
  motor_tau_scale_range: [1.0, 1.0],
  drag_scale_range: [1.0, 1.0],
  action_delay_ms_range: [0.0, 0.0],
  sensor_noise_scale_range: [1.0, 1.0],
  friction_scale_range: [1.0, 1.0],
  hide_wind_in_obs: false,
}

export const DEFAULT_RL_CONFIG: RLConfig = {
  algorithm: 'ppo',
  policy_type: 'edge_mlp',
  learning_rate: 3e-4,
  gamma: 0.99,
  gae_lambda: 0.95,
  clip_ratio: 0.2,
  entropy_coef: 0.01,
  value_coef: 0.5,
  batch_size: 64,
  rollout_steps: 128,
  hidden_dims: [128, 128],
  max_episode_steps: 1500,
  reset_on_timeout: false,
  num_episodes: 1000,
  target_sim_hz: 30,
  device: 'auto',
  bc_coef: 1.5,
  human_override_enabled: true,
  seed: 42,
  task: 'obstacle_avoidance',
  num_envs: 4,
  headless: false,
  render_vision: false,
  domain_randomization: { ...DEFAULT_DOMAIN_RANDOMIZATION },
  resume_checkpoint: null,
  use_control_prior: true,
  control_prior_residual_scale: 0.65,
  model_selection_mode: 'auto',
  selected_model_id: null,
  adaptive_control_enabled: true,
  user_data_enabled: true,
  user_data_weight: 1.0,
  user_data_batch_size: 32,
  fresh_model_on_start: true,
  reward: {
    goal_progress_weight: 4.0,
    goal_reached_bonus: 25.0,
    obstacle_clearance_weight: 0.8,
    stability_weight: 0.4,
    energy_weight: 0.05,
    jerk_weight: 0.1,
    crash_penalty: -35.0,
    out_of_bounds_penalty: -20.0,
    incident_survival_bonus: 10.0,
    human_bc_weight: 1.5,
    custom_expression: '',
    preset_name: 'obstacle_avoidance',
    case_id: 'obstacle_avoidance',
    selected_cases: ['obstacle_avoidance'],
    case_weights: { obstacle_avoidance: 1.0 },
  },
}

function normalizeRewardConfig(raw?: Partial<RewardConfig> | null): RewardConfig {
  const base = DEFAULT_RL_CONFIG.reward
  const merged: RewardConfig = { ...base, ...(raw ?? {}) }
  const fallbackCase: TrainingCaseId = merged.case_id ?? 'obstacle_avoidance'
  const rawSelected = Array.isArray(merged.selected_cases) ? merged.selected_cases : []
  const deduped: TrainingCaseId[] = []
  for (const id of rawSelected) {
    if (id && !deduped.includes(id)) deduped.push(id)
  }
  const selected_cases: TrainingCaseId[] = deduped.length > 0 ? deduped : [fallbackCase]
  const case_weights: Record<string, number> = { ...(merged.case_weights ?? {}) }
  for (const id of selected_cases) {
    if (typeof case_weights[id] !== 'number' || !Number.isFinite(case_weights[id])) {
      case_weights[id] = 1.0
    }
  }
  return {
    ...merged,
    case_id: selected_cases[0],
    preset_name: selected_cases[0],
    selected_cases,
    case_weights,
  }
}

export const DEFAULT_AI_STATUS: AIStatus = {
  mode: 'lucagate',
  active_provider: 'lucagate',
  active_model: 'LucaGate (Default)',
  triad: {},
  providers: {},
  fallback_available: true,
}

export const DEFAULT_AI_PROGRESS: AIProgressEvent = {
  active: false,
  stage: '',
  model: '',
  status: 'idle',
  progress_pct: 0,
  thought: '',
  patch_type: null,
  patch: null,
  fallback_mode: false,
  done: true,
  task: null,
}

export const DEFAULT_MANUAL_CONTROL: ManualControlState = {
  active: false,
  sticky: false,
  throttle: 0.0,
  pitch: 0.0,
  roll: 0.0,
  yaw: 0.0,
  hoverHold: false,
  pressedKeys: [],
}

export const DEFAULT_GIZMOS: DebugGizmos = {
  com: false,
  inertia: false,
  thrust: true,
  velocity: true,
  lidar: true,
  trail: true,
  caliper: false,
}

const MAX_METRICS_POINTS = 240

const VALID_POLICY_TYPES = new Set<PolicyType>([
  'edge_mlp',
  'edge_gru',
  'lidar_cnn',
  'hf_backbone_adapter',
  'decision_transformer',
  'tcn_decision',
])

function asValidPolicyType(val: unknown): PolicyType | null {
  return typeof val === 'string' && VALID_POLICY_TYPES.has(val as PolicyType)
    ? (val as PolicyType)
    : null
}

function sampleTerrainCenterZ(scene: RealWorldScene, heights: Float32Array): number {
  const cols = scene.terrain.cols
  const rows = scene.terrain.rows
  if (cols <= 0 || rows <= 0 || heights.length < cols * rows) return 0
  const r = Math.floor(rows / 2)
  const c = Math.floor(cols / 2)
  const val = heights[r * cols + c]
  return Number.isFinite(val) ? val : 0
}

export interface DroneLabState {
  // Navigation & Viewport
  activeStage: StageId
  mapPickerOpen: boolean
  pickerInitialQuery: string
  shaderMode: ShaderMode
  cameraMode: CameraMode
  showFpvPip: boolean
  debugGizmos: DebugGizmos

  // Real-World Environment State
  geoCapabilities: GeoCapabilities | null
  realWorldScene: RealWorldScene | null
  realWorldTerrain: Float32Array | null
  recentRealWorldScenes: CachedSceneSummary[]
  realWorldRenderMode: RealWorldRenderMode
  realWorldQuality: RealWorldQuality
  timeOfDayHours: number
  showCollisionOverlay: boolean
  showRoadLabels: boolean
  navToolActive: boolean
  navSnapToRoads: boolean
  navWaypointAglM: number
  plannedRoadRoute: [number, number, number][]
  googleAttributions: string[]
  realWorldBuildJob: RealWorldBuildJobState | null

  // Core data
  health: HealthResponse | null
  robot: RobotSpec
  catalog: RobotSpec[]
  robotFamilies: RobotFamily[]
  env: EnvironmentSpec
  presets: EnvironmentSpec[]
  rlConfig: RLConfig

  // Simulation & Metrics
  simFrame: SimFrame | null
  metricsHistory: MetricsPoint[]
  manualControlState: ManualControlState
  wsConnection: WebSocket | null
  wsConnected: boolean

  // AI Service
  aiStatus: AIStatus
  aiProgress: AIProgressEvent

  // Dataset
  datasetSummary: DatasetSummary | null
  datasetIntegrity: DatasetIntegrityReport | null
  datasetInitialTab: DatasetSubTab | null
  historyCount: number
  userDatasetsCount: number

  // Headless RL / Jobs / Eval Policy / Adaptive Control & Models
  activeRLJob: JobStatusResponse | null
  evalPolicy: EvalPolicyState
  controlStatus: ControlStatusResponse | null
  modelCatalog: ModelsCatalogResponse | null
  rankedModels: ModelCatalogEntry[]
  rankedModelsDeviceName: string | null
  rewardProfiles: RewardProfileSpec[]
  hardwareValidation: HardwareRealismValidationWithFit | null
  computeBudget: ComputeBudgetSummary | null

  // Pure Remote SSH & Earth Thermal (Reqs #3, #9)
  computeTarget: ComputeExecutionTarget
  sshConfig: SSHConfig
  sshRemoteStatus: SSHRemoteStatus
  earthThermal: EarthThermalConditions
  stopGuardUntilMs: number

  // UI feedback
  backendError: string | null
  leftPanelOpen: boolean
  rightPanelOpen: boolean

  // Actions
  setActiveStage: (stage: StageId) => void
  setMapPickerOpen: (open: boolean) => void
  setPickerInitialQuery: (q: string) => void
  setShaderMode: (mode: ShaderMode) => void
  setCameraMode: (mode: CameraMode) => void
  setShowFpvPip: (show: boolean) => void
  toggleGizmo: (key: keyof DebugGizmos) => void
  setDebugGizmos: (gizmos: Partial<DebugGizmos>) => void
  setLeftPanelOpen: (open: boolean) => void
  setRightPanelOpen: (open: boolean) => void

  // Real-World Actions
  loadGeoCapabilities: () => Promise<GeoCapabilities>
  loadRecentRealWorldScenes: () => Promise<CachedSceneSummary[]>
  loadRealWorldScene: (sceneId: string, activate?: boolean) => Promise<RealWorldScene>
  clearRealWorldScene: () => void
  buildRealWorldFromBbox: (bbox: RealWorldBBox, name: string, preferMarine?: boolean) => Promise<void>
  cancelRealWorldBuildJob: () => void
  setRealWorldRenderMode: (mode: RealWorldRenderMode) => void
  setRealWorldQuality: (quality: RealWorldQuality) => void
  setTimeOfDayHours: (hours: number) => void
  toggleCollisionOverlay: () => void
  toggleRoadLabels: () => void
  setNavToolActive: (active: boolean) => void
  setNavSnapToRoads: (snap: boolean) => void
  setNavWaypointAglM: (agl: number) => void
  setGoogleAttributions: (attributions: string[]) => void
  addWaypoint: (wp: [number, number, number]) => Promise<void>
  moveWaypoint: (index: number, wp: [number, number, number]) => Promise<void>
  removeWaypoint: (index: number) => Promise<void>
  clearWaypoints: () => Promise<void>
  planRoadRoute: () => Promise<{ distanceM: number; roadNames: string[]; snapped: boolean }>

  setRobot: (robot: RobotSpec) => void
  saveRobot: (robot: RobotSpec) => Promise<RobotSpec>
  setCatalog: (catalog: RobotSpec[]) => void
  setRobotFamilies: (families: RobotFamily[]) => void

  setEnv: (env: EnvironmentSpec) => void
  saveEnv: (env: EnvironmentSpec) => Promise<EnvironmentSpec>
  setPresets: (presets: EnvironmentSpec[]) => void
  buildCourseEnv: (req: CourseBuildRequest) => Promise<EnvironmentSpec>
  addObstacle: (patch?: Partial<BuildingSpec>) => Promise<void>
  updateObstacle: (id: string, patch: Partial<BuildingSpec>, persist?: boolean) => Promise<void>
  removeObstacle: (id: string) => Promise<void>
  setSpawnPosition: (pos: [number, number, number], persist?: boolean) => Promise<void>

  setRLConfig: (cfg: RLConfig) => void
  saveRLConfig: (cfg: RLConfig) => Promise<RLConfig>
  setActiveRLJob: (job: JobStatusResponse | null) => void
  setEvalPolicy: (next: Partial<EvalPolicyState>) => void
  setControlStatus: (status: ControlStatusResponse | null) => void
  refreshControlStatus: () => Promise<ControlStatusResponse | null>
  refreshModelCatalog: () => Promise<ModelsCatalogResponse | null>
  refreshRankedModels: () => Promise<ModelCatalogEntry[]>
  refreshRewardProfiles: () => Promise<RewardProfileSpec[]>
  selectModel: (req: ModelSelectRequest) => Promise<ModelSelectResponse>
  validateHardwareRealism: (overrideModelId?: string) => Promise<HardwareRealismValidationWithFit>

  // Pure Remote SSH & Earth Thermal Actions (Reqs #3, #5, #9)
  setComputeTarget: (target: ComputeExecutionTarget) => void
  setSshConfig: (cfg: SSHConfig) => void
  setSshRemoteStatus: (patch: Partial<SSHRemoteStatus>) => void
  refreshSshStatus: () => Promise<SSHRemoteStatus | null>
  setEarthThermal: (conditions: EarthThermalConditions) => void
  fetchEarthThermal: (params: {
    lat: number
    lon: number
    elevation_m?: number
    time_of_day_hours?: number
    season?: EarthSeason
    location_name?: string
  }) => Promise<EarthThermalConditions>
  resetLocalSimStateImmediate: (resetSnapshot?: SimStateSnapshot | null) => void
  stopTrainingAndReset: () => Promise<Record<string, unknown>>

  ingestSimFrame: (frame: SimFrame) => void
  clearMetricsHistory: () => void
  setManualControlState: (next: Partial<ManualControlState>) => void
  setWsConnection: (ws: WebSocket | null, connected: boolean) => void
  sendWsMessage: (payload: Record<string, unknown>) => boolean

  setAIStatus: (status: AIStatus) => void
  refreshAIStatus: () => Promise<void>
  setAIProgress: (progress: Partial<AIProgressEvent>) => void

  setDatasetSummary: (summary: DatasetSummary | null) => void
  refreshDatasetSummary: () => Promise<void>
  setDatasetIntegrity: (report: DatasetIntegrityReport | null) => void
  checkDatasetIntegrity: () => Promise<DatasetIntegrityReport>
  setDatasetInitialTab: (tab: DatasetSubTab | null) => void
  openDatasetTab: (tab: DatasetSubTab) => void
  setHistoryCount: (count: number) => void
  setUserDatasetsCount: (count: number) => void
  startNewSimulation: (req?: NewSimulationRequest) => Promise<Record<string, unknown>>
  restoreHistoryRun: (runId: string) => Promise<Record<string, unknown>>

  triggerIncidentLive: (incident?: IncidentSpec | IncidentType) => Promise<void>
  resetEpisodeLive: () => void
  bootstrap: () => Promise<void>
}

const INITIAL_HARDWARE_VALIDATION: HardwareRealismValidationWithFit =
  evaluateHardwareRealismClient({
    robot: DEFAULT_ROBOT,
    rlConfig: DEFAULT_RL_CONFIG,
    models: DEFAULT_RANKED_RL_MODELS,
    selectedModelId: DEFAULT_RL_CONFIG.selected_model_id ?? DEFAULT_RL_CONFIG.policy_type,
    executionTarget: 'local',
  })

let robotSaveQueue: Promise<unknown> = Promise.resolve()

export const useDroneLabStore = create<DroneLabState>((set, get) => ({
  activeStage: 'device',
  mapPickerOpen: false,
  pickerInitialQuery: '',
  shaderMode: 'pbr',
  cameraMode: 'orbit',
  showFpvPip: false,
  debugGizmos: { ...DEFAULT_GIZMOS },

  geoCapabilities: null,
  realWorldScene: null,
  realWorldTerrain: null,
  recentRealWorldScenes: [],
  realWorldRenderMode: 'reconstructed',
  realWorldQuality: 'high',
  timeOfDayHours: 14.5,
  showCollisionOverlay: false,
  showRoadLabels: false,
  navToolActive: false,
  navSnapToRoads: true,
  navWaypointAglM: 25,
  plannedRoadRoute: [],
  googleAttributions: [],
  realWorldBuildJob: null,

  health: null,
  robot: DEFAULT_ROBOT,
  catalog: [],
  robotFamilies: [],
  env: DEFAULT_ENV,
  presets: [],
  rlConfig: DEFAULT_RL_CONFIG,

  simFrame: null,
  metricsHistory: [],
  manualControlState: { ...DEFAULT_MANUAL_CONTROL },
  wsConnection: null,
  wsConnected: false,

  aiStatus: DEFAULT_AI_STATUS,
  aiProgress: { ...DEFAULT_AI_PROGRESS },

  datasetSummary: null,
  datasetIntegrity: null,
  datasetInitialTab: null,
  historyCount: 0,
  userDatasetsCount: 0,
  activeRLJob: null,
  evalPolicy: { active: false, artifact_path: null, policy_type: null },
  controlStatus: null,
  modelCatalog: null,
  rankedModels: DEFAULT_RANKED_RL_MODELS,
  rankedModelsDeviceName: null,
  rewardProfiles: DEFAULT_REWARD_PROFILES,
  hardwareValidation: INITIAL_HARDWARE_VALIDATION,
  computeBudget: INITIAL_HARDWARE_VALIDATION.budget,
  computeTarget: 'local',
  sshConfig: {
    host: '',
    port: 22,
    username: '',
    password: '',
    key_path: '',
    private_key: '',
    remote_dir: '~/dronelab_runs',
    python_bin: 'python3',
    gpu_ids: '0',
    auth_type: 'key',
  },
  sshRemoteStatus: {
    connected: false,
    running: false,
    pure_remote: true,
    zero_local_compute: true,
  },
  earthThermal: computeOfflineEarthThermal({
    lat: 46.5472,
    lon: 7.9821,
    elevation_m: 1200,
    time_of_day_hours: 14.5,
    season: 'summer',
    location_name: 'Alpine Canyon & River',
  }),
  stopGuardUntilMs: 0,
  backendError: null,
  leftPanelOpen: true,
  rightPanelOpen: true,

  setActiveStage: (activeStage) => set((state) => ({
    activeStage,
    mapPickerOpen: false,
    cameraMode: activeStage === 'world' && state.realWorldScene?.bathymetry?.domain === 'marine'
      ? 'seafloor'
      : (activeStage === 'world' && (state.cameraMode === 'chase' || state.cameraMode === 'fpv')) ||
          (activeStage === 'train' && state.cameraMode === 'seafloor')
        ? 'orbit' : state.cameraMode,
  })),
  setMapPickerOpen: (mapPickerOpen) => set({ mapPickerOpen }),
  setPickerInitialQuery: (pickerInitialQuery) => set({ pickerInitialQuery }),
  setShaderMode: (shaderMode) => set({ shaderMode }),
  setCameraMode: (cameraMode) => set({ cameraMode }),
  setShowFpvPip: (showFpvPip) => set({ showFpvPip }),
  toggleGizmo: (key) =>
    set((s) => ({ debugGizmos: { ...s.debugGizmos, [key]: !s.debugGizmos[key] } })),
  setDebugGizmos: (gizmos) => set((s) => ({ debugGizmos: { ...s.debugGizmos, ...gizmos } })),
  setLeftPanelOpen: (leftPanelOpen) => set({ leftPanelOpen }),
  setRightPanelOpen: (rightPanelOpen) => set({ rightPanelOpen }),

  loadGeoCapabilities: async () => {
    const caps = await realworldApi.getCapabilities()
    set((s) => ({
      geoCapabilities: caps,
      realWorldRenderMode:
        s.realWorldRenderMode === 'photorealistic' && !caps.google_photorealistic_3d
          ? 'reconstructed'
          : s.realWorldRenderMode,
    }))
    return caps
  },

  loadRecentRealWorldScenes: async () => {
    const list = await realworldApi.listScenes()
    set({ recentRealWorldScenes: list })
    return list
  },

  loadRealWorldScene: async (sceneId, activate = true) => {
    const scene = await realworldApi.getScene(sceneId)
    const heights = await realworldApi.fetchTerrainF32(scene.terrain.heights_url)
    if (heights.length !== scene.terrain.cols * scene.terrain.rows) {
      throw new Error(`Terrain for ${scene.name} did not match its scene dimensions.`)
    }
    if (!isFixtureModeEnabled()) {
      const env = activate
        ? await api.updateActiveEnv({ real_world_scene_id: sceneId, ocean_season: get().earthThermal.season })
        : get().env
      if (env.real_world_scene_id !== sceneId) {
        throw new Error(`Could not activate ${scene.name} in the simulator.`)
      }
      set({
        realWorldScene: scene,
        cameraMode: scene.bathymetry?.domain === 'marine' && get().activeStage === 'world'
          ? 'seafloor' : get().cameraMode === 'seafloor' ? 'orbit' : get().cameraMode,
        realWorldTerrain: heights,
        realWorldRenderMode: 'reconstructed',
        plannedRoadRoute: [],
        googleAttributions: [],
        env,
        metricsHistory: [],
        evalPolicy: { active: false, artifact_path: null, policy_type: null },
      })
      if (activate) void get().refreshControlStatus().catch(() => {})
      return scene
    }
    const centerZ = sampleTerrainCenterZ(scene, heights)
    const spawnZ = Number((centerZ + 30).toFixed(2))
    const spanX = scene.size_m[0] || 1000
    const spanY = scene.size_m[1] || 1000
    const maxBoundZ = Math.max(250, Math.ceil((scene.terrain.max_z || 0) + 180))
    const wpRadius = Math.min(spanX, spanY) * 0.22

    const defaultWaypoints: [number, number, number][] = [
      [0, 0, spawnZ],
      [Number((wpRadius * 0.8).toFixed(1)), Number((wpRadius * 0.5).toFixed(1)), spawnZ + 5],
      [Number((-wpRadius * 0.6).toFixed(1)), Number((wpRadius * 0.7).toFixed(1)), spawnZ + 8],
    ]

    const curEnv = get().env
    const nextEnv: EnvironmentSpec = {
      ...curEnv,
      id: scene.id,
      name: scene.name,
      source: 'real_world_map',
      real_world_scene_id: scene.id,
      description: `Real-world 3D environment (${scene.stats.buildings} buildings, ${scene.stats.roads_km.toFixed(1)} km roads, ${scene.stats.trees} trees).`,
      bounds_m: [spanX, spanY, maxBoundZ],
      geo_bbox: {
        south: scene.bbox.south,
        west: scene.bbox.west,
        north: scene.bbox.north,
        east: scene.bbox.east,
        center_lat: scene.origin.lat,
        center_lon: scene.origin.lon,
        zoom: scene.imagery.zoom || 18,
        location_name: scene.name,
      },
      spawn_position: [0, 0, spawnZ],
      waypoints: defaultWaypoints,
      terrain: {
        grid_size: 2,
        size_m: Math.max(spanX, spanY),
        min_height_m: scene.terrain.min_z,
        max_height_m: scene.terrain.max_z,
        heights: [scene.terrain.min_z, scene.terrain.min_z, scene.terrain.min_z, scene.terrain.min_z],
      },
      buildings: [],
      trees: [],
      water_zones: [],
    }

    set({
      realWorldScene: scene,
      realWorldTerrain: heights,
      plannedRoadRoute: [],
      googleAttributions: [],
      env: nextEnv,
    })

    return scene
  },

  clearRealWorldScene: () =>
    set({
      cameraMode: get().cameraMode === 'seafloor' ? 'orbit' : get().cameraMode,
      realWorldScene: null,
      realWorldTerrain: null,
      plannedRoadRoute: [],
      googleAttributions: [],
      navToolActive: false,
    }),

  buildRealWorldFromBbox: async (bbox, name, preferMarine = false) => {
    if (activeBuildUnsub) {
      activeBuildUnsub()
      activeBuildUnsub = null
    }
    set({
      realWorldBuildJob: {
        jobId: null,
        status: 'queued',
        stage: 'terrain',
        progress: 0.03,
        message: 'Submitting real-world build job...',
        error: null,
      },
    })

    try {
      const accepted = await realworldApi.startBuild({
        south: bbox.south,
        west: bbox.west,
        north: bbox.north,
        east: bbox.east,
        name: name.trim() || 'Real-World Area',
        prefer_marine: preferMarine,
        season: get().earthThermal.season,
      })

      set({
        realWorldBuildJob: {
          jobId: accepted.job_id,
          status: 'running',
          stage: 'terrain',
          progress: 0.05,
          message: 'Connected to real-world pipeline...',
          error: null,
        },
      })

      await new Promise<void>((resolve, reject) => {
        activeBuildUnsub = realworldApi.subscribeJobEvents(
          accepted.job_id,
          async (st) => {
            set({
              realWorldBuildJob: {
                jobId: accepted.job_id,
                status: st.status,
                stage: st.stage,
                progress: Number.isFinite(st.progress) ? st.progress : 0,
                message: st.message || `Stage: ${st.stage}`,
                error: st.error,
              },
            })

            if (st.status === 'done' && st.scene_id) {
              if (activeBuildUnsub) {
                activeBuildUnsub()
                activeBuildUnsub = null
              }
              try {
                await get().loadRealWorldScene(st.scene_id)
                get().loadRecentRealWorldScenes().catch(() => {})
                set({
                  mapPickerOpen: false,
                  activeStage: 'world',
                  realWorldBuildJob: null,
                })
                resolve()
              } catch (err) {
                const msg = err instanceof Error ? err.message : String(err)
                set({
                  realWorldBuildJob: {
                    jobId: accepted.job_id,
                    status: 'error',
                    stage: 'finalize',
                    progress: 0.95,
                    message: 'Failed to load built scene',
                    error: msg,
                  },
                })
                reject(err)
              }
            } else if (st.status === 'error') {
              if (activeBuildUnsub) {
                activeBuildUnsub()
                activeBuildUnsub = null
              }
              reject(new Error(st.error || 'Real-world build failed'))
            }
          },
          (err) => {
            if (activeBuildUnsub) {
              activeBuildUnsub()
              activeBuildUnsub = null
            }
            set({
              realWorldBuildJob: {
                jobId: accepted.job_id,
                status: 'error',
                stage: get().realWorldBuildJob?.stage || 'terrain',
                progress: get().realWorldBuildJob?.progress || 0,
                message: 'Build job failed',
                error: err.message,
              },
            })
            reject(err)
          },
        )
      })
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      set((s) => ({
        realWorldBuildJob: {
          jobId: s.realWorldBuildJob?.jobId ?? null,
          status: 'error',
          stage: s.realWorldBuildJob?.stage ?? 'terrain',
          progress: s.realWorldBuildJob?.progress ?? 0,
          message: 'Build failed',
          error: msg,
        },
      }))
      throw err
    }
  },

  cancelRealWorldBuildJob: () => {
    if (activeBuildUnsub) {
      activeBuildUnsub()
      activeBuildUnsub = null
    }
    set({ realWorldBuildJob: null })
  },

  setRealWorldRenderMode: (mode) => {
    const caps = get().geoCapabilities
    if (mode === 'photorealistic' && !caps?.google_photorealistic_3d) {
      return
    }
    set({ realWorldRenderMode: mode })
  },

  setRealWorldQuality: (realWorldQuality) => set({ realWorldQuality }),
  setTimeOfDayHours: (hours) => set({ timeOfDayHours: Math.max(0, Math.min(24, hours)) }),
  toggleCollisionOverlay: () => set((s) => ({ showCollisionOverlay: !s.showCollisionOverlay })),
  toggleRoadLabels: () => set((s) => ({ showRoadLabels: !s.showRoadLabels })),
  setNavToolActive: (navToolActive) => set({ navToolActive }),
  setNavSnapToRoads: (navSnapToRoads) => set({ navSnapToRoads }),
  setNavWaypointAglM: (agl) => set({ navWaypointAglM: Math.max(2, Math.min(300, agl)) }),
  setGoogleAttributions: (googleAttributions) => set({ googleAttributions }),

  addWaypoint: async (wp) => {
    const cur = get().env
    const nextEnv: EnvironmentSpec = {
      ...cur,
      waypoints: [...(cur.waypoints ?? []), wp],
    }
    set({ env: nextEnv })
    try {
      await get().saveEnv(nextEnv)
    } catch {
      // keep local state if backend offline
    }
  },

  moveWaypoint: async (index, wp) => {
    const cur = get().env
    const list = [...(cur.waypoints ?? [])]
    if (index < 0 || index >= list.length) return
    list[index] = wp
    const nextEnv: EnvironmentSpec = { ...cur, waypoints: list }
    set({ env: nextEnv })
    try {
      await get().saveEnv(nextEnv)
    } catch {
      // keep local state
    }
  },

  removeWaypoint: async (index) => {
    const cur = get().env
    const list = (cur.waypoints ?? []).filter((_, i) => i !== index)
    const nextEnv: EnvironmentSpec = { ...cur, waypoints: list }
    set({ env: nextEnv, plannedRoadRoute: list.length < 2 ? [] : get().plannedRoadRoute })
    try {
      await get().saveEnv(nextEnv)
    } catch {
      // keep local state
    }
  },

  clearWaypoints: async () => {
    const cur = get().env
    const nextEnv: EnvironmentSpec = { ...cur, waypoints: [] }
    set({ env: nextEnv, plannedRoadRoute: [] })
    try {
      await get().saveEnv(nextEnv)
    } catch {
      // keep local state
    }
  },

  planRoadRoute: async () => {
    const { realWorldScene, env, navWaypointAglM } = get()
    const wps = env.waypoints ?? []
    if (!realWorldScene || wps.length === 0) {
      return { distanceM: 0, roadNames: [], snapped: false }
    }

    const graph = buildRoadGraph(realWorldScene.roads ?? [])
    const anchors: [number, number, number][] =
      wps.length === 1 ? [env.spawn_position ?? [0, 0, navWaypointAglM], wps[0]] : wps

    const combined: [number, number, number][] = []
    const allNames = new Set<string>()
    let totalDistance = 0
    let anySnapped = false

    for (let i = 0; i < anchors.length - 1; i++) {
      const seg = findRoadRouteAStar(graph, anchors[i], anchors[i + 1], navWaypointAglM)
      totalDistance += seg.distanceM
      if (seg.snapped) anySnapped = true
      seg.roadNames.forEach((n) => allNames.add(n))
      for (let j = 0; j < seg.points.length; j++) {
        if (i > 0 && j === 0) continue
        combined.push(seg.points[j])
      }
    }

    // Save planned waypoints to backend (cap at 48 waypoints if huge road polyline)
    let savedWps = combined
    if (combined.length > 48) {
      const step = (combined.length - 1) / 47
      savedWps = Array.from({ length: 48 }, (_, idx) => combined[Math.round(idx * step)])
    }

    const nextEnv: EnvironmentSpec = { ...env, waypoints: savedWps }
    set({ plannedRoadRoute: combined, env: nextEnv })
    try {
      await get().saveEnv(nextEnv)
    } catch {
      // allow offline mode
    }

    return {
      distanceM: totalDistance,
      roadNames: Array.from(allNames),
      snapped: anySnapped,
    }
  },

  setRobot: (robot) => set({ robot }),
  saveRobot: async (robot) => {
    set({ robot })
    const save = robotSaveQueue.catch(() => {}).then(() => api.updateActiveRobot(robot))
    robotSaveQueue = save
    const saved = await save
    if (robotSaveQueue === save) {
      set((state) => ({
        robot: state.robot === robot ? saved : state.robot,
        metricsHistory: [],
        evalPolicy: { active: false, artifact_path: null, policy_type: null },
      }))
      get().refreshControlStatus().catch(() => {})
    }
    return saved
  },
  setCatalog: (catalog) => set({ catalog }),
  setRobotFamilies: (robotFamilies) => set({ robotFamilies }),

  setEnv: (env) => set({ env }),
  saveEnv: async (env) => {
    set({ env })
    const saved = await api.updateActiveEnv(env)
    set({
      env: saved,
      metricsHistory: [],
      evalPolicy: { active: false, artifact_path: null, policy_type: null },
    })
    get().refreshControlStatus().catch(() => {})
    return saved
  },
  setPresets: (presets) => set({ presets }),

  buildCourseEnv: async (req) => {
    const built = await api.buildCourse(req)
    set({
      realWorldScene: null,
      realWorldTerrain: null,
      plannedRoadRoute: [],
      googleAttributions: [],
      navToolActive: false,
      env: built,
      metricsHistory: [],
      evalPolicy: { active: false, artifact_path: null, policy_type: null },
    })
    get().refreshControlStatus().catch(() => {})
    return built
  },

  addObstacle: async (patch) => {
    const cur = get().env
    const idx = (cur.buildings?.length ?? 0) + 1
    const nextBuilding: BuildingSpec = {
      id: patch?.id ?? `obs_${Date.now().toString(36)}_${idx}`,
      position: patch?.position ?? [12 + (idx % 4) * 5, ((idx % 3) - 1) * 6, 0],
      size: patch?.size ?? [5, 5, 12],
      rotation_y: patch?.rotation_y ?? 0,
      color: patch?.color ?? '#475569',
      kind: patch?.kind ?? 'building',
    }
    const nextEnv: EnvironmentSpec = {
      ...cur,
      buildings: [...(cur.buildings ?? []), nextBuilding],
    }
    set({ env: nextEnv })
    try {
      await get().saveEnv(nextEnv)
    } catch {
      // keep local state if backend offline
    }
  },

  updateObstacle: async (id, patch, persist = false) => {
    const cur = get().env
    const nextEnv: EnvironmentSpec = {
      ...cur,
      buildings: (cur.buildings ?? []).map((b) => (b.id === id ? { ...b, ...patch } : b)),
    }
    set({ env: nextEnv })
    if (persist) {
      try {
        await get().saveEnv(nextEnv)
      } catch {
        // keep local state
      }
    }
  },

  removeObstacle: async (id) => {
    const cur = get().env
    const nextEnv: EnvironmentSpec = {
      ...cur,
      buildings: (cur.buildings ?? []).filter((b) => b.id !== id),
    }
    set({ env: nextEnv })
    try {
      await get().saveEnv(nextEnv)
    } catch {
      // keep local state
    }
  },

  setSpawnPosition: async (pos, persist = false) => {
    const cur = get().env
    const nextEnv: EnvironmentSpec = {
      ...cur,
      spawn_position: pos,
    }
    set({ env: nextEnv })
    if (persist) {
      try {
        await get().saveEnv(nextEnv)
      } catch {
        // keep local state
      }
    }
  },

  setRLConfig: (rlConfig) => set({ rlConfig }),
  saveRLConfig: async (rlConfig) => {
    set({ rlConfig })
    const saved = await api.updateRLConfig(rlConfig)
    set({
      rlConfig: {
        ...DEFAULT_RL_CONFIG,
        ...saved,
        reward: normalizeRewardConfig(saved.reward),
        domain_randomization: {
          ...DEFAULT_DOMAIN_RANDOMIZATION,
          ...(saved.domain_randomization ?? {}),
        },
      },
    })
    get().refreshControlStatus().catch(() => {})
    get().refreshModelCatalog().catch(() => {})
    return saved
  },
  setActiveRLJob: (activeRLJob) => set({ activeRLJob }),
  setEvalPolicy: (next) => set((s) => ({ evalPolicy: { ...s.evalPolicy, ...next } })),
  setControlStatus: (controlStatus) => set({ controlStatus }),
  refreshControlStatus: async () => {
    try {
      const controlStatus = await api.getControlStatus()
      set({ controlStatus })
      return controlStatus
    } catch {
      return null
    }
  },
  refreshModelCatalog: async () => {
    try {
      const modelCatalog = await api.getModelCatalog()
      const sorted = [...(modelCatalog.models ?? [])].sort(
        (a, b) => (b.param_count ?? 0) - (a.param_count ?? 0),
      )
      set({
        modelCatalog,
        rankedModels: sorted.length > 0 ? sorted : get().rankedModels,
      })
      return modelCatalog
    } catch {
      return null
    }
  },
  refreshRankedModels: async () => {
    try {
      const res = await fetch(apiUrl('/api/rl/models'))
      if (res.ok) {
        const data = (await res.json()) as
          | ModelCatalogEntry[]
          | {
              device_name?: string
              models?: ModelCatalogEntry[]
              items?: ModelCatalogEntry[]
            }
        const list = Array.isArray(data) ? data : (data.models ?? data.items ?? [])
        const deviceName =
          !Array.isArray(data) && typeof data.device_name === 'string'
            ? data.device_name
            : null
        const sorted = [...list].sort((a, b) => (b.param_count ?? 0) - (a.param_count ?? 0))
        if (sorted.length > 0) {
          set({ rankedModels: sorted, rankedModelsDeviceName: deviceName })
          return sorted
        }
      }
      const fallback = await api.getRankedRLModels()
      const sorted = [...fallback].sort((a, b) => (b.param_count ?? 0) - (a.param_count ?? 0))
      if (sorted.length > 0) {
        set({ rankedModels: sorted, rankedModelsDeviceName: null })
        return sorted
      }
      return get().rankedModels
    } catch {
      return get().rankedModels
    }
  },
  refreshRewardProfiles: async () => {
    try {
      const list = await api.getRewardProfiles()
      if (list.length > 0) {
        set({ rewardProfiles: list })
        return list
      }
      return get().rewardProfiles
    } catch {
      return get().rewardProfiles
    }
  },
  validateHardwareRealism: async (overrideModelId) => {
    const { robot, rlConfig, rankedModels, computeTarget, simFrame } = get()
    const modelId =
      overrideModelId ??
      rlConfig.selected_model_id ??
      rlConfig.policy_type ??
      'edge_mlp'
    const localVal = evaluateHardwareRealismClient({
      robot,
      rlConfig,
      models: rankedModels,
      selectedModelId: modelId,
      executionTarget: computeTarget,
      thermalThrottleFactor:
        simFrame?.thermal?.compute_throttle_factor ??
        simFrame?.state?.thermal?.compute_throttle_factor ??
        1.0,
    })
    set({ hardwareValidation: localVal, computeBudget: localVal.budget })

    try {
      const res = await fetch(apiUrl('/api/rl/validate-config'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          robot,
          edge_target: robot.edge_target,
          rl_config: { ...rlConfig, selected_model_id: modelId },
          model_id: modelId,
          execution_target: computeTarget,
        }),
      })
      if (res.status !== 404 && res.status !== 405) {
        const data = (await res.json().catch(() => null)) as Record<string, unknown> | null
        if (data) {
          const body =
            typeof data.detail === 'object' && data.detail !== null
              ? (data.detail as Record<string, unknown>)
              : data
          const valid =
            res.ok && body.valid !== false && body.rejected !== true && body.ok !== false
          const warnings = Array.isArray(body.warnings)
            ? body.warnings.map((w) => String(w))
            : localVal.warnings ?? []
          const rawFitLevel = body.fit_level
          const fitLevel: FitLevel =
            rawFitLevel === 'fit' || rawFitLevel === 'barely_fit' || rawFitLevel === 'not_fit'
              ? rawFitLevel
              : !valid
                ? 'not_fit'
                : warnings.length > 0
                  ? 'barely_fit'
                  : 'fit'
          const fitLabel =
            typeof body.fit_label === 'string' && body.fit_label
              ? body.fit_label
              : fitLevel === 'fit'
                ? 'Fit'
                : fitLevel === 'barely_fit'
                  ? 'Barely Fit'
                  : 'Not Fit'
          const rawRatios =
            body.fit_ratios && typeof body.fit_ratios === 'object'
              ? (body.fit_ratios as Partial<FitRatios>)
              : null
          const fitRatios: FitRatios | undefined =
            rawRatios &&
            typeof rawRatios.vram_ratio === 'number' &&
            typeof rawRatios.tops_ratio === 'number' &&
            typeof rawRatios.latency_ratio === 'number' &&
            typeof rawRatios.tdp_ratio === 'number'
              ? {
                  vram_ratio: rawRatios.vram_ratio,
                  tops_ratio: rawRatios.tops_ratio,
                  latency_ratio: rawRatios.latency_ratio,
                  tdp_ratio: rawRatios.tdp_ratio,
                }
              : localVal.fit_ratios
          const rawIssues = Array.isArray(body.issues)
            ? (body.issues as HardwareRealismValidation['issues'])
            : Array.isArray(body.violations)
              ? (body.violations as Record<string, unknown>[]).map((v) => ({
                  code: String(v.code ?? 'violation'),
                  severity: 'error' as const,
                  metric: String(v.metric ?? 'constraint'),
                  message: String(v.message ?? body.reason ?? 'Hardware constraint violated'),
                  required:
                    typeof v.required === 'number' || typeof v.required === 'string'
                      ? v.required
                      : undefined,
                  available:
                    typeof v.available === 'number' || typeof v.available === 'string'
                      ? v.available
                      : undefined,
                }))
              : []
          const rawRecs = Array.isArray(body.recommended_model_ids)
            ? body.recommended_model_ids
            : Array.isArray(body.compatible_models)
              ? body.compatible_models
              : []
          const recIds = rawRecs
            .map((entry) =>
              typeof entry === 'string'
                ? entry
                : entry && typeof entry === 'object' && 'model_id' in entry
                  ? String((entry as { model_id: unknown }).model_id)
                  : '',
            )
            .filter(Boolean)
          const mergedBudget =
            (body.budget ?? body.compute_budget) as ComputeBudgetSummary | undefined ??
            localVal.budget
          const isNotFit = fitLevel === 'not_fit'
          const merged: HardwareRealismValidationWithFit = {
            ...localVal,
            valid: !isNotFit,
            rejected: isNotFit,
            status: isNotFit ? 'rejected' : fitLevel === 'barely_fit' ? 'warning' : 'compatible',
            fit_level: fitLevel,
            fit_label: fitLabel,
            fit_ratios: fitRatios,
            warnings,
            reason: String(
              body.reason ??
                body.message ??
                body.error ??
                localVal.reason,
            ),
            bottleneck: (body.bottleneck as string | null) ?? localVal.bottleneck ?? null,
            issues: rawIssues.length ? rawIssues : localVal.issues,
            recommended_model_ids: recIds.length ? recIds : localVal.recommended_model_ids,
            budget: mergedBudget,
            deployment_target: body.deployment_target as HardwareRealismValidation['deployment_target'],
          }
          set({ hardwareValidation: merged, computeBudget: mergedBudget })
          return merged
        }
      }
    } catch {
      // Keep deterministic client validation when backend endpoint is unavailable
    }
    return localVal
  },
  setComputeTarget: (computeTarget) => {
    set((s) => ({
      computeTarget,
      rlConfig: { ...s.rlConfig, execution_target: computeTarget },
    }))
    get().validateHardwareRealism().catch(() => {})
  },
  setSshConfig: (sshConfig) => set({ sshConfig }),
  setSshRemoteStatus: (patch) =>
    set((s) => ({ sshRemoteStatus: { ...s.sshRemoteStatus, ...patch } })),
  refreshSshStatus: async () => {
    try {
      const raw = await api.sshStatus()
      const next: SSHRemoteStatus = {
        ...get().sshRemoteStatus,
        connected: Boolean(raw.connected ?? raw.running ?? get().sshRemoteStatus.connected),
        running: Boolean(raw.running ?? raw.status === 'running'),
        pure_remote: raw.execution_mode === 'remote_ssh',
        zero_local_compute: raw.local_compute_pct === 0,
        host: typeof raw.host === 'string' ? raw.host : get().sshConfig.host,
        remote_gpu: typeof raw.remote_gpu === 'string' ? raw.remote_gpu : get().sshRemoteStatus.remote_gpu,
        remote_step: typeof raw.remote_step === 'number' ? raw.remote_step : get().sshRemoteStatus.remote_step,
        remote_episode:
          typeof raw.remote_episode === 'number' ? raw.remote_episode : get().sshRemoteStatus.remote_episode,
        streamed_frames:
          typeof raw.streamed_frames === 'number' ? raw.streamed_frames : get().sshRemoteStatus.streamed_frames,
        imported_transitions:
          typeof raw.imported_transitions === 'number'
            ? raw.imported_transitions
            : get().sshRemoteStatus.imported_transitions,
        message: typeof raw.message === 'string' ? raw.message : get().sshRemoteStatus.message,
      }
      set({ sshRemoteStatus: next })
      return next
    } catch {
      return null
    }
  },
  setEarthThermal: (earthThermal) => {
    const direction = earthThermal.wind_direction_deg
    const wind = earthThermal.wind_mps
    const fromNorth = direction === undefined ? null : direction * Math.PI / 180
    const speed = earthThermal.wind_speed_mps
    const nextWind: [number, number, number] = wind && Math.abs(Math.hypot(wind[0], wind[1]) - speed) < 0.1
      ? wind
      : fromNorth === null
        ? [speed, 0, wind?.[2] ?? 0]
        : [-speed * Math.sin(fromNorth), -speed * Math.cos(fromNorth), wind?.[2] ?? 0]
    const conditions = { ...earthThermal, local_solar_hour: earthThermal.time_of_day_hours, wind_mps: nextWind }
    set((s) => ({
      earthThermal: conditions,
      timeOfDayHours: earthThermal.time_of_day_hours,
      env: {
        ...s.env,
        earth_thermal: conditions,
        physics: {
          ...s.env.physics,
          temperature_c: earthThermal.ambient_temp_c,
          humidity_pct: earthThermal.humidity_pct,
          pressure_hpa: earthThermal.pressure_hpa,
          air_density_kgm3: earthThermal.air_density_kgm3,
          solar_irradiance_wm2: earthThermal.solar_irradiance_wm2,
          albedo: earthThermal.albedo,
          elevation_m: earthThermal.elevation_m,
          wind_mps: nextWind,
        },
      },
    }))
  },
  fetchEarthThermal: async (params) => {
    let resolved: EarthThermalConditions
    try {
      const live = await api.getEarthThermal(params)
      resolved = {
        ...computeOfflineEarthThermal(params),
        ...live,
        location_name: live.location_name || params.location_name || `${params.lat.toFixed(2)}°, ${params.lon.toFixed(2)}°`,
      }
    } catch {
      resolved = computeOfflineEarthThermal(params)
    }
    get().setEarthThermal(resolved)
    return resolved
  },
  resetLocalSimStateImmediate: (resetSnapshot) => {
    const { env, robot, simFrame } = get()
    const spawn = env.spawn_position ?? [0, 0, 2.5]
    const cleanState: SimStateSnapshot = resetSnapshot ?? {
      t: 0,
      position: [spawn[0] ?? 0, spawn[1] ?? 0, spawn[2] ?? 2.5],
      velocity: [0, 0, 0],
      acceleration: [0, 0, 0],
      quaternion: [1, 0, 0, 0],
      angular_velocity: [0, 0, 0],
      actuator_outputs: new Array(Math.max(4, robot.actuators.length)).fill(0),
      motor_rpms: new Array(Math.max(4, robot.actuators.length)).fill(0),
      battery_voltage_v: robot.battery.max_voltage_v ?? 16.8,
      battery_soc: 1.0,
      power_w: (robot.battery.avionics_power_w ?? 8) + (robot.battery.compute_power_w ?? 10),
      wind_mps: [...(env.physics.wind_mps ?? [0, 0, 0])] as [number, number, number],
      lidar_ranges: [],
      min_lidar_m: robot.sensors.lidar_max_range_m ?? 25,
      dist_goal_m: 0,
      goal_index: 0,
      goal_position: env.waypoints?.[0] ?? [0, 0, 5],
      crashed: false,
      crash_reason: '',
      in_water: false,
      grounded: false,
      gps_jammed: false,
      failed_motors: [],
    }
    const cleanFrame: SimFrame = {
      type: 'sim_frame',
      mode: 'stopped',
      control_source: 'idle',
      step: 0,
      episode: 0,
      episode_step: 0,
      reward: 0,
      episode_reward: 0,
      total_transitions: simFrame?.total_transitions ?? 0,
      human_transitions: simFrame?.human_transitions ?? 0,
      policy_loss: 0,
      value_loss: 0,
      bc_loss: 0,
      state: cleanState,
      active_incidents: [],
      events: [],
      lidar_rays_world: [],
      trajectory: [],
      fps: 0,
    }
    set({
      stopGuardUntilMs: Date.now() + 900,
      simFrame: cleanFrame,
      metricsHistory: [],
      activeRLJob: null,
      evalPolicy: { active: false, artifact_path: null, policy_type: null },
      manualControlState: { ...DEFAULT_MANUAL_CONTROL },
    })
  },
  stopTrainingAndReset: async () => {
    get().resetLocalSimStateImmediate()
    const res = await api.stopRL()
    const remote = res.remote_stopped as { stopped?: boolean; error?: string } | null | undefined
    if (remote?.stopped) {
      set((s) => ({
        sshRemoteStatus: {
          ...s.sshRemoteStatus,
          running: false,
          message: 'Remote training stopped',
        },
      }))
    } else if (remote?.stopped === false) {
      void get().refreshSshStatus()
      throw new Error(remote.error || 'Could not stop remote training.')
    }
    const maybeState =
      res && typeof res.state === 'object' && res.state !== null
        ? (res.state as SimStateSnapshot)
        : null
    if (maybeState) {
      get().resetLocalSimStateImmediate(maybeState)
    }
    get().refreshDatasetSummary().catch(() => {})
    get().refreshControlStatus().catch(() => {})
    return res
  },
  selectModel: async (req) => {
    const res = await api.selectModel(req)
    const curCatalog = get().modelCatalog
    const curCfg = get().rlConfig
    const nextPolicyType =
      asValidPolicyType(res.rl_status?.policy_type) ??
      asValidPolicyType(res.decision.model_id) ??
      curCfg.policy_type
    set({
      metricsHistory: [],
      evalPolicy: { active: false, artifact_path: null, policy_type: null },
      modelCatalog: curCatalog
        ? {
            ...curCatalog,
            hardware: res.hardware ?? curCatalog.hardware,
            current_selection: res.decision,
          }
        : null,
      rlConfig: {
        ...curCfg,
        model_selection_mode: res.selection_mode,
        selected_model_id:
          res.selection_mode === 'explicit' ? res.decision.model_id : null,
        policy_type: nextPolicyType,
      },
    })
    get().refreshControlStatus().catch(() => {})
    get().refreshModelCatalog().catch(() => {})
    get().validateHardwareRealism(res.decision.model_id).catch(() => {})
    return res
  },

  ingestSimFrame: (frame) => {
    set((s) => {
      // Ignore stale in-flight training WS frames right after Stop & Reset (Req #5)
      if (Date.now() < s.stopGuardUntilMs && frame.mode === 'training') {
        return {}
      }
      const nextGuard = frame.mode !== 'training' ? 0 : s.stopGuardUntilMs
      const prev = s.metricsHistory
      const last = prev[prev.length - 1]
      const shouldAppend =
        frame.mode === 'training' &&
        (!last || frame.step !== last.step || frame.episode !== last.episode)
      let metricsHistory = prev
      if (shouldAppend) {
        const pt: MetricsPoint = {
          step: frame.step,
          episode: frame.episode,
          reward: Number(frame.reward ?? 0),
          episodeReward: Number(frame.episode_reward ?? 0),
          policyLoss: Number(frame.policy_loss ?? 0),
          valueLoss: Number(frame.value_loss ?? 0),
          bcLoss: Number(frame.bc_loss ?? 0),
          fps: Number(frame.fps ?? 0),
        }
        metricsHistory =
          prev.length >= MAX_METRICS_POINTS ? [...prev.slice(-(MAX_METRICS_POINTS - 1)), pt] : [...prev, pt]
      }
      return { simFrame: frame, metricsHistory, stopGuardUntilMs: nextGuard }
    })
  },

  clearMetricsHistory: () => set({ metricsHistory: [] }),

  setManualControlState: (next) =>
    set((s) => ({ manualControlState: { ...s.manualControlState, ...next } })),

  setWsConnection: (wsConnection, wsConnected) => set({ wsConnection, wsConnected }),

  sendWsMessage: (payload) => {
    const ws = get().wsConnection
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload))
      return true
    }
    return false
  },

  setAIStatus: (aiStatus) => set({ aiStatus }),
  refreshAIStatus: async () => {
    try {
      const aiStatus = await api.getAIStatus()
      set({ aiStatus })
    } catch {
      // keep existing status
    }
  },

  setAIProgress: (progress) =>
    set((s) => ({ aiProgress: { ...s.aiProgress, ...progress } })),


  setDatasetSummary: (datasetSummary) => set({ datasetSummary }),
  refreshDatasetSummary: async () => {
    try {
      const summary = await api.getDatasetSummary()
      set({ datasetSummary: summary })
    } catch {
      // silent
    }
  },
  setDatasetIntegrity: (datasetIntegrity) => set({ datasetIntegrity }),
  checkDatasetIntegrity: async () => {
    const report = await api.getDatasetIntegrity()
    set({ datasetIntegrity: report })
    return report
  },
  setDatasetInitialTab: (datasetInitialTab) => set({ datasetInitialTab }),
  openDatasetTab: (tab) => set({ datasetInitialTab: tab, activeStage: 'dataset', mapPickerOpen: false }),
  setHistoryCount: (historyCount) => set({ historyCount }),
  setUserDatasetsCount: (userDatasetsCount) => set({ userDatasetsCount }),
  startNewSimulation: async (req) => {
    const res = await api.newSimulation({
      archive_current: true,
      clear_dataset: true,
      reset_robot_pose: true,
      ...req,
    })
    set({
      metricsHistory: [],
      simFrame: null,
      evalPolicy: { active: false, artifact_path: null, policy_type: null },
      datasetIntegrity: null,
    })
    await Promise.allSettled([
      get().refreshDatasetSummary(),
      get().refreshControlStatus(),
      api.listHistory().then((h) => set({ historyCount: h?.count ?? h?.entries?.length ?? 0 })),
    ])
    return res.status ?? {}
  },
  restoreHistoryRun: async (runId) => {
    const res = await api.restoreHistory(runId)
    const patch: Partial<DroneLabState> = {
      metricsHistory: [],
      evalPolicy: { active: false, artifact_path: null, policy_type: null },
      datasetIntegrity: null,
    }
    if (res.robot) patch.robot = res.robot
    if (res.environment) patch.env = res.environment
    if (res.rl_config) {
      patch.rlConfig = {
        ...DEFAULT_RL_CONFIG,
        ...res.rl_config,
        reward: normalizeRewardConfig(res.rl_config.reward),
        domain_randomization: {
          ...DEFAULT_DOMAIN_RANDOMIZATION,
          ...(res.rl_config.domain_randomization ?? {}),
        },
      }
    }
    set(patch)
    await Promise.allSettled([
      api.getActiveRobot().then((r) => set({ robot: r })),
      api.getActiveEnv().then((e) => set({ env: e })),
      api.getRLConfig().then((cfg) =>
        set({
          rlConfig: {
            ...DEFAULT_RL_CONFIG,
            ...cfg,
            reward: normalizeRewardConfig(cfg.reward),
            domain_randomization: {
              ...DEFAULT_DOMAIN_RANDOMIZATION,
              ...(cfg.domain_randomization ?? {}),
            },
          },
        }),
      ),
      get().refreshDatasetSummary(),
      get().refreshControlStatus(),
      api.listHistory().then((h) => set({ historyCount: h?.count ?? h?.entries?.length ?? 0 })),
    ])
    return res
  },

  triggerIncidentLive: async (incident) => {
    const payload: { incident_id?: string; incident_type?: IncidentType } = {}
    if (typeof incident === 'string') {
      payload.incident_type = incident
    } else if (incident) {
      payload.incident_id = incident.id
      payload.incident_type = incident.type
    }
    const sent = get().sendWsMessage({ type: 'trigger_incident', ...payload })
    if (!sent) {
      await api.triggerIncident(payload)
    }
  },

  resetEpisodeLive: () => {
    get().sendWsMessage({ type: 'reset_episode' })
  },

  bootstrap: async () => {
    const results = await Promise.allSettled([
      api.health(),
      api.getActiveRobot(),
      api.getRobotCatalogWithFamilies(),
      api.getActiveEnv(),
      api.getEnvPresets(),
      api.getRLConfig(),
      api.getAIStatus(),
      api.getDatasetSummary(),
      realworldApi.getCapabilities(),
      realworldApi.listScenes(),
      api.getControlStatus(),
      api.getModelCatalog(),
      api.listHistory(),
      api.listUserDatasets(),
      api.getRankedRLModels(),
      api.getRewardProfiles(),
    ])
    const patch: Partial<DroneLabState> = { backendError: null }
    if (results[0].status === 'fulfilled') patch.health = results[0].value
    if (results[1].status === 'fulfilled' && results[1].value) patch.robot = results[1].value
    if (results[2].status === 'fulfilled') {
      patch.catalog = results[2].value.robots
      patch.robotFamilies = results[2].value.families
    }
    if (results[3].status === 'fulfilled' && results[3].value) patch.env = results[3].value
    if (results[4].status === 'fulfilled') patch.presets = results[4].value
    if (results[5].status === 'fulfilled' && results[5].value) {
      const rawCfg = results[5].value
      patch.rlConfig = {
        ...DEFAULT_RL_CONFIG,
        ...rawCfg,
        reward: normalizeRewardConfig(rawCfg.reward),
        domain_randomization: {
          ...DEFAULT_DOMAIN_RANDOMIZATION,
          ...(rawCfg.domain_randomization ?? {}),
        },
      }
    }
    if (results[6].status === 'fulfilled' && results[6].value) patch.aiStatus = results[6].value
    if (results[7].status === 'fulfilled' && results[7].value) patch.datasetSummary = results[7].value
    if (results[8].status === 'fulfilled' && results[8].value) patch.geoCapabilities = results[8].value
    if (results[9].status === 'fulfilled' && results[9].value) patch.recentRealWorldScenes = results[9].value
    if (results[10].status === 'fulfilled' && results[10].value) patch.controlStatus = results[10].value
    if (results[11].status === 'fulfilled' && results[11].value) patch.modelCatalog = results[11].value
    if (results[12].status === 'fulfilled' && results[12].value) {
      patch.historyCount = results[12].value.count ?? results[12].value.entries?.length ?? 0
    }
    if (results[13].status === 'fulfilled' && results[13].value) {
      patch.userDatasetsCount = results[13].value.count ?? results[13].value.datasets?.length ?? 0
    }
    if (results[14].status === 'fulfilled' && results[14].value?.length) {
      patch.rankedModels = [...results[14].value].sort(
        (a, b) => (b.param_count ?? 0) - (a.param_count ?? 0),
      )
    }
    if (results[15].status === 'fulfilled' && results[15].value?.length) {
      patch.rewardProfiles = results[15].value
    }
    if (patch.env?.earth_thermal) {
      patch.earthThermal = patch.env.earth_thermal
    }

    const allFailed = results.slice(0, 4).every((r) => r.status === 'rejected')
    if (allFailed && !isFixtureModeEnabled()) {
      patch.backendError = API_BASE
        ? `Backend server unreachable at ${API_BASE} — showing local defaults.`
        : 'Backend server unreachable on :8420 — showing local defaults.'
    }
    set(patch)

    // Auto-load ?rwfixture=1 demo scene on app boot for offline testing
    if (isFixtureModeEnabled()) {
      try {
        await get().loadRealWorldScene(FIXTURE_SCENE_ID)
        set({ activeStage: 'world' })
      } catch {
        // ignore
      }
      return
    }

    // If backend active environment is already a real-world scene, hydrate its 3D data
    const activeEnv = patch.env ?? get().env
    if (activeEnv.source === 'real_world_map' && activeEnv.real_world_scene_id) {
      get().loadRealWorldScene(activeEnv.real_world_scene_id, false).catch(() => {})
    }
    get().validateHardwareRealism().catch(() => {})
  },
}))

// Clicking Stop in TopBar or Model
// immediately stops local polling/jobs and resets viewport telemetry & trajectory.
registerStopRLHooks({
  beforeStop: () => {
    useDroneLabStore.getState().resetLocalSimStateImmediate()
  },
  afterStop: (res) => {
    const maybeState =
      res && typeof res.state === 'object' && res.state !== null
        ? (res.state as SimStateSnapshot)
        : null
    if (maybeState) {
      useDroneLabStore.getState().resetLocalSimStateImmediate(maybeState)
    }
  },
})
