import { create } from 'zustand'
import { api } from '@/lib/api'
import type {
  AIChatMessage,
  AIProgressEvent,
  AIStatus,
  CameraMode,
  DatasetSummary,
  DebugGizmos,
  EnvironmentSpec,
  HealthResponse,
  IncidentSpec,
  IncidentType,
  ManualControlState,
  MetricsPoint,
  RLConfig,
  RobotSpec,
  ShaderMode,
  SimFrame,
  StageId,
} from '@/types/dronelab'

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
  max_episode_steps: 500,
  num_episodes: 1000,
  target_sim_hz: 30,
  device: 'auto',
  bc_coef: 1.5,
  human_override_enabled: true,
  seed: 42,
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
    preset_name: 'balanced_flight',
  },
}

export const DEFAULT_AI_STATUS: AIStatus = {
  mode: 'triad',
  active_provider: 'triad',
  active_model: 'Triad (Nemotron + Muse + DeepSeek)',
  triad: {
    nemotron_ultra: {
      configured: false,
      model: 'nvidia/nemotron-3-ultra-550b-a55b',
      provider: 'nvidia',
      label: 'Nemotron Ultra',
    },
    muse_ember: {
      configured: false,
      model: 'meta/muse-ember-1.1',
      provider: 'openrouter',
      label: 'Meta Muse Ember 1.1',
    },
    deepseek_flash: {
      configured: false,
      model: 'deepseek/deepseek-v4.1-flash',
      provider: 'openrouter',
      label: 'DeepSeek-V4.1-Flash',
    },
  },
  providers: {},
  oauth: {},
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
  com: true,
  inertia: true,
  thrust: true,
  velocity: true,
  lidar: true,
  trail: true,
  caliper: false,
}

const MAX_METRICS_POINTS = 240

export interface DroneLabState {
  // Navigation & Viewport
  activeStage: StageId
  mapPickerOpen: boolean
  shaderMode: ShaderMode
  cameraMode: CameraMode
  showFpvPip: boolean
  debugGizmos: DebugGizmos

  // Core data
  health: HealthResponse | null
  robot: RobotSpec
  catalog: RobotSpec[]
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
  aiMessages: AIChatMessage[]
  aiProgress: AIProgressEvent

  // Dataset
  datasetSummary: DatasetSummary | null

  // UI feedback
  backendError: string | null
  leftPanelOpen: boolean
  rightPanelOpen: boolean

  // Actions
  setActiveStage: (stage: StageId) => void
  setMapPickerOpen: (open: boolean) => void
  setShaderMode: (mode: ShaderMode) => void
  setCameraMode: (mode: CameraMode) => void
  setShowFpvPip: (show: boolean) => void
  toggleGizmo: (key: keyof DebugGizmos) => void
  setDebugGizmos: (gizmos: Partial<DebugGizmos>) => void
  setLeftPanelOpen: (open: boolean) => void
  setRightPanelOpen: (open: boolean) => void

  setRobot: (robot: RobotSpec) => void
  saveRobot: (robot: RobotSpec) => Promise<RobotSpec>
  setCatalog: (catalog: RobotSpec[]) => void

  setEnv: (env: EnvironmentSpec) => void
  saveEnv: (env: EnvironmentSpec) => Promise<EnvironmentSpec>
  setPresets: (presets: EnvironmentSpec[]) => void

  setRLConfig: (cfg: RLConfig) => void
  saveRLConfig: (cfg: RLConfig) => Promise<RLConfig>

  ingestSimFrame: (frame: SimFrame) => void
  clearMetricsHistory: () => void
  setManualControlState: (next: Partial<ManualControlState>) => void
  setWsConnection: (ws: WebSocket | null, connected: boolean) => void
  sendWsMessage: (payload: Record<string, unknown>) => boolean

  setAIStatus: (status: AIStatus) => void
  refreshAIStatus: () => Promise<void>
  setAIProgress: (progress: Partial<AIProgressEvent>) => void
  addAIMessage: (msg: AIChatMessage) => void
  updateAIMessage: (id: string, updater: (prev: AIChatMessage) => AIChatMessage) => void
  clearAIMessages: () => void

  setDatasetSummary: (summary: DatasetSummary | null) => void
  refreshDatasetSummary: () => Promise<void>

  triggerIncidentLive: (incident?: IncidentSpec | IncidentType) => Promise<void>
  resetEpisodeLive: () => void
  bootstrap: () => Promise<void>
}

export const useDroneLabStore = create<DroneLabState>((set, get) => ({
  activeStage: 'device',
  mapPickerOpen: false,
  shaderMode: 'pbr',
  cameraMode: 'orbit',
  showFpvPip: false,
  debugGizmos: { ...DEFAULT_GIZMOS },

  health: null,
  robot: DEFAULT_ROBOT,
  catalog: [],
  env: DEFAULT_ENV,
  presets: [],
  rlConfig: DEFAULT_RL_CONFIG,

  simFrame: null,
  metricsHistory: [],
  manualControlState: { ...DEFAULT_MANUAL_CONTROL },
  wsConnection: null,
  wsConnected: false,

  aiStatus: DEFAULT_AI_STATUS,
  aiMessages: [],
  aiProgress: { ...DEFAULT_AI_PROGRESS },

  datasetSummary: null,
  backendError: null,
  leftPanelOpen: true,
  rightPanelOpen: true,

  setActiveStage: (activeStage) => set({ activeStage }),
  setMapPickerOpen: (mapPickerOpen) => set({ mapPickerOpen }),
  setShaderMode: (shaderMode) => set({ shaderMode }),
  setCameraMode: (cameraMode) => set({ cameraMode }),
  setShowFpvPip: (showFpvPip) => set({ showFpvPip }),
  toggleGizmo: (key) =>
    set((s) => ({ debugGizmos: { ...s.debugGizmos, [key]: !s.debugGizmos[key] } })),
  setDebugGizmos: (gizmos) => set((s) => ({ debugGizmos: { ...s.debugGizmos, ...gizmos } })),
  setLeftPanelOpen: (leftPanelOpen) => set({ leftPanelOpen }),
  setRightPanelOpen: (rightPanelOpen) => set({ rightPanelOpen }),

  setRobot: (robot) => set({ robot }),
  saveRobot: async (robot) => {
    set({ robot })
    const saved = await api.updateActiveRobot(robot)
    set({ robot: saved })
    return saved
  },
  setCatalog: (catalog) => set({ catalog }),

  setEnv: (env) => set({ env }),
  saveEnv: async (env) => {
    set({ env })
    const saved = await api.updateActiveEnv(env)
    set({ env: saved })
    return saved
  },
  setPresets: (presets) => set({ presets }),

  setRLConfig: (rlConfig) => set({ rlConfig }),
  saveRLConfig: async (rlConfig) => {
    set({ rlConfig })
    const saved = await api.updateRLConfig(rlConfig)
    set({ rlConfig: saved })
    return saved
  },

  ingestSimFrame: (frame) => {
    set((s) => {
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
      return { simFrame: frame, metricsHistory }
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

  addAIMessage: (msg) => set((s) => ({ aiMessages: [...s.aiMessages, msg] })),

  updateAIMessage: (id, updater) =>
    set((s) => ({
      aiMessages: s.aiMessages.map((m) => (m.id === id ? updater(m) : m)),
    })),

  clearAIMessages: () => set({ aiMessages: [] }),

  setDatasetSummary: (datasetSummary) => set({ datasetSummary }),
  refreshDatasetSummary: async () => {
    try {
      const summary = await api.getDatasetSummary()
      set({ datasetSummary: summary })
    } catch {
      // silent
    }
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
    } else {
      // Also hit REST so backend guarantees event logging even if ws lags
      api.triggerIncident(payload).catch(() => {})
    }
  },

  resetEpisodeLive: () => {
    get().sendWsMessage({ type: 'reset_episode' })
  },

  bootstrap: async () => {
    const results = await Promise.allSettled([
      api.health(),
      api.getActiveRobot(),
      api.getRobotCatalog(),
      api.getActiveEnv(),
      api.getEnvPresets(),
      api.getRLConfig(),
      api.getAIStatus(),
      api.getDatasetSummary(),
    ])
    const patch: Partial<DroneLabState> = { backendError: null }
    if (results[0].status === 'fulfilled') patch.health = results[0].value
    if (results[1].status === 'fulfilled' && results[1].value) patch.robot = results[1].value
    if (results[2].status === 'fulfilled') patch.catalog = results[2].value
    if (results[3].status === 'fulfilled' && results[3].value) patch.env = results[3].value
    if (results[4].status === 'fulfilled') patch.presets = results[4].value
    if (results[5].status === 'fulfilled' && results[5].value) patch.rlConfig = results[5].value
    if (results[6].status === 'fulfilled' && results[6].value) patch.aiStatus = results[6].value
    if (results[7].status === 'fulfilled' && results[7].value) patch.datasetSummary = results[7].value

    const allFailed = results.slice(0, 4).every((r) => r.status === 'rejected')
    if (allFailed) {
      patch.backendError = 'Backend server unreachable on :8420 — showing local defaults.'
    }
    set(patch)
  },
}))
