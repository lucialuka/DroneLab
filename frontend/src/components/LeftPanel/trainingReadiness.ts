import {
  evaluateModelFitLevel,
  type FitLevel,
  type HardwareRealismValidationWithFit,
} from './realismEngine'
import { DEFAULT_REWARD_PROFILES } from './rewardProfilesData'
import type {
  ComputeExecutionTarget,
  EnvironmentSpec,
  ModelCatalogEntry,
  RLConfig,
  PolicyType,
  RewardConfig,
  RewardProfileSpec,
  TrainingCaseId,
  RobotSpec,
  SSHConfig,
  SSHRemoteStatus,
} from '@/types/dronelab'
import type { RealWorldScene } from '@/types/realworld'

export type ReadinessGroup = 'robot' | 'environment' | 'model' | 'parameters'
export type ReadinessStatus = 'pass' | 'warn' | 'fail'

export interface ReadinessCheckItem {
  group: ReadinessGroup
  code: string
  status: ReadinessStatus
  message: string
}

export interface ReadinessGroupSummary {
  group: ReadinessGroup
  label: string
  status: ReadinessStatus
  failCount: number
  warnCount: number
}

export interface TrainingReadinessInput {
  robot: RobotSpec
  env: EnvironmentSpec
  realWorldScene?: RealWorldScene | null
  realWorldBuildJob?: {
    status?: string | null
    error?: string | null
    message?: string | null
  } | null
  rlConfig: RLConfig
  selectedModelId?: string | null
  hardwareValidation?: HardwareRealismValidationWithFit | null
  rankedModels?: ModelCatalogEntry[]
  computeTarget?: ComputeExecutionTarget
  sshConfig?: SSHConfig | null
  sshRemoteStatus?: SSHRemoteStatus | null
}

export interface TrainingReadinessResult {
  ready: boolean
  fit_level: FitLevel
  checks: ReadinessCheckItem[]
  blocking_issues: ReadinessCheckItem[]
  warnings: string[]
  groups: Record<ReadinessGroup, ReadinessGroupSummary>
  summary: string
}

const VALID_ALGORITHMS = new Set(['ppo', 'sac', 'td3', 'bc_dagger'])
const MULTIROTOR_CATEGORIES = new Set([
  'quadrotor_x',
  'quadrotor_plus',
  'hexarotor',
  'octorotor',
  'coaxial',
  'vtol_tiltrotor',
])
const GROUND_CATEGORIES = new Set(['ugv_rover', 'quadruped', 'humanoid'])
const GROUP_LABELS: Record<ReadinessGroup, string> = {
  robot: 'Robot',
  environment: 'World',
  model: 'Model',
  parameters: 'Params',
}

interface BathymetryLike {
  has_marine?: boolean
  ocean_fraction?: number
}

function isFinitePos(val: unknown): boolean {
  const f = Number(val)
  return Number.isFinite(f) && f > 0
}

function isAmphibious(robot: RobotSpec): boolean {
  const sp =
    robot.structure_profile && typeof robot.structure_profile === 'object'
      ? robot.structure_profile
      : {}
  return Boolean(sp.amphibious) || String(robot.name ?? '').toLowerCase().includes('amphibious')
}

function extractWaterProfile(
  env: EnvironmentSpec,
  realWorldScene?: RealWorldScene | null,
): { hasWater: boolean; oceanFraction: number } {
  const meta =
    env.source_metadata && typeof env.source_metadata === 'object'
      ? (env.source_metadata as Record<string, unknown>)
      : {}
  const bathyRaw =
    realWorldScene?.bathymetry ??
    (meta.bathymetry && typeof meta.bathymetry === 'object'
      ? (meta.bathymetry as BathymetryLike)
      : null)

  if (bathyRaw) {
    const oceanFrac = Number(bathyRaw.ocean_fraction ?? 0) || 0
    const hasMarine = Boolean(bathyRaw.has_marine) || oceanFrac > 0
    if (hasMarine) {
      return { hasWater: true, oceanFraction: Math.max(0, Math.min(1, oceanFrac)) }
    }
  }

  const hasWater = Boolean(env.physics?.water_enabled) || (env.water_zones?.length ?? 0) > 0
  if (!hasWater) return { hasWater: false, oceanFraction: 0 }

  let oceanFrac = 0
  const heights = env.terrain?.heights ?? []
  const waterLevel = Number(env.physics?.water_level_m ?? 0)
  if (env.physics?.water_enabled && heights.length > 0) {
    let below = 0
    for (const h of heights) {
      if (Number(h) < waterLevel - 0.05) below += 1
    }
    oceanFrac = below / heights.length
  } else if (env.water_zones?.length) {
    const bx = Math.max(1, Number(env.bounds_m?.[0] ?? 100))
    const by = Math.max(1, Number(env.bounds_m?.[1] ?? 100))
    const totalArea = bx * by
    let oceanArea = 0
    for (const wz of env.water_zones) {
      const kind = String(wz.kind ?? '').toLowerCase()
      if (kind === 'ocean' || kind === 'sea' || kind === 'marine' || kind === 'trench' || kind === 'basin') {
        if ((wz.size?.length ?? 0) >= 2) {
          oceanArea += Math.max(0, Number(wz.size[0])) * Math.max(0, Number(wz.size[1]))
        }
      }
    }
    oceanFrac = Math.max(oceanFrac, Math.min(1, oceanArea / totalArea))
  }

  const domain = String(meta.domain ?? '').toLowerCase()
  if (
    (domain === 'marine' || domain === 'ocean' || domain === 'underwater') &&
    oceanFrac < 0.95 &&
    env.physics?.water_enabled
  ) {
    const maxH = heights.length > 0 ? Math.max(...heights.map(Number)) : -Infinity
    if ((env.buildings?.length ?? 0) === 0 && (heights.length === 0 || maxH < waterLevel)) {
      oceanFrac = 1.0
    }
  }

  return { hasWater: true, oceanFraction: Math.max(0, Math.min(1, oceanFrac)) }
}

function estimateHoverTwrFallback(robot: RobotSpec): number {
  const massKg = Number(robot.mass_kg)
  if (!Number.isFinite(massKg) || massKg <= 0) return 0
  let totalThrustN = 0
  for (const act of robot.actuators ?? []) {
    if (act.type !== 'rotor' && act.type !== 'thruster') continue
    const omega = (Number(act.max_rpm ?? 0) * 2 * Math.PI) / 60
    totalThrustN += Number(act.thrust_coeff_kt ?? 0) * omega * omega
  }
  return totalThrustN / (massKg * 9.80665)
}

/**
 * Fix #1 — Client-side mirror of `backend/rl/readiness.py`.
 * Validates robot, environment (including domain match), model 3-level fit
 * (allowing both `fit` and `barely_fit`, blocking only `not_fit`), and RL params.
 */
export function evaluateTrainingReadiness(
  input: TrainingReadinessInput,
): TrainingReadinessResult {
  const {
    robot,
    env,
    realWorldScene,
    realWorldBuildJob,
    rlConfig,
    selectedModelId,
    hardwareValidation,
    rankedModels = [],
    computeTarget,
    sshConfig,
    sshRemoteStatus,
  } = input

  const checks: ReadinessCheckItem[] = []
  const warnings: string[] = []

  const add = (group: ReadinessGroup, code: string, status: ReadinessStatus, message: string) => {
    // Req #10: Advisory only — never block Start Online RL anywhere.
    const advisoryStatus: ReadinessStatus = status === 'fail' ? 'warn' : status
    const item: ReadinessCheckItem = { group, code, status: advisoryStatus, message }
    checks.push(item)
    if (advisoryStatus === 'warn') warnings.push(message)
  }

  // ------------------------------------------------------------------
  // Group 1: Robot hardware integrity
  // ------------------------------------------------------------------
  if (!String(robot.id ?? '').trim()) {
    add('robot', 'missing_robot_id', 'fail', 'Robot id is missing.')
  } else {
    add('robot', 'robot_id', 'pass', `Robot '${robot.id}' selected.`)
  }

  if (!isFinitePos(robot.mass_kg)) {
    add('robot', 'invalid_mass', 'fail', `Robot mass_kg must be > 0 (got ${String(robot.mass_kg)}).`)
  } else {
    add('robot', 'mass', 'pass', `Mass ${Number(robot.mass_kg).toFixed(3)} kg valid.`)
  }

  const dims = robot.dimensions_m ?? []
  if (dims.length < 3 || !dims.slice(0, 3).every(isFinitePos)) {
    add(
      'robot',
      'invalid_dimensions',
      'fail',
      'Robot dimensions_m must contain 3 positive finite values.',
    )
  } else {
    add('robot', 'dimensions', 'pass', 'Robot dimensions valid.')
  }

  if ((robot.actuators?.length ?? 0) < 1) {
    add('robot', 'missing_actuators', 'fail', 'Robot must define at least one actuator.')
  } else {
    add('robot', 'actuators', 'pass', `${robot.actuators.length} actuator(s) configured.`)
  }

  const batt = robot.battery
  const battOk =
    Number(batt?.cells_s ?? 0) >= 1 &&
    isFinitePos(batt?.capacity_mah) &&
    isFinitePos(batt?.nominal_voltage_v)
  if (!battOk) {
    add(
      'robot',
      'invalid_battery',
      'fail',
      'Battery requires cells_s >= 1, capacity_mah > 0, and nominal_voltage_v > 0.',
    )
  } else {
    add('robot', 'battery', 'pass', `Battery ${batt.cells_s}S ${Math.round(batt.capacity_mah)}mAh valid.`)
  }

  const et = robot.edge_target
  const etOk =
    Boolean(String(et?.device_name ?? '').trim()) &&
    isFinitePos(et?.tops) &&
    isFinitePos(et?.vram_mb) &&
    Number(et?.target_hz ?? 0) >= 1
  if (!etOk) {
    add(
      'robot',
      'invalid_edge_target',
      'fail',
      'Onboard edge_target requires device name, tops > 0, vram_mb > 0, and target_hz >= 1.',
    )
  } else {
    add('robot', 'edge_target', 'pass', `Compute target '${et.device_name}' (${et.tops} TOPS) valid.`)
  }

  if (MULTIROTOR_CATEGORIES.has(robot.category)) {
    const dmTwr = robot.derived_metrics?.hover_twr
    const hoverTwr =
      typeof dmTwr === 'number' && Number.isFinite(dmTwr) && dmTwr > 0
        ? dmTwr
        : estimateHoverTwrFallback(robot)
    if (!Number.isFinite(hoverTwr) || hoverTwr < 1.05) {
      add(
        'robot',
        'insufficient_hover_twr',
        'fail',
        `Aerial multirotor '${robot.name}' has hover_twr=${hoverTwr.toFixed(2)} (< 1.05 required to lift off).`,
      )
    } else {
      add('robot', 'hover_twr', 'pass', `Hover TWR ${hoverTwr.toFixed(2)} >= 1.05.`)
    }
  }

  // ------------------------------------------------------------------
  // Group 2: Environment & domain compatibility
  // ------------------------------------------------------------------
  if (!String(env.id ?? '').trim()) {
    add('environment', 'missing_env_id', 'fail', 'Environment id is missing.')
  } else {
    add('environment', 'env_id', 'pass', `Environment '${env.id}' selected.`)
  }

  const bounds = env.bounds_m ?? []
  let hx = 0
  let hy = 0
  if (bounds.length < 3 || !bounds.slice(0, 3).every(isFinitePos)) {
    add(
      'environment',
      'invalid_bounds',
      'fail',
      'Environment bounds_m must contain 3 positive finite values.',
    )
  } else {
    hx = Number(bounds[0]) * 0.5
    hy = Number(bounds[1]) * 0.5
    add('environment', 'bounds', 'pass', `Bounds ${bounds[0].toFixed(0)}×${bounds[1].toFixed(0)}×${bounds[2].toFixed(0)} m valid.`)
  }

  const hasScene = Boolean(String(env.real_world_scene_id ?? '').trim())
  const hasTerrain =
    Boolean(env.terrain) &&
    Number(env.terrain.grid_size ?? 0) >= 2 &&
    isFinitePos(env.terrain.size_m) &&
    (env.terrain.heights?.length ?? 0) >= 4
  if (!hasScene && !hasTerrain) {
    add(
      'environment',
      'missing_terrain',
      'fail',
      'Environment must provide terrain heightfield data or a real_world_scene_id.',
    )
  } else {
    add('environment', 'terrain', 'pass', 'Terrain / real-world scene data present.')
  }

  if (realWorldBuildJob) {
    const status = String(realWorldBuildJob.status ?? '').toLowerCase()
    if (status === 'queued' || status === 'running') {
      add('environment', 'scene_build_in_progress', 'fail', 'Real-world scene build is still running.')
    } else if (status === 'error') {
      add(
        'environment',
        'scene_build_error',
        'fail',
        realWorldBuildJob.error || 'Real-world scene build failed.',
      )
    }
  }

  if (rlConfig.task !== 'flight_control' && (env.waypoints?.length ?? 0) < 1) {
    add(
      'environment',
      'missing_waypoints',
      'fail',
      `Task '${rlConfig.task ?? 'waypoint_nav'}' requires at least 1 waypoint.`,
    )
  } else {
    add('environment', 'waypoints', 'pass', `${env.waypoints?.length ?? 0} waypoint(s) ready.`)
  }

  const sp = env.spawn_position ?? []
  const spawnFinite = sp.length >= 3 && sp.slice(0, 3).every((v) => Number.isFinite(Number(v)))
  if (!spawnFinite) {
    add('environment', 'invalid_spawn', 'fail', 'Environment spawn_position must contain 3 finite numbers.')
  } else if (hx > 0 && hy > 0 && (Math.abs(Number(sp[0])) > hx + 1e-6 || Math.abs(Number(sp[1])) > hy + 1e-6)) {
    add(
      'environment',
      'spawn_out_of_bounds',
      'fail',
      `Spawn position (${Number(sp[0]).toFixed(1)}, ${Number(sp[1]).toFixed(1)}) lies outside bounds ±(${hx.toFixed(1)}, ${hy.toFixed(1)}) m.`,
    )
  } else {
    add('environment', 'spawn_position', 'pass', 'Spawn position inside environment bounds.')
  }

  const { hasWater, oceanFraction } = extractWaterProfile(env, realWorldScene)
  if ((robot.category === 'auv_underwater' || robot.category === 'usv_surface')) {
    if (!hasWater) {
      add(
        'environment',
        'marine_requires_water',
        'fail',
        `Underwater robot '${robot.name}' requires an ocean or water environment.`,
      )
    } else {
      add('environment', 'domain_compatibility', 'pass', 'Water environment compatible with AUV.')
    }
  } else if (GROUND_CATEGORIES.has(robot.category) && !isAmphibious(robot)) {
    if (oceanFraction >= 0.95) {
      add(
        'environment',
        'land_robot_in_open_ocean',
        'fail',
        `Non-amphibious ground robot '${robot.name}' cannot train in pure open ocean (${Math.round(oceanFraction * 100)}% ocean coverage).`,
      )
    } else {
      add('environment', 'domain_compatibility', 'pass', 'Environment compatible with ground robot.')
    }
  } else {
    add('environment', 'domain_compatibility', 'pass', 'Robot and environment domains compatible.')
  }

  // ------------------------------------------------------------------
  // Group 3: Model selection & HuggingFace 3-level fit
  // ------------------------------------------------------------------
  let modelId = ''
  if (selectedModelId !== undefined && selectedModelId !== null) {
    modelId = String(selectedModelId).trim()
  } else if (
    rlConfig.model_selection_mode === 'explicit' &&
    rlConfig.selected_model_id !== undefined &&
    rlConfig.selected_model_id !== null &&
    !String(rlConfig.selected_model_id).trim()
  ) {
    modelId = ''
  } else {
    modelId = String(rlConfig.selected_model_id ?? '').trim() || String(rlConfig.policy_type ?? '').trim()
  }

  let fitLevel: FitLevel = 'not_fit'
  if (!modelId) {
    add('model', 'missing_model_id', 'fail', 'No AI model or policy selected.')
  } else if (hardwareValidation) {
    fitLevel =
      hardwareValidation.fit_level === 'fit' ||
      hardwareValidation.fit_level === 'barely_fit' ||
      hardwareValidation.fit_level === 'not_fit'
        ? hardwareValidation.fit_level
        : hardwareValidation.rejected || !hardwareValidation.valid
          ? 'not_fit'
          : hardwareValidation.status === 'warning'
            ? 'barely_fit'
            : 'fit'

    if (fitLevel === 'not_fit') {
      add('model', 'model_not_fit', 'fail', hardwareValidation.reason || `Model '${modelId}' is Not Fit for ${robot.edge_target.device_name}.`)
    } else if (fitLevel === 'barely_fit') {
      const warnMsg = hardwareValidation.warnings?.[0] || hardwareValidation.reason
      add('model', 'model_barely_fit', 'warn', warnMsg)
      for (const extra of hardwareValidation.warnings?.slice(1) ?? []) {
        warnings.push(extra)
      }
    } else {
      add('model', 'model_fit', 'pass', hardwareValidation.reason || `Model '${modelId}' fits ${robot.edge_target.device_name}.`)
    }
  } else {
    const entry =
      rankedModels.find((m) => m.model_id === modelId) ??
      rankedModels.find((m) => m.architecture === rlConfig.policy_type) ??
      null
    const evaluated = evaluateModelFitLevel(entry, robot.edge_target, robot)
    fitLevel = evaluated.level
    if (fitLevel === 'not_fit') {
      add('model', 'model_not_fit', 'fail', evaluated.reason)
    } else if (fitLevel === 'barely_fit') {
      add('model', 'model_barely_fit', 'warn', evaluated.warnings[0] ?? evaluated.reason)
    } else {
      add('model', 'model_fit', 'pass', evaluated.reason)
    }
  }

  // ------------------------------------------------------------------
  // Group 4: RL parameters & execution target
  // ------------------------------------------------------------------
  const algo = String(rlConfig.algorithm ?? '').toLowerCase().trim()
  if (!VALID_ALGORITHMS.has(algo)) {
    add('parameters', 'invalid_algorithm', 'fail', `Unsupported RL algorithm '${rlConfig.algorithm}'.`)
  } else {
    add('parameters', 'algorithm', 'pass', `Algorithm '${algo}' valid.`)
  }

  const lr = Number(rlConfig.learning_rate)
  if (!Number.isFinite(lr) || lr <= 0 || lr > 0.1) {
    add('parameters', 'invalid_learning_rate', 'fail', `learning_rate must satisfy 0 < lr <= 0.1 (got ${lr}).`)
  } else {
    add('parameters', 'learning_rate', 'pass', `learning_rate=${lr} valid.`)
  }

  const gamma = Number(rlConfig.gamma)
  if (!Number.isFinite(gamma) || gamma < 0.5 || gamma >= 1.0) {
    add('parameters', 'invalid_gamma', 'fail', `gamma must satisfy 0.5 <= gamma < 1.0 (got ${gamma}).`)
  } else {
    add('parameters', 'gamma', 'pass', `gamma=${gamma.toFixed(3)} valid.`)
  }

  const batchSize = Number(rlConfig.batch_size)
  if (!Number.isFinite(batchSize) || batchSize < 8) {
    add('parameters', 'invalid_batch_size', 'fail', `batch_size must be >= 8 (got ${rlConfig.batch_size}).`)
  } else {
    add('parameters', 'batch_size', 'pass', `batch_size=${batchSize} valid.`)
  }

  const rolloutSteps = Number(rlConfig.rollout_steps)
  if (!Number.isFinite(rolloutSteps) || rolloutSteps < 16) {
    add('parameters', 'invalid_rollout_steps', 'fail', `rollout_steps must be >= 16 (got ${rlConfig.rollout_steps}).`)
  } else {
    add('parameters', 'rollout_steps', 'pass', `rollout_steps=${rolloutSteps} valid.`)
  }

  const maxEpisodeSteps = Number(rlConfig.max_episode_steps)
  if (!Number.isFinite(maxEpisodeSteps) || maxEpisodeSteps < 32) {
    add('parameters', 'invalid_max_episode_steps', 'fail', `max_episode_steps must be >= 32 (got ${rlConfig.max_episode_steps}).`)
  } else {
    add('parameters', 'max_episode_steps', 'pass', `max_episode_steps=${maxEpisodeSteps} valid.`)
  }

  const numEpisodes = Number(rlConfig.num_episodes)
  if (!Number.isFinite(numEpisodes) || numEpisodes < 1) {
    add('parameters', 'invalid_num_episodes', 'fail', `num_episodes must be >= 1 (got ${rlConfig.num_episodes}).`)
  } else {
    add('parameters', 'num_episodes', 'pass', `num_episodes=${numEpisodes} valid.`)
  }

  const numEnvs = Number(rlConfig.num_envs ?? 1)
  if (!Number.isFinite(numEnvs) || numEnvs < 1 || numEnvs > 64) {
    add('parameters', 'invalid_num_envs', 'fail', `num_envs must be in [1, 64] (got ${rlConfig.num_envs}).`)
  } else {
    add('parameters', 'num_envs', 'pass', `num_envs=${numEnvs} valid.`)
  }

  const targetSimHz = Number(rlConfig.target_sim_hz)
  if (!Number.isFinite(targetSimHz) || targetSimHz < 1 || targetSimHz > 240) {
    add('parameters', 'invalid_target_sim_hz', 'fail', `target_sim_hz must be in [1, 240] (got ${rlConfig.target_sim_hz}).`)
  } else {
    add('parameters', 'target_sim_hz', 'pass', `target_sim_hz=${targetSimHz} Hz valid.`)
  }

  // Reward config validation
  const rc = rlConfig.reward
  const expr = String(rc?.custom_expression ?? '').trim()
  if (!rc) {
    add('parameters', 'empty_reward_config', 'fail', 'Reward configuration is missing.')
  } else if (rc.case_id) {
    const profile = DEFAULT_REWARD_PROFILES.find((p) => p.id === rc.case_id)
    if (!profile) {
      add('parameters', 'unknown_reward_profile', 'fail', `Unknown reward profile '${rc.case_id}'.`)
    } else {
      const enabledMap = rc.component_enabled ?? {}
      const weightMap = rc.component_weights ?? {}
      const hasActive = profile.components.some((c) => {
        const enabled = typeof enabledMap[c.id] === 'boolean' ? enabledMap[c.id] : c.enabled_by_default
        const weight = typeof weightMap[c.id] === 'number' ? weightMap[c.id] : c.default_weight
        return enabled && Math.abs(weight) > 1e-9
      })
      if (!hasActive && !expr) {
        add('parameters', 'empty_reward_config', 'fail', `Reward profile '${rc.case_id}' has no active non-zero components.`)
      } else {
        add('parameters', 'reward_config', 'pass', `Reward profile '${rc.case_id}' active.`)
      }
    }
  } else {
    const hasLegacyWeight = [
      rc.goal_progress_weight,
      rc.goal_reached_bonus,
      rc.obstacle_clearance_weight,
      rc.stability_weight,
      rc.incident_survival_bonus,
      rc.human_bc_weight,
    ].some((v) => Math.abs(Number(v ?? 0)) > 1e-9)
    const hasCustomComp = Object.entries(rc.component_weights ?? {}).some(([k, v]) => {
      const enabled = rc.component_enabled?.[k] ?? true
      return enabled && Math.abs(Number(v ?? 0)) > 1e-9
    })
    if (!hasLegacyWeight && !hasCustomComp && !expr) {
      add(
        'parameters',
        'empty_reward_config',
        'fail',
        'Reward configuration must have at least one active non-zero term or custom expression.',
      )
    } else {
      add('parameters', 'reward_config', 'pass', 'Reward configuration valid.')
    }
  }

  const effectiveTarget = computeTarget ?? rlConfig.execution_target ?? 'local'
  if (effectiveTarget === 'remote_ssh') {
    if (!sshRemoteStatus?.connected) {
      add(
        'parameters',
        'ssh_not_connected',
        'fail',
        "Compute target is 'remote_ssh', but no SSH training host is connected.",
      )
    } else {
      const hostLabel = sshConfig?.host ? ` (${sshConfig.host})` : ''
      add('parameters', 'ssh_connection', 'pass', `Remote SSH host connected${hostLabel}.`)
    }
  }

  const summarizeGroup = (group: ReadinessGroup): ReadinessGroupSummary => {
    const items = checks.filter((c) => c.group === group)
    const failCount = items.filter((c) => c.status === 'fail').length
    const warnCount = items.filter((c) => c.status === 'warn').length
    return {
      group,
      label: GROUP_LABELS[group],
      status: failCount > 0 ? 'fail' : warnCount > 0 ? 'warn' : 'pass',
      failCount,
      warnCount,
    }
  }

  const groups: Record<ReadinessGroup, ReadinessGroupSummary> = {
    robot: summarizeGroup('robot'),
    environment: summarizeGroup('environment'),
    model: summarizeGroup('model'),
    parameters: summarizeGroup('parameters'),
  }

  const ready = true
  const summary =
    fitLevel === 'barely_fit'
      ? `Ready to train (Tight fit): ${warnings.length} advisory note(s).`
      : warnings.length > 0
        ? `Ready to train with ${warnings.length} advisory note(s): ${warnings[0]}`
        : 'Ready to train.'

  return {
    ready,
    fit_level: fitLevel,
    checks,
    blocking_issues: [],
    warnings,
    groups,
    summary,
  }
}

export const VALID_POLICY_TYPES = new Set<PolicyType>([
  'edge_mlp',
  'edge_gru',
  'lidar_cnn',
  'hf_backbone_adapter',
  'decision_transformer',
  'tcn_decision',
])

export function resolveSelectedCases(reward: RewardConfig, profiles: RewardProfileSpec[]): TrainingCaseId[] {
  const deduped: TrainingCaseId[] = []
  if (Array.isArray(reward.selected_cases)) {
    for (const id of reward.selected_cases) {
      if (id && !deduped.includes(id)) deduped.push(id)
    }
  }
  if (deduped.length > 0) return deduped
  const fallback =
    reward.case_id ??
    profiles.find((p) => p.id === reward.preset_name)?.id ??
    profiles[0]?.id ??
    'obstacle_avoidance'
  return [fallback]
}

export function deduceTrainingDefaults(params: {
  rlConfig: RLConfig
  selectedModelId: string
  computeTarget: ComputeExecutionTarget
  selectedCases: TrainingCaseId[]
  rewardProfiles: RewardProfileSpec[]
}): RLConfig {
  const { rlConfig, selectedModelId, computeTarget, selectedCases, rewardProfiles } = params
  const primaryId = selectedCases[0] ?? 'obstacle_avoidance'
  const primaryProfile = rewardProfiles.find((p) => p.id === primaryId)
  const caseWeights: Record<string, number> = { ...(rlConfig.reward.case_weights ?? {}) }
  for (const cid of selectedCases) {
    if (typeof caseWeights[cid] !== 'number' || !Number.isFinite(caseWeights[cid])) {
      caseWeights[cid] = 1.0
    }
  }
  const safePolicyType: PolicyType = VALID_POLICY_TYPES.has(rlConfig.policy_type)
    ? rlConfig.policy_type
    : VALID_POLICY_TYPES.has(selectedModelId as PolicyType)
      ? (selectedModelId as PolicyType)
      : 'edge_mlp'

  const numEnvs =
    typeof rlConfig.num_envs === 'number' && rlConfig.num_envs >= 1
      ? Math.min(64, Math.round(rlConfig.num_envs))
      : computeTarget === 'remote_ssh'
        ? 8
        : 4
  const targetSimHz = Math.max(1, Math.min(240, Math.round(rlConfig.target_sim_hz || 30)))

  return {
    ...rlConfig,
    algorithm: rlConfig.algorithm || 'ppo',
    policy_type: safePolicyType,
    selected_model_id: rlConfig.model_selection_mode === 'explicit' ? selectedModelId || safePolicyType : null,
    task: primaryProfile?.recommended_task ?? rlConfig.task ?? 'obstacle_avoidance',
    num_envs: numEnvs,
    target_sim_hz: targetSimHz,
    use_control_prior: rlConfig.use_control_prior ?? true,
    execution_target: computeTarget,
    enforce_onboard_budget: true,
    reward: {
      ...rlConfig.reward,
      case_id: primaryId,
      preset_name: primaryId,
      selected_cases: selectedCases,
      case_weights: caseWeights,
    },
  }
}
