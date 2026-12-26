import type {
  AIOAuthStatus,
  AIProgressEvent,
  AIStatus,
  ComponentOverrideMap,
  ComputeBudgetSummary,
  ControlNudgeRequest,
  ControlNudgeResponse,
  ControlStatusResponse,
  CourseBuildRequest,
  DatasetAnalyticsResponse,
  DatasetIntegrityReport,
  DatasetSummary,
  DerivedMetrics,
  EarthSeason,
  EarthThermalConditions,
  EnvironmentSpec,
  EpisodeRow,
  EvalReportsResponse,
  ExportConfig,
  FitLevel,
  GeoBBox,
  HardwareRealismValidation,
  HeadlessTrainRequest,
  HealthResponse,
  HFDownloadJob,
  HFModelItem,
  HistoryListResponse,
  HistoryRestoreResponse,
  IncidentType,
  JobStatusResponse,
  LoadPolicyRequest,
  LoadPolicyResponse,
  Local1BExperimentRequest,
  LocalModelItem,
  ManualExtractionResult,
  ModelCatalogEntry,
  ModelSelectRequest,
  ModelSelectResponse,
  ModelsCatalogResponse,
  MultiModelEvalRequest,
  NewSimulationRequest,
  NewSimulationResponse,
  ParallelCollectRequest,
  PolicyEvalRequest,
  PolicyEvalResponse,
  RewardPreviewResponse,
  RewardProfileSpec,
  RLConfig,
  RobotCatalogResponse,
  RobotComponentDescriptor,
  RobotComponentParamSpec,
  RobotSpec,
  SSHConfig,
  SSHRemoteStatus,
  StageId,
  SysIDFitRequest,
  SysIDFitResponse,
  TrainingReadinessCheck,
  TrainingReadinessReport,
  TransitionRow,
  UserDatasetConfigPatch,
  UserDatasetDetailResponse,
  UserDatasetExportResult,
  UserDatasetMeta,
} from '@/types/dronelab'

import { apiUrl } from '@/lib/runtimeConfig'

type StopRLBeforeHook = () => void
type StopRLAfterHook = (res?: Record<string, unknown>) => void

const stopRLBeforeHooks = new Set<StopRLBeforeHook>()
const stopRLAfterHooks = new Set<StopRLAfterHook>()

export function registerStopRLHooks(hooks: {
  beforeStop?: StopRLBeforeHook
  afterStop?: StopRLAfterHook
}): () => void {
  if (hooks.beforeStop) stopRLBeforeHooks.add(hooks.beforeStop)
  if (hooks.afterStop) stopRLAfterHooks.add(hooks.afterStop)
  return () => {
    if (hooks.beforeStop) stopRLBeforeHooks.delete(hooks.beforeStop)
    if (hooks.afterStop) stopRLAfterHooks.delete(hooks.afterStop)
  }
}

async function requestJson<T>(url: string, init?: RequestInit & { timeoutMs?: number }): Promise<T> {
  const { timeoutMs, ...fetchInit } = init ?? {}
  const controller = timeoutMs ? new AbortController() : null
  const timer =
    timeoutMs && controller ? window.setTimeout(() => controller.abort(), timeoutMs) : null
  let res: Response
  try {
    res = await fetch(apiUrl(url), {
      ...fetchInit,
      signal: fetchInit.signal ?? controller?.signal,
      headers: {
        ...(fetchInit.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
        ...(fetchInit.headers ?? {}),
      },
    })
  } catch (err) {
    if (timer !== null) window.clearTimeout(timer)
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error('Request timed out')
    }
    throw err
  }
  if (timer !== null) window.clearTimeout(timer)
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const data = await res.json()
      const detail = data.detail
      msg = typeof detail === 'string' ? detail
        : Array.isArray(detail) ? detail.map((issue) => issue.msg).filter(Boolean).join('. ') || msg
          : data.reason || data.error || data.message || msg
    } catch {
      const text = await res.text().catch(() => '')
      if (text) msg = text.slice(0, 240)
    }
    throw new Error(msg)
  }
  return (await res.json()) as T
}

function normalizeComponentDescriptors(raw: unknown): RobotComponentDescriptor[] {
  if (!Array.isArray(raw)) return []
  return raw.map((item) => {
    const d = item as Record<string, unknown>
    const rawParams = Array.isArray(d.params) ? d.params : []
    const params: RobotComponentParamSpec[] = rawParams.map((pItem) => {
      const p = pItem as Record<string, unknown>
      const rawChoices = Array.isArray(p.choices) ? p.choices : undefined
      const choices = rawChoices?.map((c) => {
        if (c && typeof c === 'object' && 'value' in (c as Record<string, unknown>)) {
          const obj = c as Record<string, unknown>
          return { value: String(obj.value), label: String(obj.label ?? obj.value) }
        }
        return { value: String(c), label: String(c) }
      })
      return {
        key: String(p.key ?? ''),
        label: String(p.label ?? p.key ?? ''),
        value: (p.value as number | boolean | string) ?? 0,
        min: typeof p.min === 'number' ? p.min : undefined,
        max: typeof p.max === 'number' ? p.max : undefined,
        step: typeof p.step === 'number' ? p.step : undefined,
        unit: typeof p.unit === 'string' ? p.unit : undefined,
        kind: (p.kind === 'boolean' || p.kind === 'choice' ? p.kind : 'number') as RobotComponentParamSpec['kind'],
        ...(choices ? { choices } : {}),
      }
    })
    return {
      id: String(d.id ?? ''),
      label: String(d.label ?? d.id ?? ''),
      icon: typeof d.icon === 'string' ? d.icon : undefined,
      summary: String(d.summary ?? ''),
      supports_per_actuator: Boolean(d.supports_per_actuator),
      params,
    }
  })
}

function normalizeReadinessReport(raw: Record<string, unknown>): TrainingReadinessReport {
  const mapCheck = (c: unknown, idx: number, fallbackSeverity: 'error' | 'warning'): TrainingReadinessCheck => {
    if (typeof c === 'string') {
      return {
        id: `${fallbackSeverity}_${idx}`,
        group: 'parameters',
        label: fallbackSeverity === 'error' ? 'Issue' : 'Warning',
        ok: false,
        severity: fallbackSeverity,
        message: c,
      }
    }
    const obj = (c ?? {}) as Record<string, unknown>
    const groupRaw = String(obj.group ?? 'parameters')
    const group: TrainingReadinessCheck['group'] =
      groupRaw === 'robot' || groupRaw === 'environment' || groupRaw === 'model' || groupRaw === 'parameters'
        ? groupRaw
        : 'parameters'
    const status = String(obj.status ?? '')
    const ok = typeof obj.ok === 'boolean' ? obj.ok : status === 'pass' || status === 'ok'
    const severity: 'error' | 'warning' =
      obj.severity === 'warning' || status === 'warn' ? 'warning' : obj.severity === 'error' || status === 'fail' ? 'error' : fallbackSeverity
    const code = typeof obj.code === 'string' ? obj.code : undefined
    const fixStage: StageId | undefined =
      obj.fixStage === 'device' || obj.fixStage === 'world' || obj.fixStage === 'train' || obj.fixStage === 'dataset'
        ? obj.fixStage
        : group === 'robot'
          ? 'device'
          : group === 'environment'
            ? 'world'
            : 'train'
    const rawLabel = typeof obj.label === 'string' && obj.label.trim() ? obj.label : code ? code.replace(/_/g, ' ') : group
    return {
      id: typeof obj.id === 'string' && obj.id ? obj.id : `${group}_${code ?? idx}`,
      group,
      label: rawLabel,
      ok,
      severity,
      message: String(obj.message ?? ''),
      code,
      fixStage,
    }
  }
  const checks = Array.isArray(raw.checks) ? raw.checks.map((c, i) => mapCheck(c, i, 'error')) : []
  const blocking_issues = Array.isArray(raw.blocking_issues)
    ? raw.blocking_issues.map((c, i) => mapCheck(c, i, 'error'))
    : checks.filter((c) => !c.ok && c.severity === 'error')
  const warnings = Array.isArray(raw.warnings)
    ? raw.warnings.map((c, i) => mapCheck(c, i, 'warning'))
    : checks.filter((c) => !c.ok && c.severity === 'warning')
  const fitRaw = String(raw.fit_level ?? 'fit')
  const fit_level: FitLevel = fitRaw === 'not_fit' || fitRaw === 'barely_fit' ? fitRaw : 'fit'
  return {
    ready: Boolean(raw.ready),
    checks,
    blocking_issues,
    warnings,
    fit_level,
    summary: String(raw.summary ?? ''),
  }
}

export const api = {
  // Health
  health: () => requestJson<HealthResponse>('/api/health'),

  // Robots
  getRobotCatalog: (q = '') =>
    requestJson<RobotSpec[] | RobotCatalogResponse>(
      `/api/robots/catalog${q ? `?q=${encodeURIComponent(q)}` : ''}`,
    ).then((res) => (Array.isArray(res) ? res : res.robots ?? [])),

  getRobotCatalogWithFamilies: (q = '') =>
    requestJson<RobotSpec[] | RobotCatalogResponse>(
      `/api/robots/catalog${q ? `?q=${encodeURIComponent(q)}` : ''}`,
    ).then((res) =>
      Array.isArray(res)
        ? { robots: res, families: [], count: res.length }
        : {
            robots: res.robots ?? [],
            families: res.families ?? [],
            count: res.count ?? (res.robots?.length ?? 0),
          },
    ),

  getActiveRobot: () => requestJson<RobotSpec>('/api/robots/active'),

  updateActiveRobot: (robot: RobotSpec) =>
    requestJson<RobotSpec>('/api/robots/active', {
      method: 'PUT',
      body: JSON.stringify(robot),
    }),

  getRobotComponents: () =>
    requestJson<{
      robot_id: string
      base_robot_id: string
      customized: boolean
      component_overrides: ComponentOverrideMap
      components: unknown[]
      derived_metrics: DerivedMetrics
    }>('/api/robots/active/components').then((res) => ({
      ...res,
      components: normalizeComponentDescriptors(res.components),
    })),

  patchRobotComponent: (
    componentId: string,
    payload: { params: Record<string, unknown>; actuator_ids?: string[]; variant_name?: string },
  ) =>
    requestJson<{
      robot: RobotSpec
      components: unknown[]
      diff?: Record<string, unknown>
    }>(`/api/robots/active/components/${encodeURIComponent(componentId)}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }).then((res) => ({
      ...res,
      components: normalizeComponentDescriptors(res.components),
    })),

  resetRobotCustomization: () =>
    requestJson<{
      robot: RobotSpec
      components: unknown[]
    }>('/api/robots/active/reset-customization', {
      method: 'POST',
    }).then((res) => ({
      ...res,
      components: normalizeComponentDescriptors(res.components),
    })),

  uploadRobotCad: (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return requestJson<{ robot: RobotSpec; summary?: string; warnings?: string[] } | RobotSpec>(
      '/api/robots/upload-cad',
      { method: 'POST', body: fd },
    )
  },

  uploadRobotManual: (file: File, apply = true) => {
    const fd = new FormData()
    fd.append('file', file)
    return requestJson<ManualExtractionResult>(
      `/api/robots/upload-manual?apply=${apply ? 'true' : 'false'}`,
      { method: 'POST', body: fd },
    )
  },

  exportRobotUrdfUrl: () => apiUrl('/api/robots/export-urdf'),

  // Environments
  getEnvPresets: () =>
    requestJson<EnvironmentSpec[] | { presets: EnvironmentSpec[] }>('/api/environments/presets').then(
      (res) => (Array.isArray(res) ? res : res.presets ?? []),
    ),

  getActiveEnv: () => requestJson<EnvironmentSpec>('/api/environments/active'),

  updateActiveEnv: (env: EnvironmentSpec) =>
    requestJson<EnvironmentSpec>('/api/environments/active', {
      method: 'PUT',
      body: JSON.stringify(env),
    }),

  fetchGeoEnv: (bbox: GeoBBox) =>
    requestJson<EnvironmentSpec>('/api/environments/fetch-geo', {
      method: 'POST',
      body: JSON.stringify(bbox),
    }),

  uploadEnv3D: (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return requestJson<EnvironmentSpec | { environment: EnvironmentSpec }>(
      '/api/environments/upload-3d',
      { method: 'POST', body: fd },
    ).then((res) => ('environment' in res ? res.environment : res))
  },

  triggerIncident: (payload: { incident_id?: string; incident_type?: IncidentType }) =>
    requestJson<Record<string, unknown>>('/api/environments/incidents/trigger', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  buildCourse: (req: CourseBuildRequest) =>
    requestJson<EnvironmentSpec>('/api/environments/build-course', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  // Global Earth Thermal Conditions (Req #9)
  getEarthThermal: (params: {
    lat: number
    lon: number
    elevation_m?: number
    time_of_day_hours?: number
    season?: EarthSeason
    location_name?: string
  }) => {
    const sp = new URLSearchParams()
    sp.set('lat', String(params.lat))
    sp.set('lon', String(params.lon))
    if (params.elevation_m !== undefined) sp.set('elevation_m', String(params.elevation_m))
    if (params.time_of_day_hours !== undefined) {
      sp.set('local_solar_hour', String(params.time_of_day_hours))
    }
    if (params.season) {
      const seasonDay = { spring: 105, summer: 197, autumn: 288, winter: 15 }[params.season]
      sp.set('day_of_year', String(params.lat < 0 ? ((seasonDay + 181) % 365) + 1 : seasonDay))
    }
    if (params.location_name) sp.set('location_name', params.location_name)
    return requestJson<EarthThermalConditions | { earth_thermal: EarthThermalConditions }>(
      `/api/world/earth-thermal?${sp.toString()}`,
      { timeoutMs: 8000 },
    ).then((res) => {
      const geo = 'earth_thermal' in res ? res.earth_thermal : res
      return { ...geo, time_of_day_hours: geo.local_solar_hour ?? geo.time_of_day_hours }
    })
  },

  // RL Control
  getRLConfig: () => requestJson<RLConfig>('/api/rl/config'),
  updateRLConfig: (cfg: RLConfig) =>
    requestJson<RLConfig>('/api/rl/config', {
      method: 'PUT',
      body: JSON.stringify(cfg),
    }),
  getRLStatus: () => requestJson<Record<string, unknown>>('/api/rl/status'),
  startRL: (cfg?: Partial<RLConfig>) =>
    requestJson<Record<string, unknown>>('/api/rl/start', {
      method: 'POST',
      body: JSON.stringify(cfg ?? {}),
      timeoutMs: 20000,
    }),
  pauseRL: () => requestJson<Record<string, unknown>>('/api/rl/pause', { method: 'POST' }),
  resumeRL: () => requestJson<Record<string, unknown>>('/api/rl/resume', { method: 'POST' }),
  stopRL: async () => {
    stopRLBeforeHooks.forEach((fn) => {
      try {
        fn()
      } catch {
        // never block stop call
      }
    })
    const res = await requestJson<Record<string, unknown>>('/api/rl/stop', {
      method: 'POST',
      timeoutMs: 12000,
    })
    stopRLAfterHooks.forEach((fn) => {
      try {
        fn(res)
      } catch {
        // ignore listener failure
      }
    })
    return res
  },
  previewSim: () => requestJson<Record<string, unknown>>('/api/rl/sim/preview', { method: 'POST' }),

  // Ranked RL Models (Req #2), Hardware Realism Validation & Compute Budget (Req #8)
  getRankedRLModels: async (): Promise<ModelCatalogEntry[]> => {
    try {
      const res = await requestJson<
        ModelCatalogEntry[] | { models?: ModelCatalogEntry[]; items?: ModelCatalogEntry[] }
      >('/api/rl/models', { timeoutMs: 6000 })
      const list = Array.isArray(res) ? res : (res.models ?? res.items ?? [])
      return [...list].sort((a, b) => (b.param_count ?? 0) - (a.param_count ?? 0))
    } catch {
      const cat = await requestJson<ModelsCatalogResponse>('/api/models/catalog', {
        timeoutMs: 6000,
      })
      return [...(cat.models ?? [])].sort((a, b) => (b.param_count ?? 0) - (a.param_count ?? 0))
    }
  },

  validateRLConfig: async (payload: {
    robot?: RobotSpec
    rl_config?: Partial<RLConfig>
    model_id?: string | null
    execution_target?: 'local' | 'remote_ssh'
  }): Promise<HardwareRealismValidation | null> => {
    const res = await fetch(apiUrl('/api/rl/validate-config'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
    if (res.status === 404 || res.status === 405) return null
    const data = (await res.json().catch(() => null)) as Record<string, unknown> | null
    if (!data) return null
    const body =
      typeof data.detail === 'object' && data.detail !== null
        ? (data.detail as Record<string, unknown>)
        : data
    const valid =
      res.ok && body.valid !== false && body.rejected !== true && body.ok !== false
    const fitRaw = typeof body.fit_level === 'string' ? body.fit_level : undefined
    const fit_level: FitLevel | undefined =
      fitRaw === 'fit' || fitRaw === 'barely_fit' || fitRaw === 'not_fit' ? fitRaw : undefined
    const warnings = Array.isArray(body.warnings) ? body.warnings.map((w) => String(w)) : []
    return {
      valid,
      rejected: !valid,
      fit_level,
      fit_label: typeof body.fit_label === 'string' ? body.fit_label : undefined,
      fit_ratios:
        body.fit_ratios && typeof body.fit_ratios === 'object'
          ? (body.fit_ratios as Record<string, number>)
          : undefined,
      warnings,
      status: valid
        ? fit_level === 'barely_fit' || warnings.length > 0
          ? 'warning'
          : 'compatible'
        : 'rejected',
      reason: String(
        body.reason ??
          body.message ??
          body.error ??
          (valid ? 'Compatible with onboard drone compute' : 'Incompatible with onboard drone compute'),
      ),
      bottleneck: (body.bottleneck as string | null) ?? null,
      issues: Array.isArray(body.issues) ? (body.issues as HardwareRealismValidation['issues']) : [],
      recommended_model_ids: Array.isArray(body.recommended_model_ids)
        ? (body.recommended_model_ids as string[])
        : Array.isArray(body.compatible_models)
          ? (body.compatible_models as string[])
          : [],
      budget: (body.budget ?? body.compute_budget) as ComputeBudgetSummary,
    }
  },

  getTrainingReadiness: (payload?: Record<string, unknown>) =>
    requestJson<Record<string, unknown>>('/api/rl/readiness', {
      method: 'POST',
      body: JSON.stringify(payload ?? {}),
      timeoutMs: 8000,
    }).then((res) => normalizeReadinessReport(res)),

  getComputeBudget: () =>
    requestJson<ComputeBudgetSummary | { budget: ComputeBudgetSummary }>('/api/rl/compute-budget', {
      timeoutMs: 5000,
    }).then((res) => ('budget' in res ? res.budget : res)),

  // Tailored Per-Case Reward Profiles (Req #12)
  getRewardProfiles: () =>
    requestJson<RewardProfileSpec[] | { profiles: RewardProfileSpec[] }>(
      '/api/rl/reward-profiles',
      { timeoutMs: 6000 },
    ).then((res) => (Array.isArray(res) ? res : (res.profiles ?? []))),

  getRewardProfile: (caseId: string) =>
    requestJson<RewardProfileSpec | { profile: RewardProfileSpec }>(
      `/api/rl/reward-profiles/${encodeURIComponent(caseId)}`,
      { timeoutMs: 6000 },
    ).then((res) => ('profile' in res ? res.profile : res)),

  previewReward: (payload: {
    case_id: string
    component_weights?: Record<string, number>
    component_enabled?: Record<string, boolean>
    shaping_params?: Record<string, number>
    custom_expression?: string
  }) =>
    requestJson<RewardPreviewResponse>('/api/rl/reward-preview', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeoutMs: 6000,
    }),

  startParallelCollect: (req: ParallelCollectRequest) =>
    requestJson<{ job_id: string; status: string }>('/api/rl/collect-parallel', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  startHeadlessTrain: (req: HeadlessTrainRequest) =>
    requestJson<{ job_id: string; status: string }>('/api/rl/train-headless', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  getRLJobStatus: (jobId: string) =>
    requestJson<JobStatusResponse>(`/api/rl/jobs/${encodeURIComponent(jobId)}`),

  evaluatePolicy: (req: PolicyEvalRequest) =>
    requestJson<PolicyEvalResponse>('/api/rl/evaluate', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  loadPolicyForEval: (req: LoadPolicyRequest) =>
    requestJson<LoadPolicyResponse>('/api/rl/load-policy', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  startLocal1BExperiment: (req: Local1BExperimentRequest) =>
    requestJson<{ job_id: string; status: string }>('/api/rl/local-1b-experiment', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  getControlStatus: () => requestJson<ControlStatusResponse>('/api/rl/control-status'),

  nudgeControlSettings: (req: ControlNudgeRequest) =>
    requestJson<ControlNudgeResponse>('/api/rl/control-nudge', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  startMultiModelEval: (req: MultiModelEvalRequest) =>
    requestJson<{ job_id: string; status: string }>('/api/rl/evaluate-suite', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  getEvalReports: () => requestJson<EvalReportsResponse>('/api/rl/eval-reports'),

  // Models & Hugging Face
  getModelCatalog: () => requestJson<ModelsCatalogResponse>('/api/models/catalog'),

  selectModel: (req: ModelSelectRequest) =>
    requestJson<ModelSelectResponse>('/api/models/select', {
      method: 'POST',
      body: JSON.stringify(req),
    }),

  getLocalModels: () =>
    requestJson<{
      models_dir?: string
      connected_folders?: string[]
      models?: LocalModelItem[]
      items?: LocalModelItem[]
    }>('/api/models/local'),

  connectModelFolder: (path: string) =>
    requestJson<{
      ok?: boolean
      folder?: string
      connected_folders?: string[]
      models?: LocalModelItem[]
      count?: number
    }>('/api/models/connect-folder', {
      method: 'POST',
      body: JSON.stringify({ path, folder_path: path }),
    }),

  searchHFModels: (q: string, limit = 12) =>
    requestJson<HFModelItem[] | { models?: HFModelItem[]; items?: HFModelItem[]; results?: HFModelItem[] }>(
      `/api/models/hf/search?q=${encodeURIComponent(q)}&limit=${limit}`,
    ).then((res) => (Array.isArray(res) ? res : res.models ?? res.items ?? res.results ?? [])),

  downloadHFModel: (repo_id: string) =>
    requestJson<HFDownloadJob>('/api/models/hf/download', {
      method: 'POST',
      body: JSON.stringify({ repo_id }),
    }),

  getHFDownloadStatus: (jobId: string) =>
    requestJson<HFDownloadJob>(`/api/models/hf/download/${encodeURIComponent(jobId)}`),

  getCheckpointStatus: () =>
    requestJson<{
      available: boolean
      filename?: string | null
      step?: number
      episode?: number
      policy_ready?: boolean
    }>('/api/models/checkpoint'),

  exportEdgeModel: (precision: 'fp32' | 'fp16' | 'int8' = 'fp32') =>
    requestJson<{
      filename?: string
      format?: string
      download_url?: string
      path?: string
      size_bytes?: number
      error?: string
    }>('/api/models/export-edge', {
      method: 'POST',
      body: JSON.stringify({ precision }),
    }),

  downloadModelUrl: (filename: string) =>
    apiUrl(`/api/models/download/${encodeURIComponent(filename)}`),

  // Remote SSH Compute
  sshConnect: (cfg: SSHConfig) =>
    requestJson<{ ok?: boolean; connected?: boolean; gpu?: string; uname?: string; python?: string; torch?: string; message?: string; error?: string }>(
      '/api/ssh/connect',
      { method: 'POST', body: JSON.stringify(cfg) },
    ),
  sshDisconnect: () => requestJson<Record<string, unknown>>('/api/ssh/disconnect', { method: 'POST' }),

  sshSyncAndRun: (payload: { ssh: SSHConfig; rl_config?: RLConfig }) =>
    requestJson<Record<string, unknown>>('/api/ssh/sync-and-run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  sshStatus: () => requestJson<SSHRemoteStatus & Record<string, unknown>>('/api/ssh/status'),
  sshPull: () => requestJson<Record<string, unknown>>('/api/ssh/import-data', { method: 'POST' }),

  // Dataset
  getDatasetSummary: () => requestJson<DatasetSummary>('/api/dataset/summary'),

  getDatasetIntegrity: () => requestJson<DatasetIntegrityReport>('/api/dataset/integrity'),

  getDatasetEpisodes: () =>
    requestJson<EpisodeRow[] | { episodes: EpisodeRow[] }>('/api/dataset/episodes').then((res) =>
      Array.isArray(res) ? res : res.episodes ?? [],
    ),

  getDatasetTransitions: (
    params: {
      limit?: number
      offset?: number
      source?: 'all' | 'ai_policy' | 'human_override'
      episode?: number | null
      tail?: boolean
    },
    signal?: AbortSignal,
  ) => {
    const sp = new URLSearchParams()
    if (params.limit !== undefined) sp.set('limit', String(params.limit))
    if (params.offset !== undefined) sp.set('offset', String(params.offset))
    if (params.source && params.source !== 'all') sp.set('source', params.source)
    if (params.episode !== null && params.episode !== undefined) sp.set('episode', String(params.episode))
    if (params.tail !== undefined) sp.set('tail', params.tail ? 'true' : 'false')
    return requestJson<{
      rows?: TransitionRow[]
      transitions?: TransitionRow[]
      total?: number
      limit?: number
      offset?: number
    }>(`/api/dataset/transitions?${sp.toString()}`, { signal })
  },

  getDatasetAnalytics: (limit = 240, signal?: AbortSignal) =>
    requestJson<DatasetAnalyticsResponse>(
      `/api/dataset/analytics?limit=${encodeURIComponent(String(limit))}`,
      { signal },
    ),

  // BYOD User Datasets
  uploadUserDataset: (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return requestJson<{ ok: boolean; dataset: UserDatasetMeta }>('/api/dataset/user/upload', {
      method: 'POST',
      body: fd,
    })
  },

  listUserDatasets: (signal?: AbortSignal) =>
    requestJson<{ datasets: UserDatasetMeta[]; count: number }>('/api/dataset/user', { signal }),

  getUserDatasetDetail: (datasetId: string, limit = 10, signal?: AbortSignal) =>
    requestJson<UserDatasetDetailResponse>(
      `/api/dataset/user/${encodeURIComponent(datasetId)}?limit=${encodeURIComponent(String(limit))}`,
      { signal },
    ),

  updateUserDatasetConfig: (datasetId: string, patch: UserDatasetConfigPatch) =>
    requestJson<{ ok: boolean; dataset: UserDatasetMeta }>(
      `/api/dataset/user/${encodeURIComponent(datasetId)}/config`,
      {
        method: 'PUT',
        body: JSON.stringify(patch),
      },
    ),

  deleteUserDataset: (datasetId: string) =>
    requestJson<{ ok?: boolean; deleted?: string }>(`/api/dataset/user/${encodeURIComponent(datasetId)}`, {
      method: 'DELETE',
    }),

  exportSimInUserSchema: (datasetId: string, limit = 1000) =>
    requestJson<UserDatasetExportResult>(
      `/api/dataset/user/${encodeURIComponent(datasetId)}/export-sim?limit=${encodeURIComponent(String(limit))}`,
      { method: 'POST' },
    ),

  // New Simulation & 5-Slot History
  newSimulation: (req: NewSimulationRequest = {}) =>
    requestJson<NewSimulationResponse>('/api/rl/new-simulation', {
      method: 'POST',
      body: JSON.stringify(req),
      timeoutMs: 20000,
    }),

  listHistory: (signal?: AbortSignal) =>
    requestJson<HistoryListResponse>('/api/history', { signal }),

  restoreHistory: (runId: string) =>
    requestJson<HistoryRestoreResponse>(`/api/history/${encodeURIComponent(runId)}/restore`, {
      method: 'POST',
      timeoutMs: 20000,
    }),

  deleteHistory: (runId: string) =>
    requestJson<{ ok?: boolean; deleted?: string }>(`/api/history/${encodeURIComponent(runId)}`, {
      method: 'DELETE',
    }),

  historyCheckpointUrl: (runId: string) =>
    apiUrl(`/api/history/${encodeURIComponent(runId)}/checkpoint`),

  // Sim2Real System Identification
  fitSysID: (req: SysIDFitRequest) =>
    requestJson<SysIDFitResponse>('/api/rl/sysid/fit', {
      method: 'POST',
      body: JSON.stringify(req),
      timeoutMs: 120000,
    }),

  exportDataset: (cfg: ExportConfig) =>
    requestJson<{
      filename?: string
      format?: string
      rows?: number
      size_bytes?: number
      download_url?: string
      path?: string
    }>('/api/dataset/export', {
      method: 'POST',
      body: JSON.stringify(cfg),
    }),

  downloadDatasetUrl: (filename: string) =>
    apiUrl(`/api/dataset/download/${encodeURIComponent(filename)}`),

  clearDataset: () =>
    requestJson<Record<string, unknown>>('/api/dataset/clear', { method: 'DELETE' }),

  // AI Service
  getAIStatus: () => requestJson<AIStatus>('/api/ai/status'),

  updateAIConfig: (payload: {
    mode?: 'triad' | 'byok' | 'oauth'
    provider?: string
    api_key?: string
    model?: string
    base_url?: string
    active_provider?: string
  }) =>
    requestJson<AIStatus>('/api/ai/config', {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  testAI: (payload: { provider?: string; model?: string }) =>
    requestJson<{ ok?: boolean; latency_ms?: number; model?: string; provider?: string; message?: string; error?: string; fallback_mode?: boolean }>(
      '/api/ai/test',
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  oauthStatus: (provider: 'openai_codex' | 'google_gemini', signal?: AbortSignal) =>
    requestJson<AIOAuthStatus>(`/api/ai/oauth/${provider}/status`, { signal }),

  setGoogleOAuthClient: (payload: {
    client_id?: string
    client_secret?: string
    project_id?: string
  }) =>
    requestJson<{ ok?: boolean; has_client_secret?: boolean; client_id_configured?: boolean; project_id?: string }>(
      '/api/ai/oauth/google_gemini/client',
      {
        method: 'PUT',
        body: JSON.stringify({
          google_client_id: payload.client_id,
          google_client_secret: payload.client_secret,
          google_project_id: payload.project_id,
        }),
      },
    ),

  oauthStart: (provider: 'openai_codex' | 'google_gemini') =>
    requestJson<{
      authorize_url?: string
      auth_url?: string
      state?: string
      redirect_uri?: string
      loopback_active?: boolean
      instructions?: string
      error?: string
    }>(`/api/ai/oauth/${provider}/start`, { method: 'POST' }),

  oauthComplete: (
    provider: 'openai_codex' | 'google_gemini',
    payload: { callback_url?: string; code?: string; import_local?: boolean },
  ) =>
    requestJson<{ ok?: boolean; connected?: boolean; email?: string; message?: string; error?: string }>(
      `/api/ai/oauth/${provider}/complete`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  oauthDisconnect: (provider: 'openai_codex' | 'google_gemini') =>
    requestJson<{ ok?: boolean }>(`/api/ai/oauth/${provider}/disconnect`, { method: 'POST' }),
}
