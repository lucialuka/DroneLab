import type {
  AIOAuthStatus,
  AIProgressEvent,
  AIStatus,
  ControlNudgeRequest,
  ControlNudgeResponse,
  ControlStatusResponse,
  CourseBuildRequest,
  DatasetAnalyticsResponse,
  DatasetIntegrityReport,
  DatasetSummary,
  EnvironmentSpec,
  EpisodeRow,
  EvalReportsResponse,
  ExportConfig,
  GeoBBox,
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
  ModelSelectRequest,
  ModelSelectResponse,
  ModelsCatalogResponse,
  MultiModelEvalRequest,
  NewSimulationRequest,
  NewSimulationResponse,
  ParallelCollectRequest,
  PolicyEvalRequest,
  PolicyEvalResponse,
  RLConfig,
  RobotCatalogResponse,
  RobotSpec,
  SSHConfig,
  SysIDFitRequest,
  SysIDFitResponse,
  TransitionRow,
  UserDatasetConfigPatch,
  UserDatasetDetailResponse,
  UserDatasetExportResult,
  UserDatasetMeta,
} from '@/types/dronelab'

import { apiUrl } from '@/lib/runtimeConfig'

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
      msg = data.detail || data.error || data.message || msg
    } catch {
      const text = await res.text().catch(() => '')
      if (text) msg = text.slice(0, 240)
    }
    throw new Error(msg)
  }
  return (await res.json()) as T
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
  stopRL: () =>
    requestJson<Record<string, unknown>>('/api/rl/stop', { method: 'POST', timeoutMs: 12000 }),
  previewSim: () => requestJson<Record<string, unknown>>('/api/rl/sim/preview', { method: 'POST' }),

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
  sshTest: (cfg: SSHConfig) =>
    requestJson<{ ok?: boolean; connected?: boolean; gpu?: string; uname?: string; python?: string; torch?: string; message?: string; error?: string }>(
      '/api/ssh/test',
      { method: 'POST', body: JSON.stringify(cfg) },
    ),

  sshSyncAndRun: (payload: { ssh: SSHConfig; rl_config?: RLConfig }) =>
    requestJson<Record<string, unknown>>('/api/ssh/sync-and-run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  sshStatus: () => requestJson<Record<string, unknown>>('/api/ssh/status'),
  sshStop: () => requestJson<Record<string, unknown>>('/api/ssh/stop', { method: 'POST' }),
  sshPull: () => requestJson<Record<string, unknown>>('/api/ssh/pull', { method: 'POST' }),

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
      timeoutMs: 30000,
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
