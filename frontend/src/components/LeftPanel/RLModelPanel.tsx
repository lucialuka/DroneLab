import { useEffect, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  Add01Icon,
  CheckmarkCircle02Icon,
  CpuIcon,
  Delete02Icon,
  Download01Icon,
  Folder01Icon,
  Link01Icon,
  RefreshIcon,
  Search01Icon,
  ServerStack01Icon,
  StopIcon,
} from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { GlassSelect } from '@/components/liquid-glass/glass-select'
import { RangeSlider } from '@/components/liquid-glass/controls/RangeSlider'
import { Switch } from '@/components/liquid-glass/controls/Switch'
import { api } from '@/lib/api'
import { formatNum, triggerFileDownload } from '@/lib/utils'
import { DEFAULT_DOMAIN_RANDOMIZATION, useDroneLabStore } from '@/store/useDroneLabStore'
import type {
  DatasetFormat,
  DomainRandomizationConfig,
  HardwareCapabilities,
  HFDownloadJob,
  HFModelItem,
  HistoryEntry,
  JobStatusResponse,
  Local1BExperimentReport,
  LocalModelItem,
  ModelCatalogEntry,
  ModelSelectionMode,
  MultiModelEvalReport,
  PolicyEvalResponse,
  PolicyType,
  PrecisionType,
  RLAlgorithm,
  RLTaskType,
  SSHConfig,
  SysIDFitResponse,
  UserDatasetMeta,
} from '@/types/dronelab'

const SIM2REAL_DR_PRESETS: Record<'standard' | 'aggressive', Partial<DomainRandomizationConfig>> = {
  standard: {
    enabled: true,
    wind_range_mps: [-4.5, 4.5],
    turbulence_range: [0.05, 0.35],
    mass_scale_range: [0.88, 1.12],
    battery_sag_scale_range: [0.85, 1.3],
    initial_soc_range: [0.65, 1.0],
    spawn_jitter_m: 1.5,
    obstacle_jitter_m: 0.4,
    com_offset_jitter_m: 0.015,
    inertia_scale_range: [0.9, 1.12],
    motor_kt_scale_range: [0.92, 1.08],
    motor_tau_scale_range: [0.85, 1.2],
    drag_scale_range: [0.85, 1.2],
    action_delay_ms_range: [0, 20],
    sensor_noise_scale_range: [0.8, 1.5],
    friction_scale_range: [0.75, 1.25],
    hide_wind_in_obs: true,
  },
  aggressive: {
    enabled: true,
    wind_range_mps: [-9.0, 9.0],
    turbulence_range: [0.15, 0.75],
    mass_scale_range: [0.75, 1.3],
    battery_sag_scale_range: [0.7, 1.6],
    initial_soc_range: [0.45, 1.0],
    spawn_jitter_m: 3.0,
    obstacle_jitter_m: 1.2,
    com_offset_jitter_m: 0.035,
    inertia_scale_range: [0.78, 1.28],
    motor_kt_scale_range: [0.82, 1.18],
    motor_tau_scale_range: [0.7, 1.55],
    drag_scale_range: [0.7, 1.45],
    action_delay_ms_range: [5, 40],
    sensor_noise_scale_range: [1.0, 2.5],
    friction_scale_range: [0.5, 1.5],
    hide_wind_in_obs: true,
  },
}

function formatRelativeTime(tsSeconds: number): string {
  if (!Number.isFinite(tsSeconds) || tsSeconds <= 0) return '—'
  const delta = Math.max(0, Date.now() / 1000 - tsSeconds)
  if (delta < 60) return `${Math.floor(delta)}s ago`
  if (delta < 3600) return `${Math.floor(delta / 60)}m ago`
  if (delta < 86400) return `${Math.floor(delta / 3600)}h ago`
  return new Date(tsSeconds * 1000).toLocaleDateString()
}

const ALGO_OPTIONS = [
  { value: 'ppo', label: 'PPO (Clipped Surrogate + GAE)' },
  { value: 'sac', label: 'SAC (Twin Q + Auto Alpha)' },
  { value: 'td3', label: 'TD3 (Delayed Actor)' },
  { value: 'bc_dagger', label: 'BC / DAgger (Interactive)' },
]

const POLICY_OPTIONS = [
  { value: 'edge_mlp', label: 'Edge MLP (Ultra-Low Latency)' },
  { value: 'edge_gru', label: 'Edge GRU (Recurrent Memory)' },
  { value: 'lidar_cnn', label: '1D LiDAR CNN + MLP' },
  { value: 'hf_backbone_adapter', label: 'HF Backbone Adapter' },
  { value: 'decision_transformer', label: 'Decision Transformer (Sequence)' },
  { value: 'tcn_decision', label: 'TCN Decision Net (Multi-Scale)' },
]

const FORMAT_OPTIONS = [
  { value: 'jsonl', label: 'JSONL (Streaming)' },
  { value: 'parquet', label: 'Parquet (PyArrow)' },
  { value: 'csv', label: 'CSV (Spreadsheet)' },
  { value: 'npz', label: 'NPZ (NumPy Arrays)' },
  { value: 'lerobot_zip', label: 'LeRobot ZIP Bundle' },
]

const PRECISION_OPTIONS = [
  { value: 'fp32', label: 'FP32' },
  { value: 'fp16', label: 'FP16' },
  { value: 'int8', label: 'INT8' },
]

const TASK_OPTIONS: { value: RLTaskType; label: string }[] = [
  { value: 'obstacle_avoidance', label: 'Obstacle Avoidance' },
  { value: 'flight_control', label: 'Local Flight / Motor Control' },
  { value: 'incident_recovery', label: 'Incident Recovery' },
  { value: 'waypoint_nav', label: 'Waypoint Navigation' },
]

const MODEL_1B_PRESETS = [
  { id: 'auto', label: 'Auto (Hardware Default)' },
  { id: 'Qwen/Qwen2.5-0.5B-Instruct', label: 'Qwen2.5-0.5B (<1B)' },
  { id: 'HuggingFaceTB/SmolLM2-360M-Instruct', label: 'SmolLM2-360M (<1B)' },
  { id: 'Qwen/Qwen3-0.6B', label: 'Qwen3-0.6B (<1B)' },
  { id: 'Qwen/Qwen2.5-1.5B-Instruct', label: 'Qwen2.5-1.5B' },
  { id: 'Qwen/Qwen3-1.7B', label: 'Qwen3-1.7B' },
]

const FALLBACK_CATALOG_MODELS: ModelCatalogEntry[] = [
  {
    model_id: 'HuggingFaceTB/SmolLM2-360M-Instruct',
    display_name: 'SmolLM2 360M Instruct',
    family: 'hf_llm',
    architecture: 'llama',
    param_count: 361_821_120,
    within_2b_cap: true,
    min_ram_gb: 2.5,
    preferred_devices: ['mps', 'cuda', 'cpu'],
    requires_hf_download: true,
    description: 'Compact <1B HF instruction model',
  },
  {
    model_id: 'Qwen/Qwen2.5-0.5B-Instruct',
    display_name: 'Qwen2.5 0.5B Instruct',
    family: 'hf_llm',
    architecture: 'qwen2',
    param_count: 494_032_768,
    within_2b_cap: true,
    min_ram_gb: 3.0,
    preferred_devices: ['mps', 'cuda', 'cpu'],
    requires_hf_download: true,
    description: 'Fast <1B Qwen chat & JSON control bridge model',
  },
  {
    model_id: 'Qwen/Qwen3-0.6B',
    display_name: 'Qwen3 0.6B',
    family: 'hf_llm',
    architecture: 'qwen3',
    param_count: 751_632_384,
    within_2b_cap: true,
    min_ram_gb: 3.5,
    preferred_devices: ['mps', 'cuda', 'cpu'],
    requires_hf_download: true,
    description: 'Compact Qwen3 <1B model',
  },
  {
    model_id: 'Qwen/Qwen2.5-1.5B-Instruct',
    display_name: 'Qwen2.5 1.5B Instruct',
    family: 'hf_llm',
    architecture: 'qwen2',
    param_count: 1_543_714_304,
    within_2b_cap: true,
    min_ram_gb: 6.0,
    preferred_devices: ['mps', 'cuda'],
    requires_hf_download: false,
    description: '1.5B local HF model (LoRA compatible)',
  },
  {
    model_id: 'edge_mlp',
    display_name: 'Edge MLP Policy',
    family: 'neural_policy',
    architecture: 'edge_mlp',
    param_count: 35_000,
    within_2b_cap: true,
    min_ram_gb: 0.2,
    preferred_devices: ['cpu', 'npu', 'mps', 'cuda'],
    requires_hf_download: false,
    description: 'Ultra-low-latency feedforward policy',
  },
  {
    model_id: 'edge_gru',
    display_name: 'Edge GRU Policy',
    family: 'neural_policy',
    architecture: 'edge_gru',
    param_count: 110_000,
    within_2b_cap: true,
    min_ram_gb: 0.3,
    preferred_devices: ['cpu', 'mps', 'cuda'],
    requires_hf_download: false,
    description: 'Recurrent GRU policy for partial observability',
  },
  {
    model_id: 'lidar_cnn',
    display_name: '1D LiDAR CNN Policy',
    family: 'neural_policy',
    architecture: 'lidar_cnn',
    param_count: 68_000,
    within_2b_cap: true,
    min_ram_gb: 0.3,
    preferred_devices: ['cpu', 'mps', 'cuda'],
    requires_hf_download: false,
    description: '1D Conv LiDAR spatial encoder',
  },
  {
    model_id: 'hf_backbone_adapter',
    display_name: 'HF Backbone Adapter',
    family: 'neural_policy',
    architecture: 'hf_backbone_adapter',
    param_count: 120_000,
    within_2b_cap: true,
    min_ram_gb: 0.3,
    preferred_devices: ['cpu', 'mps', 'cuda'],
    requires_hf_download: false,
    description: 'Residual LayerNorm/SiLU adapter network',
  },
  {
    model_id: 'decision_transformer',
    display_name: 'Decision Transformer',
    family: 'decision_model',
    architecture: 'decision_transformer',
    param_count: 185_000,
    within_2b_cap: true,
    min_ram_gb: 0.5,
    preferred_devices: ['mps', 'cuda', 'cpu'],
    requires_hf_download: false,
    description: 'Causal sequence Transformer decision model',
  },
  {
    model_id: 'tcn_decision',
    display_name: 'TCN Decision Net',
    family: 'decision_model',
    architecture: 'tcn_decision',
    param_count: 140_000,
    within_2b_cap: true,
    min_ram_gb: 0.4,
    preferred_devices: ['cpu', 'mps', 'cuda'],
    requires_hf_download: false,
    description: 'Multi-scale dilated TCN + GLU decision model',
  },
]

const ADAPTIVE_GAIN_FIELDS: { key: string; label: string; digits?: number }[] = [
  { key: 'kp_pos', label: 'kp_pos', digits: 2 },
  { key: 'kp_vel', label: 'kp_vel', digits: 2 },
  { key: 'kp_att', label: 'kp_att', digits: 2 },
  { key: 'k_wind', label: 'k_wind', digits: 2 },
  { key: 'max_speed_mps', label: 'max_spd', digits: 2 },
  { key: 'max_tilt_rad', label: 'max_tilt', digits: 2 },
  { key: 'cbf_safety_dist_m', label: 'cbf_dist', digits: 2 },
  { key: 'agl_floor_gain', label: 'agl_gain', digits: 2 },
  { key: 'residual_scale', label: 'res_scale', digits: 2 },
]

function formatHardwarePill(hw: HardwareCapabilities | undefined | null): string {
  if (!hw) return 'Detecting hardware...'
  const cpuLabel = hw.cpu_brand?.trim() || hw.machine || 'Host'
  const devLabel = String(hw.effective_device || hw.gpu_backend || 'cpu').toUpperCase()
  const ramLabel = `${Math.round(hw.total_ram_gb)} GB`
  const npuTag = hw.npu_available
    ? hw.npu_backend === 'apple_ane'
      ? ' · ANE'
      : hw.npu_backend
        ? ` · ${hw.npu_backend.toUpperCase()}`
        : ' · NPU'
    : ''
  return `${cpuLabel} · ${devLabel} · ${ramLabel}${npuTag}`
}

function formatParams(n: number | undefined): string {
  if (!n || !Number.isFinite(n)) return '—'
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`
  return String(n)
}

export function RLModelPanel() {
  const rlConfig = useDroneLabStore((s) => s.rlConfig)
  const setRLConfig = useDroneLabStore((s) => s.setRLConfig)
  const saveRLConfig = useDroneLabStore((s) => s.saveRLConfig)
  const health = useDroneLabStore((s) => s.health)
  const activeRLJob = useDroneLabStore((s) => s.activeRLJob)
  const setActiveRLJob = useDroneLabStore((s) => s.setActiveRLJob)
  const evalPolicy = useDroneLabStore((s) => s.evalPolicy)
  const setEvalPolicy = useDroneLabStore((s) => s.setEvalPolicy)
  const setActiveStage = useDroneLabStore((s) => s.setActiveStage)
  const refreshDatasetSummary = useDroneLabStore((s) => s.refreshDatasetSummary)
  const checkDatasetIntegrity = useDroneLabStore((s) => s.checkDatasetIntegrity)
  const controlStatus = useDroneLabStore((s) => s.controlStatus)
  const setControlStatus = useDroneLabStore((s) => s.setControlStatus)
  const refreshControlStatus = useDroneLabStore((s) => s.refreshControlStatus)
  const modelCatalog = useDroneLabStore((s) => s.modelCatalog)
  const refreshModelCatalog = useDroneLabStore((s) => s.refreshModelCatalog)
  const selectModelInStore = useDroneLabStore((s) => s.selectModel)
  const robot = useDroneLabStore((s) => s.robot)
  const setRobot = useDroneLabStore((s) => s.setRobot)
  const env = useDroneLabStore((s) => s.env)
  const setEnv = useDroneLabStore((s) => s.setEnv)
  const saveEnv = useDroneLabStore((s) => s.saveEnv)
  const historyCount = useDroneLabStore((s) => s.historyCount)
  const setHistoryCount = useDroneLabStore((s) => s.setHistoryCount)
  const userDatasetsCount = useDroneLabStore((s) => s.userDatasetsCount)
  const setUserDatasetsCount = useDroneLabStore((s) => s.setUserDatasetsCount)
  const openDatasetTab = useDroneLabStore((s) => s.openDatasetTab)
  const startNewSimulation = useDroneLabStore((s) => s.startNewSimulation)
  const restoreHistoryRun = useDroneLabStore((s) => s.restoreHistoryRun)

  const [subTab, setSubTab] = useState<'rl' | 'parallel' | 'models' | 'reward' | 'history' | 'ssh'>('rl')
  const [saving, setSaving] = useState(false)
  const [notice, setNotice] = useState<{ kind: 'success' | 'error'; text: string } | null>(null)
  const [newSimConfirm, setNewSimConfirm] = useState(false)
  const [newSimBusy, setNewSimBusy] = useState(false)

  // 5-slot History state
  const [historyEntries, setHistoryEntries] = useState<HistoryEntry[]>([])
  const [historyMax, setHistoryMax] = useState(5)
  const [historyLoading, setHistoryLoading] = useState(false)
  const [historyBusyId, setHistoryBusyId] = useState<string | null>(null)
  const [confirmDeleteRunId, setConfirmDeleteRunId] = useState<string | null>(null)

  // Sim2Real / SysID & BYOD list state
  const [userDatasetsList, setUserDatasetsList] = useState<UserDatasetMeta[]>([])
  const [sysidDatasetId, setSysidDatasetId] = useState<string>('')
  const [sysidBusy, setSysidBusy] = useState(false)
  const [sysidApplying, setSysidApplying] = useState(false)
  const [sysidResult, setSysidResult] = useState<SysIDFitResponse | null>(null)
  const [physicsSaving, setPhysicsSaving] = useState(false)

  // Headless parallel RL, collection, evaluation & 1B experiment state
  const [totalTrainSteps, setTotalTrainSteps] = useState(8192)
  const [evalEpisodes, setEvalEpisodes] = useState(5)
  const [headlessPrecision, setHeadlessPrecision] = useState<PrecisionType>('fp32')
  const [stepsPerEnv, setStepsPerEnv] = useState(250)
  const [collectSeed, setCollectSeed] = useState(42)
  const [clearBeforeCollect, setClearBeforeCollect] = useState(false)
  const [artifactPath, setArtifactPath] = useState('')
  const [evalResult, setEvalResult] = useState<PolicyEvalResponse | null>(null)
  const [evalBusy, setEvalBusy] = useState(false)
  const [loadBusy, setLoadBusy] = useState(false)
  const [trainResult, setTrainResult] = useState<Record<string, unknown> | null>(null)
  const [collectResult, setCollectResult] = useState<Record<string, unknown> | null>(null)
  const [exp1BResult, setExp1BResult] = useState<Local1BExperimentReport | null>(null)
  const [exp1BModelId, setExp1BModelId] = useState('auto')
  const [exp1BPresetId, setExp1BPresetId] = useState('urban_corridor')
  const [exp1BMaxSteps, setExp1BMaxSteps] = useState(120)
  const [exp1BStride, setExp1BStride] = useState(10)
  const [exp1BBcDistill, setExp1BBcDistill] = useState(true)
  const [exp1BUseBridge, setExp1BUseBridge] = useState(true)

  // Model Selection & Adaptive Control UI state
  const [selMode, setSelMode] = useState<ModelSelectionMode>(
    rlConfig.model_selection_mode ?? 'auto',
  )
  const [selectedCatalogId, setSelectedCatalogId] = useState<string>(
    rlConfig.selected_model_id ?? 'decision_transformer',
  )
  const [modelSelectBusy, setModelSelectBusy] = useState(false)
  const [ctrlBusy, setCtrlBusy] = useState(false)

  // Multi-Model Eval Suite state
  const [suitePresetId, setSuitePresetId] = useState('urban_corridor')
  const [suiteMaxSteps, setSuiteMaxSteps] = useState(90)
  const [evalSuiteReport, setEvalSuiteReport] = useState<MultiModelEvalReport | null>(null)

  // Local models
  const [modelsDir, setModelsDir] = useState('~/DroneLab_Workspace/models')
  const [localModels, setLocalModels] = useState<LocalModelItem[]>([])
  const [connectedFolders, setConnectedFolders] = useState<string[]>([])
  const [customFolder, setCustomFolder] = useState('')

  // Hugging Face
  const [hfQuery, setHfQuery] = useState('robotics policy')
  const [hfResults, setHfResults] = useState<HFModelItem[]>([])
  const [hfSearching, setHfSearching] = useState(false)
  const [dlJob, setDlJob] = useState<HFDownloadJob | null>(null)

  // Export
  const [exportFmt, setExportFmt] = useState<DatasetFormat>('jsonl')
  const [edgePrecision, setEdgePrecision] = useState<PrecisionType>('fp32')
  const [exportingEdge, setExportingEdge] = useState(false)
  const [checkpointAvailable, setCheckpointAvailable] = useState(false)

  // SSH Compute
  const [computeHost, setComputeHost] = useState<'local' | 'ssh'>('local')
  const [ssh, setSsh] = useState<SSHConfig>({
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
  })
  const [showKeyPathFallback, setShowKeyPathFallback] = useState(false)
  const [sshStatus, setSshStatus] = useState<string>('')
  const [sshBusy, setSshBusy] = useState(false)

  const loadLocalModels = async () => {
    try {
      const res = await api.getLocalModels()
      if (res.models_dir) setModelsDir(res.models_dir)
      if (res.connected_folders) setConnectedFolders(res.connected_folders)
      setLocalModels(res.models ?? res.items ?? [])
    } catch {
      // backend might be warming up
    }
  }

  const loadEvalReports = async () => {
    try {
      const res = await api.getEvalReports()
      const mmReport = res.multi_model_eval ?? res.latest_multi_model
      if (mmReport) {
        setEvalSuiteReport(mmReport)
      }
    } catch {
      // backend might be warming up
    }
  }

  useEffect(() => {
    let alive = true
    const refreshCheckpoint = async () => {
      try {
        const status = await api.getCheckpointStatus()
        if (alive) setCheckpointAvailable(Boolean(status.available))
      } catch {
        if (alive) setCheckpointAvailable(false)
      }
    }
    void refreshCheckpoint()
    const timer = window.setInterval(() => {
      void refreshCheckpoint()
    }, 2500)
    return () => {
      alive = false
      window.clearInterval(timer)
    }
  }, [])

  const loadHistory = async () => {
    setHistoryLoading(true)
    try {
      const res = await api.listHistory()
      setHistoryEntries(res.entries ?? [])
      setHistoryMax(res.max_entries ?? 5)
      setHistoryCount(res.count ?? (res.entries?.length ?? 0))
    } catch {
      // backend might be warming up
    } finally {
      setHistoryLoading(false)
    }
  }

  const loadUserDatasetsList = async () => {
    try {
      const res = await api.listUserDatasets()
      setUserDatasetsList(res.datasets ?? [])
      setUserDatasetsCount(res.count ?? (res.datasets?.length ?? 0))
    } catch {
      // backend might be warming up
    }
  }

  useEffect(() => {
    if (subTab === 'models' || subTab === 'parallel' || subTab === 'rl') loadLocalModels()
    if (subTab === 'rl') {
      refreshModelCatalog().catch(() => {})
      refreshControlStatus().catch(() => {})
      loadUserDatasetsList()
    }
    if (subTab === 'parallel') {
      loadEvalReports()
    }
    if (subTab === 'history') {
      loadHistory()
    }
  }, [subTab])

  useEffect(() => {
    if (rlConfig.model_selection_mode) {
      setSelMode(rlConfig.model_selection_mode)
    }
    if (rlConfig.selected_model_id) {
      setSelectedCatalogId(rlConfig.selected_model_id)
    } else if (modelCatalog?.current_selection?.model_id) {
      setSelectedCatalogId(modelCatalog.current_selection.model_id)
    }
  }, [
    rlConfig.model_selection_mode,
    rlConfig.selected_model_id,
    modelCatalog?.current_selection?.model_id,
  ])

  // Poll active headless train / parallel collect / 1B experiment / eval suite job
  useEffect(() => {
    if (
      !activeRLJob ||
      activeRLJob.status === 'completed' ||
      activeRLJob.status === 'failed'
    ) {
      return
    }
    const jobId = activeRLJob.job_id
    const timer = window.setInterval(async () => {
      try {
        const next: JobStatusResponse = await api.getRLJobStatus(jobId)
        setActiveRLJob(next)
        if (next.status === 'completed') {
          const res = (next.result ?? {}) as Record<string, unknown>
          if (next.kind === 'headless_train' || next.kind === 'train_headless') {
            setTrainResult(res)
            const ckpt = typeof res.checkpoint_path === 'string' ? res.checkpoint_path : ''
            if (ckpt) setArtifactPath(ckpt)
            setNotice({ kind: 'success', text: 'Headless parallel RL training completed' })
            loadLocalModels()
            refreshControlStatus().catch(() => {})
          } else if (next.kind === 'parallel_collect' || next.kind === 'collect_parallel') {
            setCollectResult(res)
            refreshDatasetSummary()
            checkDatasetIntegrity().catch(() => {})
            setNotice({
              kind: 'success',
              text: `Parallel dataset collection completed · ${res.total_collected ?? 0} transitions @ ${Math.round(Number(res.steps_per_sec ?? 0))} steps/s`,
            })
          } else if (next.kind === 'local_1b_experiment') {
            setExp1BResult(res as unknown as Local1BExperimentReport)
            refreshDatasetSummary()
            setNotice({
              kind: 'success',
              text: `Local ~1B experiment completed · ${String(res.model_id ?? exp1BModelId)}`,
            })
          } else if (next.kind === 'evaluate_suite') {
            setEvalSuiteReport(res as unknown as MultiModelEvalReport)
            loadEvalReports()
            setNotice({
              kind: 'success',
              text: `Multi-model evaluation suite completed · ${Array.isArray(res.models) ? res.models.length : 0} models`,
            })
          } else {
            setNotice({ kind: 'success', text: 'Background RL job completed' })
          }
        } else if (next.status === 'failed') {
          setNotice({
            kind: 'error',
            text: `${next.kind || 'Job'} failed: ${next.error || next.message || 'Unknown error'}`,
          })
        }
      } catch {
        // ignore transient poll errors
      }
    }, 650)
    return () => window.clearInterval(timer)
  }, [activeRLJob, setActiveRLJob, refreshDatasetSummary, checkDatasetIntegrity, exp1BModelId, refreshControlStatus])

  useEffect(() => {
    if (!dlJob || dlJob.status === 'completed' || dlJob.status === 'failed' || dlJob.status === 'done') {
      return
    }
    const timer = window.setInterval(async () => {
      try {
        const next = await api.getHFDownloadStatus(dlJob.job_id)
        setDlJob(next)
        if (next.status === 'completed' || next.status === 'done') {
          setNotice({ kind: 'success', text: `Hugging Face model downloaded · ${next.repo_id}` })
          loadLocalModels()
        } else if (next.status === 'failed') {
          setNotice({
            kind: 'error',
            text: `Download failed: ${next.error || next.message || 'Unknown error'}`,
          })
        }
      } catch {
        // ignore transient poll errors
      }
    }, 1200)
    return () => window.clearInterval(timer)
  }, [dlJob])

  const drCfg: DomainRandomizationConfig = rlConfig.domain_randomization ?? DEFAULT_DOMAIN_RANDOMIZATION
  const updateDR = (patch: Partial<DomainRandomizationConfig>) => {
    setRLConfig({
      ...rlConfig,
      domain_randomization: { ...drCfg, ...patch },
    })
  }

  const applySim2RealDRPreset = async (preset: 'standard' | 'aggressive') => {
    const nextCfg = {
      ...rlConfig,
      domain_randomization: {
        ...drCfg,
        ...SIM2REAL_DR_PRESETS[preset],
      },
    }
    setRLConfig(nextCfg)
    try {
      await saveRLConfig(nextCfg)
      setNotice({
        kind: 'success',
        text: `Applied ${preset === 'standard' ? 'Standard' : 'Aggressive'} Sim2Real DR preset`,
      })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Preset save failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    }
  }

  const updateSim2RealPhysics = (patch: Partial<typeof env.physics>) => {
    setEnv({
      ...env,
      physics: { ...env.physics, ...patch },
    })
  }

  const commitSim2RealPhysics = async (patch?: Partial<typeof env.physics>) => {
    const nextEnv = patch ? { ...env, physics: { ...env.physics, ...patch } } : env
    if (patch) setEnv(nextEnv)
    setPhysicsSaving(true)
    setNotice(null)
    try {
      await saveEnv(nextEnv)
      setNotice({ kind: 'success', text: 'Sim2Real physics & latency settings saved' })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Physics save failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setPhysicsSaving(false)
    }
  }

  const handleRunSysID = async (applyToRobot: boolean) => {
    if (applyToRobot) setSysidApplying(true)
    else setSysidBusy(true)
    setNotice(null)
    try {
      const res = await api.fitSysID({
        dataset_id: sysidDatasetId || null,
        apply_to_robot: applyToRobot,
      })
      setSysidResult(res)
      if (applyToRobot) {
        const patchedRobot = res.robot ?? res.patched_robot
        if (patchedRobot) {
          setRobot(patchedRobot)
        } else {
          try {
            setRobot(await api.getActiveRobot())
          } catch {
            // keep current robot
          }
        }
        if (res.recommended_dr_config) {
          const nextCfg = {
            ...rlConfig,
            domain_randomization: {
              ...drCfg,
              ...res.recommended_dr_config,
              enabled: true,
            },
          }
          setRLConfig(nextCfg)
          await saveRLConfig(nextCfg).catch(() => {})
        }
        refreshControlStatus().catch(() => {})
        setNotice({
          kind: 'success',
          text: `SysID applied · score ${formatNum(res.sim2real_score, 1)}/100 · RMSE −${formatNum(res.improvement_pct, 1)}%`,
        })
      } else {
        setNotice({
          kind: 'success',
          text: `System ID complete · score ${formatNum(res.sim2real_score, 1)}/100 (${formatNum(res.improvement_pct, 1)}% RMSE gain)`,
        })
      }
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `System ID failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setSysidBusy(false)
      setSysidApplying(false)
    }
  }

  const handleNewSim = async () => {
    setNewSimBusy(true)
    setNotice(null)
    try {
      await startNewSimulation({
        archive_current: true,
        clear_dataset: true,
        reset_robot_pose: true,
      })
      setNewSimConfirm(false)
      await loadHistory()
      setNotice({ kind: 'success', text: 'Previous run archived · fresh simulation ready' })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `New simulation reset failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setNewSimBusy(false)
    }
  }

  const handleRestoreRun = async (runId: string, label: string) => {
    setHistoryBusyId(runId)
    setNotice(null)
    try {
      await restoreHistoryRun(runId)
      await loadHistory()
      setNotice({ kind: 'success', text: `Restored run · ${label}` })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Restore failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setHistoryBusyId(null)
    }
  }

  const handleDeleteRun = async (runId: string) => {
    setHistoryBusyId(runId)
    setNotice(null)
    try {
      await api.deleteHistory(runId)
      setConfirmDeleteRunId(null)
      await loadHistory()
      setNotice({ kind: 'success', text: 'History entry deleted' })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Delete failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setHistoryBusyId(null)
    }
  }

  const jobRunning = Boolean(
    activeRLJob && (activeRLJob.status === 'queued' || activeRLJob.status === 'running'),
  )

  const handleStartHeadlessTrain = async () => {
    setNotice(null)
    try {
      const { job_id, status } = await api.startHeadlessTrain({
        rl_config: rlConfig,
        total_steps: totalTrainSteps,
        eval_episodes: evalEpisodes,
        export_precision: headlessPrecision,
      })
      setActiveRLJob({
        job_id,
        kind: 'headless_train',
        status: (status as JobStatusResponse['status']) || 'queued',
        progress_pct: 0,
        message: 'Queued headless parallel PPO training...',
      })
      setNotice({
        kind: 'success',
        text: `Headless parallel training started · ${rlConfig.num_envs ?? 4} envs · ${totalTrainSteps} steps`,
      })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Headless train launch failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    }
  }

  const handleStartParallelCollect = async () => {
    setNotice(null)
    try {
      const { job_id, status } = await api.startParallelCollect({
        num_envs: rlConfig.num_envs ?? 4,
        steps_per_env: stepsPerEnv,
        task: rlConfig.task ?? 'obstacle_avoidance',
        domain_randomization: drCfg,
        policy_path: artifactPath.trim() || null,
        seed: collectSeed,
        export_format: null,
        clear_existing: clearBeforeCollect,
      })
      setActiveRLJob({
        job_id,
        kind: 'parallel_collect',
        status: (status as JobStatusResponse['status']) || 'queued',
        progress_pct: 0,
        message: 'Queued parallel data collection...',
      })
      setNotice({
        kind: 'success',
        text: `Parallel data collection started · ${rlConfig.num_envs ?? 4} envs × ${stepsPerEnv} steps`,
      })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Parallel collection failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    }
  }

  const handleEvaluatePolicy = async (targetPath?: string) => {
    setEvalBusy(true)
    setNotice(null)
    try {
      const p = (targetPath ?? artifactPath).trim() || null
      const res = await api.evaluatePolicy({
        artifact_path: p,
        num_episodes: evalEpisodes,
        seed: rlConfig.seed ?? 100,
        deterministic: true,
      })
      setEvalResult(res)
      setNotice({
        kind: 'success',
        text: `Policy evaluation complete · Return ${res.mean_return.toFixed(1)} · Success ${(res.success_rate * 100).toFixed(0)}%`,
      })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Policy evaluation failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setEvalBusy(false)
    }
  }

  const handleLoadPolicyIn3D = async (targetPath?: string) => {
    const p = (targetPath ?? artifactPath).trim()
    if (!p) {
      setNotice({ kind: 'error', text: 'Select or enter a policy artifact path first' })
      return
    }
    setLoadBusy(true)
    setNotice(null)
    try {
      const res = await api.loadPolicyForEval({
        artifact_path: p,
        start_eval_preview: true,
      })
      setArtifactPath(res.artifact_path)
      setEvalPolicy({
        active: res.eval_policy_active,
        artifact_path: res.artifact_path,
        policy_type: res.policy_type,
        obs_dim: res.obs_dim,
        action_dim: res.action_dim,
      })
      setActiveStage('train')
      setNotice({
        kind: 'success',
        text: `Loaded policy in live 3D preview · ${res.policy_type} (${res.obs_dim}→${res.action_dim})`,
      })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Load policy failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setLoadBusy(false)
    }
  }

  const handleStartLocal1B = async () => {
    setNotice(null)
    const rawModel = exp1BModelId.trim()
    const isAuto = !rawModel || rawModel.toLowerCase() === 'auto'
    const mode: ModelSelectionMode = isAuto ? 'auto' : 'explicit'
    const modelIdPayload = isAuto ? null : rawModel
    try {
      const { job_id, status } = await api.startLocal1BExperiment({
        model_id: modelIdPayload,
        selection_mode: mode,
        preset_id: exp1BPresetId.trim() || 'urban_corridor',
        max_steps: exp1BMaxSteps,
        decision_stride: exp1BStride,
        run_bc_distill: exp1BBcDistill,
        use_control_bridge: exp1BUseBridge,
        seed: rlConfig.seed ?? 42,
      })
      setActiveRLJob({
        job_id,
        kind: 'local_1b_experiment',
        status: (status as JobStatusResponse['status']) || 'queued',
        progress_pct: 0,
        message: isAuto
          ? 'Running hardware-aware default HF model closed-loop sim...'
          : `Running ${rawModel} closed-loop sim...`,
      })
      setNotice({
        kind: 'success',
        text: isAuto
          ? 'Local <1B–2B experiment started · Auto (Hardware Default)'
          : `Local <1B–2B experiment started · ${rawModel}`,
      })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Local ~1B launch failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    }
  }

  const catalogModels = modelCatalog?.models?.length ? modelCatalog.models : FALLBACK_CATALOG_MODELS
  const hfCatalogModels = catalogModels.filter((m) => m.family === 'hf_llm')
  const neuralCatalogModels = catalogModels.filter((m) => m.family === 'neural_policy')
  const decisionCatalogModels = catalogModels.filter((m) => m.family === 'decision_model')
  const activeCatalogEntry = catalogModels.find((m) => m.model_id === selectedCatalogId)

  const handleApplyModelSelection = async (overrideMode?: ModelSelectionMode) => {
    const mode = overrideMode ?? selMode
    setModelSelectBusy(true)
    setNotice(null)
    try {
      const entry = catalogModels.find((m) => m.model_id === selectedCatalogId)
      const res = await selectModelInStore({
        selection_mode: mode,
        model_id: mode === 'explicit' ? selectedCatalogId : null,
        model_family: mode === 'explicit' ? (entry?.family ?? null) : null,
        device: 'auto',
        activate: true,
      })
      setSelMode(res.selection_mode)
      setSelectedCatalogId(res.decision.model_id)
      setNotice({
        kind: 'success',
        text: `Model active (${res.selection_mode}): ${res.decision.model_id} · ${res.decision.device.toUpperCase()} (${res.decision.reason})`,
      })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Model selection failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setModelSelectBusy(false)
    }
  }

  const handleResetControlContext = async () => {
    setCtrlBusy(true)
    setNotice(null)
    try {
      const res = await api.nudgeControlSettings({ reset_to_context: true })
      setControlStatus(res)
      setNotice({ kind: 'success', text: 'Adaptive control settings reset to context baseline' })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Control reset failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setCtrlBusy(false)
    }
  }

  const handleStartMultiModelEval = async () => {
    setNotice(null)
    try {
      const { job_id, status } = await api.startMultiModelEval({
        include_hardware_default: true,
        preset_id: suitePresetId.trim() || 'urban_corridor',
        max_steps: suiteMaxSteps,
        decision_stride: 15,
        seed: rlConfig.seed ?? 42,
        save_to_workspace: true,
      })
      setActiveRLJob({
        job_id,
        kind: 'evaluate_suite',
        status: (status as JobStatusResponse['status']) || 'queued',
        progress_pct: 0,
        message: 'Queued multi-architecture evaluation suite...',
      })
      setNotice({
        kind: 'success',
        text: `Multi-model eval suite started on ${suitePresetId.trim() || 'urban_corridor'}`,
      })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Multi-model eval launch failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    }
  }

  const commitRL = async () => {
    setSaving(true)
    setNotice(null)
    try {
      await saveRLConfig(rlConfig)
      setNotice({ kind: 'success', text: 'RL configuration saved' })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Save failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setSaving(false)
    }
  }

  const handleConnectFolder = async () => {
    if (!customFolder.trim()) return
    setNotice(null)
    try {
      const res = await api.connectModelFolder(customFolder.trim())
      if (res.connected_folders) setConnectedFolders(res.connected_folders)
      if (res.models) setLocalModels(res.models)
      setNotice({ kind: 'success', text: `Custom model folder connected · ${customFolder.trim()}` })
      setCustomFolder('')
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Connect folder failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    }
  }

  const handleHFSearch = async () => {
    setHfSearching(true)
    setNotice(null)
    try {
      const items = await api.searchHFModels(hfQuery)
      setHfResults(items)
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `HF search failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setHfSearching(false)
    }
  }

  const handleHFDownload = async (repoId: string) => {
    setNotice(null)
    try {
      const job = await api.downloadHFModel(repoId)
      setDlJob(job)
      setNotice({ kind: 'success', text: `Downloading from Hugging Face Hub · ${repoId}` })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `HF download failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    }
  }

  const handleExportEdge = async () => {
    if (!checkpointAvailable) {
      setNotice({
        kind: 'error',
        text: 'No trained checkpoint is available yet. Start training first.',
      })
      return
    }
    setExportingEdge(true)
    setNotice(null)
    try {
      const res = await api.exportEdgeModel(edgePrecision)
      setNotice({
        kind: 'success',
        text: `Edge policy exported · ${res.filename || res.format || 'ONNX / TorchScript ready'}`,
      })
      if (res.filename) {
        triggerFileDownload(api.downloadModelUrl(res.filename), res.filename)
      }
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Edge export failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setExportingEdge(false)
    }
  }

  const handleExportDatasetQuick = async () => {
    setNotice(null)
    try {
      const res = await api.exportDataset({
        format: exportFmt,
        include_lidar: true,
        include_human_only: false,
        filename_prefix: 'dronelab_dataset',
      })
      setNotice({
        kind: 'success',
        text: `Exported ${exportFmt.toUpperCase()} · ${res.rows ?? 0} transitions`,
      })
      if (res.filename) {
        triggerFileDownload(api.downloadDatasetUrl(res.filename), res.filename)
      }
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Dataset export failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    }
  }

  const handleSSHTest = async () => {
    setSshBusy(true)
    setNotice(null)
    try {
      const res = await api.sshTest(ssh)
      const ok = Boolean(res.ok || res.connected)
      const msg = ok
        ? `Connected · ${res.gpu || res.uname || 'GPU ready'}`
        : res.error || res.message || 'Unreachable'
      setSshStatus(msg)
      setNotice({
        kind: ok ? 'success' : 'error',
        text: `${ok ? 'SSH GPU probe succeeded' : 'SSH probe failed'} · ${msg}`,
      })
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      setSshStatus(msg)
      setNotice({ kind: 'error', text: `SSH test failed: ${msg}` })
    } finally {
      setSshBusy(false)
    }
  }

  const handleSSHRun = async () => {
    setSshBusy(true)
    setNotice(null)
    try {
      await api.sshSyncAndRun({ ssh, rl_config: rlConfig })
      setSshStatus('Remote training synced & launched')
      setNotice({ kind: 'success', text: 'Remote SSH training started' })
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      setSshStatus(msg)
      setNotice({ kind: 'error', text: `Remote launch failed: ${msg}` })
    } finally {
      setSshBusy(false)
    }
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <h2 className="text-[15px] font-semibold text-white">Online RL &amp; Models</h2>
          <p className="mt-0.5 text-[12px] text-neutral-400">
            {health?.mps_available
              ? 'Apple MPS GPU Active'
              : health?.cuda_available
                ? 'NVIDIA CUDA GPU Active'
                : 'PyTorch Auto-Device'}
            {health?.torch_version ? ` · v${health.torch_version}` : ''}
          </p>
        </div>
        <GlassButton
          size="sm"
          material="tinted"
          onClick={() => setNewSimConfirm((v) => !v)}
          icon={<HugeiconsIcon icon={Add01Icon} />}
          iconPosition="start"
          className="shrink-0 bg-raised text-ink"
          title="Archive current run and start a fresh simulation"
        >
          New Sim
        </GlassButton>
      </div>

      {newSimConfirm && (
        <div className="studio-section flex flex-col gap-2 rounded-xl border-accent/40 p-2.5 text-[11px]">
          <div className="text-ink">
            Archive current run to History ({historyCount}/{historyMax}), clear dataset, and reset robot pose?
          </div>
          <div className="flex gap-2">
            <GlassButton
              size="sm"
              material="tinted"
              onClick={() => setNewSimConfirm(false)}
              className="flex-1 bg-white/[0.06] text-muted"
            >
              Cancel
            </GlassButton>
            <GlassButton
              size="sm"
              material="tinted"
              disabled={newSimBusy}
              onClick={() => void handleNewSim()}
              className="flex-1 bg-ink text-black"
            >
              {newSimBusy ? 'Resetting…' : 'Start Fresh'}
            </GlassButton>
          </div>
        </div>
      )}

      {/* Sub-navigation (3x2 grid so every label stays legible with zero truncation) */}
      <div className="grid grid-cols-3 gap-1 rounded-xl border border-white/10 bg-white/[0.03] p-1">
        {(
          [
            ['rl', 'Algo'],
            ['parallel', 'Parallel'],
            ['models', 'Models'],
            ['reward', 'Reward'],
            ['history', `History (${historyCount}/${historyMax})`],
            ['ssh', 'SSH'],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setSubTab(id)}
            className={`h-7 cursor-pointer rounded-lg px-1.5 text-[11px] font-medium whitespace-nowrap tabular-nums transition-colors ${
              subTab === id
                ? 'bg-ink text-black'
                : 'text-neutral-400 hover:bg-white/[0.06] hover:text-white'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {notice && (
        <div
          role={notice.kind === 'error' ? 'alert' : 'status'}
          className={`flex items-start justify-between gap-2 rounded-xl border px-3 py-2 text-[11px] leading-snug ${
            notice.kind === 'error'
              ? 'border-rose-500/30 bg-rose-500/10 text-rose-200'
              : 'border-emerald-500/25 bg-emerald-500/10 text-emerald-200'
          }`}
        >
          <span className="min-w-0 break-words">{notice.text}</span>
          <button
            type="button"
            onClick={() => setNotice(null)}
            aria-label="Dismiss notice"
            className="shrink-0 cursor-pointer text-[10px] opacity-70 hover:opacity-100"
          >
            ✕
          </button>
        </div>
      )}

      {/* SUBTAB: ALGORITHM & HYPERPARAMS */}
      {subTab === 'rl' && (
        <div className="flex flex-col gap-3">
          <GlassSelect
            label="Online RL Algorithm"
            className="w-full"
            value={rlConfig.algorithm}
            onValueChange={(val) => {
              if (val) setRLConfig({ ...rlConfig, algorithm: val as RLAlgorithm })
            }}
            options={ALGO_OPTIONS}
          />
          <GlassSelect
            label="Edge Policy Architecture"
            className="w-full"
            value={rlConfig.policy_type}
            onValueChange={(val) => {
              if (val) {
                const pt = val as PolicyType
                setSelMode('explicit')
                setSelectedCatalogId(pt)
                setRLConfig({
                  ...rlConfig,
                  policy_type: pt,
                  model_selection_mode: 'explicit',
                  selected_model_id: pt,
                })
              }
            }}
            options={POLICY_OPTIONS}
          />
          <GlassSelect
            label="Autonomy Task Profile"
            className="w-full"
            value={rlConfig.task ?? 'obstacle_avoidance'}
            onValueChange={(val) => {
              if (val) setRLConfig({ ...rlConfig, task: val as RLTaskType })
            }}
            options={TASK_OPTIONS}
          />

          <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold tracking-wider text-cyan-300 uppercase">
                Model Selection &amp; Hardware Default
              </span>
              <span className="shrink-0 whitespace-nowrap rounded-full border border-emerald-400/35 bg-emerald-500/15 px-2 py-0.5 font-mono text-[9px] text-emerald-200">
                CAP ≤ 2B
              </span>
            </div>

            <div className="rounded-lg border border-white/10 bg-black/40 px-2.5 py-1.5 font-mono text-[10px] text-cyan-200">
              {formatHardwarePill(modelCatalog?.hardware)}
            </div>

            <div className="grid grid-cols-2 gap-1 rounded-lg border border-white/10 bg-black/30 p-0.5">
              <button
                type="button"
                onClick={() => {
                  setSelMode('auto')
                  setRLConfig({
                    ...rlConfig,
                    model_selection_mode: 'auto',
                    selected_model_id: null,
                  })
                }}
                className={`h-7 cursor-pointer rounded-md px-2 text-[10px] font-medium transition-colors ${
                  selMode === 'auto'
                    ? 'bg-ink text-black'
                    : 'text-neutral-400 hover:text-white'
                }`}
              >
                Auto (Hardware Default)
              </button>
              <button
                type="button"
                onClick={() => {
                  setSelMode('explicit')
                  setRLConfig({
                    ...rlConfig,
                    model_selection_mode: 'explicit',
                    selected_model_id: selectedCatalogId,
                  })
                }}
                className={`h-7 cursor-pointer rounded-md px-2 text-[10px] font-medium transition-colors ${
                  selMode === 'explicit'
                    ? 'bg-ink text-black'
                    : 'text-neutral-400 hover:text-white'
                }`}
              >
                Explicit Selection
              </button>
            </div>

            {modelCatalog?.default_selection && (
              <div className="rounded-lg border border-white/8 bg-white/[0.02] px-2.5 py-1.5 text-[10px] text-neutral-300">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-neutral-400">Recommended:</span>
                  <span className="truncate font-mono font-semibold text-emerald-300">
                    {modelCatalog.default_selection.model_id}
                  </span>
                </div>
                <div className="mt-0.5 flex items-center justify-between gap-2 text-[9px] text-neutral-400">
                  <span>
                    {modelCatalog.default_selection.family} ·{' '}
                    {modelCatalog.default_selection.device.toUpperCase()} (
                    {modelCatalog.default_selection.dtype})
                  </span>
                  <span className="truncate font-mono text-cyan-300">
                    {(modelCatalog.current_selection ?? modelCatalog.default_selection).reason}
                  </span>
                </div>
              </div>
            )}

            <label className="flex flex-col gap-1 text-[10px] text-neutral-400">
              <div className="flex items-center justify-between">
                <span>Model / Architecture</span>
                {activeCatalogEntry && (
                  <span className="font-mono text-[9px] text-amber-300">
                    {formatParams(activeCatalogEntry.param_count)} ·{' '}
                    {activeCatalogEntry.within_2b_cap ? '≤ 2B OK' : '> 2B'}
                  </span>
                )}
              </div>
              <select
                value={selectedCatalogId}
                disabled={selMode === 'auto'}
                onChange={(e) => {
                  const id = e.target.value
                  setSelectedCatalogId(id)
                  setRLConfig({
                    ...rlConfig,
                    model_selection_mode: 'explicit',
                    selected_model_id: id,
                  })
                }}
                className="studio-input h-8 text-[11px] disabled:opacity-55"
              >
                <optgroup label="Small HF LLMs (<1B–2B)">
                  {hfCatalogModels.map((m) => (
                    <option key={m.model_id} value={m.model_id}>
                      {m.display_name} ({formatParams(m.param_count)})
                    </option>
                  ))}
                </optgroup>
                <optgroup label="Non-LLM Neural Policies">
                  {neuralCatalogModels.map((m) => (
                    <option key={m.model_id} value={m.model_id}>
                      {m.display_name} ({formatParams(m.param_count)})
                    </option>
                  ))}
                </optgroup>
                <optgroup label="Sequence / Decision Models">
                  {decisionCatalogModels.map((m) => (
                    <option key={m.model_id} value={m.model_id}>
                      {m.display_name} ({formatParams(m.param_count)})
                    </option>
                  ))}
                </optgroup>
              </select>
            </label>

            <div className="flex items-center gap-2">
              <GlassButton
                size="sm"
                material="tinted"
                disabled={modelSelectBusy}
                onClick={() => handleApplyModelSelection()}
                className="flex-1 bg-raised text-white"
              >
                {modelSelectBusy ? 'Applying…' : 'Apply Selection'}
              </GlassButton>
              <GlassButton
                size="sm"
                material="tinted"
                disabled={modelSelectBusy}
                onClick={() => refreshModelCatalog()}
                className="bg-white/[0.06] text-neutral-300"
              >
                Refresh
              </GlassButton>
            </div>
          </div>

          <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold tracking-wider text-emerald-300 uppercase">
                Adaptive Control Engineering
              </span>
              <span className="rounded bg-white/10 px-1.5 py-0.5 font-mono text-[9px] text-neutral-300">
                {controlStatus?.adaptation_stats?.last_adaptation_source ?? 'context_init'}
              </span>
            </div>

            <Switch
              size="sm"
              label="RL-Adaptive Control Settings"
              description="Adapt gains & limits to drone, env, task & overrides"
              checked={
                controlStatus?.adaptive_control_enabled ??
                rlConfig.adaptive_control_enabled ??
                true
              }
              onChange={(checked) => {
                const next = { ...rlConfig, adaptive_control_enabled: checked }
                setRLConfig(next)
                saveRLConfig(next).catch(() => {})
              }}
            />

            <div className="flex flex-wrap items-center justify-between gap-1 rounded-lg border border-white/8 bg-black/35 px-2 py-1 font-mono text-[9px] text-neutral-400">
              <span className="truncate" title={controlStatus?.adaptation_stats?.context_key}>
                Ctx:{' '}
                <strong className="text-neutral-200">
                  {controlStatus?.adaptation_stats?.context_key ??
                    `${robot.id}|${env.id}|${rlConfig.task ?? 'obstacle_avoidance'}`}
                </strong>
              </span>
              <span className="shrink-0 text-cyan-300">
                RL:{controlStatus?.adaptation_stats?.rl_update_count ?? 0} · Nudge:
                {controlStatus?.adaptation_stats?.override_nudge_count ?? 0}
              </span>
            </div>

            <div className="grid grid-cols-3 gap-1.5 rounded-lg border border-white/8 bg-black/45 p-2 font-mono text-[9px]">
              {ADAPTIVE_GAIN_FIELDS.map(({ key, label, digits = 2 }) => {
                const val = controlStatus?.adapted_control_config?.[key]
                const baseVal = controlStatus?.base_control_config?.[key]
                const changed =
                  typeof val === 'number' &&
                  typeof baseVal === 'number' &&
                  Math.abs(val - baseVal) > 1e-4
                return (
                  <div key={key} className="flex flex-col">
                    <span className="text-neutral-500">{label}</span>
                    <span className={changed ? 'font-semibold text-emerald-300' : 'text-neutral-200'}>
                      {typeof val === 'number' ? val.toFixed(digits) : '—'}
                    </span>
                  </div>
                )
              })}
            </div>

            <div className="flex items-center gap-2">
              <GlassButton
                size="sm"
                material="tinted"
                disabled={ctrlBusy}
                onClick={handleResetControlContext}
                className="flex-1 bg-raised text-white"
              >
                {ctrlBusy ? 'Resetting…' : 'Reset Context'}
              </GlassButton>
              <GlassButton
                size="sm"
                material="tinted"
                disabled={ctrlBusy}
                onClick={() => refreshControlStatus()}
                className="bg-white/[0.06] text-neutral-300"
              >
                Refresh
              </GlassButton>
            </div>
          </div>

          {/* Compact BYOD Co-Training Indicator */}
          <div className="studio-section flex flex-col gap-2 rounded-xl p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold tracking-wider text-accent uppercase">
                BYOD Co-Training
              </span>
              <span className="rounded-full bg-accent/15 px-2 py-0.5 font-mono text-[9.5px] font-semibold tabular-nums text-accent">
                {userDatasetsList.filter((d) => d.active).length || userDatasetsCount} dataset
                {(userDatasetsList.filter((d) => d.active).length || userDatasetsCount) === 1 ? '' : 's'}
              </span>
            </div>
            <Switch
              size="sm"
              label="Co-Train External User Data"
              description={`Weight ${formatNum(rlConfig.user_data_weight ?? 1.0, 1)}× · preserves native schema`}
              checked={rlConfig.user_data_enabled ?? true}
              onChange={(checked) => {
                const next = { ...rlConfig, user_data_enabled: checked }
                setRLConfig(next)
                saveRLConfig(next).catch(() => {})
              }}
            />
            <button
              type="button"
              onClick={() => openDatasetTab('byod')}
              className="flex cursor-pointer items-center justify-between rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-1.5 text-[11px] font-medium text-ink transition-colors hover:border-accent/50 hover:bg-accent/10"
            >
              <span>Manage Bring Your Own Data</span>
              <span className="text-accent">→</span>
            </button>
          </div>

          {/* Sim2Real Fidelity & System ID */}
          <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold tracking-wider text-cyan-300 uppercase">
                Sim2Real Fidelity &amp; SysID
              </span>
              <span className="rounded bg-white/10 px-1.5 py-0.5 font-mono text-[9px] text-neutral-300">
                {env.physics.sim2real_enabled ? 'ACTIVE' : 'IDEAL'}
              </span>
            </div>

            <Switch
              size="sm"
              label="Sim2Real Physics & Latency"
              description="Air density, gyro, asym motor lag & ring buffers"
              checked={env.physics.sim2real_enabled ?? false}
              onChange={(checked) => void commitSim2RealPhysics({ sim2real_enabled: checked })}
            />
            <Switch
              size="sm"
              label="Noisy Sensor Observations"
              checked={env.physics.use_noisy_obs ?? false}
              onChange={(checked) => void commitSim2RealPhysics({ use_noisy_obs: checked })}
            />

            <div className="grid grid-cols-2 gap-2">
              <RangeSlider
                label={`Act Delay (${Math.round(env.physics.action_delay_ms ?? 0)}ms)`}
                size="sm"
                showValue={false}
                min={0}
                max={60}
                step={2}
                value={env.physics.action_delay_ms ?? 0}
                onChange={(v) => updateSim2RealPhysics({ action_delay_ms: Math.round(v) })}
              />
              <RangeSlider
                label={`Obs Delay (${Math.round(env.physics.obs_delay_ms ?? 0)}ms)`}
                size="sm"
                showValue={false}
                min={0}
                max={60}
                step={2}
                value={env.physics.obs_delay_ms ?? 0}
                onChange={(v) => updateSim2RealPhysics({ obs_delay_ms: Math.round(v) })}
              />
            </div>

            <div className="flex items-center gap-1.5">
              <GlassButton
                size="sm"
                material="tinted"
                disabled={physicsSaving}
                onClick={() => void commitSim2RealPhysics()}
                className="flex-1 bg-raised text-ink"
              >
                {physicsSaving ? 'Saving…' : 'Save Delays'}
              </GlassButton>
              <button
                type="button"
                onClick={() => void applySim2RealDRPreset('standard')}
                className="h-7 cursor-pointer rounded-lg border border-white/12 bg-white/[0.04] px-2 text-[10px] font-medium text-ink hover:border-cyan-400/50 hover:text-cyan-300"
              >
                Standard DR
              </button>
              <button
                type="button"
                onClick={() => void applySim2RealDRPreset('aggressive')}
                className="h-7 cursor-pointer rounded-lg border border-amber-400/35 bg-amber-500/10 px-2 text-[10px] font-medium text-amber-300 hover:bg-amber-500/20"
              >
                Aggressive DR
              </button>
            </div>

            <div className="flex flex-col gap-2 border-t border-white/10 pt-2">
              <select
                value={sysidDatasetId}
                onChange={(e) => setSysidDatasetId(e.target.value)}
                aria-label="System ID data source"
                className="studio-input h-8 text-[10.5px]"
              >
                <option value="">Fit from Active Sim Buffer</option>
                {userDatasetsList.map((d) => (
                  <option key={d.id} value={d.id}>
                    BYOD: {d.name} ({d.row_count} rows)
                  </option>
                ))}
              </select>
              <div className="flex gap-1.5">
                <GlassButton
                  size="sm"
                  material="tinted"
                  disabled={sysidBusy || sysidApplying}
                  onClick={() => void handleRunSysID(false)}
                  className="flex-1 bg-ink text-black"
                >
                  {sysidBusy ? 'Identifying…' : 'Run System ID'}
                </GlassButton>
                {sysidResult && (
                  <GlassButton
                    size="sm"
                    material="tinted"
                    disabled={sysidBusy || sysidApplying}
                    onClick={() => void handleRunSysID(true)}
                    className="flex-1 bg-go text-go-ink"
                  >
                    {sysidApplying ? 'Applying…' : 'Apply SysID'}
                  </GlassButton>
                )}
              </div>

              {sysidResult && (
                <div className="flex flex-col gap-2 rounded-xl border border-white/10 bg-raised/70 p-2.5 text-[10.5px]">
                  <div className="flex items-end justify-between">
                    <div>
                      <div className="text-[9.5px] uppercase text-faint">Sim2Real Score</div>
                      <div className="font-mono text-[20px] font-semibold leading-none tabular-nums text-emerald-400">
                        {formatNum(sysidResult.sim2real_score, 1)}
                        <span className="text-[11px] font-normal text-faint"> / 100</span>
                      </div>
                    </div>
                    <div className="text-right font-mono text-[10px] tabular-nums">
                      <div className="text-emerald-400">
                        −{formatNum(sysidResult.improvement_pct, 1)}% RMSE
                      </div>
                      <div className="text-muted">
                        Delay ~{formatNum(sysidResult.estimated_delay_ms, 0)} ms
                      </div>
                    </div>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-white/10">
                    <div
                      className="h-full rounded-full bg-emerald-400"
                      style={{ width: `${Math.max(0, Math.min(100, sysidResult.sim2real_score))}%` }}
                    />
                  </div>
                  <div className="flex justify-between font-mono text-[9.5px] tabular-nums text-muted">
                    <span>Base RMSE: {formatNum(sysidResult.baseline_rmse_vel, 4)}</span>
                    <span>Fit RMSE: {formatNum(sysidResult.fitted_rmse_vel, 4)}</span>
                  </div>
                  {sysidResult.fitted_params && Object.keys(sysidResult.fitted_params).length > 0 && (
                    <div className="flex flex-wrap gap-1 font-mono text-[9.5px] tabular-nums">
                      {Object.entries(sysidResult.fitted_params).map(([k, v]) => (
                        <span key={k} className="rounded bg-white/[0.06] px-1.5 py-0.5 text-ink">
                          {k}: {formatNum(Number(v), 3)}
                        </span>
                      ))}
                    </div>
                  )}
                  {sysidResult.gap_breakdown && (
                    <div className="flex flex-col gap-1 border-t border-white/8 pt-1.5 font-mono text-[9.5px]">
                      {Array.isArray(sysidResult.gap_breakdown)
                        ? sysidResult.gap_breakdown.slice(0, 6).map((item, idx) => (
                            <div key={idx} className="flex items-center justify-between gap-2 text-muted">
                              <span className="truncate">{item.label || item.metric || `Gap ${idx + 1}`}</span>
                              <span className="shrink-0 tabular-nums text-ink">
                                {typeof item.value === 'number' ? formatNum(item.value, 3) : item.severity || '—'}
                              </span>
                            </div>
                          ))
                        : Object.entries(sysidResult.gap_breakdown)
                            .slice(0, 6)
                            .map(([k, v]) => (
                              <div key={k} className="flex items-center justify-between gap-2 text-muted">
                                <span className="truncate">{k.replace(/_/g, ' ')}</span>
                                <span className="shrink-0 tabular-nums text-ink">
                                  {typeof v === 'number' ? formatNum(v, 3) : String(v)}
                                </span>
                              </div>
                            ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>

          <div className="studio-section rounded-xl p-3">
            <Switch
              size="sm"
              label="Embedded Control Prior (Anti-Drop)"
              checked={rlConfig.use_control_prior ?? true}
              onChange={(checked) => setRLConfig({ ...rlConfig, use_control_prior: checked })}
            />
          </div>

          <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
            <RangeSlider
              label={`Parallel Environments (N = ${rlConfig.num_envs ?? 4})`}
              size="sm"
              min={1}
              max={16}
              step={1}
              value={rlConfig.num_envs ?? 4}
              onChange={(v) => setRLConfig({ ...rlConfig, num_envs: Math.round(v) })}
            />
            <label className="flex flex-col gap-1 text-[10px] text-neutral-400">
              Resume Checkpoint (optional)
              <input
                type="text"
                value={rlConfig.resume_checkpoint ?? ''}
                onChange={(e) =>
                  setRLConfig({
                    ...rlConfig,
                    resume_checkpoint: e.target.value.trim() ? e.target.value : null,
                  })
                }
                placeholder="/path/to/checkpoint.pt or .safetensors"
                className="studio-input h-8 font-mono text-[10px]"
              />
            </label>
          </div>

          <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
            <div className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
              Hyperparameters
            </div>
            <div className="grid grid-cols-2 gap-2">
              <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                Learning Rate
                <input
                  type="number"
                  step="0.0001"
                  value={rlConfig.learning_rate}
                  onChange={(e) =>
                    setRLConfig({ ...rlConfig, learning_rate: Number(e.target.value) || 3e-4 })
                  }
                  className="studio-input h-8 text-[11px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                Gamma (γ)
                <input
                  type="number"
                  step="0.005"
                  value={rlConfig.gamma}
                  onChange={(e) =>
                    setRLConfig({ ...rlConfig, gamma: Number(e.target.value) || 0.99 })
                  }
                  className="studio-input h-8 text-[11px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                Batch Size
                <input
                  type="number"
                  value={rlConfig.batch_size}
                  onChange={(e) =>
                    setRLConfig({ ...rlConfig, batch_size: Number(e.target.value) || 64 })
                  }
                  className="studio-input h-8 text-[11px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                Rollout Steps
                <input
                  type="number"
                  value={rlConfig.rollout_steps}
                  onChange={(e) =>
                    setRLConfig({ ...rlConfig, rollout_steps: Number(e.target.value) || 128 })
                  }
                  className="studio-input h-8 text-[11px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                Max Ep Steps
                <input
                  type="number"
                  value={rlConfig.max_episode_steps}
                  onChange={(e) =>
                    setRLConfig({ ...rlConfig, max_episode_steps: Number(e.target.value) || 1500 })
                  }
                  className="studio-input h-8 text-[11px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                Target Sim Hz
                <input
                  type="number"
                  value={rlConfig.target_sim_hz}
                  onChange={(e) =>
                    setRLConfig({ ...rlConfig, target_sim_hz: Number(e.target.value) || 30 })
                  }
                  className="studio-input h-8 text-[11px]"
                />
              </label>
            </div>
            <RangeSlider
              label="Human Override BC Coef"
              size="sm"
              min={0}
              max={5}
              step={0.1}
              value={rlConfig.bc_coef}
              onChange={(v) => setRLConfig({ ...rlConfig, bc_coef: v })}
            />
            <Switch
              size="sm"
              label="Reset on Max Steps (optional)"
              checked={rlConfig.reset_on_timeout ?? false}
              onChange={(checked) =>
                setRLConfig({ ...rlConfig, reset_on_timeout: checked })
              }
            />
            <Switch
              size="sm"
              label="Live Human Override Learning"
              checked={rlConfig.human_override_enabled}
              onChange={(checked) =>
                setRLConfig({ ...rlConfig, human_override_enabled: checked })
              }
            />
          </div>

          <GlassButton
            size="md"
            material="tinted"
            disabled={saving}
            onClick={commitRL}
            className="w-full bg-ink text-black"
          >
            {saving ? 'Saving...' : 'Save RL Config'}
          </GlassButton>

          {/* Edge Export & Quick Dataset Format */}
          <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
            <div className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
              Deploy &amp; Output Format
            </div>
            <div className="flex items-end gap-2">
              <GlassSelect
                label="Edge Export"
                className="flex-1"
                value={edgePrecision}
                onValueChange={(v) => v && setEdgePrecision(v as PrecisionType)}
                options={PRECISION_OPTIONS}
              />
              <GlassButton
                size="lg"
                material="tinted"
                disabled={exportingEdge || !checkpointAvailable}
                onClick={handleExportEdge}
                className="bg-emerald-600 text-[#fff]"
                icon={<HugeiconsIcon icon={Download01Icon} />}
                iconPosition="start"
                title={
                  checkpointAvailable
                    ? 'Export the trained policy'
                    : 'No trained checkpoint is available yet'
                }
              >
                {checkpointAvailable ? 'ONNX' : 'No Checkpoint'}
              </GlassButton>
            </div>
            <div className="flex items-end gap-2">
              <GlassSelect
                label="Dataset Format"
                className="flex-1"
                value={exportFmt}
                onValueChange={(v) => v && setExportFmt(v as DatasetFormat)}
                options={FORMAT_OPTIONS}
              />
              <GlassButton
                size="lg"
                material="tinted"
                onClick={handleExportDatasetQuick}
                className="bg-raised text-white"
              >
                Export
              </GlassButton>
            </div>
          </div>
        </div>
      )}

      {/* SUBTAB: HEADLESS PARALLEL RL, DATA COLLECTION, EVAL & LOCAL ~1B */}
      {subTab === 'parallel' && (
        <div className="flex flex-col gap-3">
          {/* Active Background Job Progress Card */}
          {activeRLJob && (
            <div
              className={`rounded-xl border p-3 text-[11px] ${
                activeRLJob.status === 'failed'
                  ? 'border-rose-500/40 bg-rose-950/35'
                  : activeRLJob.status === 'completed'
                    ? 'border-emerald-500/40 bg-emerald-950/30'
                    : 'border-cyan-500/40 bg-cyan-950/30'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono font-semibold text-white uppercase">
                  {activeRLJob.kind.replace(/_/g, ' ')}
                </span>
                <span className="rounded-full bg-white/10 px-2 py-0.5 font-mono text-[10px] text-cyan-200 uppercase">
                  {activeRLJob.status} · {Math.round(activeRLJob.progress_pct ?? 0)}%
                </span>
              </div>
              <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-black/50">
                <div
                  className="h-full bg-gradient-to-r from-cyan-400 to-emerald-400 transition-all duration-300"
                  style={{ width: `${Math.max(4, Math.min(100, activeRLJob.progress_pct ?? 0))}%` }}
                />
              </div>
              <div className="mt-1.5 text-[10px] text-neutral-300">{activeRLJob.message}</div>
              {activeRLJob.error && (
                <div className="mt-1 font-mono text-[10px] text-rose-300">{activeRLJob.error}</div>
              )}
            </div>
          )}

          {/* Task, Parallelism & Domain Randomization */}
          <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
            <div className="text-[11px] font-semibold tracking-wider text-cyan-300 uppercase">
              Headless Vectorized Rollout (Fixed dt = 1/30s)
            </div>
            <GlassSelect
              label="Task Profile"
              className="w-full"
              value={rlConfig.task ?? 'obstacle_avoidance'}
              onValueChange={(val) => {
                if (val) setRLConfig({ ...rlConfig, task: val as RLTaskType })
              }}
              options={TASK_OPTIONS}
            />
            <RangeSlider
              label={`Parallel Envs (N = ${rlConfig.num_envs ?? 4})`}
              size="sm"
              min={1}
              max={16}
              step={1}
              value={rlConfig.num_envs ?? 4}
              onChange={(v) => setRLConfig({ ...rlConfig, num_envs: Math.round(v) })}
            />

            <div className="flex items-center justify-between gap-2 border-t border-white/10 pt-2">
              <Switch
                size="sm"
                label="Domain Randomization"
                description="Wind, mass, battery sag, latency & jitter"
                checked={drCfg.enabled}
                onChange={(checked) => updateDR({ enabled: checked })}
              />
            </div>
            <div className="flex gap-1.5">
              <button
                type="button"
                onClick={() => void applySim2RealDRPreset('standard')}
                className="h-7 flex-1 cursor-pointer rounded-lg border border-white/12 bg-white/[0.04] text-[10px] font-medium text-ink hover:border-cyan-400/50"
              >
                Standard Sim2Real
              </button>
              <button
                type="button"
                onClick={() => void applySim2RealDRPreset('aggressive')}
                className="h-7 flex-1 cursor-pointer rounded-lg border border-amber-400/35 bg-amber-500/10 text-[10px] font-medium text-amber-300 hover:bg-amber-500/20"
              >
                Aggressive Sim2Real
              </button>
            </div>

            {drCfg.enabled && (
              <div className="grid grid-cols-2 gap-1.5 rounded-lg border border-white/8 bg-black/30 p-2">
                <label className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                  Wind Range (m/s)
                  <div className="flex gap-1">
                    <input
                      type="number"
                      step="0.5"
                      value={drCfg.wind_range_mps[0]}
                      onChange={(e) =>
                        updateDR({ wind_range_mps: [Number(e.target.value) || 0, drCfg.wind_range_mps[1]] })
                      }
                      className="studio-input h-7 w-full px-1.5 text-[10px]"
                    />
                    <input
                      type="number"
                      step="0.5"
                      value={drCfg.wind_range_mps[1]}
                      onChange={(e) =>
                        updateDR({ wind_range_mps: [drCfg.wind_range_mps[0], Number(e.target.value) || 0] })
                      }
                      className="studio-input h-7 w-full px-1.5 text-[10px]"
                    />
                  </div>
                </label>
                <label className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                  Mass Scale
                  <div className="flex gap-1">
                    <input
                      type="number"
                      step="0.05"
                      value={drCfg.mass_scale_range[0]}
                      onChange={(e) =>
                        updateDR({
                          mass_scale_range: [Number(e.target.value) || 0.85, drCfg.mass_scale_range[1]],
                        })
                      }
                      className="studio-input h-7 w-full px-1.5 text-[10px]"
                    />
                    <input
                      type="number"
                      step="0.05"
                      value={drCfg.mass_scale_range[1]}
                      onChange={(e) =>
                        updateDR({
                          mass_scale_range: [drCfg.mass_scale_range[0], Number(e.target.value) || 1.15],
                        })
                      }
                      className="studio-input h-7 w-full px-1.5 text-[10px]"
                    />
                  </div>
                </label>
                <label className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                  Battery Sag Scale
                  <div className="flex gap-1">
                    <input
                      type="number"
                      step="0.1"
                      value={drCfg.battery_sag_scale_range[0]}
                      onChange={(e) =>
                        updateDR({
                          battery_sag_scale_range: [
                            Number(e.target.value) || 0.8,
                            drCfg.battery_sag_scale_range[1],
                          ],
                        })
                      }
                      className="studio-input h-7 w-full px-1.5 text-[10px]"
                    />
                    <input
                      type="number"
                      step="0.1"
                      value={drCfg.battery_sag_scale_range[1]}
                      onChange={(e) =>
                        updateDR({
                          battery_sag_scale_range: [
                            drCfg.battery_sag_scale_range[0],
                            Number(e.target.value) || 1.4,
                          ],
                        })
                      }
                      className="studio-input h-7 w-full px-1.5 text-[10px]"
                    />
                  </div>
                </label>
                <label className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                  Initial SoC
                  <div className="flex gap-1">
                    <input
                      type="number"
                      step="0.05"
                      min={0.1}
                      max={1}
                      value={drCfg.initial_soc_range[0]}
                      onChange={(e) =>
                        updateDR({
                          initial_soc_range: [
                            Number(e.target.value) || 0.65,
                            drCfg.initial_soc_range[1],
                          ],
                        })
                      }
                      className="studio-input h-7 w-full px-1.5 text-[10px]"
                    />
                    <input
                      type="number"
                      step="0.05"
                      min={0.1}
                      max={1}
                      value={drCfg.initial_soc_range[1]}
                      onChange={(e) =>
                        updateDR({
                          initial_soc_range: [
                            drCfg.initial_soc_range[0],
                            Number(e.target.value) || 1.0,
                          ],
                        })
                      }
                      className="studio-input h-7 w-full px-1.5 text-[10px]"
                    />
                  </div>
                </label>
                <label className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                  Spawn Jitter (m)
                  <input
                    type="number"
                    step="0.25"
                    min={0}
                    value={drCfg.spawn_jitter_m}
                    onChange={(e) => updateDR({ spawn_jitter_m: Number(e.target.value) || 0 })}
                    className="studio-input h-7 px-1.5 text-[10px]"
                  />
                </label>
                <label className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                  Obstacle Jitter / +Extra
                  <div className="flex gap-1">
                    <input
                      type="number"
                      step="0.5"
                      min={0}
                      value={drCfg.obstacle_jitter_m}
                      onChange={(e) => updateDR({ obstacle_jitter_m: Number(e.target.value) || 0 })}
                      className="studio-input h-7 w-full px-1.5 text-[10px]"
                    />
                    <input
                      type="number"
                      min={0}
                      max={20}
                      value={drCfg.extra_obstacles}
                      onChange={(e) => updateDR({ extra_obstacles: Number(e.target.value) || 0 })}
                      className="studio-input h-7 w-14 px-1.5 text-[10px]"
                    />
                  </div>
                </label>
              </div>
            )}
          </div>

          {/* Headless Parallel RL Training */}
          <div className="studio-section flex flex-col gap-2 rounded-xl p-3">
            <div className="text-[11px] font-semibold tracking-wider text-emerald-300 uppercase">
              Headless Parallel PPO Training
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              <label className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                Total Steps
                <input
                  type="number"
                  step={512}
                  min={256}
                  value={totalTrainSteps}
                  onChange={(e) => setTotalTrainSteps(Number(e.target.value) || 8192)}
                  className="studio-input h-7 px-1.5 text-[10px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                Eval Eps
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={evalEpisodes}
                  onChange={(e) => setEvalEpisodes(Number(e.target.value) || 5)}
                  className="studio-input h-7 px-1.5 text-[10px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                Export
                <select
                  value={headlessPrecision}
                  onChange={(e) => setHeadlessPrecision(e.target.value as PrecisionType)}
                  className="studio-input h-7 px-1.5 text-[10px]"
                >
                  <option value="fp32">FP32</option>
                  <option value="fp16">FP16</option>
                  <option value="int8">INT8</option>
                </select>
              </label>
            </div>
            <GlassButton
              size="md"
              material="tinted"
              disabled={jobRunning}
              onClick={handleStartHeadlessTrain}
              className="w-full bg-go text-go-ink"
            >
              Run Headless Parallel Train
            </GlassButton>

            {trainResult && (
              <div className="rounded-lg border border-emerald-500/30 bg-black/45 p-2 font-mono text-[10px]">
                <div className="flex justify-between text-emerald-300">
                  <span>Δ Reward</span>
                  <span>
                    {Number(trainResult.delta_reward ?? 0) >= 0 ? '+' : ''}
                    {formatNum(Number(trainResult.delta_reward ?? 0), 2)}
                  </span>
                </div>
                {Boolean(trainResult.baseline_metrics && trainResult.trained_metrics) && (
                  <div className="mt-1 grid grid-cols-2 gap-1 text-[9px] text-neutral-300">
                    <div>
                      Base Ret:{' '}
                      {formatNum(
                        Number((trainResult.baseline_metrics as Record<string, unknown>).mean_return ?? 0),
                        1,
                      )}
                    </div>
                    <div>
                      Trained:{' '}
                      {formatNum(
                        Number((trainResult.trained_metrics as Record<string, unknown>).mean_return ?? 0),
                        1,
                      )}
                    </div>
                    <div>
                      Base Coll:{' '}
                      {Math.round(
                        Number((trainResult.baseline_metrics as Record<string, unknown>).collision_rate ?? 0) *
                          100,
                      )}
                      %
                    </div>
                    <div>
                      Trained Coll:{' '}
                      {Math.round(
                        Number((trainResult.trained_metrics as Record<string, unknown>).collision_rate ?? 0) *
                          100,
                      )}
                      %
                    </div>
                  </div>
                )}
                <div className="mt-1 flex justify-between text-[9px] text-neutral-400">
                  <span>Throughput</span>
                  <span>{Math.round(Number(trainResult.steps_per_sec ?? 0))} steps/s</span>
                </div>
                {typeof trainResult.checkpoint_path === 'string' && (
                  <div className="mt-1 truncate text-[9px] text-cyan-300" title={trainResult.checkpoint_path}>
                    Ckpt: {trainResult.checkpoint_path}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Parallel Dataset Collection */}
          <div className="studio-section flex flex-col gap-2 rounded-xl p-3">
            <div className="text-[11px] font-semibold tracking-wider text-sky-300 uppercase">
              Parallel Data Collection
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              <label className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                Steps / Env
                <input
                  type="number"
                  min={20}
                  step={50}
                  value={stepsPerEnv}
                  onChange={(e) => setStepsPerEnv(Number(e.target.value) || 250)}
                  className="studio-input h-7 px-1.5 text-[10px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                Seed
                <input
                  type="number"
                  value={collectSeed}
                  onChange={(e) => setCollectSeed(Number(e.target.value) || 42)}
                  className="studio-input h-7 px-1.5 text-[10px]"
                />
              </label>
            </div>
            <Switch
              size="sm"
              label="Clear Existing Dataset First"
              checked={clearBeforeCollect}
              onChange={setClearBeforeCollect}
            />
            <GlassButton
              size="md"
              material="tinted"
              disabled={jobRunning}
              onClick={handleStartParallelCollect}
              className="w-full bg-ink text-black"
            >
              Collect Parallel Dataset
            </GlassButton>

            {collectResult && (
              <div className="rounded-lg border border-sky-500/30 bg-black/45 p-2 font-mono text-[10px]">
                <div className="flex justify-between text-sky-200">
                  <span>Collected</span>
                  <span>{String(collectResult.total_collected ?? 0)} rows</span>
                </div>
                <div className="mt-0.5 flex justify-between text-neutral-300">
                  <span>Throughput</span>
                  <span>{Math.round(Number(collectResult.steps_per_sec ?? 0))} steps/s</span>
                </div>
                {Boolean(collectResult.integrity) && (
                  <div className="mt-0.5 flex justify-between">
                    <span className="text-neutral-400">Integrity</span>
                    <span
                      className={
                        (collectResult.integrity as Record<string, unknown>).valid
                          ? 'text-emerald-400'
                          : 'text-rose-400'
                      }
                    >
                      {(collectResult.integrity as Record<string, unknown>).valid ? 'VALID' : 'ERRORS'}
                    </span>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Policy Evaluation & Live 3D Preview */}
          <div className="studio-section flex flex-col gap-2 rounded-xl p-3">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold tracking-wider text-neutral-300 uppercase">
                Policy Eval &amp; 3D Preview
              </span>
              {evalPolicy.active && (
                <span className="rounded-full bg-emerald-500/20 px-2 py-0.5 font-mono text-[9px] text-emerald-300">
                  ACTIVE IN 3D
                </span>
              )}
            </div>
            <input
              type="text"
              value={artifactPath}
              onChange={(e) => setArtifactPath(e.target.value)}
              placeholder="Artifact path (.pt / .safetensors / blank for current)"
              className="studio-input h-8 font-mono text-[10px]"
            />
            {localModels.length > 0 && (
              <select
                value={artifactPath}
                onChange={(e) => setArtifactPath(e.target.value)}
                className="studio-input h-7 text-[10px]"
              >
                <option value="">Pick local artifact…</option>
                {localModels.map((m) => (
                  <option key={m.path} value={m.path}>
                    {m.name} ({m.format || 'model'})
                  </option>
                ))}
              </select>
            )}
            <div className="grid grid-cols-2 gap-1.5">
              <GlassButton
                size="sm"
                material="tinted"
                disabled={evalBusy}
                onClick={() => handleEvaluatePolicy()}
                className="bg-raised text-white"
              >
                {evalBusy ? 'Evaluating…' : 'Evaluate Policy'}
              </GlassButton>
              <GlassButton
                size="sm"
                material="tinted"
                disabled={loadBusy || !artifactPath.trim()}
                onClick={() => handleLoadPolicyIn3D()}
                className="bg-ink text-black"
              >
                {loadBusy ? 'Loading…' : 'Load in 3D'}
              </GlassButton>
            </div>
            {evalResult && (
              <div className="grid grid-cols-2 gap-1 rounded-lg border border-white/10 bg-black/45 p-2 font-mono text-[10px] text-neutral-200">
                <div>Return: {formatNum(evalResult.mean_return, 2)}</div>
                <div>Success: {Math.round(evalResult.success_rate * 100)}%</div>
                <div>Collision: {Math.round(evalResult.collision_rate * 100)}%</div>
                <div>Min LiDAR: {formatNum(evalResult.mean_min_lidar_m, 2)}m</div>
              </div>
            )}
          </div>

          {/* Local <1B–2B Open-Source Model Experiment */}
          <div className="studio-section flex flex-col gap-2 rounded-xl border border-amber-500/25 p-3">
            <div className="text-[11px] font-semibold tracking-wider text-amber-300 uppercase">
              Local &lt;1B–2B Model Experiment
            </div>
            <input
              type="text"
              value={exp1BModelId}
              onChange={(e) => setExp1BModelId(e.target.value)}
              placeholder="auto (hardware-aware) or HF repo ID"
              className="studio-input h-8 font-mono text-[10px]"
            />
            <div className="flex flex-wrap gap-1">
              {MODEL_1B_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => setExp1BModelId(preset.id)}
                  className={`cursor-pointer rounded-full border px-2 py-0.5 font-mono text-[9px] transition ${
                    exp1BModelId.trim().toLowerCase() === preset.id.toLowerCase()
                      ? 'border-amber-400/60 bg-amber-500/20 text-amber-200'
                      : 'border-white/10 bg-white/[0.03] text-neutral-400 hover:text-white'
                  }`}
                >
                  {preset.label}
                </button>
              ))}
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              <label className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                Preset
                <input
                  type="text"
                  value={exp1BPresetId}
                  onChange={(e) => setExp1BPresetId(e.target.value)}
                  className="studio-input h-7 px-1.5 text-[10px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                Steps
                <input
                  type="number"
                  min={10}
                  value={exp1BMaxSteps}
                  onChange={(e) => setExp1BMaxSteps(Number(e.target.value) || 120)}
                  className="studio-input h-7 px-1.5 text-[10px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                Stride
                <input
                  type="number"
                  min={1}
                  value={exp1BStride}
                  onChange={(e) => setExp1BStride(Number(e.target.value) || 10)}
                  className="studio-input h-7 px-1.5 text-[10px]"
                />
              </label>
            </div>
            <Switch
              size="sm"
              label="Use Dynamic Control Bridge + LoRA"
              checked={exp1BUseBridge}
              onChange={setExp1BUseBridge}
            />
            <Switch
              size="sm"
              label="Run 1-Epoch BC Distillation"
              checked={exp1BBcDistill}
              onChange={setExp1BBcDistill}
            />
            <GlassButton
              size="md"
              material="tinted"
              disabled={jobRunning}
              onClick={handleStartLocal1B}
              className="w-full bg-amber-600 text-[#fff]"
            >
              Run Local ~1B Experiment
            </GlassButton>

            {exp1BResult && (
              <div className="rounded-lg border border-amber-500/30 bg-black/50 p-2 font-mono text-[10px] text-neutral-200">
                <div className="truncate font-semibold text-amber-200">{exp1BResult.model_id}</div>
                <div className="mt-1 grid grid-cols-2 gap-1 text-[9px]">
                  <div>Params: {formatParams(exp1BResult.param_count)}</div>
                  <div>
                    Dev: {exp1BResult.device} ({exp1BResult.dtype})
                  </div>
                  <div>Latency: {formatNum(exp1BResult.mean_latency_ms, 1)} ms</div>
                  <div>RSS Peak: {formatNum(exp1BResult.rss_peak_mb, 0)} MB</div>
                  <div>MPS Mem: {formatNum(exp1BResult.mps_allocated_mb, 0)} MB</div>
                  <div>JSON Valid: {Math.round((exp1BResult.valid_json_rate ?? 0) * 100)}%</div>
                  {exp1BResult.structured_json_rate !== undefined && (
                    <div>Structured: {Math.round((exp1BResult.structured_json_rate ?? 0) * 100)}%</div>
                  )}
                  <div>Reward: {formatNum(exp1BResult.total_reward, 2)}</div>
                  <div>Collisions: {exp1BResult.collisions}</div>
                  {exp1BResult.min_agl_m !== undefined && (
                    <div>Min AGL: {formatNum(exp1BResult.min_agl_m, 2)}m</div>
                  )}
                  {exp1BResult.lora_adapter_path && (
                    <div className="col-span-2 truncate text-cyan-300">
                      LoRA: {exp1BResult.lora_adapter_path.split('/').pop()}
                    </div>
                  )}
                  {exp1BResult.bc_distill_loss !== undefined && exp1BResult.bc_distill_loss !== null && (
                    <div className="col-span-2 text-emerald-300">
                      BC Distill Loss: {formatNum(exp1BResult.bc_distill_loss, 4)}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Multi-Architecture Evaluation Suite */}
          <div className="studio-section flex flex-col gap-2 rounded-xl border border-cyan-500/25 p-3">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold tracking-wider text-cyan-300 uppercase">
                Multi-Architecture Eval Suite
              </span>
              <button
                type="button"
                onClick={loadEvalReports}
                className="cursor-pointer font-mono text-[9px] text-neutral-400 hover:text-white"
              >
                Reload
              </button>
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              <label className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                Env Preset
                <input
                  type="text"
                  value={suitePresetId}
                  onChange={(e) => setSuitePresetId(e.target.value)}
                  className="studio-input h-7 px-1.5 text-[10px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                Max Steps
                <input
                  type="number"
                  min={20}
                  value={suiteMaxSteps}
                  onChange={(e) => setSuiteMaxSteps(Number(e.target.value) || 90)}
                  className="studio-input h-7 px-1.5 text-[10px]"
                />
              </label>
            </div>
            <GlassButton
              size="md"
              material="tinted"
              disabled={jobRunning}
              onClick={handleStartMultiModelEval}
              className="w-full bg-ink text-black"
            >
              Run Multi-Model Eval Suite
            </GlassButton>

            {evalSuiteReport && evalSuiteReport.models?.length > 0 && (
              <div className="overflow-x-auto rounded-lg border border-white/10 bg-black/50 p-1.5">
                <div className="mb-1 flex items-center justify-between px-1 font-mono text-[9px] text-neutral-400">
                  <span>{evalSuiteReport.preset_id}</span>
                  <span>{evalSuiteReport.max_steps} steps</span>
                </div>
                <table className="w-full border-collapse text-left font-mono text-[9px] text-neutral-200">
                  <thead>
                    <tr className="border-b border-white/10 text-neutral-400">
                      <th className="py-1 pr-1.5">Model</th>
                      <th className="py-1 pr-1.5">Family</th>
                      <th className="py-1 pr-1.5">Params</th>
                      <th className="py-1 pr-1.5">Lat</th>
                      <th className="py-1 pr-1.5">Rew</th>
                      <th className="py-1">Coll</th>
                    </tr>
                  </thead>
                  <tbody>
                    {evalSuiteReport.models.map((m) => (
                      <tr key={m.model_id} className="border-b border-white/5 last:border-b-0">
                        <td className="max-w-[96px] truncate py-1 pr-1.5 text-cyan-200" title={m.model_id}>
                          {m.model_id.includes('/') ? m.model_id.split('/').pop() : m.model_id}
                        </td>
                        <td className="py-1 pr-1.5 text-neutral-400">
                          {m.family === 'decision_model'
                            ? 'decision'
                            : m.family === 'neural_policy'
                              ? 'neural'
                              : m.family}
                        </td>
                        <td className="py-1 pr-1.5">{formatParams(m.param_count)}</td>
                        <td className="py-1 pr-1.5">{formatNum(m.mean_latency_ms, 1)}ms</td>
                        <td
                          className={`py-1 pr-1.5 ${
                            m.total_reward >= 0 ? 'text-emerald-300' : 'text-rose-300'
                          }`}
                        >
                          {formatNum(m.total_reward, 1)}
                        </td>
                        <td className="py-1">{m.collisions}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {/* SUBTAB: LOCAL FOLDER & HUGGING FACE */}
      {subTab === 'models' && (
        <div className="flex flex-col gap-3">
          <div className="studio-section flex flex-col gap-2 rounded-xl p-3">
            <div className="flex items-center gap-1.5 text-[11px] font-semibold text-emerald-400 uppercase">
              <HugeiconsIcon icon={Folder01Icon} className="size-3.5" />
              Auto-Created Local Model Folder
            </div>
            <div className="truncate rounded-lg bg-black/60 px-2.5 py-1.5 font-mono text-[11px] text-neutral-300">
              {modelsDir}
            </div>
            {connectedFolders.length > 0 && (
              <div className="flex flex-col gap-1">
                {connectedFolders.map((f) => (
                  <div
                    key={f}
                    className="flex items-center gap-1.5 truncate text-[11px] text-cyan-300"
                  >
                    <HugeiconsIcon icon={Link01Icon} className="size-3 shrink-0" />
                    <span className="truncate font-mono">{f}</span>
                  </div>
                ))}
              </div>
            )}
            <div className="flex gap-2 pt-1">
              <input
                type="text"
                value={customFolder}
                onChange={(e) => setCustomFolder(e.target.value)}
                placeholder="/path/to/local/models"
                className="studio-input h-10 flex-1"
              />
              <GlassButton
                size="md"
                material="tinted"
                onClick={handleConnectFolder}
                className="bg-raised text-white"
              >
                Connect
              </GlassButton>
            </div>
            {localModels.length > 0 && (
              <div className="mt-1 flex max-h-32 flex-col gap-1 overflow-y-auto border-t border-white/10 pt-2">
                {localModels.map((m) => (
                  <div
                    key={m.path}
                    className="flex items-center justify-between gap-2 text-[11px] text-neutral-300"
                  >
                    <span className="min-w-0 truncate" title={m.path}>
                      {m.name}
                    </span>
                    <div className="flex shrink-0 items-center gap-1.5">
                      <span className="font-mono text-[10px] text-neutral-500">
                        {m.format || 'model'}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleLoadPolicyIn3D(m.path)}
                        className="cursor-pointer rounded bg-[#D97757]/20 px-1.5 py-0.5 text-[9px] font-semibold text-cyan-200 hover:bg-[#D97757]/35"
                      >
                        Load 3D
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Hugging Face Hub Search */}
          <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
            <div className="text-[11px] font-semibold tracking-wider text-amber-300 uppercase">
              Hugging Face Hub
            </div>
            <div className="flex gap-2">
              <div className="relative flex-1">
                <HugeiconsIcon
                  icon={Search01Icon}
                  className="pointer-events-none absolute top-1/2 left-3 size-3.5 -translate-y-1/2 text-neutral-500"
                />
                <input
                  type="text"
                  value={hfQuery}
                  onChange={(e) => setHfQuery(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && handleHFSearch()}
                  placeholder="Search lerobot, ppo, drone..."
                  className="studio-input h-10 w-full pl-9"
                />
              </div>
              <GlassButton
                size="md"
                material="tinted"
                disabled={hfSearching}
                onClick={handleHFSearch}
                className="bg-amber-600 text-[#fff]"
              >
                {hfSearching ? '...' : 'Search'}
              </GlassButton>
            </div>

            {dlJob && (
              <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-2 text-[11px]">
                <div className="flex items-center justify-between text-amber-200">
                  <span className="truncate font-mono">{dlJob.repo_id}</span>
                  <span>{dlJob.status}</span>
                </div>
                <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-black/40">
                  <div
                    className="h-full bg-amber-400 transition-all duration-300"
                    style={{ width: `${Math.min(100, dlJob.progress_pct ?? (dlJob.status === 'completed' ? 100 : 35))}%` }}
                  />
                </div>
              </div>
            )}

            <div className="flex max-h-56 flex-col gap-1.5 overflow-y-auto pr-1">
              {hfResults.map((item) => {
                const repo = item.repo_id || item.id
                return (
                  <div
                    key={repo}
                    className="flex items-center justify-between gap-2 rounded-lg border border-white/8 bg-white/[0.02] p-2"
                  >
                    <div className="min-w-0">
                      <div className="truncate text-[12px] font-medium text-white">{repo}</div>
                      <div className="text-[10px] text-neutral-500">
                        ↓ {item.downloads ?? 0} · ♥ {item.likes ?? 0}
                      </div>
                    </div>
                    <GlassButton
                      size="sm"
                      material="tinted"
                      onClick={() => handleHFDownload(repo)}
                      className="bg-raised text-white"
                      icon={<HugeiconsIcon icon={Download01Icon} />}
                      iconPosition="start"
                    >
                      Get
                    </GlassButton>
                  </div>
                )
              })}
              {hfResults.length === 0 && (
                <div className="py-4 text-center text-[11px] text-neutral-500">
                  Search Hugging Face Hub to download policies directly into your local models folder.
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* SUBTAB: REWARD SHAPING */}
      {subTab === 'reward' && (
        <div className="flex flex-col gap-3">
          <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
            <div className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
              Reward Function Weights
            </div>
            <RangeSlider
              label="Goal Progress"
              size="sm"
              min={0}
              max={10}
              step={0.2}
              value={rlConfig.reward.goal_progress_weight}
              onChange={(v) =>
                setRLConfig({
                  ...rlConfig,
                  reward: { ...rlConfig.reward, goal_progress_weight: v },
                })
              }
            />
            <RangeSlider
              label="Obstacle Clearance"
              size="sm"
              min={0}
              max={5}
              step={0.1}
              value={rlConfig.reward.obstacle_clearance_weight}
              onChange={(v) =>
                setRLConfig({
                  ...rlConfig,
                  reward: { ...rlConfig.reward, obstacle_clearance_weight: v },
                })
              }
            />
            <RangeSlider
              label="Attitude Stability"
              size="sm"
              min={0}
              max={3}
              step={0.1}
              value={rlConfig.reward.stability_weight}
              onChange={(v) =>
                setRLConfig({
                  ...rlConfig,
                  reward: { ...rlConfig.reward, stability_weight: v },
                })
              }
            />
            <RangeSlider
              label="Energy Penalty"
              size="sm"
              min={0}
              max={1}
              step={0.02}
              value={rlConfig.reward.energy_weight}
              onChange={(v) =>
                setRLConfig({
                  ...rlConfig,
                  reward: { ...rlConfig.reward, energy_weight: v },
                })
              }
            />
            <RangeSlider
              label="Jerk Penalty"
              size="sm"
              min={0}
              max={1}
              step={0.02}
              value={rlConfig.reward.jerk_weight}
              onChange={(v) =>
                setRLConfig({
                  ...rlConfig,
                  reward: { ...rlConfig.reward, jerk_weight: v },
                })
              }
            />
            <RangeSlider
              label="Crash Penalty"
              size="sm"
              min={-100}
              max={0}
              step={5}
              value={rlConfig.reward.crash_penalty}
              onChange={(v) =>
                setRLConfig({
                  ...rlConfig,
                  reward: { ...rlConfig.reward, crash_penalty: v },
                })
              }
            />
          </div>

          <div className="studio-section flex flex-col gap-2 rounded-xl p-3">
            <div className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
              Custom Python Reward Expression
            </div>
            <textarea
              rows={3}
              value={rlConfig.reward.custom_expression}
              onChange={(e) =>
                setRLConfig({
                  ...rlConfig,
                  reward: { ...rlConfig.reward, custom_expression: e.target.value },
                })
              }
              placeholder="e.g. 2.0 * progress - 0.5 * tilt_rad + 0.1 * min_lidar"
              className="studio-textarea w-full font-mono text-[11px]"
            />
            <p className="text-[10px] leading-relaxed text-neutral-500">
              Vars: dist_goal, progress, min_lidar, speed, tilt_rad, power_w, jerk, crashed,
              in_water, incident_dist
            </p>
          </div>

          <GlassButton
            size="md"
            material="tinted"
            disabled={saving}
            onClick={commitRL}
            className="w-full bg-ink text-black"
          >
            {saving ? 'Applying...' : 'Apply Reward Function'}
          </GlassButton>
        </div>
      )}

      {/* SUBTAB: 5-SLOT SIMULATION HISTORY */}
      {subTab === 'history' && (
        <div className="flex flex-col gap-3">
          <div className="studio-section flex items-center justify-between gap-2 rounded-xl p-3">
            <div>
              <div className="text-[12px] font-semibold tracking-tight text-ink">
                Saved Runs ({historyEntries.length}/{historyMax})
              </div>
              <div className="text-[10.5px] text-muted">
                Rolling archive created on New Sim or Stop
              </div>
            </div>
            <GlassButton
              size="sm"
              material="tinted"
              disabled={historyLoading}
              onClick={() => void loadHistory()}
              className="bg-raised text-ink"
              icon={<HugeiconsIcon icon={RefreshIcon} />}
              iconPosition="start"
            >
              Refresh
            </GlassButton>
          </div>

          <div className="h-1.5 overflow-hidden rounded-full bg-white/10">
            <div
              className="h-full rounded-full bg-accent transition-[width] duration-300"
              style={{ width: `${Math.min(100, (historyEntries.length / Math.max(1, historyMax)) * 100)}%` }}
            />
          </div>

          {historyLoading && historyEntries.length === 0 ? (
            <div className="studio-section rounded-xl p-6 text-center text-[12px] text-muted">
              Loading run archive…
            </div>
          ) : historyEntries.length === 0 ? (
            <div className="studio-section flex flex-col items-center gap-2 rounded-xl p-6 text-center text-[12px] text-muted">
              <div>No archived runs yet.</div>
              <div className="text-[11px] text-faint">
                Use &ldquo;New Sim&rdquo; after training to preserve up to {historyMax} checkpoints &amp; configs here.
              </div>
            </div>
          ) : (
            <div className="flex flex-col gap-2.5">
              {historyEntries.map((entry) => {
                const isBusy = historyBusyId === entry.run_id
                return (
                  <div key={entry.run_id} className="studio-section flex flex-col gap-2 rounded-xl p-3">
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="truncate text-[12.5px] font-semibold tracking-tight text-ink">
                          {entry.label}
                        </div>
                        <div className="mt-0.5 truncate text-[10.5px] text-muted">
                          {entry.robot_name} · {entry.env_name}
                        </div>
                      </div>
                      <span className="shrink-0 font-mono text-[9.5px] text-faint">
                        {formatRelativeTime(entry.created_at)}
                      </span>
                    </div>

                    <div className="flex flex-wrap gap-1 font-mono text-[9.5px]">
                      <span className="rounded bg-accent/15 px-1.5 py-0.5 uppercase text-accent">
                        {entry.algorithm}
                      </span>
                      <span className="rounded bg-white/[0.06] px-1.5 py-0.5 text-muted">
                        {entry.policy_type}
                      </span>
                      <span className="rounded bg-white/[0.05] px-1.5 py-0.5 text-faint">
                        {entry.reason}
                      </span>
                      {entry.user_datasets_count > 0 && (
                        <span className="rounded bg-cyan-500/12 px-1.5 py-0.5 text-cyan-300">
                          {entry.user_datasets_count} BYOD
                        </span>
                      )}
                    </div>

                    <div className="grid grid-cols-3 gap-1.5 rounded-lg border border-white/8 bg-white/[0.02] p-2 font-mono text-[10px] tabular-nums">
                      <div>
                        <div className="text-[9px] text-faint">Steps</div>
                        <div className="text-ink">{entry.steps.toLocaleString()}</div>
                      </div>
                      <div>
                        <div className="text-[9px] text-faint">Episodes</div>
                        <div className="text-ink">{entry.episodes}</div>
                      </div>
                      <div>
                        <div className="text-[9px] text-faint">Avg Return</div>
                        <div className="text-emerald-400">{formatNum(entry.avg_reward, 2)}</div>
                      </div>
                    </div>

                    <div className="flex flex-wrap gap-1.5 pt-0.5">
                      <GlassButton
                        size="sm"
                        material="tinted"
                        disabled={isBusy}
                        onClick={() => void handleRestoreRun(entry.run_id, entry.label)}
                        className="flex-1 bg-ink text-black"
                      >
                        {isBusy ? 'Restoring…' : 'Restore'}
                      </GlassButton>
                      <GlassButton
                        size="sm"
                        material="tinted"
                        disabled={!entry.has_checkpoint}
                        onClick={() =>
                          triggerFileDownload(
                            api.historyCheckpointUrl(entry.run_id),
                            `${entry.run_id}_checkpoint.pt`,
                          )
                        }
                        className="bg-raised text-ink"
                        icon={<HugeiconsIcon icon={Download01Icon} />}
                        iconPosition="start"
                      >
                        Export
                      </GlassButton>
                      {confirmDeleteRunId === entry.run_id ? (
                        <div className="flex items-center gap-1">
                          <GlassButton
                            size="sm"
                            material="tinted"
                            disabled={isBusy}
                            onClick={() => void handleDeleteRun(entry.run_id)}
                            className="bg-[#be123c] text-[#fff]"
                          >
                            Confirm
                          </GlassButton>
                          <button
                            type="button"
                            onClick={() => setConfirmDeleteRunId(null)}
                            className="cursor-pointer px-1 text-[10px] text-muted hover:text-ink"
                          >
                            Cancel
                          </button>
                        </div>
                      ) : (
                        <GlassButton
                          size="sm"
                          material="tinted"
                          aria-label={`Delete run ${entry.label}`}
                          onClick={() => setConfirmDeleteRunId(entry.run_id)}
                          className="w-8 !px-0 bg-white/[0.06] text-rose-400"
                        >
                          <HugeiconsIcon icon={Delete02Icon} />
                        </GlassButton>
                      )}
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}

      {/* SUBTAB: COMPUTE HOST & REMOTE SSH */}
      {subTab === 'ssh' && (
        <div className="flex flex-col gap-3">
          <div className="grid grid-cols-2 gap-1 rounded-xl border border-white/10 bg-white/[0.03] p-1">
            <button
              type="button"
              onClick={() => setComputeHost('local')}
              className={`flex h-8 cursor-pointer items-center justify-center gap-1.5 rounded-lg text-[12px] font-medium ${
                computeHost === 'local'
                  ? 'bg-emerald-600 text-[#fff]'
                  : 'text-neutral-400 hover:text-white'
              }`}
            >
              <HugeiconsIcon icon={CpuIcon} className="size-3.5" />
              Local GPU
            </button>
            <button
              type="button"
              onClick={() => setComputeHost('ssh')}
              className={`flex h-8 cursor-pointer items-center justify-center gap-1.5 rounded-lg text-[12px] font-medium ${
                computeHost === 'ssh'
                  ? 'bg-ink text-black'
                  : 'text-neutral-400 hover:text-white'
              }`}
            >
              <HugeiconsIcon icon={ServerStack01Icon} className="size-3.5" />
              Remote SSH
            </button>
          </div>

          {computeHost === 'local' ? (
            <div className="studio-section flex flex-col gap-2 rounded-xl p-3 text-[12px]">
              <div className="flex items-center gap-1.5 font-semibold text-emerald-400">
                <HugeiconsIcon icon={CheckmarkCircle02Icon} className="size-4" />
                Local Accelerator Ready
              </div>
              <p className="text-[11px] text-neutral-400">
                Training runs directly on your machine using{' '}
                {health?.mps_available
                  ? 'Apple Metal (MPS)'
                  : health?.cuda_available
                    ? 'NVIDIA CUDA'
                    : 'CPU'}
                . Switch to Remote SSH to offload long RL runs to a GPU server.
              </p>
            </div>
          ) : (
            <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
              <div className="grid grid-cols-3 gap-1.5">
                <label className="col-span-2 flex flex-col gap-0.5 text-[10px] text-neutral-400">
                  Host / IP
                  <input
                    type="text"
                    value={ssh.host}
                    onChange={(e) => setSsh({ ...ssh, host: e.target.value })}
                    placeholder="gpu.example.com"
                    className="studio-input h-8 text-[11px]"
                  />
                </label>
                <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                  Port
                  <input
                    type="number"
                    value={ssh.port}
                    onChange={(e) => setSsh({ ...ssh, port: Number(e.target.value) || 22 })}
                    className="studio-input h-8 text-[11px]"
                  />
                </label>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                  Username
                  <input
                    type="text"
                    value={ssh.username}
                    onChange={(e) => setSsh({ ...ssh, username: e.target.value })}
                    placeholder="ubuntu"
                    className="studio-input h-8 text-[11px]"
                  />
                </label>
                <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                  Auth Type
                  <select
                    value={ssh.auth_type}
                    onChange={(e) =>
                      setSsh({ ...ssh, auth_type: e.target.value as 'key' | 'password' })
                    }
                    className="studio-input h-8 text-[11px]"
                  >
                    <option value="key">SSH Key</option>
                    <option value="password">Password</option>
                  </select>
                </label>
              </div>
              {ssh.auth_type === 'key' ? (
                <div className="flex flex-col gap-1.5">
                  <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                    Private Key
                    <textarea
                      value={ssh.private_key ?? ''}
                      onChange={(e) => setSsh({ ...ssh, private_key: e.target.value })}
                      placeholder="Paste the private key, including BEGIN and END lines"
                      autoComplete="off"
                      autoCorrect="off"
                      autoCapitalize="off"
                      spellCheck={false}
                      rows={6}
                      className="studio-textarea min-h-[112px] resize-y font-mono text-[11px] leading-relaxed"
                    />
                  </label>
                  <p className="text-[10px] leading-snug text-neutral-500">
                    The key stays in this session and is sent only to authenticate. It is not written to logs.
                  </p>
                  <button
                    type="button"
                    onClick={() => setShowKeyPathFallback((v) => !v)}
                    className="self-start cursor-pointer text-[10px] text-neutral-400 underline-offset-2 hover:text-white hover:underline"
                  >
                    {showKeyPathFallback ? 'Hide key file path' : 'Use a key file path instead'}
                  </button>
                  {showKeyPathFallback && (
                    <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                      Key Path
                      <input
                        type="text"
                        value={ssh.key_path ?? ''}
                        onChange={(e) => setSsh({ ...ssh, key_path: e.target.value })}
                        placeholder="~/.ssh/id_ed25519"
                        autoComplete="off"
                        className="studio-input h-8 font-mono text-[11px]"
                      />
                    </label>
                  )}
                </div>
              ) : (
                <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                  Password
                  <input
                    type="password"
                    value={ssh.password ?? ''}
                    onChange={(e) => setSsh({ ...ssh, password: e.target.value })}
                    className="studio-input h-8 text-[11px]"
                  />
                </label>
              )}
              <div className="grid grid-cols-2 gap-1.5">
                <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                  Remote Dir
                  <input
                    type="text"
                    value={ssh.remote_dir}
                    onChange={(e) => setSsh({ ...ssh, remote_dir: e.target.value })}
                    className="studio-input h-8 font-mono text-[11px]"
                  />
                </label>
                <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                  Python Bin
                  <input
                    type="text"
                    value={ssh.python_bin}
                    onChange={(e) => setSsh({ ...ssh, python_bin: e.target.value })}
                    className="studio-input h-8 font-mono text-[11px]"
                  />
                </label>
              </div>

              <div className="flex gap-2 pt-1">
                <GlassButton
                  size="sm"
                  material="tinted"
                  disabled={sshBusy}
                  onClick={handleSSHTest}
                  className="flex-1 bg-raised text-white"
                >
                  Test &amp; Probe GPU
                </GlassButton>
                <GlassButton
                  size="sm"
                  material="tinted"
                  disabled={sshBusy}
                  onClick={handleSSHRun}
                  className="flex-1 bg-ink text-black"
                >
                  Sync &amp; Run
                </GlassButton>
              </div>
              <div className="flex gap-2">
                <GlassButton
                  size="sm"
                  material="tinted"
                  disabled={sshBusy}
                  onClick={async () => {
                    setNotice(null)
                    try {
                      await api.sshStop()
                      setSshStatus('Remote job stopped')
                      setNotice({ kind: 'success', text: 'Remote SSH job stopped' })
                    } catch (err) {
                      setNotice({
                        kind: 'error',
                        text: err instanceof Error ? err.message : String(err),
                      })
                    }
                  }}
                  className="flex-1 bg-[#e11d48] text-[#fff]"
                  icon={<HugeiconsIcon icon={StopIcon} />}
                  iconPosition="start"
                >
                  Stop
                </GlassButton>
                <GlassButton
                  size="sm"
                  material="tinted"
                  disabled={sshBusy}
                  onClick={async () => {
                    setNotice(null)
                    try {
                      await api.sshPull()
                      setSshStatus('Artifacts pulled locally')
                      setNotice({ kind: 'success', text: 'Pulled remote checkpoints' })
                    } catch (err) {
                      setNotice({
                        kind: 'error',
                        text: err instanceof Error ? err.message : String(err),
                      })
                    }
                  }}
                  className="flex-1 bg-go text-go-ink"
                  icon={<HugeiconsIcon icon={Download01Icon} />}
                  iconPosition="start"
                >
                  Pull
                </GlassButton>
              </div>
              {sshStatus && (
                <div className="rounded-lg bg-black/60 p-2 font-mono text-[10px] text-neutral-300">
                  {sshStatus}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
