import { useEffect, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  CheckmarkCircle02Icon,
  CpuIcon,
  Download01Icon,
  Folder01Icon,
  Link01Icon,
  Search01Icon,
  ServerStack01Icon,
  StopIcon,
} from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { GlassSelect } from '@/components/liquid-glass/glass-select'
import { RangeSlider } from '@/components/liquid-glass/controls/RangeSlider'
import { Switch } from '@/components/liquid-glass/controls/Switch'
import { toast } from '@/components/liquid-glass/glass-toast'
import { api } from '@/lib/api'
import { formatNum, triggerFileDownload } from '@/lib/utils'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type {
  DatasetFormat,
  HFDownloadJob,
  HFModelItem,
  LocalModelItem,
  PolicyType,
  PrecisionType,
  RLAlgorithm,
  SSHConfig,
} from '@/types/dronelab'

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

export function RLModelPanel() {
  const rlConfig = useDroneLabStore((s) => s.rlConfig)
  const setRLConfig = useDroneLabStore((s) => s.setRLConfig)
  const saveRLConfig = useDroneLabStore((s) => s.saveRLConfig)
  const health = useDroneLabStore((s) => s.health)

  const [subTab, setSubTab] = useState<'rl' | 'models' | 'reward' | 'ssh'>('rl')
  const [saving, setSaving] = useState(false)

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

  // SSH Compute
  const [computeHost, setComputeHost] = useState<'local' | 'ssh'>('local')
  const [ssh, setSsh] = useState<SSHConfig>({
    host: '',
    port: 22,
    username: '',
    password: '',
    key_path: '~/.ssh/id_ed25519',
    remote_dir: '~/dronelab_runs',
    python_bin: 'python3',
    gpu_ids: '0',
    auth_type: 'key',
  })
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

  useEffect(() => {
    if (subTab === 'models') loadLocalModels()
  }, [subTab])

  useEffect(() => {
    if (!dlJob || dlJob.status === 'completed' || dlJob.status === 'failed' || dlJob.status === 'done') {
      return
    }
    const timer = window.setInterval(async () => {
      try {
        const next = await api.getHFDownloadStatus(dlJob.job_id)
        setDlJob(next)
        if (next.status === 'completed' || next.status === 'done') {
          toast.success('Hugging Face model downloaded', { description: next.repo_id })
          loadLocalModels()
        } else if (next.status === 'failed') {
          toast.error('Download failed', { description: next.error || next.message })
        }
      } catch {
        // ignore transient poll errors
      }
    }, 1200)
    return () => window.clearInterval(timer)
  }, [dlJob])

  const commitRL = async () => {
    setSaving(true)
    try {
      await saveRLConfig(rlConfig)
      toast.success('RL configuration saved')
    } catch (err) {
      toast.error('Save failed', { description: err instanceof Error ? err.message : String(err) })
    } finally {
      setSaving(false)
    }
  }

  const handleConnectFolder = async () => {
    if (!customFolder.trim()) return
    try {
      const res = await api.connectModelFolder(customFolder.trim())
      if (res.connected_folders) setConnectedFolders(res.connected_folders)
      if (res.models) setLocalModels(res.models)
      toast.success('Custom model folder connected', { description: customFolder.trim() })
      setCustomFolder('')
    } catch (err) {
      toast.error('Connect folder failed', {
        description: err instanceof Error ? err.message : String(err),
      })
    }
  }

  const handleHFSearch = async () => {
    setHfSearching(true)
    try {
      const items = await api.searchHFModels(hfQuery)
      setHfResults(items)
    } catch (err) {
      toast.error('HF search failed', { description: err instanceof Error ? err.message : String(err) })
    } finally {
      setHfSearching(false)
    }
  }

  const handleHFDownload = async (repoId: string) => {
    try {
      const job = await api.downloadHFModel(repoId)
      setDlJob(job)
      toast('Downloading from Hugging Face Hub', { description: repoId })
    } catch (err) {
      toast.error('HF download failed', {
        description: err instanceof Error ? err.message : String(err),
      })
    }
  }

  const handleExportEdge = async () => {
    setExportingEdge(true)
    try {
      const res = await api.exportEdgeModel(edgePrecision)
      toast.success('Edge policy exported', {
        description: res.filename || res.format || 'ONNX / TorchScript ready',
      })
      if (res.filename) {
        triggerFileDownload(api.downloadModelUrl(res.filename), res.filename)
      }
    } catch (err) {
      toast.error('Edge export failed', {
        description: err instanceof Error ? err.message : String(err),
      })
    } finally {
      setExportingEdge(false)
    }
  }

  const handleExportDatasetQuick = async () => {
    try {
      const res = await api.exportDataset({
        format: exportFmt,
        include_lidar: true,
        include_human_only: false,
        filename_prefix: 'dronelab_dataset',
      })
      toast.success(`Exported ${exportFmt.toUpperCase()}`, {
        description: `${res.rows ?? 0} transitions`,
      })
      if (res.filename) {
        triggerFileDownload(api.downloadDatasetUrl(res.filename), res.filename)
      }
    } catch (err) {
      toast.error('Dataset export failed', {
        description: err instanceof Error ? err.message : String(err),
      })
    }
  }

  const handleSSHTest = async () => {
    setSshBusy(true)
    try {
      const res = await api.sshTest(ssh)
      const msg = res.ok || res.connected
        ? `Connected · ${res.gpu || res.uname || 'GPU ready'}`
        : res.error || res.message || 'Unreachable'
      setSshStatus(msg)
      toast(res.ok || res.connected ? 'SSH GPU probe succeeded' : 'SSH probe failed', {
        description: msg,
      })
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      setSshStatus(msg)
      toast.error('SSH test failed', { description: msg })
    } finally {
      setSshBusy(false)
    }
  }

  const handleSSHRun = async () => {
    setSshBusy(true)
    try {
      await api.sshSyncAndRun({ ssh, rl_config: rlConfig })
      setSshStatus('Remote training synced & launched')
      toast.success('Remote SSH training started')
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      setSshStatus(msg)
      toast.error('Remote launch failed', { description: msg })
    } finally {
      setSshBusy(false)
    }
  }

  return (
    <div className="flex flex-col gap-4">
      <div>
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

      {/* Sub-navigation */}
      <div className="grid grid-cols-4 gap-1 rounded-xl border border-white/10 bg-white/[0.03] p-1">
        {(
          [
            ['rl', 'Algo'],
            ['models', 'Models'],
            ['reward', 'Reward'],
            ['ssh', 'SSH'],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setSubTab(id)}
            className={`h-7 cursor-pointer rounded-lg text-[12px] font-medium transition-colors ${
              subTab === id
                ? 'bg-[#3291ff] text-white'
                : 'text-neutral-400 hover:bg-white/[0.06] hover:text-white'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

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
              if (val) setRLConfig({ ...rlConfig, policy_type: val as PolicyType })
            }}
            options={POLICY_OPTIONS}
          />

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
                    setRLConfig({ ...rlConfig, max_episode_steps: Number(e.target.value) || 500 })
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
            className="w-full bg-[#3291ff] text-white"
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
                disabled={exportingEdge}
                onClick={handleExportEdge}
                className="bg-emerald-600 text-white"
                icon={<HugeiconsIcon icon={Download01Icon} />}
                iconPosition="start"
              >
                ONNX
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
                className="bg-[#1e2636] text-white"
              >
                Export
              </GlassButton>
            </div>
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
                className="bg-[#1e2636] text-white"
              >
                Connect
              </GlassButton>
            </div>
            {localModels.length > 0 && (
              <div className="mt-1 flex max-h-32 flex-col gap-1 overflow-y-auto border-t border-white/10 pt-2">
                {localModels.map((m) => (
                  <div
                    key={m.path}
                    className="flex items-center justify-between text-[11px] text-neutral-300"
                  >
                    <span className="truncate">{m.name}</span>
                    <span className="shrink-0 font-mono text-[10px] text-neutral-500">
                      {m.format || 'model'}
                    </span>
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
                className="bg-amber-600 text-white"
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
                      className="bg-[#1e2636] text-white"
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
            className="w-full bg-[#3291ff] text-white"
          >
            {saving ? 'Applying...' : 'Apply Reward Function'}
          </GlassButton>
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
                  ? 'bg-emerald-600 text-white'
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
                  ? 'bg-[#3291ff] text-white'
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
                <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                  Key Path
                  <input
                    type="text"
                    value={ssh.key_path ?? ''}
                    onChange={(e) => setSsh({ ...ssh, key_path: e.target.value })}
                    className="studio-input h-8 font-mono text-[11px]"
                  />
                </label>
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
                  className="flex-1 bg-[#1e2636] text-white"
                >
                  Test &amp; Probe GPU
                </GlassButton>
                <GlassButton
                  size="sm"
                  material="tinted"
                  disabled={sshBusy}
                  onClick={handleSSHRun}
                  className="flex-1 bg-[#3291ff] text-white"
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
                    try {
                      await api.sshStop()
                      setSshStatus('Remote job stopped')
                      toast('Remote SSH job stopped')
                    } catch (err) {
                      toast.error(err instanceof Error ? err.message : String(err))
                    }
                  }}
                  className="flex-1 bg-[#e11d48] text-white"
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
                    try {
                      await api.sshPull()
                      setSshStatus('Artifacts pulled locally')
                      toast.success('Pulled remote checkpoints')
                    } catch (err) {
                      toast.error(err instanceof Error ? err.message : String(err))
                    }
                  }}
                  className="flex-1 bg-[#059669] text-white"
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
