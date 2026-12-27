import { useEffect, useMemo, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  CpuIcon,
  Download01Icon,
  PauseIcon,
  PlayIcon,
  ServerStack01Icon,
  StopIcon,
} from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { ModelSelector } from './ModelSelector'
import { InlineNotice, SegmentedBar } from './PanelPrimitives'
import { RewardBuilder } from './RewardBuilder'
import { RunsAndHubTab } from './RunsAndHubTab'
import { api } from '@/lib/api'
import { formatNum } from '@/lib/utils'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type {
  ComputeExecutionTarget,
  JobStatusResponse,
  ModelCatalogEntry,
  PolicyType,
  RewardConfig,
  RewardPreviewResponse,
  RewardProfileSpec,
  RLConfig,
  TrainingCaseId,
} from '@/types/dronelab'

type ModelPanelTab = 'setup' | 'hub'

const VALID_POLICY_TYPES = new Set<PolicyType>([
  'edge_mlp',
  'edge_gru',
  'lidar_cnn',
  'hf_backbone_adapter',
  'decision_transformer',
  'tcn_decision',
])

function resolveSelectedCases(reward: RewardConfig, profiles: RewardProfileSpec[]): TrainingCaseId[] {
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

function deduceTrainingDefaults(params: {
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
    selected_model_id: selectedModelId || safePolicyType,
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

export function RLModelPanel() {
  const rlConfig = useDroneLabStore((s) => s.rlConfig)
  const setRLConfig = useDroneLabStore((s) => s.setRLConfig)
  const saveRLConfig = useDroneLabStore((s) => s.saveRLConfig)
  const robot = useDroneLabStore((s) => s.robot)
  const simFrame = useDroneLabStore((s) => s.simFrame)
  const rankedModels = useDroneLabStore((s) => s.rankedModels)
  const rankedModelsDeviceName = useDroneLabStore((s) => s.rankedModelsDeviceName)
  const rewardProfiles = useDroneLabStore((s) => s.rewardProfiles)
  const hardwareValidation = useDroneLabStore((s) => s.hardwareValidation)
  const validateHardwareRealism = useDroneLabStore((s) => s.validateHardwareRealism)
  const refreshRankedModels = useDroneLabStore((s) => s.refreshRankedModels)
  const selectModelInStore = useDroneLabStore((s) => s.selectModel)

  const computeTarget = useDroneLabStore((s) => s.computeTarget)
  const setComputeTarget = useDroneLabStore((s) => s.setComputeTarget)
  const sshConfig = useDroneLabStore((s) => s.sshConfig)
  const setSshConfig = useDroneLabStore((s) => s.setSshConfig)
  const sshRemoteStatus = useDroneLabStore((s) => s.sshRemoteStatus)
  const setSshRemoteStatus = useDroneLabStore((s) => s.setSshRemoteStatus)
  const refreshSshStatus = useDroneLabStore((s) => s.refreshSshStatus)

  const activeRLJob = useDroneLabStore((s) => s.activeRLJob)
  const setActiveRLJob = useDroneLabStore((s) => s.setActiveRLJob)
  const stopTrainingAndReset = useDroneLabStore((s) => s.stopTrainingAndReset)
  const refreshDatasetSummary = useDroneLabStore((s) => s.refreshDatasetSummary)
  const refreshControlStatus = useDroneLabStore((s) => s.refreshControlStatus)
  const historyCount = useDroneLabStore((s) => s.historyCount)

  const [tab, setTab] = useState<ModelPanelTab>('setup')
  const [actionBusy, setActionBusy] = useState(false)
  const [modelBusy, setModelBusy] = useState(false)
  const [sshBusy, setSshBusy] = useState(false)
  const [rewardPreview, setRewardPreview] = useState<RewardPreviewResponse | null>(null)
  const [notice, setNotice] = useState<{ kind: 'success' | 'error' | 'warning'; text: string } | null>(
    null,
  )

  const selectedModelId =
    rlConfig.selected_model_id ||
    rlConfig.policy_type ||
    rankedModels[rankedModels.length - 1]?.model_id ||
    'edge_mlp'

  const selectedCases = useMemo(
    () => resolveSelectedCases(rlConfig.reward, rewardProfiles),
    [rlConfig.reward, rewardProfiles],
  )

  const simMode = simFrame?.mode ?? 'stopped'
  const isTraining = simMode === 'training' || sshRemoteStatus.running
  const isPaused = simMode === 'paused'
  const jobRunning = Boolean(
    activeRLJob && (activeRLJob.status === 'queued' || activeRLJob.status === 'running'),
  )

  // Refresh informational Fit/Tight/Heavy badges when hardware/model changes
  useEffect(() => {
    void validateHardwareRealism(selectedModelId)
    void refreshRankedModels()
  }, [
    robot.id,
    robot.edge_target.device_name,
    robot.edge_target.tops,
    robot.edge_target.vram_mb,
    robot.edge_target.target_hz,
    robot.edge_target.precision,
    robot.battery.compute_power_w,
    selectedModelId,
    rlConfig.num_envs,
    rlConfig.target_sim_hz,
    computeTarget,
    validateHardwareRealism,
    refreshRankedModels,
  ])

  // Poll remote SSH status only while remote SSH is running
  useEffect(() => {
    if (computeTarget !== 'remote_ssh' || !sshRemoteStatus.running) return
    const timer = window.setInterval(() => {
      void refreshSshStatus()
    }, 2000)
    return () => window.clearInterval(timer)
  }, [computeTarget, sshRemoteStatus.running, refreshSshStatus])

  // Poll active background job (cancels immediately on Stop & Reset)
  useEffect(() => {
    if (!activeRLJob || activeRLJob.status === 'completed' || activeRLJob.status === 'failed') {
      return
    }
    const jobId = activeRLJob.job_id
    const timer = window.setInterval(async () => {
      try {
        const next: JobStatusResponse = await api.getRLJobStatus(jobId)
        if (!useDroneLabStore.getState().activeRLJob) return
        setActiveRLJob(next)
        if (next.status === 'completed') {
          setNotice({ kind: 'success', text: `Completed · ${next.kind.replace(/_/g, ' ')}` })
          refreshDatasetSummary().catch(() => {})
          refreshControlStatus().catch(() => {})
        } else if (next.status === 'failed') {
          setNotice({ kind: 'error', text: next.error || next.message || 'Background job failed' })
        }
      } catch {
        // ignore transient poll failure
      }
    }, 800)
    return () => window.clearInterval(timer)
  }, [activeRLJob, setActiveRLJob, refreshDatasetSummary, refreshControlStatus])

  const handleUpdateReward = (reward: RewardConfig) => {
    const nextCases = resolveSelectedCases(reward, rewardProfiles)
    const primaryProfile = rewardProfiles.find((p) => p.id === nextCases[0])
    setRLConfig({
      ...rlConfig,
      task: primaryProfile?.recommended_task ?? rlConfig.task,
      reward,
    })
    setRewardPreview(null)
  }

  const handlePreviewReward = async () => {
    const caseId = selectedCases[0] ?? 'obstacle_avoidance'
    try {
      const res = await api.previewReward({
        case_id: caseId,
        selected_cases: selectedCases,
        case_weights: rlConfig.reward.case_weights,
        component_weights: rlConfig.reward.component_weights,
        component_enabled: rlConfig.reward.component_enabled,
        shaping_params: rlConfig.reward.shaping_params,
        custom_expression: rlConfig.reward.custom_expression,
      })
      setRewardPreview(res)
      setNotice({
        kind: 'success',
        text: `Reward preview · ${formatNum(res.total_reward, 2)}/step`,
      })
    } catch (error) {
      setNotice({
        kind: 'error',
        text: error instanceof Error ? error.message : 'Could not preview the reward.',
      })
    }
  }

  const handleSelectModel = async (model: ModelCatalogEntry) => {
    setModelBusy(true)
    setNotice(null)
    const nextPolicyType: PolicyType = VALID_POLICY_TYPES.has(model.architecture as PolicyType)
      ? (model.architecture as PolicyType)
      : VALID_POLICY_TYPES.has(model.model_id as PolicyType)
        ? (model.model_id as PolicyType)
        : 'hf_backbone_adapter'

    setRLConfig({
      ...rlConfig,
      model_selection_mode: 'explicit',
      selected_model_id: model.model_id,
      policy_type: nextPolicyType,
    })
    void validateHardwareRealism(model.model_id)

    try {
      await selectModelInStore({
        selection_mode: 'explicit',
        model_id: model.model_id,
        model_family: model.family,
        device: 'auto',
        activate: true,
      })
    } catch {
      // keep local selection even if backend rejects metadata sync
    } finally {
      setModelBusy(false)
    }
  }

  const handleSSHConnect = async () => {
    setSshBusy(true)
    setNotice(null)
    try {
      const res = await api.sshConnect(sshConfig)
      const ok = Boolean(res.ok || res.connected)
      setSshRemoteStatus({
        connected: ok,
        pure_remote: ok,
        zero_local_compute: ok,
        host: sshConfig.host,
        remote_gpu: res.gpu || res.uname || 'Remote GPU',
        message: ok
          ? `Connected to ${res.gpu || res.uname || sshConfig.host} · 0% local compute`
          : res.error || res.message || 'Connection failed',
        error: ok ? null : res.error || res.message || 'Unreachable',
      })
      setNotice({
        kind: ok ? 'success' : 'error',
        text: ok ? `Remote SSH ready · ${res.gpu || sshConfig.host}` : res.error || 'SSH probe failed',
      })
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      setSshRemoteStatus({ connected: false, message: msg, error: msg })
      setNotice({ kind: 'error', text: `SSH connection failed: ${msg}` })
    } finally {
      setSshBusy(false)
    }
  }

  const handleComputeTargetChange = async (target: ComputeExecutionTarget) => {
    if (target === 'local' && sshRemoteStatus.connected) {
      setSshBusy(true)
      try {
        const result = await api.sshDisconnect()
        if (result.ok === false) {
          throw new Error(String(result.error ?? 'Could not disconnect the SSH host.'))
        }
        setSshRemoteStatus({
          connected: false,
          running: false,
          pure_remote: false,
          zero_local_compute: false,
        })
        useDroneLabStore.setState({ simFrame: null })
        await refreshControlStatus()
      } catch (error) {
        setNotice({
          kind: 'error',
          text: error instanceof Error ? error.message : 'Could not disconnect the SSH host.',
        })
        return
      } finally {
        setSshBusy(false)
      }
    }
    setComputeTarget(target)
  }

  const handleSSHPull = async () => {
    setSshBusy(true)
    setNotice(null)
    try {
      const result = await api.sshPull()
      if (result.ok === false) {
        throw new Error(String(result.error ?? result.message ?? 'SSH import failed.'))
      }
      await refreshDatasetSummary()
      setSshRemoteStatus({
        last_sync_at: Date.now() / 1000,
        message: 'Imported remote simulation dataset & checkpoints',
      })
      setNotice({ kind: 'success', text: 'Imported simulation data & checkpoints from SSH host' })
    } catch (err) {
      setNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) })
    } finally {
      setSshBusy(false)
    }
  }

  const handleStartTraining = async () => {
    if (actionBusy) return
    setActionBusy(true)
    setNotice(null)
    try {
      const useRemote = computeTarget === 'remote_ssh' && Boolean(sshConfig.host.trim())
      const effectiveTarget: ComputeExecutionTarget = useRemote ? 'remote_ssh' : 'local'
      const cfgToStart = deduceTrainingDefaults({
        rlConfig,
        selectedModelId,
        computeTarget: effectiveTarget,
        selectedCases,
        rewardProfiles,
      })

      await saveRLConfig(cfgToStart).catch(() => {})

      if (useRemote) {
        const result = await api.sshSyncAndRun({ ssh: sshConfig, rl_config: cfgToStart })
        if (result.ok === false) {
          throw new Error(String(result.error ?? result.message ?? 'Remote training failed to start.'))
        }
        setSshRemoteStatus({
          connected: true,
          running: true,
          pure_remote: true,
          zero_local_compute: true,
          message: 'Remote simulation & RL training active (0% local compute)',
        })
        setNotice({
          kind: 'success',
          text: 'Remote SSH training started · streaming data back locally',
        })
      } else {
        await api.startRL(cfgToStart)
        setNotice(
          computeTarget === 'remote_ssh'
            ? {
                kind: 'warning',
                text: 'No SSH host configured — started locally instead.',
              }
            : { kind: 'success', text: 'Online RL training started' },
        )
      }
    } catch (err) {
      setNotice({
        kind: 'error',
        text: err instanceof Error ? err.message : String(err),
      })
    } finally {
      setActionBusy(false)
    }
  }

  const handleStopAndReset = async () => {
    setActionBusy(true)
    setNotice(null)
    try {
      await stopTrainingAndReset()
      setNotice({
        kind: 'success',
        text: 'Training stopped & simulation reset to spawn',
      })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: err instanceof Error ? err.message : String(err),
      })
    } finally {
      setActionBusy(false)
    }
  }

  return (
    <div className="flex flex-col gap-3.5">
      {/* 1. Compact Header & 2-Tab Switcher */}
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 flex-1">
          <h2 className="truncate text-[15px] font-semibold tracking-[-0.015em] text-ink">
            Model
          </h2>
          <p className="mt-0.5 truncate text-[11.5px] text-muted">
            {computeTarget === 'remote_ssh'
              ? sshRemoteStatus.connected
                ? `Remote SSH · ${sshRemoteStatus.remote_gpu || sshConfig.host}`
                : 'Remote SSH · 0% local compute'
              : robot.edge_target.device_name}
          </p>
        </div>
        <span
          className={`shrink-0 rounded-full border px-2 py-0.5 font-mono text-[9.5px] font-semibold uppercase ${
            isTraining
              ? 'border-emerald-400/50 bg-emerald-500/15 text-emerald-300'
              : isPaused
                ? 'border-amber-400/50 bg-amber-500/15 text-amber-200'
                : 'border-white/12 bg-white/[0.04] text-muted'
          }`}
        >
          {isTraining
            ? computeTarget === 'remote_ssh'
              ? 'SSH Live'
              : 'Training'
            : isPaused
              ? 'Paused'
              : 'Ready'}
        </span>
      </div>

      <SegmentedBar<ModelPanelTab>
        ariaLabel="Model sections"
        value={tab}
        onChange={setTab}
        options={[
          { id: 'setup', label: 'Setup' },
          { id: 'hub', label: 'Runs & Hub', badge: historyCount || undefined },
        ]}
      />

      <InlineNotice notice={notice} onDismiss={() => setNotice(null)} />

      {tab === 'setup' ? (
        <div className="flex flex-col gap-3">
          {/* 2. Training Case & Reward (multi-goal + directly-under-bar objective weights) */}
          <RewardBuilder
            profiles={rewardProfiles}
            reward={rlConfig.reward}
            liveBreakdown={simFrame?.reward_components ?? simFrame?.state?.reward_components ?? null}
            preview={rewardPreview}
            onUpdateReward={handleUpdateReward}
            onPreviewRequest={() => void handlePreviewReward()}
          />

          {/* 3. RL Model (clean ranked list with informational Fit / Tight / Heavy badges) */}
          <div id="dronelab-model-selector">
            <ModelSelector
              models={rankedModels}
              selectedModelId={selectedModelId}
              edgeTarget={robot.edge_target}
              robot={robot}
              controlHz={rlConfig.target_sim_hz}
              backendDeviceName={rankedModelsDeviceName}
              validation={hardwareValidation}
              busy={modelBusy}
              onSelectModel={(m) => void handleSelectModel(m)}
            />
          </div>

          {/* 4. Compact Compute Toggle (SSH inputs expand ONLY when Remote SSH selected) */}
          <div className="studio-section flex flex-col gap-2.5 rounded-xl p-2.5">
            <div className="grid grid-cols-2 gap-1 rounded-xl border border-white/[0.09] bg-white/[0.03] p-1">
              <button
                type="button"
                onClick={() => void handleComputeTargetChange('local')}
                className={`flex h-8 cursor-pointer items-center justify-center gap-1.5 rounded-lg text-[11.5px] font-medium transition-all ${
                  computeTarget === 'local'
                    ? 'bg-ink text-black shadow-xs'
                    : 'text-muted hover:bg-white/[0.05] hover:text-ink'
                }`}
              >
                <HugeiconsIcon icon={CpuIcon} className="size-3.5" />
                Local
              </button>
              <button
                type="button"
                onClick={() => void handleComputeTargetChange('remote_ssh')}
                className={`flex h-8 cursor-pointer items-center justify-center gap-1.5 rounded-lg text-[11.5px] font-medium transition-all ${
                  computeTarget === 'remote_ssh'
                    ? 'bg-ink text-black shadow-xs'
                    : 'text-muted hover:bg-white/[0.05] hover:text-ink'
                }`}
              >
                <HugeiconsIcon icon={ServerStack01Icon} className="size-3.5" />
                Remote SSH
              </button>
            </div>

            {computeTarget === 'remote_ssh' && (
              <div className="flex flex-col gap-2 pt-0.5">
                <div className="grid grid-cols-3 gap-1.5">
                  <label className="col-span-2 flex flex-col gap-0.5 text-[10px] text-muted">
                    Host / IP
                    <input
                      type="text"
                      value={sshConfig.host}
                      onChange={(e) => setSshConfig({ ...sshConfig, host: e.target.value })}
                      placeholder="gpu.example.com"
                      className="studio-input h-8 text-[11.5px]"
                    />
                  </label>
                  <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                    Port
                    <input
                      type="number"
                      value={sshConfig.port}
                      onChange={(e) =>
                        setSshConfig({ ...sshConfig, port: Number(e.target.value) || 22 })
                      }
                      className="studio-input h-8 font-mono text-[11.5px]"
                    />
                  </label>
                </div>

                <div className="grid grid-cols-2 gap-1.5">
                  <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                    Username
                    <input
                      type="text"
                      value={sshConfig.username}
                      onChange={(e) => setSshConfig({ ...sshConfig, username: e.target.value })}
                      placeholder="ubuntu"
                      className="studio-input h-8 text-[11.5px]"
                    />
                  </label>
                  <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                    Auth
                    <select
                      value={sshConfig.auth_type ?? 'key'}
                      onChange={(e) =>
                        setSshConfig({
                          ...sshConfig,
                          auth_type: e.target.value as 'key' | 'password',
                        })
                      }
                      className="studio-input h-8 text-[11.5px]"
                    >
                      <option value="key">Private Key</option>
                      <option value="password">Password</option>
                    </select>
                  </label>
                </div>

                {(sshConfig.auth_type ?? 'key') === 'key' ? (
                  <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                    Key File Path
                    <input
                      type="text"
                      value={sshConfig.key_path ?? ''}
                      onChange={(e) => setSshConfig({ ...sshConfig, key_path: e.target.value })}
                      placeholder="~/.ssh/id_ed25519"
                      className="studio-input h-8 font-mono text-[11px]"
                    />
                  </label>
                ) : (
                  <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                    Password
                    <input
                      type="password"
                      value={sshConfig.password ?? ''}
                      onChange={(e) => setSshConfig({ ...sshConfig, password: e.target.value })}
                      className="studio-input h-8 text-[11.5px]"
                    />
                  </label>
                )}

                <div className="grid grid-cols-3 gap-1.5">
                  <label className="col-span-2 flex flex-col gap-0.5 text-[10px] text-muted">
                    Remote Workspace
                    <input
                      type="text"
                      value={sshConfig.remote_dir}
                      onChange={(e) => setSshConfig({ ...sshConfig, remote_dir: e.target.value })}
                      className="studio-input h-8 font-mono text-[10.5px]"
                    />
                  </label>
                  <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                    GPU IDs
                    <input
                      type="text"
                      value={sshConfig.gpu_ids}
                      onChange={(e) => setSshConfig({ ...sshConfig, gpu_ids: e.target.value })}
                      placeholder="0"
                      className="studio-input h-8 font-mono text-[10.5px]"
                    />
                  </label>
                </div>

                <div className="flex gap-1.5">
                  <GlassButton
                    size="sm"
                    material="tinted"
                    disabled={sshBusy || !sshConfig.host.trim()}
                    onClick={() => void handleSSHConnect()}
                    className="flex-1 bg-raised text-ink"
                  >
                    {sshBusy ? 'Probing…' : sshRemoteStatus.connected ? 'Re-Probe' : 'Connect'}
                  </GlassButton>
                  <GlassButton
                    size="sm"
                    material="tinted"
                    disabled={sshBusy || !sshRemoteStatus.connected}
                    onClick={() => void handleSSHPull()}
                    className="bg-go text-go-ink"
                    icon={<HugeiconsIcon icon={Download01Icon} />}
                    iconPosition="start"
                  >
                    Import
                  </GlassButton>
                </div>

                {sshRemoteStatus.message && (
                  <div className="rounded-lg bg-white/[0.03] px-2.5 py-1.5 font-mono text-[10px] text-muted break-words">
                    {sshRemoteStatus.message}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* 5. Primary Start / Pause / Stop & Reset (ALWAYS enabled) */}
          <div className="flex gap-2">
            {isTraining || isPaused || jobRunning ? (
              <>
                {!jobRunning && computeTarget === 'local' && (
                  <GlassButton
                    size="md"
                    material="tinted"
                    disabled={actionBusy}
                    onClick={() => void (isPaused ? api.resumeRL() : api.pauseRL())}
                    className="bg-raised text-ink"
                    icon={<HugeiconsIcon icon={isPaused ? PlayIcon : PauseIcon} />}
                    iconPosition="start"
                  >
                    {isPaused ? 'Resume' : 'Pause'}
                  </GlassButton>
                )}
                <GlassButton
                  size="md"
                  material="tinted"
                  disabled={actionBusy}
                  onClick={() => void handleStopAndReset()}
                  className="flex-1 border-[#FF453A]/45 bg-[#FF453A] text-[#fff]"
                  icon={<HugeiconsIcon icon={StopIcon} />}
                  iconPosition="start"
                >
                  {actionBusy ? 'Stopping…' : 'Stop & Reset'}
                </GlassButton>
              </>
            ) : (
              <GlassButton
                size="md"
                material="tinted"
                disabled={actionBusy}
                onClick={() => void handleStartTraining()}
                className="w-full border-ink bg-ink text-black"
                icon={<HugeiconsIcon icon={PlayIcon} />}
                iconPosition="start"
              >
                {actionBusy
                  ? 'Starting…'
                  : computeTarget === 'remote_ssh'
                    ? 'Start Remote SSH Training'
                    : 'Start Training'}
              </GlassButton>
            )}
          </div>

          {activeRLJob && (
            <div className="rounded-lg border border-cyan-500/30 bg-cyan-950/25 p-2 text-[10.5px]">
              <div className="flex items-center justify-between font-mono text-cyan-200">
                <span>{activeRLJob.kind.replace(/_/g, ' ')}</span>
                <span>{Math.round(activeRLJob.progress_pct ?? 0)}%</span>
              </div>
              <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-black/40">
                <div
                  className="h-full bg-cyan-400 transition-[width] duration-300"
                  style={{ width: `${Math.max(4, Math.min(100, activeRLJob.progress_pct ?? 0))}%` }}
                />
              </div>
              <div className="mt-1 break-words text-[10px] text-muted">{activeRLJob.message}</div>
            </div>
          )}
        </div>
      ) : (
        <RunsAndHubTab onNotice={setNotice} />
      )}
    </div>
  )
}
