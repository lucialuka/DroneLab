import { useEffect, useMemo, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  PauseIcon,
  PlayIcon,
  Shield01Icon,
  StopIcon,
} from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { GlassSelect } from '@/components/liquid-glass/glass-select'
import { RangeSlider } from '@/components/liquid-glass/controls/RangeSlider'
import { Switch } from '@/components/liquid-glass/controls/Switch'
import { ComputeTargetCard } from './ComputeTargetCard'
import { ModelSelector } from './ModelSelector'
import { evaluateTrainingReadiness, type ReadinessGroup } from './trainingReadiness'
import {
  CollapsibleSection,
  InlineNotice,
  SegmentedBar,
  StepHeader,
} from './PanelPrimitives'
import { RewardBuilder } from './RewardBuilder'
import { RunsAndHubTab } from './RunsAndHubTab'
import { api } from '@/lib/api'
import { formatNum } from '@/lib/utils'
import { DEFAULT_DOMAIN_RANDOMIZATION, useDroneLabStore } from '@/store/useDroneLabStore'
import type {
  DomainRandomizationConfig,
  ComputeExecutionTarget,
  JobStatusResponse,
  ModelCatalogEntry,
  PolicyType,
  PrecisionType,
  RewardPreviewResponse,
  RewardProfileSpec,
  RLAlgorithm,
} from '@/types/dronelab'

type TrainPanelTab = 'train' | 'hub'

const ALGO_OPTIONS = [
  { value: 'ppo', label: 'PPO (Clipped Surrogate + GAE)' },
  { value: 'sac', label: 'SAC (Twin Q + Auto Alpha)' },
  { value: 'td3', label: 'TD3 (Delayed Actor)' },
  { value: 'bc_dagger', label: 'BC / DAgger (Interactive)' },
]

const VALID_POLICY_TYPES = new Set<PolicyType>([
  'edge_mlp',
  'edge_gru',
  'lidar_cnn',
  'hf_backbone_adapter',
  'decision_transformer',
  'tcn_decision',
])

const SIM2REAL_DR_PRESETS: Record<'standard' | 'aggressive', Partial<DomainRandomizationConfig>> = {
  standard: {
    enabled: true,
    wind_range_mps: [-4.5, 4.5],
    turbulence_range: [0.05, 0.35],
    mass_scale_range: [0.88, 1.12],
    battery_sag_scale_range: [0.85, 1.3],
    initial_soc_range: [0.65, 1.0],
    spawn_jitter_m: 1.5,
    action_delay_ms_range: [0, 20],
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
    action_delay_ms_range: [5, 40],
    hide_wind_in_obs: true,
  },
}

export function RLModelPanel() {
  const rlConfig = useDroneLabStore((s) => s.rlConfig)
  const setRLConfig = useDroneLabStore((s) => s.setRLConfig)
  const saveRLConfig = useDroneLabStore((s) => s.saveRLConfig)
  const health = useDroneLabStore((s) => s.health)
  const robot = useDroneLabStore((s) => s.robot)
  const env = useDroneLabStore((s) => s.env)
  const realWorldScene = useDroneLabStore((s) => s.realWorldScene)
  const realWorldBuildJob = useDroneLabStore((s) => s.realWorldBuildJob)
  const setActiveStage = useDroneLabStore((s) => s.setActiveStage)
  const simFrame = useDroneLabStore((s) => s.simFrame)
  const rankedModels = useDroneLabStore((s) => s.rankedModels)
  const rankedModelsDeviceName = useDroneLabStore((s) => s.rankedModelsDeviceName)
  const rewardProfiles = useDroneLabStore((s) => s.rewardProfiles)
  const hardwareValidation = useDroneLabStore((s) => s.hardwareValidation)
  const computeBudget = useDroneLabStore((s) => s.computeBudget)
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
  const userDatasetsCount = useDroneLabStore((s) => s.userDatasetsCount)
  const historyCount = useDroneLabStore((s) => s.historyCount)
  const openDatasetTab = useDroneLabStore((s) => s.openDatasetTab)

  const [tab, setTab] = useState<TrainPanelTab>('train')
  const [actionBusy, setActionBusy] = useState(false)
  const [modelBusy, setModelBusy] = useState(false)
  const [sshBusy, setSshBusy] = useState(false)
  const [saving, setSaving] = useState(false)
  const [totalTrainSteps, setTotalTrainSteps] = useState(8192)
  const [headlessPrecision, setHeadlessPrecision] = useState<PrecisionType>('fp16')
  const [advancedOpen, setAdvancedOpen] = useState(false)
  const [rewardPreview, setRewardPreview] = useState<RewardPreviewResponse | null>(null)
  const [notice, setNotice] = useState<{ kind: 'success' | 'error' | 'warning'; text: string } | null>(
    null,
  )

  const selectedModelId =
    rlConfig.selected_model_id || rlConfig.policy_type || rankedModels[rankedModels.length - 1]?.model_id || 'edge_mlp'

  const simMode = simFrame?.mode ?? 'stopped'
  const isTraining = simMode === 'training' || sshRemoteStatus.running
  const isPaused = simMode === 'paused'
  const jobRunning = Boolean(
    activeRLJob && (activeRLJob.status === 'queued' || activeRLJob.status === 'running'),
  )
  const readiness = useMemo(
    () =>
      evaluateTrainingReadiness({
        robot,
        env,
        realWorldScene,
        realWorldBuildJob,
        rlConfig,
        selectedModelId,
        hardwareValidation,
        rankedModels,
        computeTarget,
        sshConfig,
        sshRemoteStatus,
      }),
    [
      robot,
      env,
      realWorldScene,
      realWorldBuildJob,
      rlConfig,
      selectedModelId,
      hardwareValidation,
      rankedModels,
      computeTarget,
      sshConfig,
      sshRemoteStatus,
    ],
  )
  const isNotReady = !readiness.ready
  const isBarelyFit = readiness.ready && readiness.fit_level === 'barely_fit'
  const modelIsSoleBlocker =
    isNotReady && readiness.blocking_issues.every((item) => item.group === 'model')

  const jumpToReadinessGroup = (group: ReadinessGroup) => {
    if (group === 'robot') {
      setActiveStage('device')
    } else if (group === 'environment') {
      setActiveStage('world')
    } else if (group === 'parameters') {
      setAdvancedOpen(true)
    } else {
      document.getElementById('dronelab-model-selector')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
    }
  }

  // Re-evaluate hardware realism & refresh server model fit metadata when hardware/model/Hz changes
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

  // Poll active background headless RL job (cancels immediately on Stop & Reset)
  useEffect(() => {
    if (!activeRLJob || activeRLJob.status === 'completed' || activeRLJob.status === 'failed') {
      return
    }
    const jobId = activeRLJob.job_id
    const timer = window.setInterval(async () => {
      try {
        const next: JobStatusResponse = await api.getRLJobStatus(jobId)
        // Stop if user already clicked Stop & Reset while request was in flight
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

  const drCfg: DomainRandomizationConfig = rlConfig.domain_randomization ?? DEFAULT_DOMAIN_RANDOMIZATION

  const handleSelectCase = (profile: RewardProfileSpec) => {
    const defaultWeights: Record<string, number> = {}
    const defaultEnabled: Record<string, boolean> = {}
    for (const c of profile.components) {
      defaultWeights[c.id] = c.default_weight
      defaultEnabled[c.id] = c.enabled_by_default
    }
    const nextCfg = {
      ...rlConfig,
      task: profile.recommended_task,
      reward: {
        ...rlConfig.reward,
        ...(profile.legacy_weights ?? {}),
        case_id: profile.id,
        preset_name: profile.id,
        component_weights: defaultWeights,
        component_enabled: defaultEnabled,
        shaping_params: { ...profile.shaping_params },
      },
    }
    setRLConfig(nextCfg)
    setRewardPreview(null)
    saveRLConfig(nextCfg).catch(() => {})
  }

  const handlePreviewReward = async () => {
    const caseId = rlConfig.reward.case_id
      ?? rewardProfiles.find((profile) => profile.id === rlConfig.reward.preset_name)?.id
      ?? 'obstacle_avoidance'
    try {
      const res = await api.previewReward({
        case_id: caseId,
        component_weights: rlConfig.reward.component_weights,
        component_enabled: rlConfig.reward.component_enabled,
        shaping_params: rlConfig.reward.shaping_params,
        custom_expression: rlConfig.reward.custom_expression,
      })
      setRewardPreview(res)
      setNotice({ kind: 'success', text: `Reward formula validated · ${formatNum(res.total_reward, 2)}/step` })
    } catch (error) {
      setNotice({ kind: 'error', text: error instanceof Error ? error.message : 'Could not preview the reward.' })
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

    const nextCfg = {
      ...rlConfig,
      model_selection_mode: 'explicit' as const,
      selected_model_id: model.model_id,
      policy_type: nextPolicyType,
    }
    setRLConfig(nextCfg)
    const validation = await validateHardwareRealism(model.model_id)

    try {
      await selectModelInStore({
        selection_mode: 'explicit',
        model_id: model.model_id,
        model_family: model.family,
        device: 'auto',
        activate: !validation.rejected,
      })
    } catch {
      // keep local selection even if backend rejects unrealistic pairing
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
        if (result.ok === false) throw new Error(String(result.error ?? 'Could not disconnect the SSH host.'))
        setSshRemoteStatus({ connected: false, running: false, pure_remote: false, zero_local_compute: false })
        useDroneLabStore.setState({ simFrame: null })
        await refreshControlStatus()
      } catch (error) {
        setNotice({ kind: 'error', text: error instanceof Error ? error.message : 'Could not disconnect the SSH host.' })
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
      if (result.ok === false) throw new Error(String(result.error ?? result.message ?? 'SSH import failed.'))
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
    setNotice(null)
    const validation = await validateHardwareRealism(selectedModelId)
    const freshReadiness = evaluateTrainingReadiness({
      robot,
      env,
      realWorldScene,
      realWorldBuildJob,
      rlConfig,
      selectedModelId,
      hardwareValidation: validation,
      rankedModels,
      computeTarget,
      sshConfig,
      sshRemoteStatus,
    })
    if (!freshReadiness.ready) {
      setNotice({
        kind: 'error',
        text: `Blocked: ${freshReadiness.blocking_issues[0]?.message ?? validation.reason}`,
      })
      return
    }
    if (computeTarget === 'remote_ssh' && !sshConfig.host.trim()) {
      setNotice({ kind: 'error', text: 'Enter and connect a Remote SSH host first.' })
      return
    }

    setActionBusy(true)
    try {
      const cfgToStart = {
        ...rlConfig,
        selected_model_id: selectedModelId,
        execution_target: computeTarget,
        enforce_onboard_budget: true,
      }
      await saveRLConfig(cfgToStart).catch(() => {})

      if (computeTarget === 'remote_ssh') {
        const result = await api.sshSyncAndRun({ ssh: sshConfig, rl_config: cfgToStart })
        if (result.ok === false) throw new Error(String(result.error ?? result.message ?? 'Remote training failed to start.'))
        setSshRemoteStatus({
          connected: true,
          running: true,
          pure_remote: true,
          zero_local_compute: true,
          message: 'Remote simulation & RL training active (0% local compute)',
        })
        setNotice({
          kind: 'success',
          text: 'Pure Remote SSH training started · streaming data back locally',
        })
      } else {
        await api.startRL(cfgToStart)
        setNotice({ kind: 'success', text: 'Online RL training started' })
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
        text: 'Training stopped immediately & simulation reset to spawn',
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

  const handleStartHeadless = async () => {
    const validation = await validateHardwareRealism(selectedModelId)
    const freshReadiness = evaluateTrainingReadiness({
      robot,
      env,
      realWorldScene,
      realWorldBuildJob,
      rlConfig,
      selectedModelId,
      hardwareValidation: validation,
      rankedModels,
      computeTarget,
      sshConfig,
      sshRemoteStatus,
    })
    if (!freshReadiness.ready) {
      setNotice({
        kind: 'error',
        text: `Blocked: ${freshReadiness.blocking_issues[0]?.message ?? validation.reason}`,
      })
      return
    }
    try {
      const { job_id, status } = await api.startHeadlessTrain({
        rl_config: { ...rlConfig, execution_target: computeTarget, enforce_onboard_budget: true },
        total_steps: totalTrainSteps,
        eval_episodes: 5,
        export_precision: headlessPrecision,
      })
      setActiveRLJob({
        job_id,
        kind: 'headless_train',
        status: (status as JobStatusResponse['status']) || 'queued',
        progress_pct: 0,
        message: `Running ${rlConfig.num_envs ?? 4} parallel envs (onboard-budget capped)…`,
      })
    } catch (err) {
      setNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) })
    }
  }

  const budget = computeBudget ?? hardwareValidation?.budget

  return (
    <div className="flex flex-col gap-3.5">
      {/* Compact Header */}
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 flex-1">
          <h2 className="truncate text-[15px] font-semibold tracking-[-0.015em] text-ink">
            Train Policy
          </h2>
          <p className="mt-0.5 truncate text-[11.5px] text-muted">
            {computeTarget === 'remote_ssh'
              ? sshRemoteStatus.connected
                ? `Remote SSH · ${sshRemoteStatus.remote_gpu || sshConfig.host}`
                : 'Remote SSH · 0% local compute'
              : `${robot.edge_target.device_name} · ${robot.edge_target.tops} TOPS cap`}
          </p>
        </div>
        <span
          className={`shrink-0 rounded-full border px-2 py-0.5 font-mono text-[9.5px] font-semibold uppercase ${
            isTraining
              ? 'border-emerald-400/50 bg-emerald-500/15 text-emerald-300'
              : isPaused
                ? 'border-amber-400/50 bg-amber-500/15 text-amber-200'
                : isNotReady
                  ? 'border-rose-400/45 bg-rose-500/12 text-rose-200'
                  : isBarelyFit
                    ? 'border-amber-400/40 bg-amber-500/12 text-amber-200'
                    : 'border-white/12 bg-white/[0.04] text-muted'
          }`}
        >
          {isTraining
            ? computeTarget === 'remote_ssh'
              ? 'SSH Live'
              : 'Training'
            : isPaused
              ? 'Paused'
              : isNotReady
                ? 'Setup'
                : 'Ready'}
        </span>
      </div>

      {/* Clean 2-Mode Switcher (keeps Train uncluttered, preserves History/Hub/SysID) */}
      <SegmentedBar<TrainPanelTab>
        ariaLabel="Training sections"
        value={tab}
        onChange={setTab}
        options={[
          { id: 'train', label: 'Train Setup' },
          { id: 'hub', label: 'Runs & Hub', badge: historyCount || undefined },
        ]}
      />

      <InlineNotice notice={notice} onDismiss={() => setNotice(null)} />

      {tab === 'train' ? (
        <div className="flex flex-col gap-3">
          {/* STEP 1: COMPUTE EXECUTION TARGET (Req #3) */}
          <ComputeTargetCard
            target={computeTarget}
            onTargetChange={(target) => void handleComputeTargetChange(target)}
            health={health}
            sshConfig={sshConfig}
            onSshConfigChange={setSshConfig}
            sshStatus={sshRemoteStatus}
            sshBusy={sshBusy}
            onTestConnect={handleSSHConnect}
            onPullData={handleSSHPull}
            onStopRemote={handleStopAndReset}
          />

          {/* STEP 2: TRAINING CASE & TAILORED REWARD MODEL (Req #12) */}
          <RewardBuilder
            profiles={rewardProfiles}
            reward={rlConfig.reward}
            liveBreakdown={simFrame?.reward_components ?? simFrame?.state?.reward_components ?? null}
            preview={rewardPreview}
            onSelectCase={handleSelectCase}
            onUpdateReward={(reward) => setRLConfig({ ...rlConfig, reward })}
            onPreviewRequest={() => void handlePreviewReward()}
          />

          {/* STEP 3: RL MODEL SELECTION & HARDWARE REALISM GUARD (Reqs #2 & #8) */}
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

          {/* STEP 4: TRAINING CONTROLS & PER-TASK ONBOARD COMPUTE BUDGET (Reqs #5 & #8) */}
          <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
            <StepHeader
              step={4}
              title="Run & Onboard Budget"
              badge={
                budget && (
                  <span className="inline-flex items-center gap-1 rounded-full border border-cyan-400/30 bg-cyan-500/10 px-2 py-0.5 font-mono text-[9.5px] text-cyan-300">
                    <HugeiconsIcon icon={Shield01Icon} className="size-3" />
                    1× Onboard / Task
                  </span>
                )
              }
            />

            {/* Per-Task Onboard Compute Budget Summary */}
            {budget && (
              <div className="grid grid-cols-3 gap-1.5 rounded-lg border border-white/[0.07] bg-white/[0.02] p-2 font-mono text-[10px] tabular-nums">
                <div>
                  <div className="text-[9px] text-faint">Eff. TOPS</div>
                  <div className="font-semibold text-ink">
                    {formatNum(budget.effective_tops, 1)}
                    <span className="text-faint">/{budget.max_tops}</span>
                  </div>
                </div>
                <div>
                  <div className="text-[9px] text-faint">Latency</div>
                  <div
                    className={`font-semibold ${
                      budget.inference_latency_ms > budget.control_period_ms
                        ? 'text-rose-400'
                        : 'text-emerald-400'
                    }`}
                  >
                    {formatNum(budget.inference_latency_ms, 1)}ms
                  </div>
                </div>
                <div>
                  <div className="text-[9px] text-faint">Parallel</div>
                  <div className="font-semibold text-cyan-300">
                    {budget.num_parallel_envs}× capped
                  </div>
                </div>
              </div>
            )}

            {/* Fix #1: Compact 4-pill Readiness Strip right above Start Training */}
            <div className="flex flex-col gap-2">
              <div
                className="grid grid-cols-4 gap-1"
                role="status"
                aria-label="Training readiness checks"
              >
                {(['robot', 'environment', 'model', 'parameters'] as ReadinessGroup[]).map((key) => {
                  const grp = readiness.groups[key]
                  const cls =
                    grp.status === 'fail'
                      ? 'border-rose-500/45 bg-rose-500/12 text-rose-200 hover:bg-rose-500/20'
                      : grp.status === 'warn'
                        ? 'border-amber-400/40 bg-amber-500/12 text-amber-200 hover:bg-amber-500/20'
                        : 'border-emerald-400/30 bg-emerald-500/10 text-emerald-200 hover:bg-emerald-500/16'
                  const dotCls =
                    grp.status === 'fail'
                      ? 'bg-rose-400'
                      : grp.status === 'warn'
                        ? 'bg-amber-400'
                        : 'bg-emerald-400'
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => jumpToReadinessGroup(key)}
                      title={
                        grp.status === 'fail'
                          ? `${grp.label}: ${grp.failCount} blocking issue(s) — click to fix`
                          : grp.status === 'warn'
                            ? `${grp.label}: warning (${grp.warnCount}) — training still allowed`
                            : `${grp.label}: ready`
                      }
                      className={`inline-flex cursor-pointer items-center justify-center gap-1 rounded-full border px-1.5 py-1 font-mono text-[9.5px] font-semibold transition-colors ${cls}`}
                    >
                      <span className={`size-1.5 shrink-0 rounded-full ${dotCls}`} />
                      <span className="truncate">{grp.label}</span>
                    </button>
                  )
                })}
              </div>

              {isNotReady && (
                <div
                  role="alert"
                  className="flex flex-col gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 p-2 text-[10px] text-rose-100"
                >
                  {readiness.blocking_issues.map((issue, idx) => {
                    const jumpLabel =
                      issue.group === 'robot'
                        ? 'Open Device →'
                        : issue.group === 'environment'
                          ? 'Open World →'
                          : issue.group === 'parameters'
                            ? 'Open Params →'
                            : 'Select Model →'
                    return (
                      <div
                        key={`${issue.code}_${idx}`}
                        className="flex items-start justify-between gap-2"
                      >
                        <span className="min-w-0 flex-1 leading-snug text-rose-200/95">
                          {issue.message}
                        </span>
                        <button
                          type="button"
                          onClick={() => jumpToReadinessGroup(issue.group)}
                          className="shrink-0 cursor-pointer font-mono text-[9.5px] font-semibold text-rose-100 underline-offset-2 hover:underline"
                        >
                          {jumpLabel}
                        </button>
                      </div>
                    )
                  })}
                </div>
              )}
            </div>

            {/* Primary Start / Immediate Stop & Reset Bar (Req #5) */}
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
                  disabled={actionBusy || isNotReady}
                  title={
                    isNotReady
                      ? readiness.blocking_issues.map((i) => i.message).join(' • ')
                      : isBarelyFit
                        ? 'Start training (Barely Fit — tight onboard headroom)'
                        : 'Start RL training'
                  }
                  onClick={() => void handleStartTraining()}
                  className={`w-full ${
                    isNotReady
                      ? 'border-rose-500/30 bg-rose-500/15 text-rose-300'
                      : 'border-ink bg-ink text-black'
                  }`}
                  icon={<HugeiconsIcon icon={PlayIcon} />}
                  iconPosition="start"
                >
                  <span className="inline-flex items-center gap-1.5">
                    <span>
                      {isNotReady
                        ? modelIsSoleBlocker
                          ? 'Not Fit for Device'
                          : 'Complete Setup to Train'
                        : actionBusy
                          ? 'Starting…'
                          : computeTarget === 'remote_ssh'
                            ? 'Start Remote SSH Training'
                            : 'Start Training'}
                    </span>
                    {!isNotReady && !actionBusy && isBarelyFit && (
                      <span className="rounded-full border border-amber-500/60 bg-amber-500/20 px-1.5 py-0.2 font-mono text-[9px] font-semibold text-amber-800">
                        Barely Fit
                      </span>
                    )}
                  </span>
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
                <div className="mt-1 truncate text-[10px] text-muted">{activeRLJob.message}</div>
              </div>
            )}
          </div>

          {/* PROGRESSIVE DISCLOSURE: ADVANCED HYPERPARAMS, DR, HEADLESS & BYOD */}
          <CollapsibleSection
            title="Advanced RL, Parallel & Domain Randomization"
            subtitle={`${rlConfig.algorithm.toUpperCase()} · ${rlConfig.num_envs ?? 4} envs · DR ${drCfg.enabled ? 'ON' : 'OFF'} · ${userDatasetsCount} BYOD`}
            open={advancedOpen}
            onOpenChange={setAdvancedOpen}
          >
            <GlassSelect
              label="RL Algorithm"
              className="w-full"
              value={rlConfig.algorithm}
              onValueChange={(val) =>
                val && setRLConfig({ ...rlConfig, algorithm: val as RLAlgorithm })
              }
              options={ALGO_OPTIONS}
            />

            <RangeSlider
              label={`Parallel Environments (${rlConfig.num_envs ?? 4})`}
              size="sm"
              showValue={false}
              min={1}
              max={16}
              step={1}
              value={rlConfig.num_envs ?? 4}
              onChange={(v) => setRLConfig({ ...rlConfig, num_envs: Math.round(v) })}
            />

            <div className="grid grid-cols-2 gap-2">
              <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                Learning Rate
                <input
                  type="number"
                  step="0.0001"
                  value={rlConfig.learning_rate}
                  onChange={(e) =>
                    setRLConfig({ ...rlConfig, learning_rate: Number(e.target.value) || 3e-4 })
                  }
                  className="studio-input h-8 font-mono text-[11px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                Discount (γ)
                <input
                  type="number"
                  step="0.005"
                  value={rlConfig.gamma}
                  onChange={(e) => setRLConfig({ ...rlConfig, gamma: Number(e.target.value) || 0.99 })}
                  className="studio-input h-8 font-mono text-[11px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                Batch Size
                <input
                  type="number"
                  value={rlConfig.batch_size}
                  onChange={(e) =>
                    setRLConfig({ ...rlConfig, batch_size: Number(e.target.value) || 64 })
                  }
                  className="studio-input h-8 font-mono text-[11px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                Max Ep Steps
                <input
                  type="number"
                  value={rlConfig.max_episode_steps}
                  onChange={(e) =>
                    setRLConfig({ ...rlConfig, max_episode_steps: Number(e.target.value) || 1500 })
                  }
                  className="studio-input h-8 font-mono text-[11px]"
                />
              </label>
            </div>

            <div className="flex flex-col gap-2 border-t border-white/[0.08] pt-2">
              <Switch
                size="sm"
                label="Embedded Control Prior (Anti-Drop)"
                checked={rlConfig.use_control_prior ?? true}
                onChange={(use_control_prior) => setRLConfig({ ...rlConfig, use_control_prior })}
              />
              <Switch
                size="sm"
                label="Live Human Override Learning (BC)"
                checked={rlConfig.human_override_enabled}
                onChange={(human_override_enabled) =>
                  setRLConfig({ ...rlConfig, human_override_enabled })
                }
              />
              <Switch
                size="sm"
                label="Domain Randomization (Sim2Real)"
                checked={drCfg.enabled}
                onChange={(enabled) =>
                  setRLConfig({
                    ...rlConfig,
                    domain_randomization: { ...drCfg, enabled },
                  })
                }
              />
              <div className="flex gap-1.5">
                {(['standard', 'aggressive'] as const).map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    onClick={() =>
                      setRLConfig({
                        ...rlConfig,
                        domain_randomization: { ...drCfg, ...SIM2REAL_DR_PRESETS[preset] },
                      })
                    }
                    className="h-7 flex-1 cursor-pointer rounded-lg border border-white/10 bg-white/[0.03] text-[10.5px] font-medium text-ink capitalize hover:border-white/25"
                  >
                    {preset} DR
                  </button>
                ))}
              </div>
            </div>

            <div className="flex flex-col gap-2 border-t border-white/[0.08] pt-2">
              <Switch
                size="sm"
                label="BYOD Co-Training"
                description={`${userDatasetsCount} external user datasets`}
                checked={rlConfig.user_data_enabled ?? true}
                onChange={(user_data_enabled) => setRLConfig({ ...rlConfig, user_data_enabled })}
              />
              <button
                type="button"
                onClick={() => openDatasetTab('byod')}
                className="flex cursor-pointer items-center justify-between rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-1.5 text-[11px] font-medium text-ink hover:border-accent/50"
              >
                <span>Open BYOD Dataset Manager</span>
                <span className="text-accent">→</span>
              </button>
            </div>

            <div className="flex flex-col gap-2 border-t border-white/[0.08] pt-2">
              <div className="grid grid-cols-2 gap-1.5">
                <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                  Headless Steps
                  <input
                    type="number"
                    step={1024}
                    min={512}
                    value={totalTrainSteps}
                    onChange={(e) => setTotalTrainSteps(Number(e.target.value) || 8192)}
                    className="studio-input h-7 font-mono text-[10.5px]"
                  />
                </label>
                <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                  Export Precision
                  <select
                    value={headlessPrecision}
                    onChange={(e) => setHeadlessPrecision(e.target.value as PrecisionType)}
                    className="studio-input h-7 text-[10.5px]"
                  >
                    <option value="fp32">FP32</option>
                    <option value="fp16">FP16</option>
                    <option value="int8">INT8</option>
                  </select>
                </label>
              </div>
              <div className="flex gap-1.5">
                <GlassButton
                  size="sm"
                  material="tinted"
                  disabled={saving}
                  onClick={async () => {
                    setSaving(true)
                    try {
                      await saveRLConfig(rlConfig)
                      setNotice({ kind: 'success', text: 'Advanced RL config saved' })
                    } catch (err) {
                      setNotice({
                        kind: 'error',
                        text: err instanceof Error ? err.message : String(err),
                      })
                    } finally {
                      setSaving(false)
                    }
                  }}
                  className="flex-1 bg-raised text-ink"
                >
                  {saving ? 'Saving…' : 'Save Config'}
                </GlassButton>
                <GlassButton
                  size="sm"
                  material="tinted"
                  disabled={jobRunning || isNotReady}
                  title={
                    isNotReady
                      ? readiness.blocking_issues.map((i) => i.message).join(' • ')
                      : 'Run headless parallel batch training'
                  }
                  onClick={() => void handleStartHeadless()}
                  className="flex-1 bg-go text-go-ink"
                >
                  {isNotReady
                    ? modelIsSoleBlocker
                      ? 'Not Fit for Device'
                      : 'Complete Setup to Train'
                    : 'Headless Batch'}
                </GlassButton>
              </div>
            </div>
          </CollapsibleSection>
        </div>
      ) : (
        <RunsAndHubTab onNotice={setNotice} />
      )}
    </div>
  )
}
