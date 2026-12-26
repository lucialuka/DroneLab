import { useEffect, useMemo, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  Add01Icon,
  Alert02Icon,
  BookOpen01Icon,
  CpuIcon,
  Database01Icon,
  DroneIcon,
  GameController01Icon,
  Globe02Icon,
  Moon02Icon,
  PauseIcon,
  PlayIcon,
  RotateLeft01Icon,
  ServerStack01Icon,
  SidebarLeft01Icon,
  SidebarRight01Icon,
  StopIcon,
  Sun03Icon,
} from '@hugeicons/core-free-icons'
import {
  GlassButton,
  GlassButtonGroup,
  GlassButtonGroupItem,
  GlassButtonGroupSeparator,
  GlassTabs,
} from '@/components/liquid-glass'
import { DroneLabMark } from '@/components/DroneLabMark'
import { evaluateTrainingReadiness } from '@/components/LeftPanel/trainingReadiness'
import { api } from '@/lib/api'
import { setTheme, useTheme } from '@/lib/theme'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type { StageId } from '@/types/dronelab'

const STAGE_OPTIONS = [
  { value: 'device' as StageId, label: 'Device', icon: <HugeiconsIcon icon={DroneIcon} /> },
  { value: 'world' as StageId, label: 'World', icon: <HugeiconsIcon icon={Globe02Icon} /> },
  { value: 'train' as StageId, label: 'Train', icon: <HugeiconsIcon icon={CpuIcon} /> },
  { value: 'dataset' as StageId, label: 'Dataset', icon: <HugeiconsIcon icon={Database01Icon} /> },
]

interface TopBarProps {
  onOpenGuide?: () => void
  guideOpen?: boolean
}

interface SshIndicatorState {
  connected: boolean
  host: string
  status: string
}

function asRecord(val: unknown): Record<string, unknown> | null {
  return val && typeof val === 'object' ? (val as Record<string, unknown>) : null
}

function extractSshState(
  simFrame: unknown,
  rlStatus: Record<string, unknown> | null,
  sshPoll: Record<string, unknown> | null,
  storeSsh: unknown,
): SshIndicatorState {
  const frameRec = asRecord(simFrame)
  const telemetryRec = asRecord(frameRec?.telemetry)
  const frameSsh = asRecord(frameRec?.ssh) ?? asRecord(telemetryRec?.ssh)
  const storeRec = asRecord(storeSsh)

  const connected = Boolean(
    storeRec?.connected === true ||
      storeRec?.active === true ||
      storeRec?.remote_mode === true ||
      frameRec?.execution_mode === 'remote_ssh' ||
      frameRec?.remote_ssh === true ||
      frameRec?.ssh_active === true ||
      frameSsh?.connected === true ||
      telemetryRec?.execution_mode === 'remote_ssh' ||
      rlStatus?.execution_mode === 'remote_ssh' ||
      rlStatus?.remote_ssh === true ||
      rlStatus?.ssh_active === true ||
      rlStatus?.ssh_connected === true ||
      sshPoll?.connected === true ||
      sshPoll?.active === true ||
      sshPoll?.remote_mode === true ||
      sshPoll?.status === 'running',
  )

  const host =
    (typeof storeRec?.host === 'string' && storeRec.host) ||
    (typeof frameSsh?.host === 'string' && frameSsh.host) ||
    (typeof sshPoll?.host === 'string' && sshPoll.host) ||
    (typeof rlStatus?.ssh_host === 'string' && rlStatus.ssh_host) ||
    ''

  const status =
    (typeof sshPoll?.status === 'string' && sshPoll.status) ||
    (typeof storeRec?.status === 'string' && storeRec.status) ||
    (typeof frameSsh?.status === 'string' && frameSsh.status) ||
    (connected ? 'connected' : 'idle')

  return { connected, host, status }
}

export function TopBar({ onOpenGuide, guideOpen = false }: TopBarProps = {}) {
  const activeStage = useDroneLabStore((s) => s.activeStage)
  const setActiveStage = useDroneLabStore((s) => s.setActiveStage)
  const simFrame = useDroneLabStore((s) => s.simFrame)
  const storeSshStatus = useDroneLabStore((s) => s.sshRemoteStatus)
  const stopTrainingAndReset = useDroneLabStore((s) => s.stopTrainingAndReset)
  const wsConnected = useDroneLabStore((s) => s.wsConnected)
  const manualControlState = useDroneLabStore((s) => s.manualControlState)
  const setManualControlState = useDroneLabStore((s) => s.setManualControlState)
  const sendWsMessage = useDroneLabStore((s) => s.sendWsMessage)
  const triggerIncidentLive = useDroneLabStore((s) => s.triggerIncidentLive)
  const resetEpisodeLive = useDroneLabStore((s) => s.resetEpisodeLive)
  const startNewSimulation = useDroneLabStore((s) => s.startNewSimulation)
  const rlConfig = useDroneLabStore((s) => s.rlConfig)
  const robot = useDroneLabStore((s) => s.robot)
  const env = useDroneLabStore((s) => s.env)
  const realWorldScene = useDroneLabStore((s) => s.realWorldScene)
  const realWorldBuildJob = useDroneLabStore((s) => s.realWorldBuildJob)
  const hardwareValidation = useDroneLabStore((s) => s.hardwareValidation)
  const rankedModels = useDroneLabStore((s) => s.rankedModels)
  const computeTarget = useDroneLabStore((s) => s.computeTarget)
  const sshConfig = useDroneLabStore((s) => s.sshConfig)
  const leftPanelOpen = useDroneLabStore((s) => s.leftPanelOpen)
  const rightPanelOpen = useDroneLabStore((s) => s.rightPanelOpen)
  const setLeftPanelOpen = useDroneLabStore((s) => s.setLeftPanelOpen)
  const setRightPanelOpen = useDroneLabStore((s) => s.setRightPanelOpen)

  const theme = useTheme()
  const [rlBusy, setRlBusy] = useState(false)
  const [newSimOpen, setNewSimOpen] = useState(false)
  const [newSimBusy, setNewSimBusy] = useState(false)
  const [archiveCurrent, setArchiveCurrent] = useState(true)
  const [clearDataOnNew, setClearDataOnNew] = useState(true)
  const [resetPoseOnNew, setResetPoseOnNew] = useState(true)
  const [inlineError, setInlineError] = useState<string | null>(null)
  const [backendMode, setBackendMode] = useState<string | null>(null)
  const [rlStatusSnapshot, setRlStatusSnapshot] = useState<Record<string, unknown> | null>(null)
  const [sshPollSnapshot, setSshPollSnapshot] = useState<Record<string, unknown> | null>(null)

  const mode = simFrame?.mode ?? backendMode ?? 'preview'
  const isTraining = mode === 'training' || backendMode === 'training'
  const isPaused = mode === 'paused' || backendMode === 'paused'
  const sshState = extractSshState(simFrame, rlStatusSnapshot, sshPollSnapshot, storeSshStatus)

  const selectedModelId =
    rlConfig.selected_model_id ||
    rlConfig.policy_type ||
    rankedModels[rankedModels.length - 1]?.model_id ||
    'edge_mlp'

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
        sshRemoteStatus: storeSshStatus,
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
      storeSshStatus,
    ],
  )
  const startBlocked = !isTraining && !isPaused && !readiness.ready
  const primaryTitle =
    isTraining || isPaused
      ? 'Stop training and reset simulation'
      : startBlocked
        ? `Not ready to train: ${readiness.blocking_issues.map((i) => i.message).join(' • ')}`
        : readiness.fit_level === 'barely_fit'
          ? 'Start Online RL (Barely Fit — tight onboard headroom)'
          : 'Start Online RL training'

  useEffect(() => {
    let alive = true
    const poll = async () => {
      try {
        const status = await api.getRLStatus()
        if (!alive) return
        setRlStatusSnapshot(status)
        if (typeof status.mode === 'string') setBackendMode(status.mode)
      } catch {
        // Keep the last known transport state if the status probe fails.
      }
    }
    void poll()
    const timer = window.setInterval(() => {
      void poll()
    }, 1000)
    return () => {
      alive = false
      window.clearInterval(timer)
    }
  }, [])

  useEffect(() => {
    let alive = true
    const pollSsh = async () => {
      try {
        const res = await api.sshStatus()
        if (!alive) return
        setSshPollSnapshot(res)
      } catch {
        // Silent when backend or SSH probe is unavailable.
      }
    }
    void pollSsh()
    const timer = window.setInterval(() => {
      void pollSsh()
    }, 4500)
    return () => {
      alive = false
      window.clearInterval(timer)
    }
  }, [])

  useEffect(() => {
    if (!inlineError) return
    const timer = window.setTimeout(() => setInlineError(null), 5000)
    return () => window.clearTimeout(timer)
  }, [inlineError])

  const handleTogglePreview = async () => {
    setInlineError(null)
    try {
      if (isTraining) {
        await api.pauseRL()
      } else if (isPaused) {
        await api.resumeRL()
      } else {
        await api.previewSim()
      }
    } catch (err) {
      setInlineError(err instanceof Error ? err.message : String(err))
    }
  }

  const handleToggleManual = () => {
    const nextSticky = !manualControlState.sticky
    setManualControlState({
      sticky: nextSticky,
      active: nextSticky,
      hoverHold: nextSticky ? manualControlState.hoverHold : false,
    })
    sendWsMessage({
      type: 'manual_control',
      active: nextSticky,
      sticky: nextSticky,
      throttle: 0,
      pitch: 0,
      roll: 0,
      yaw: 0,
      hover_hold: false,
    })
  }

  const handlePrimaryAction = async () => {
    if (rlBusy) return
    setRlBusy(true)
    setInlineError(null)
    try {
      if (isTraining || isPaused) {
        const stopped = await stopTrainingAndReset()
        if (typeof stopped.mode === 'string') setBackendMode(stopped.mode)
        else setBackendMode('stopped')
      } else {
        if (!readiness.ready) {
          setInlineError(readiness.blocking_issues[0]?.message ?? 'Complete setup before training')
          return
        }
        const started = await api.startRL(rlConfig)
        if (typeof started.mode === 'string') setBackendMode(started.mode)
        if (activeStage !== 'train') setActiveStage('train')
      }
    } catch (err) {
      setInlineError(err instanceof Error ? err.message : String(err))
    } finally {
      setRlBusy(false)
    }
  }

  const handleConfirmNewSim = async () => {
    setNewSimBusy(true)
    setInlineError(null)
    try {
      await startNewSimulation({
        archive_current: archiveCurrent,
        clear_dataset: clearDataOnNew,
        reset_robot_pose: resetPoseOnNew,
      })
      setBackendMode('preview')
      setNewSimOpen(false)
    } catch (err) {
      setInlineError(err instanceof Error ? err.message : String(err))
    } finally {
      setNewSimBusy(false)
    }
  }

  return (
    <header className="app-titlebar relative flex h-13 min-w-0 shrink-0 items-center justify-between gap-2 border-b border-white/[0.08] bg-black px-3">
      {/* Leading: Brand + Left panel toggle */}
      <div className="flex min-w-0 shrink-0 items-center gap-2">
        <GlassButton
          size="md"
          material="tinted"
          aria-label="Toggle left inspector panel"
          onClick={() => setLeftPanelOpen(!leftPanelOpen)}
          className={`w-8 !px-0 ${leftPanelOpen ? 'bg-white/[0.12] text-ink' : 'bg-white/[0.04] text-muted'}`}
        >
          <HugeiconsIcon icon={SidebarLeft01Icon} />
        </GlassButton>

        <div className="flex items-center gap-2 pl-0.5 pr-1">
          <div className="relative flex size-7 items-center justify-center rounded-lg bg-[#000] text-[#fff]">
            <DroneLabMark className="size-[22px]" />
          </div>
          <div className="hidden leading-tight sm:block">
            <div className="flex items-center gap-1.5">
              <span className="font-serif-display text-[15px] tracking-tight text-ink">DroneLab</span>
              <span
                title={wsConnected ? 'Live WebSocket connected' : 'WebSocket reconnecting'}
                className={`size-1.5 rounded-full ${wsConnected ? 'bg-[#30D158]' : 'bg-[#FF9F0A]'}`}
              />
            </div>
            <div className="font-mono text-[9.5px] tracking-wider text-faint uppercase">
              Studio · {mode}
            </div>
          </div>
        </div>

        {sshState.connected && (
          <button
            type="button"
            onClick={() => {
              setActiveStage('train')
              setLeftPanelOpen(true)
            }}
            title={`Remote SSH active${sshState.host ? ` (${sshState.host})` : ''} — 100% simulation & training runs remotely (0% local compute). Click to open Remote SSH controls.`}
            aria-label="Remote SSH active — 0% local compute"
            className="inline-flex h-7 shrink-0 cursor-pointer items-center gap-1.5 rounded-full border border-emerald-400/35 bg-emerald-500/12 px-2.5 text-[10.5px] font-semibold tracking-wide text-emerald-300 transition-colors duration-150 hover:border-emerald-400/55 hover:bg-emerald-500/20"
          >
            <span className="size-1.5 animate-pulse rounded-full bg-emerald-400" />
            <HugeiconsIcon icon={ServerStack01Icon} className="size-3.5" />
            <span className="hidden md:inline">Remote SSH</span>
            <span className="hidden font-mono text-[9.5px] text-emerald-200/80 2xl:inline">
              · 0% local
            </span>
          </button>
        )}
      </div>

      {/* Center: Stage Switcher Tabs */}
      <GlassTabs<StageId>
        aria-label="Workspace stage"
        size="md"
        value={activeStage}
        onValueChange={setActiveStage}
        options={STAGE_OPTIONS}
        highlightClassName="bg-white/[0.14] border border-white/[0.12]"
        className="shrink-0 border border-white/[0.08] bg-white/[0.03]"
      />

      {/* Trailing: Optional inline error + Transport Group + Primary Action + Right Panel Toggle */}
      <div className="flex min-w-0 shrink-0 items-center gap-2">
        {inlineError && (
          <span
            role="status"
            title={inlineError}
            className="hidden max-w-[180px] truncate rounded-md border border-[#FF453A]/30 bg-[#FF453A]/10 px-2 py-1 text-[11px] font-medium text-rose-300 xl:inline-block"
          >
            {inlineError}
          </span>
        )}

        <GlassButtonGroup
          aria-label="Simulation transport"
          size="md"
          material="tinted"
          className="bg-white/[0.04] text-ink"
        >
          <GlassButtonGroupItem
            aria-label="Reset episode"
            title="Reset Episode (R)"
            onClick={() => {
              setInlineError(null)
              resetEpisodeLive()
            }}
          >
            <HugeiconsIcon icon={RotateLeft01Icon} />
          </GlassButtonGroupItem>

          <GlassButtonGroupItem
            aria-label={isTraining ? 'Pause training' : isPaused ? 'Resume training' : 'Physics preview'}
            title={isTraining ? 'Pause Training' : isPaused ? 'Resume Training' : 'Start Preview'}
            onClick={handleTogglePreview}
          >
            <HugeiconsIcon icon={isTraining ? PauseIcon : PlayIcon} />
          </GlassButtonGroupItem>

          <GlassButtonGroupSeparator />

          <GlassButtonGroupItem
            aria-label="Trigger dynamic incident"
            title="Trigger Incident (B)"
            onClick={async () => {
              setInlineError(null)
              try {
                await triggerIncidentLive()
              } catch (err) {
                setInlineError(err instanceof Error ? err.message : String(err))
              }
            }}
          >
            <HugeiconsIcon icon={Alert02Icon} />
          </GlassButtonGroupItem>

          <GlassButtonGroupItem
            aria-label="Toggle manual keyboard override"
            title="Manual Override (M)"
            aria-pressed={manualControlState.sticky}
            onClick={handleToggleManual}
            className={manualControlState.sticky ? 'bg-amber-500/15 text-amber-300' : ''}
          >
            <HugeiconsIcon icon={GameController01Icon} />
          </GlassButtonGroupItem>
        </GlassButtonGroup>

        <div className="relative">
          <GlassButton
            size="md"
            material="tinted"
            aria-label="New Simulation"
            aria-expanded={newSimOpen}
            title="Archive current run & start fresh simulation"
            onClick={() => setNewSimOpen((v) => !v)}
            icon={<HugeiconsIcon icon={Add01Icon} />}
            iconPosition="start"
            className="bg-white/[0.05] text-ink"
          >
            <span className="hidden lg:inline">New Sim</span>
          </GlassButton>

          {newSimOpen && (
            <div
              className="absolute top-10 right-0 z-50 flex w-64 flex-col gap-2.5 rounded-2xl border p-3 shadow-2xl"
              style={{
                borderColor: 'var(--border-subtle)',
                background: 'color-mix(in srgb, var(--color-raised) 94%, transparent)',
                backdropFilter: 'blur(24px) saturate(160%)',
              }}
            >
              <div className="text-[12.5px] font-semibold tracking-tight text-ink">
                Start New Simulation
              </div>
              <label className="flex cursor-pointer items-center gap-2 text-[11px] text-muted">
                <input
                  type="checkbox"
                  checked={archiveCurrent}
                  onChange={(e) => setArchiveCurrent(e.target.checked)}
                  className="accent-[var(--color-accent)]"
                />
                Archive current run (5-slot history)
              </label>
              <label className="flex cursor-pointer items-center gap-2 text-[11px] text-muted">
                <input
                  type="checkbox"
                  checked={clearDataOnNew}
                  onChange={(e) => setClearDataOnNew(e.target.checked)}
                  className="accent-[var(--color-accent)]"
                />
                Clear active dataset buffer
              </label>
              <label className="flex cursor-pointer items-center gap-2 text-[11px] text-muted">
                <input
                  type="checkbox"
                  checked={resetPoseOnNew}
                  onChange={(e) => setResetPoseOnNew(e.target.checked)}
                  className="accent-[var(--color-accent)]"
                />
                Reset robot pose to spawn
              </label>
              <div className="flex gap-2 pt-0.5">
                <GlassButton
                  size="sm"
                  material="tinted"
                  onClick={() => setNewSimOpen(false)}
                  className="flex-1 bg-white/[0.06] text-muted"
                >
                  Cancel
                </GlassButton>
                <GlassButton
                  size="sm"
                  material="tinted"
                  disabled={newSimBusy}
                  onClick={() => void handleConfirmNewSim()}
                  className="flex-1 bg-ink text-black"
                >
                  {newSimBusy ? 'Resetting…' : 'Start Fresh'}
                </GlassButton>
              </div>
            </div>
          )}
        </div>

        <GlassButton
          size="md"
          material="tinted"
          disabled={rlBusy || startBlocked}
          title={primaryTitle}
          aria-label={isTraining || isPaused ? 'Stop Training' : 'Start Online RL'}
          onClick={handlePrimaryAction}
          icon={
            rlBusy ? (
              <span
                aria-hidden
                className="inline-block size-3.5 animate-spin rounded-full border-2 border-white/30 border-t-white"
              />
            ) : (
              <HugeiconsIcon icon={isTraining || isPaused ? StopIcon : PlayIcon} />
            )
          }
          iconPosition="start"
          className={
            isTraining || isPaused
              ? 'border-[#FF453A]/40 bg-[#FF453A] text-[#fff]'
              : startBlocked
                ? 'border-rose-500/35 bg-rose-500/15 text-rose-200'
                : 'border-ink bg-ink text-black'
          }
        >
          {rlBusy
            ? isTraining || isPaused
              ? 'Stopping…'
              : 'Starting…'
            : isTraining || isPaused
              ? 'Stop Training'
              : 'Start Online RL'}
        </GlassButton>

        {onOpenGuide && (
          <GlassButton
            size="md"
            material="tinted"
            aria-label="Open User Guide"
            aria-expanded={guideOpen}
            title="User Guide (?)"
            onClick={onOpenGuide}
            icon={<HugeiconsIcon icon={BookOpen01Icon} />}
            iconPosition="start"
            className={`px-2.5 xl:px-3 ${
              guideOpen
                ? 'border-white/20 bg-white/[0.14] text-ink'
                : 'bg-white/[0.05] text-ink/90 hover:bg-white/[0.1]'
            }`}
          >
            <span className="hidden xl:inline">Guide</span>
          </GlassButton>
        )}

        <GlassButton
          size="md"
          material="tinted"
          aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
          onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
          className="w-8 !px-0 bg-white/[0.04] text-muted"
        >
          <HugeiconsIcon icon={theme === 'dark' ? Sun03Icon : Moon02Icon} />
        </GlassButton>

        <GlassButton
          size="md"
          material="tinted"
          aria-label="Toggle Lucia panel"
          onClick={() => setRightPanelOpen(!rightPanelOpen)}
          className={`w-8 !px-0 ${rightPanelOpen ? 'bg-white/[0.12] text-ink' : 'bg-white/[0.04] text-muted'}`}
        >
          <HugeiconsIcon icon={SidebarRight01Icon} />
        </GlassButton>
      </div>
    </header>
  )
}
