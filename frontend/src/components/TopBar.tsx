import { useEffect, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  Alert02Icon,
  CpuIcon,
  Database01Icon,
  DroneIcon,
  GameController01Icon,
  Globe02Icon,
  Moon02Icon,
  PauseIcon,
  PlayIcon,
  RotateLeft01Icon,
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

export function TopBar() {
  const activeStage = useDroneLabStore((s) => s.activeStage)
  const setActiveStage = useDroneLabStore((s) => s.setActiveStage)
  const simFrame = useDroneLabStore((s) => s.simFrame)
  const wsConnected = useDroneLabStore((s) => s.wsConnected)
  const manualControlState = useDroneLabStore((s) => s.manualControlState)
  const setManualControlState = useDroneLabStore((s) => s.setManualControlState)
  const sendWsMessage = useDroneLabStore((s) => s.sendWsMessage)
  const triggerIncidentLive = useDroneLabStore((s) => s.triggerIncidentLive)
  const resetEpisodeLive = useDroneLabStore((s) => s.resetEpisodeLive)
  const rlConfig = useDroneLabStore((s) => s.rlConfig)
  const leftPanelOpen = useDroneLabStore((s) => s.leftPanelOpen)
  const rightPanelOpen = useDroneLabStore((s) => s.rightPanelOpen)
  const setLeftPanelOpen = useDroneLabStore((s) => s.setLeftPanelOpen)
  const setRightPanelOpen = useDroneLabStore((s) => s.setRightPanelOpen)

  const theme = useTheme()
  const [rlBusy, setRlBusy] = useState(false)
  const [inlineError, setInlineError] = useState<string | null>(null)
  const [backendMode, setBackendMode] = useState<string | null>(null)

  const mode = simFrame?.mode ?? backendMode ?? 'preview'
  const isTraining = mode === 'training' || backendMode === 'training'
  const isPaused = mode === 'paused' || backendMode === 'paused'

  useEffect(() => {
    let alive = true
    const poll = async () => {
      try {
        const status = await api.getRLStatus()
        if (!alive) return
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
        const stopped = await api.stopRL()
        if (typeof stopped.mode === 'string') setBackendMode(stopped.mode)
        else setBackendMode('stopped')
      } else {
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

  return (
    <header className="app-titlebar flex h-13 min-w-0 shrink-0 items-center justify-between gap-2 overflow-hidden border-b border-white/[0.08] bg-black px-3">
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

        <GlassButton
          size="md"
          material="tinted"
          disabled={rlBusy}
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
