import { useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  Alert02Icon,
  CpuIcon,
  Database01Icon,
  DroneIcon,
  GameController01Icon,
  Globe02Icon,
  PauseIcon,
  PlayIcon,
  RotateLeft01Icon,
  SidebarLeft01Icon,
  SidebarRight01Icon,
  StopIcon,
} from '@hugeicons/core-free-icons'
import {
  GlassActionButton,
  GlassButton,
  GlassButtonGroup,
  GlassButtonGroupItem,
  GlassButtonGroupSeparator,
  GlassTabs,
} from '@/components/liquid-glass'
import { toast } from '@/components/liquid-glass/glass-toast'
import { api } from '@/lib/api'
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

  const [localActionKey, setLocalActionKey] = useState(0)
  const mode = simFrame?.mode ?? 'preview'
  const isTraining = mode === 'training'
  const isPaused = mode === 'paused'

  const handleTogglePreview = async () => {
    try {
      if (isTraining) {
        await api.pauseRL()
        toast('Training paused')
      } else if (isPaused) {
        await api.resumeRL()
        toast('Training resumed')
      } else {
        await api.previewSim()
        toast('Physics preview active')
      }
    } catch (err) {
      toast.error('Transport error', {
        description: err instanceof Error ? err.message : String(err),
      })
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
    toast(nextSticky ? 'Manual override locked ON (WASD/Space)' : 'Returned control to AI policy')
  }

  const handlePrimaryAction = async () => {
    if (isTraining || isPaused) {
      await api.stopRL()
      toast('Online RL stopped — checkpoint & dataset flushed')
    } else {
      await api.startRL(rlConfig)
      if (activeStage !== 'train') setActiveStage('train')
      toast.success('Online RL started', {
        description: `${rlConfig.algorithm.toUpperCase()} · ${rlConfig.policy_type} running live`,
      })
    }
    setLocalActionKey((k) => k + 1)
  }

  return (
    <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-white/10 bg-[#050608] px-3">
      {/* Leading: Brand + Left panel toggle */}
      <div className="flex items-center gap-2">
        <GlassButton
          size="md"
          material="tinted"
          aria-label="Toggle left inspector panel"
          onClick={() => setLeftPanelOpen(!leftPanelOpen)}
          className={`w-10 !px-0 ${leftPanelOpen ? 'bg-[#1f2633] text-white' : 'bg-[#12161f] text-neutral-400'}`}
        >
          <HugeiconsIcon icon={SidebarLeft01Icon} />
        </GlassButton>

        <div className="flex items-center gap-2.5 pl-1 pr-2">
          <div className="relative flex size-8 items-center justify-center rounded-xl bg-gradient-to-br from-[#3291ff] to-cyan-400 text-white shadow-[0_0_20px_rgba(50,145,255,0.35)]">
            <HugeiconsIcon icon={DroneIcon} className="size-4" />
          </div>
          <div className="leading-tight">
            <div className="flex items-center gap-1.5">
              <span className="text-[14px] font-semibold tracking-tight text-white">DroneLab</span>
              <span
                title={wsConnected ? 'Live WebSocket connected' : 'WebSocket reconnecting'}
                className={`size-1.5 rounded-full ${
                  wsConnected ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]' : 'bg-amber-400'
                }`}
              />
            </div>
            <div className="text-[10px] font-medium tracking-wider text-neutral-500 uppercase">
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
        highlightClassName="bg-[#3291ff]"
        className="border border-white/10 bg-white/[0.06]"
      />

      {/* Trailing: Transport Group + Single Action Button + Right Panel Toggle */}
      <div className="flex items-center gap-2">
        <GlassButtonGroup
          aria-label="Simulation transport"
          size="md"
          material="tinted"
          className="bg-[#1b2230] text-white"
        >
          <GlassButtonGroupItem
            aria-label="Reset episode"
            title="Reset Episode (R)"
            onClick={() => {
              resetEpisodeLive()
              toast('Episode reset')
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
              await triggerIncidentLive()
              toast('Dynamic incident triggered')
            }}
          >
            <HugeiconsIcon icon={Alert02Icon} />
          </GlassButtonGroupItem>

          <GlassButtonGroupItem
            aria-label="Toggle manual keyboard override"
            title="Manual Override (M)"
            aria-pressed={manualControlState.sticky}
            onClick={handleToggleManual}
            className={manualControlState.sticky ? 'text-amber-300' : ''}
          >
            <HugeiconsIcon icon={GameController01Icon} />
          </GlassButtonGroupItem>
        </GlassButtonGroup>

        <GlassActionButton
          size="md"
          material="tinted"
          aria-label={isTraining || isPaused ? 'Stop Training' : 'Start Online RL'}
          resetAfter={900}
          resetKey={`${isTraining ? 'train' : isPaused ? 'paused' : 'idle'}-${localActionKey}`}
          pendingLabel={isTraining || isPaused ? 'Stopping' : 'Starting'}
          successLabel={isTraining || isPaused ? 'Stopped' : 'Live'}
          errorLabel="Retry"
          icon={<HugeiconsIcon icon={isTraining || isPaused ? StopIcon : PlayIcon} />}
          onAction={handlePrimaryAction}
          onActionError={(err) =>
            toast.error('RL action failed', {
              description: err instanceof Error ? err.message : String(err),
            })
          }
          className={
            isTraining || isPaused
              ? 'bg-[#e11d48] text-white'
              : 'bg-[#3291ff] text-white'
          }
        >
          {isTraining || isPaused ? 'Stop Training' : 'Start Online RL'}
        </GlassActionButton>

        <GlassButton
          size="md"
          material="tinted"
          aria-label="Toggle AI assistant panel"
          onClick={() => setRightPanelOpen(!rightPanelOpen)}
          className={`w-10 !px-0 ${rightPanelOpen ? 'bg-[#1f2633] text-white' : 'bg-[#12161f] text-neutral-400'}`}
        >
          <HugeiconsIcon icon={SidebarRight01Icon} />
        </GlassButton>
      </div>
    </header>
  )
}
