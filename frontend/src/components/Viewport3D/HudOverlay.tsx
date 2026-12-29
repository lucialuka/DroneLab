import { useEffect, useMemo, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  BatteryFullIcon,
  BatteryLowIcon,
  BatteryMediumIcon,
  CpuIcon,
  ServerStack01Icon,
  ThermometerIcon,
  ThermometerWarmIcon,
} from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { api } from '@/lib/api'
import { realworldApi } from '@/lib/realworldApi'
import { enuToGeodetic, geodeticToEnu } from '@/realworld/geo'
import { computePathDistanceM } from '@/realworld/routing'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type { CameraMode, DebugGizmos, EnvironmentSpec, RobotSpec, ShaderMode, SimFrame } from '@/types/dronelab'
import type { RealWorldQuality } from '@/types/realworld'

const CAMERA_MODES: { id: CameraMode; label: string }[] = [
  { id: 'orbit', label: 'Orbit' },
  { id: 'chase', label: 'Chase' },
  { id: 'fpv', label: 'FPV' },
  { id: 'topdown', label: 'Top' },
  { id: 'freefly', label: 'Free-Fly' },
  { id: 'seafloor', label: 'Seafloor' },
]

const SHADER_MODES: { id: ShaderMode; label: string }[] = [
  { id: 'pbr', label: 'PBR' },
  { id: 'wireframe', label: 'Wire' },
  { id: 'contour', label: 'Contour' },
  { id: 'thermal', label: 'Thermal' },
]

const QUALITY_OPTIONS: { id: RealWorldQuality; label: string }[] = [
  { id: 'low', label: 'Low' },
  { id: 'medium', label: 'Med' },
  { id: 'high', label: 'High' },
  { id: 'ultra', label: 'Ultra' },
]

const GIZMO_ITEMS: { key: keyof DebugGizmos; label: string }[] = [
  { key: 'com', label: 'CoM' },
  { key: 'inertia', label: 'Inertia' },
  { key: 'thrust', label: 'Thrust' },
  { key: 'velocity', label: 'Vel' },
  { key: 'lidar', label: 'LiDAR' },
  { key: 'trail', label: 'Trail' },
  { key: 'caliper', label: 'Caliper' },
]

function StatusPill({
  label,
  className = '',
}: {
  label: string
  className?: string
}) {
  return (
    <span
      className={`inline-flex shrink-0 items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[10px] font-semibold tracking-wider whitespace-nowrap uppercase backdrop-blur-md ${className}`}
    >
      {label}
    </span>
  )
}

function formatHour(h: number): string {
  const wrapped = ((h % 24) + 24) % 24
  const hh = Math.floor(wrapped)
  const mm = Math.round((wrapped - hh) * 60) % 60
  return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`
}

type FailsafeLevel = 'nominal' | 'low' | 'rtl' | 'critical'

interface BatteryHudMetrics {
  socPct: number
  voltageV: number
  currentA: number
  powerW: number
  failsafe: FailsafeLevel
  failsafeLabel: string
}

interface ThermalHudMetrics {
  motorC: number
  batteryC: number
  computeC: number
  throttled: boolean
  throttlePct: number
  isLive: boolean
}

interface ComputeHudMetrics {
  chipLabel: string
  effectiveTops: number
  ratedTops: number
  latencyMs: number
  remoteSsh: boolean
  remoteHost: string
}

function asRec(val: unknown): Record<string, unknown> | null {
  return val && typeof val === 'object' ? (val as Record<string, unknown>) : null
}

function firstFiniteNum(...candidates: unknown[]): number | null {
  for (const c of candidates) {
    if (typeof c === 'number' && Number.isFinite(c)) return c
  }
  return null
}

function firstStr(...candidates: unknown[]): string | null {
  for (const c of candidates) {
    if (typeof c === 'string' && c.trim().length > 0) return c.trim()
  }
  return null
}

function normalizeFailsafe(raw: string | null, socPct: number): { level: FailsafeLevel; label: string } {
  const lower = (raw ?? '').toLowerCase()
  if (lower) {
    if (
      lower.includes('crit') ||
      lower.includes('cutoff') ||
      lower.includes('brownout') ||
      lower.includes('forced') ||
      lower.includes('emergency') ||
      lower.includes('overtemp')
    ) {
      return { level: 'critical', label: lower.includes('cutoff') ? 'CUTOFF' : 'CRITICAL' }
    }
    if (lower.includes('rtl') || lower.includes('return')) {
      return { level: 'rtl', label: 'RTL' }
    }
    if (lower.includes('low') || lower.includes('warn')) {
      return { level: 'low', label: 'LOW' }
    }
    if (lower.includes('nom') || lower === 'ok' || lower === 'normal') {
      return { level: 'nominal', label: 'NOMINAL' }
    }
  }
  if (socPct <= 10) return { level: 'critical', label: 'CRITICAL' }
  if (socPct <= 20) return { level: 'rtl', label: 'RTL' }
  if (socPct <= 30) return { level: 'low', label: 'LOW' }
  return { level: 'nominal', label: 'NOMINAL' }
}

function extractHudTelemetry(
  simFrame: SimFrame | null,
  robot: RobotSpec,
  env: EnvironmentSpec,
  sshPoll: Record<string, unknown> | null,
  storeSsh: unknown,
): {
  battery: BatteryHudMetrics
  thermal: ThermalHudMetrics
  compute: ComputeHudMetrics
} {
  const frameRec = asRec(simFrame)
  const stateRec = asRec(simFrame?.state)
  const telemetryRec = asRec(frameRec?.telemetry)

  const battRec =
    asRec(telemetryRec?.battery) ??
    asRec(stateRec?.battery) ??
    asRec(stateRec?.battery_telemetry) ??
    asRec(frameRec?.battery)

  const thermRec =
    asRec(telemetryRec?.thermal) ??
    asRec(stateRec?.thermal) ??
    asRec(stateRec?.thermal_telemetry) ??
    asRec(frameRec?.thermal)

  const compRec =
    asRec(telemetryRec?.compute_budget) ??
    asRec(telemetryRec?.compute) ??
    asRec(frameRec?.compute_budget) ??
    asRec(stateRec?.compute_budget) ??
    asRec(stateRec?.compute)

  // --- Battery BMS ---
  const rawSocPct = firstFiniteNum(battRec?.soc_pct, stateRec?.battery_soc_pct)
  const rawSocFrac = firstFiniteNum(battRec?.soc, stateRec?.battery_soc)
  const socPct = Math.max(
    0,
    Math.min(
      100,
      rawSocPct !== null
        ? rawSocPct
        : rawSocFrac !== null
          ? rawSocFrac <= 1.01
            ? rawSocFrac * 100
            : rawSocFrac
          : 100,
    ),
  )

  const defaultVoltage = robot.battery?.nominal_voltage_v ?? 14.8
  const voltageV = Math.max(
    0,
    firstFiniteNum(
      battRec?.voltage_v,
      battRec?.terminal_voltage_v,
      battRec?.pack_voltage_v,
      stateRec?.battery_voltage_v,
      defaultVoltage,
    ) ?? defaultVoltage,
  )

  const idleBasePower =
    (robot.battery?.avionics_power_w ?? 8) + (robot.battery?.compute_power_w ?? 10)
  const rawPowerW = firstFiniteNum(
    battRec?.power_w,
    battRec?.total_power_w,
    stateRec?.power_w,
  )
  const rawCurrentA = firstFiniteNum(
    battRec?.current_a,
    battRec?.draw_current_a,
    battRec?.pack_current_a,
    stateRec?.battery_current_a,
    stateRec?.current_a,
  )

  const powerW = Math.max(
    0,
    rawPowerW !== null
      ? rawPowerW
      : rawCurrentA !== null
        ? rawCurrentA * voltageV
        : idleBasePower,
  )
  const currentA = Math.max(
    0,
    rawCurrentA !== null ? rawCurrentA : voltageV > 0.1 ? powerW / voltageV : 0,
  )

  const rawFailsafe = firstStr(
    battRec?.failsafe_state,
    battRec?.failsafe,
    battRec?.state,
    stateRec?.battery_failsafe,
    stateRec?.failsafe_state,
  )
  const fs = normalizeFailsafe(rawFailsafe, socPct)

  // --- Thermal 3-Node ---
  const ambientC = Number.isFinite(env.physics?.temperature_c) ? env.physics.temperature_c : 22
  const liveMotorC = firstFiniteNum(
    thermRec?.motor_temp_c,
    thermRec?.motors_temp_c,
    thermRec?.motor_winding_temp_c,
    thermRec?.motor_c,
    stateRec?.motor_temp_c,
  )
  const liveBattC = firstFiniteNum(
    thermRec?.battery_temp_c,
    thermRec?.pack_temp_c,
    thermRec?.battery_c,
    battRec?.temperature_c,
    battRec?.temp_c,
    stateRec?.battery_temp_c,
  )
  const liveComputeC = firstFiniteNum(
    thermRec?.compute_temp_c,
    thermRec?.soc_temp_c,
    thermRec?.npu_temp_c,
    thermRec?.gpu_temp_c,
    thermRec?.compute_tj_c,
    thermRec?.tj_c,
    thermRec?.compute_c,
    compRec?.junction_temp_c,
    stateRec?.compute_temp_c,
    stateRec?.soc_temp_c,
  )

  const isThermalLive = liveMotorC !== null || liveBattC !== null || liveComputeC !== null
  const motorC = liveMotorC ?? ambientC + Math.min(28, currentA * 0.35)
  const batteryC = liveBattC ?? ambientC + Math.min(16, currentA * 0.18)
  const computeC = liveComputeC ?? ambientC + (robot.battery?.compute_power_w ?? 10) * 1.15

  const throttleRatio = firstFiniteNum(
    thermRec?.throttle_ratio,
    thermRec?.throttle_factor,
    thermRec?.compute_throttle_factor,
    thermRec?.effective_tops_ratio,
    compRec?.thermal_throttle_factor,
    compRec?.throttle_factor,
  )
  const explicitThrottlePct = firstFiniteNum(
    thermRec?.throttle_pct,
    thermRec?.thermal_throttle_pct,
    compRec?.throttle_pct,
  )
  const explicitThrottled = Boolean(
    thermRec?.thermal_throttled === true ||
      thermRec?.throttled === true ||
      thermRec?.is_throttled === true ||
      thermRec?.compute_throttled === true ||
      thermRec?.motor_derated === true ||
      compRec?.thermal_throttled === true ||
      stateRec?.thermal_throttled === true,
  )
  const derivedThrottlePct =
    explicitThrottlePct !== null
      ? Math.max(0, Math.min(100, explicitThrottlePct))
      : throttleRatio !== null && throttleRatio < 0.995
        ? Math.round((1 - Math.max(0, throttleRatio)) * 100)
        : 0
  const throttled = explicitThrottled || derivedThrottlePct > 1 || (isThermalLive && computeC >= 85)

  // --- Onboard Compute Budget & Remote SSH ---
  const ratedTops = Math.max(0.01, robot.edge_target?.tops ?? 40)
  const effectiveFactor =
    throttleRatio !== null ? Math.max(0.05, Math.min(1, throttleRatio)) : throttled ? 0.72 : 1
  const effectiveTops =
    firstFiniteNum(
      compRec?.effective_tops,
      compRec?.available_tops,
      compRec?.tops,
      thermRec?.effective_tops,
    ) ?? ratedTops * effectiveFactor

  const baseLatencyMs =
    ratedTops >= 100 ? 1.5 : ratedTops >= 20 ? 3.2 : ratedTops >= 5 ? 8.0 : 14.0
  const rawSimLatency =
    typeof simFrame?.sim2real_latency_ms === 'number' && simFrame.sim2real_latency_ms > 0
      ? simFrame.sim2real_latency_ms
      : null
  const latencyMs =
    firstFiniteNum(
      compRec?.effective_latency_ms,
      compRec?.inference_latency_ms,
      compRec?.latency_ms,
      thermRec?.inference_latency_ms,
      rawSimLatency,
    ) ?? baseLatencyMs / Math.max(0.2, effectiveFactor)

  const rawChip =
    firstStr(compRec?.device_name, compRec?.chip_name, robot.edge_target?.device_name) ??
    'Onboard NPU'
  const chipLabel = rawChip.replace(/^NVIDIA\s+/i, '').replace(/\s+Flight$/i, '')

  const storeSshRec = asRec(storeSsh)
  const frameSshRec = asRec(frameRec?.ssh) ?? asRec(telemetryRec?.ssh)
  const remoteSsh = Boolean(
    storeSshRec?.connected === true ||
      storeSshRec?.active === true ||
      storeSshRec?.remote_mode === true ||
      frameRec?.execution_mode === 'remote_ssh' ||
      frameRec?.remote_ssh === true ||
      frameRec?.ssh_active === true ||
      frameSshRec?.connected === true ||
      telemetryRec?.execution_mode === 'remote_ssh' ||
      sshPoll?.connected === true ||
      sshPoll?.active === true ||
      sshPoll?.remote_mode === true ||
      sshPoll?.status === 'running',
  )
  const remoteHost =
    firstStr(storeSshRec?.host, frameSshRec?.host, sshPoll?.host) ?? ''

  return {
    battery: {
      socPct,
      voltageV,
      currentA,
      powerW,
      failsafe: fs.level,
      failsafeLabel: fs.label,
    },
    thermal: {
      motorC,
      batteryC,
      computeC,
      throttled,
      throttlePct: derivedThrottlePct,
      isLive: isThermalLive,
    },
    compute: {
      chipLabel,
      effectiveTops,
      ratedTops,
      latencyMs,
      remoteSsh,
      remoteHost,
    },
  }
}

function tempToneClass(tempC: number, warnAt: number, critAt: number): string {
  if (tempC >= critAt) return 'text-rose-300'
  if (tempC >= warnAt) return 'text-amber-300'
  return 'text-white/90'
}

export function HudOverlay({
  onResetCamera,
  studioOpen = true,
  onOpenStudio,
}: {
  onResetCamera: () => void
  studioOpen?: boolean
  onOpenStudio?: () => void
}) {
  const activeStage = useDroneLabStore((s) => s.activeStage)
  const setActiveStage = useDroneLabStore((s) => s.setActiveStage)
  const cameraMode = useDroneLabStore((s) => s.cameraMode)
  const setCameraMode = useDroneLabStore((s) => s.setCameraMode)
  const shaderMode = useDroneLabStore((s) => s.shaderMode)
  const setShaderMode = useDroneLabStore((s) => s.setShaderMode)
  const showFpvPip = useDroneLabStore((s) => s.showFpvPip)
  const setShowFpvPip = useDroneLabStore((s) => s.setShowFpvPip)
  const debugGizmos = useDroneLabStore((s) => s.debugGizmos)
  const toggleGizmo = useDroneLabStore((s) => s.toggleGizmo)
  const robot = useDroneLabStore((s) => s.robot)
  const env = useDroneLabStore((s) => s.env)
  const simFrame = useDroneLabStore((s) => s.simFrame)
  const storeSshStatus = useDroneLabStore(
    (s) => (s as unknown as Record<string, unknown>).sshStatus,
  )
  const manual = useDroneLabStore((s) => s.manualControlState)
  const aiProgress = useDroneLabStore((s) => s.aiProgress)
  const evalPolicy = useDroneLabStore((s) => s.evalPolicy)

  // Real-World state
  const realWorldScene = useDroneLabStore((s) => s.realWorldScene)
  const realWorldRenderMode = useDroneLabStore((s) => s.realWorldRenderMode)
  const realWorldQuality = useDroneLabStore((s) => s.realWorldQuality)
  const setRealWorldQuality = useDroneLabStore((s) => s.setRealWorldQuality)
  const timeOfDayHours = useDroneLabStore((s) => s.timeOfDayHours)
  const setTimeOfDayHours = useDroneLabStore((s) => s.setTimeOfDayHours)
  const showCollisionOverlay = useDroneLabStore((s) => s.showCollisionOverlay)
  const toggleCollisionOverlay = useDroneLabStore((s) => s.toggleCollisionOverlay)
  const showRoadLabels = useDroneLabStore((s) => s.showRoadLabels)
  const toggleRoadLabels = useDroneLabStore((s) => s.toggleRoadLabels)
  const navToolActive = useDroneLabStore((s) => s.navToolActive)
  const setNavToolActive = useDroneLabStore((s) => s.setNavToolActive)
  const navSnapToRoads = useDroneLabStore((s) => s.navSnapToRoads)
  const setNavSnapToRoads = useDroneLabStore((s) => s.setNavSnapToRoads)
  const navWaypointAglM = useDroneLabStore((s) => s.navWaypointAglM)
  const setNavWaypointAglM = useDroneLabStore((s) => s.setNavWaypointAglM)
  const googleAttributions = useDroneLabStore((s) => s.googleAttributions)
  const addWaypoint = useDroneLabStore((s) => s.addWaypoint)
  const removeWaypoint = useDroneLabStore((s) => s.removeWaypoint)
  const clearWaypoints = useDroneLabStore((s) => s.clearWaypoints)
  const planRoadRoute = useDroneLabStore((s) => s.planRoadRoute)

  const [navDrawerOpen, setNavDrawerOpen] = useState(false)
  const [navAddressQuery, setNavAddressQuery] = useState('')
  const [navSearching, setNavSearching] = useState(false)
  const [planningRoute, setPlanningRoute] = useState(false)
  const [navStatus, setNavStatus] = useState<{ kind: 'info' | 'error'; text: string } | null>(null)
  const [sshPollSnapshot, setSshPollSnapshot] = useState<Record<string, unknown> | null>(null)
  const [hudEvent, setHudEvent] = useState<{
    kind: 'episode_timeout' | 'waypoint_reached' | 'task_completed' | 'crash' | 'incident_impact'
    label: string
    seq: number
  } | null>(null)

  useEffect(() => {
    let alive = true
    const pollSsh = async () => {
      try {
        const res = await api.sshStatus()
        if (alive) setSshPollSnapshot(res)
      } catch {
        // Silent fallback when backend/SSH is offline
      }
    }
    void pollSsh()
    const timer = window.setInterval(() => {
      void pollSsh()
    }, 5000)
    return () => {
      alive = false
      window.clearInterval(timer)
    }
  }, [])

  const isRealWorld = Boolean(realWorldScene && activeStage !== 'device')

  const state = simFrame?.state
  const isOverride = manual.active || simFrame?.control_source === 'human_override'
  const speed = state
    ? Math.hypot(state.velocity[0] ?? 0, state.velocity[1] ?? 0, state.velocity[2] ?? 0)
    : 0
  const alt = state ? (state.position[2] ?? 0) : 0
  const twr = robot.derived_metrics?.hover_twr ?? 2.0
  const numInputs = robot.derived_metrics?.num_control_inputs ?? robot.actuators.length
  const hudTelemetry = useMemo(
    () => extractHudTelemetry(simFrame, robot, env, sshPollSnapshot, storeSshStatus),
    [simFrame, robot, env, sshPollSnapshot, storeSshStatus],
  )
  const { battery: bms, thermal, compute } = hudTelemetry
  const isAuv = robot.category === 'auv_underwater'
  const surface = robot.category === 'usv_surface'
  const marineWorld = Boolean(realWorldScene?.bathymetry?.has_marine) || (env.source_metadata?.domain === 'marine' || env.id === 'deep_sea_trench' || env.id === 'coastal_harbor')
  const sonar = surface ? state?.sensors?.radar_ranges_m : state?.sensors?.sonar_ranges_m
  const sonarRange = robot.sensors?.lidar_max_range_m ?? 20
  const nearestEcho = sonar?.length ? Math.min(...sonar) : sonarRange
  const minLidarM = isAuv || surface
    ? nearestEcho < sonarRange ? nearestEcho : undefined
    : state?.min_lidar_m ?? state?.sensors?.min_lidar_m
  const contactCount = state?.contact_count ?? 0
  const contactImpulse = state?.contact_impulse_n_s ?? 0
  const sensors = state?.sensors
  const gpsValid = sensors?.gps_valid ?? !(state?.gps_jammed ?? false)
  const hasImu = Boolean(sensors?.accel_mps2 || sensors?.gyro_rads)
  const hasBaro = typeof sensors?.baro_alt_m === 'number'
  const isEvalPolicyActive =
    evalPolicy.active || (simFrame?.control_source === 'ai_policy' && simFrame?.mode === 'preview')

  const domainCtx = asRec(state?.domain_context)
  const robotDomain = firstStr(domainCtx?.robot_domain) ?? ''
  const marineDepthM = sensors?.pressure_depth_m ?? firstFiniteNum(domainCtx?.depth_m) ?? 0
  const hydrostaticBar = typeof sensors?.pressure_kpa === 'number'
    ? sensors.pressure_kpa / 100
    : firstFiniteNum(domainCtx?.hydrostatic_pressure_bar) ?? 1.013
  const survey = activeStage !== 'device' && cameraMode === 'seafloor' && marineWorld
  const glider = robot.structure_profile?.hull_type === 'glider'
  const steering = surface || glider || robot.structure_profile?.hull_type === 'torpedo'
  const showMarineBadge = isAuv && marineDepthM > 0
  const dvlClearance = sensors?.dvl_altitude_m
  const onRoad = domainCtx?.on_road === true
  const onSidewalk = domainCtx?.on_sidewalk === true
  const onBridge = domainCtx?.on_bridge === true
  const surfaceSlopeDeg = firstFiniteNum(domainCtx?.surface_slope_deg) ?? 0
  const isGroundDomain =
    robotDomain === 'av_ground' ||
    robotDomain === 'humanoid' ||
    robotDomain === 'quadruped' ||
    robot.category === 'ugv_rover' ||
    robot.category === 'humanoid' ||
    robot.category === 'quadruped'
  const showRoadSlopeBadge =
    isGroundDomain && (onRoad || onSidewalk || onBridge || surfaceSlopeDeg > 0.5)
  const roadLabel = onBridge ? 'Bridge' : onRoad ? 'Road' : onSidewalk ? 'Sidewalk' : 'Slope'

  useEffect(() => {
    const events = [
      ...(Array.isArray(simFrame?.events) ? simFrame.events : []),
      ...(Array.isArray(simFrame?.state?.events) ? simFrame.state.events : []),
    ]
    const priority: Array<'task_completed' | 'crash' | 'incident_impact' | 'episode_timeout' | 'waypoint_reached'> = [
      'task_completed',
      'crash',
      'incident_impact',
      'episode_timeout',
      'waypoint_reached',
    ]
    const match = priority
      .map((kind) => events.find((ev) => ev?.kind === kind))
      .find(Boolean)
    if (!match) return
    if (match.kind === 'task_completed') {
      const doneCount =
        typeof match.waypoints_completed === 'number' ? match.waypoints_completed : null
      const totalCount =
        typeof match.total_waypoints === 'number' ? match.total_waypoints : null
      setHudEvent({
        kind: 'task_completed',
        label:
          doneCount !== null && totalCount !== null
            ? `TASK COMPLETED · ${doneCount}/${totalCount}`
            : 'TASK COMPLETED',
        seq: Date.now(),
      })
    } else if (match.kind === 'crash') {
      const reason = typeof match.reason === 'string' && match.reason ? match.reason : 'collision'
      setHudEvent({
        kind: 'crash',
        label: `CRASH · ${reason}`,
        seq: Date.now(),
      })
    } else if (match.kind === 'incident_impact') {
      const sev = typeof match.severity === 'string' ? match.severity.replace('_', ' ') : 'impact'
      const incName = typeof match.name === 'string' ? match.name : 'incident'
      setHudEvent({
        kind: 'incident_impact',
        label: `IMPACT · ${incName} (${sev})`,
        seq: Date.now(),
      })
    } else if (match.kind === 'episode_timeout') {
      const maxSteps =
        typeof match.max_episode_steps === 'number' ? match.max_episode_steps : null
      setHudEvent({
        kind: 'episode_timeout',
        label: maxSteps ? `EPISODE TIMEOUT · ${maxSteps} steps` : 'EPISODE TIMEOUT',
        seq: Date.now(),
      })
    } else if (match.kind === 'waypoint_reached') {
      const idx = typeof match.goal_index === 'number' ? match.goal_index : null
      const doneCount =
        typeof match.waypoints_completed === 'number' ? match.waypoints_completed : null
      const totalCount =
        typeof match.total_waypoints === 'number' ? match.total_waypoints : null
      setHudEvent({
        kind: 'waypoint_reached',
        label:
          doneCount !== null && totalCount !== null
            ? `WAYPOINT ${doneCount}/${totalCount} REACHED`
            : idx !== null
              ? `WAYPOINT REACHED · WP ${idx}`
              : 'WAYPOINT REACHED',
        seq: Date.now(),
      })
    }
  }, [simFrame])

  useEffect(() => {
    if (!hudEvent) return
    const timer = window.setTimeout(() => {
      setHudEvent(null)
    }, 3500)
    return () => window.clearTimeout(timer)
  }, [hudEvent])

  const badgeText = isOverride
    ? 'MANUAL'
    : simFrame?.mode === 'training'
      ? 'LIVE RL'
      : simFrame?.mode === 'preview'
        ? 'SIM'
        : 'IDLE'
  const badgeClass = isOverride
    ? 'border-amber-400/50 bg-amber-950/85 text-amber-200'
    : simFrame?.mode === 'training'
      ? 'border-emerald-400/50 bg-emerald-950/85 text-emerald-200'
      : simFrame?.mode === 'preview'
        ? 'border-sky-400/50 bg-sky-950/85 text-sky-100'
        : 'border-white/15 bg-panel/85 text-white/80'

  const stageLabel =
    activeStage === 'device' ? 'STUDIO' : isRealWorld ? 'REAL-WORLD' : activeStage === 'world' ? 'WORLD' : 'MODEL'

  const waypoints = env.waypoints ?? []
  const totalRouteDistM = useMemo(() => computePathDistanceM(waypoints), [waypoints])

  const handleAddressToWaypoint = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!navAddressQuery.trim() || !realWorldScene) return
    setNavSearching(true)
    setNavStatus(null)
    try {
      const results = await realworldApi.searchGeo(navAddressQuery.trim(), 1)
      if (!results.length) {
        setNavStatus({ kind: 'error', text: 'Address not found.' })
        return
      }
      const hit = results[0]
      const [east, north] = geodeticToEnu(hit.lat, hit.lon, realWorldScene.origin.alt_m, realWorldScene.origin)
      const halfX = (realWorldScene.size_m[0] || 1000) * 0.55
      const halfY = (realWorldScene.size_m[1] || 1000) * 0.55
      if (Math.abs(east) > halfX || Math.abs(north) > halfY) {
        setNavStatus({
          kind: 'error',
          text: `Outside loaded area: ${hit.display_name.split(',')[0]} (${Math.round(Math.hypot(east, north))}m from center)`,
        })
        return
      }
      await addWaypoint([Number(east.toFixed(1)), Number(north.toFixed(1)), navWaypointAglM])
      setNavAddressQuery('')
      setNavStatus({ kind: 'info', text: `Added waypoint: ${hit.display_name.split(',')[0]}` })
    } catch (err) {
      setNavStatus({
        kind: 'error',
        text: err instanceof Error ? err.message : String(err),
      })
    } finally {
      setNavSearching(false)
    }
  }

  const handlePlanRoadRoute = async () => {
    setPlanningRoute(true)
    setNavStatus(null)
    try {
      const res = await planRoadRoute()
      if (res.snapped) {
        setNavStatus({
          kind: 'info',
          text: `A* route: ${(res.distanceM / 1000).toFixed(2)} km${res.roadNames.length ? ` via ${res.roadNames.slice(0, 2).join(', ')}` : ''}`,
        })
      } else {
        setNavStatus({ kind: 'info', text: 'Direct route computed (no nearby road edges).' })
      }
    } catch (err) {
      setNavStatus({
        kind: 'error',
        text: err instanceof Error ? err.message : String(err),
      })
    } finally {
      setPlanningRoute(false)
    }
  }

  const attributionLine = useMemo(() => {
    if (!realWorldScene) return ''
    const parts = [...(realWorldScene.attribution ?? [])]
    if (realWorldRenderMode === 'photorealistic' && !realWorldScene.bathymetry?.has_marine) {
      if (googleAttributions.length > 0) {
        parts.unshift(...googleAttributions)
      } else {
        parts.unshift('3D Tiles © Google')
      }
    }
    return Array.from(new Set(parts)).join(' · ')
  }, [realWorldScene, realWorldRenderMode, googleAttributions])

  return (
    <div className="pointer-events-none absolute inset-0 z-10 flex flex-col justify-between gap-2 overflow-hidden p-3 select-none">
      {/* Top Toolbar Stack — outer wrapper stays pointer-events-none so empty gaps pass directly to the 3D canvas */}
      <div className="pointer-events-none flex w-full flex-col gap-1.5">
        {/* Row 1: Camera modes (left) | Studio/SIM toggle or Status pills (right) */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <div className="studio-hud-glass flex items-center gap-0.5 rounded-full border border-white/12 p-0.5">
              {CAMERA_MODES.filter(({ id }) =>
                activeStage === 'device' ? id === 'orbit' :
                id === 'seafloor' ? marineWorld :
                activeStage !== 'world' || id === 'orbit' || id === 'topdown' || id === 'freefly',
              ).map((cm) => (
                <button
                  key={cm.id}
                  type="button"
                  onClick={() => setCameraMode(cm.id)}
                  aria-pressed={cameraMode === cm.id || activeStage === 'device'}
                  title={cm.id === 'topdown' ? 'Top view · drag to pan, scroll to zoom' : cm.id === 'freefly' ? 'Free-Fly · drag to look, WASD to move' : undefined}
                  className={`pointer-events-auto min-h-7 cursor-pointer rounded-full px-2.5 py-1 text-[11px] font-semibold whitespace-nowrap transition-colors duration-150 ${
                    cameraMode === cm.id || activeStage === 'device'
                      ? 'bg-ink text-black'
                      : 'text-white/65 hover:bg-white/10 hover:text-white'
                  }`}
                >
                  {cm.label}
                </button>
              ))}
            </div>
            <GlassButton
              material="tinted"
              size="sm"
              className="pointer-events-auto h-7 rounded-full bg-raised px-3 text-[11px] text-white"
              onClick={onResetCamera}
              aria-label="Reset camera view"
            >
              Reset
            </GlassButton>
          </div>

          <div className="flex shrink-0 flex-wrap items-center justify-end gap-1.5">
            {hudEvent && (
              <StatusPill
                label={hudEvent.label}
                className={
                  hudEvent.kind === 'crash'
                    ? 'border-rose-400/60 bg-rose-950/90 text-rose-200'
                    : hudEvent.kind === 'incident_impact' || hudEvent.kind === 'episode_timeout'
                      ? 'border-amber-400/55 bg-amber-950/90 text-amber-200'
                      : hudEvent.kind === 'task_completed'
                        ? 'border-cyan-400/60 bg-cyan-950/90 text-cyan-200'
                        : 'border-emerald-400/55 bg-emerald-950/90 text-emerald-200'
                }
              />
            )}
            {thermal.throttled && (
              <StatusPill
                label={
                  thermal.throttlePct > 0
                    ? `THERMAL THROTTLE -${thermal.throttlePct}%`
                    : 'THERMAL THROTTLE'
                }
                className="border-amber-400/55 bg-amber-950/90 text-amber-200"
              />
            )}
            {compute.remoteSsh && (
              <StatusPill
                label="REMOTE SSH · 0% LOCAL"
                className="border-emerald-400/50 bg-emerald-950/88 text-emerald-200"
              />
            )}
            {isEvalPolicyActive && (
              <StatusPill
                label={evalPolicy.policy_type ? `AI POLICY · ${evalPolicy.policy_type}` : 'AI POLICY'}
                className="border-cyan-400/50 bg-cyan-950/85 text-cyan-200"
              />
            )}
            {activeStage === 'device' ? (
              <div
                role="group"
                aria-label="Device Studio and Simulation toggle"
                className="pointer-events-auto inline-flex shrink-0 items-center gap-0.5 rounded-full border border-white/15 bg-panel/85 p-0.5 backdrop-blur-md"
              >
                <button
                  type="button"
                  onClick={() => onOpenStudio?.()}
                  aria-pressed={Boolean(studioOpen)}
                  aria-label="Open Device Studio Customizer"
                  className={`cursor-pointer rounded-full px-2.5 py-0.5 text-[10px] font-semibold tracking-wider whitespace-nowrap uppercase transition-colors duration-150 ${
                    studioOpen
                      ? 'bg-ink text-black shadow-xs'
                      : 'text-white/70 hover:bg-white/10 hover:text-white'
                  }`}
                >
                  STUDIO
                </button>
                <button
                  type="button"
                  onClick={() => {
                    api.previewSim().catch(() => {})
                    setActiveStage('train')
                  }}
                  aria-pressed={false}
                  aria-label="Preview robot in simulation"
                  className="cursor-pointer rounded-full px-2.5 py-0.5 text-[10px] font-semibold tracking-wider whitespace-nowrap text-sky-200 uppercase transition-colors duration-150 hover:bg-sky-500/20 hover:text-sky-100"
                >
                  SIM
                </button>
              </div>
            ) : (
              <>
                <StatusPill label={stageLabel} className="border-white/12 bg-panel/80 text-white/85" />
                <StatusPill label={badgeText} className={badgeClass} />
              </>
            )}
          </div>
        </div>

        {/* Row 2: Shader modes (left) | Debug gizmo toggles wrapping cleanly (right) */}
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <div className="studio-hud-glass flex items-center gap-0.5 rounded-full border border-white/12 p-0.5">
            {SHADER_MODES.map((sm) => (
              <button
                key={sm.id}
                type="button"
                onClick={() => setShaderMode(sm.id)}
                className={`cursor-pointer rounded-full px-2.5 py-1 text-[11px] font-semibold whitespace-nowrap transition-colors duration-150 ${
                  shaderMode === sm.id
                    ? 'bg-cyan-500/85 text-white'
                    : 'text-white/65 hover:bg-white/10 hover:text-white'
                }`}
              >
                {sm.label}
              </button>
            ))}
          </div>

          <div className="pointer-events-auto flex flex-wrap items-center gap-1 rounded-full border border-white/12 bg-panel/80 p-0.5 backdrop-blur-md">
            {GIZMO_ITEMS.map((g) => (
              <button
                key={g.key}
                type="button"
                onClick={() => toggleGizmo(g.key)}
                className={`cursor-pointer rounded-full px-2 py-0.5 text-[10px] font-semibold whitespace-nowrap transition-colors duration-150 ${
                  debugGizmos[g.key]
                    ? 'bg-white/15 text-cyan-300 ring-1 ring-cyan-400/40'
                    : 'text-white/55 hover:text-white/90'
                }`}
              >
                  {g.key === 'lidar' && (surface || isAuv) ? surface ? 'Radar' : 'Sonar' : g.label}
              </button>
            ))}
            <button
              type="button"
              onClick={() => setShowFpvPip(!showFpvPip)}
              className={`cursor-pointer rounded-full px-2 py-0.5 text-[10px] font-semibold whitespace-nowrap transition-colors duration-150 ${
                showFpvPip
                  ? 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-400/40'
                  : 'text-white/55 hover:text-white/90'
              }`}
            >
              PIP
            </button>
            {!isRealWorld && activeStage !== 'device' && (
              <button
                type="button"
                onClick={toggleCollisionOverlay}
                className={`cursor-pointer rounded-full px-2 py-0.5 text-[10px] font-semibold whitespace-nowrap transition-colors duration-150 ${
                  showCollisionOverlay
                    ? 'bg-amber-500/20 text-amber-200 ring-1 ring-amber-400/40'
                    : 'text-white/55 hover:text-white/90'
                }`}
              >
                Collision
              </button>
            )}
          </div>
        </div>

        {/* Row 3: Real-World Controls Strip (visible whenever a real-world scene is active) */}
        {isRealWorld && (
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex flex-wrap items-center gap-1.5">
              {/* Collision & Road Labels */}
              <div className="pointer-events-auto flex items-center gap-1 rounded-full border border-white/12 bg-panel/80 p-0.5 backdrop-blur-md">
                <button
                  type="button"
                  onClick={toggleCollisionOverlay}
                  className={`cursor-pointer rounded-full px-2 py-0.5 text-[10px] font-semibold whitespace-nowrap transition-colors duration-150 ${
                    showCollisionOverlay
                      ? 'bg-amber-500/20 text-amber-200 ring-1 ring-amber-400/40'
                      : 'text-white/55 hover:text-white'
                  }`}
                >
                  Collision
                </button>
                <button
                  type="button"
                  onClick={toggleRoadLabels}
                  className={`cursor-pointer rounded-full px-2 py-0.5 text-[10px] font-semibold whitespace-nowrap transition-colors duration-150 ${
                    showRoadLabels
                      ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/40'
                      : 'text-white/55 hover:text-white'
                  }`}
                >
                  Roads
                </button>
              </div>

              {/* Solar Time of Day Slider */}
              <div className="pointer-events-auto flex items-center gap-2 rounded-full border border-white/12 bg-panel/80 px-2.5 py-0.5 backdrop-blur-md">
                <span className="font-mono text-[10px] text-amber-300">
                  ☀ {formatHour(timeOfDayHours)}
                </span>
                <input
                  type="range"
                  aria-label="Solar time of day"
                  min={0}
                  max={24}
                  step={0.25}
                  value={timeOfDayHours}
                  onChange={(e) => setTimeOfDayHours(Number(e.target.value))}
                  className="h-1 w-20 cursor-pointer accent-amber-400"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {/* Quality Selector */}
              <div className="pointer-events-auto flex items-center gap-0.5 rounded-full border border-white/12 bg-panel/80 p-0.5 backdrop-blur-md">
                {QUALITY_OPTIONS.map((q) => (
                  <button
                    key={q.id}
                    type="button"
                    onClick={() => setRealWorldQuality(q.id)}
                    className={`cursor-pointer rounded-full px-2 py-0.5 text-[10px] font-semibold transition-colors duration-150 ${
                      realWorldQuality === q.id
                        ? 'bg-white/20 text-white'
                        : 'text-white/50 hover:text-white'
                    }`}
                  >
                    {q.label}
                  </button>
                ))}
              </div>

              {/* Navigation Popover Trigger */}
              <button
                type="button"
                onClick={() => setNavDrawerOpen((o) => !o)}
                className={`pointer-events-auto cursor-pointer rounded-full border px-2.5 py-0.5 text-[10px] font-semibold whitespace-nowrap backdrop-blur-md transition-colors duration-150 ${
                  navDrawerOpen || navToolActive
                    ? 'border-emerald-400/50 bg-emerald-500/20 text-emerald-200'
                    : 'border-white/12 bg-panel/80 text-white/80 hover:border-white/25 hover:text-white'
                }`}
              >
                Navigation ({waypoints.length})
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Navigation Popover Drawer (anchored safely inside top-right viewport area without colliding with telemetry) */}
      {isRealWorld && navDrawerOpen && realWorldScene && (
        <div className="pointer-events-auto absolute top-3 right-3 z-30 flex max-h-[calc(100%-24px)] w-[308px] flex-col gap-2.5 overflow-y-auto rounded-2xl border border-white/[0.12] bg-panel/95 p-3.5 shadow-2xl backdrop-blur-xl">
          <div className="flex items-center justify-between">
            <span className="text-[12px] font-semibold text-white">Real-World Navigation</span>
            <button
              type="button"
              onClick={() => setNavDrawerOpen(false)}
              className="cursor-pointer rounded px-1.5 py-0.5 text-[11px] text-neutral-400 transition-colors duration-150 hover:text-white"
            >
              ✕
            </button>
          </div>

          {/* Click-to-add & AGL */}
          <div className="flex items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => setNavToolActive(!navToolActive)}
              className={`flex-1 cursor-pointer rounded-lg border px-2.5 py-1.5 text-[11px] font-semibold transition-colors duration-150 ${
                navToolActive
                  ? 'border-emerald-400/50 bg-emerald-500/18 text-emerald-200'
                  : 'border-white/12 bg-white/[0.04] text-neutral-300 hover:bg-white/10'
              }`}
            >
              {navToolActive ? '● Click 3D Map: ON' : 'Click 3D Map to Add'}
            </button>
            <button
              type="button"
              onClick={() => setNavSnapToRoads(!navSnapToRoads)}
              className={`cursor-pointer rounded-lg border px-2.5 py-1.5 text-[11px] font-semibold transition-colors duration-150 ${
                navSnapToRoads
                  ? 'border-cyan-400/50 bg-cyan-500/18 text-cyan-200'
                  : 'border-white/12 bg-white/[0.04] text-neutral-400'
              }`}
            >
              A* Snap
            </button>
          </div>

          <div className="flex items-center justify-between gap-2 text-[11px] text-neutral-300">
            <span>Waypoint AGL</span>
            <input
              type="range"
              min={5}
              max={150}
              step={1}
              value={navWaypointAglM}
              onChange={(e) => setNavWaypointAglM(Number(e.target.value))}
              className="h-1 flex-1 cursor-pointer accent-emerald-400"
            />
            <span className="w-10 text-right font-mono text-emerald-300">{navWaypointAglM}m</span>
          </div>

          {/* Address-to-Waypoint Search */}
          <form onSubmit={handleAddressToWaypoint} className="flex gap-1.5">
            <input
              type="text"
              value={navAddressQuery}
              onChange={(e) => setNavAddressQuery(e.target.value)}
              placeholder="Address or lat,lon → Waypoint"
              className="studio-input h-7 flex-1 text-[11px]"
            />
            <GlassButton
              type="submit"
              size="sm"
              material="tinted"
              disabled={navSearching}
              className="h-7 bg-[#0891b2] px-2.5 text-[10px] text-[#fff]"
            >
              {navSearching ? '…' : '+ Add'}
            </GlassButton>
          </form>

          {/* Route Actions */}
          <div className="flex items-center gap-1.5">
            <GlassButton
              size="sm"
              material="tinted"
              disabled={planningRoute || waypoints.length === 0}
              onClick={handlePlanRoadRoute}
              className="flex-1 bg-[#047857] text-[11px] text-[#fff]"
            >
              {planningRoute ? 'Routing…' : 'Plan A* Road Route'}
            </GlassButton>
            <GlassButton
              size="sm"
              material="tinted"
              disabled={waypoints.length === 0}
              onClick={() => {
                setNavStatus(null)
                clearWaypoints()
              }}
              className="bg-danger-soft px-2.5 text-[11px] text-rose-200"
            >
              Clear
            </GlassButton>
          </div>

          {/* Panel-local inline status/error feedback */}
          {navStatus && (
            <div
              role="status"
              className={`rounded-lg border px-2.5 py-1.5 text-[11px] leading-snug ${
                navStatus.kind === 'error'
                  ? 'border-rose-500/35 bg-rose-500/10 text-rose-200'
                  : 'border-cyan-500/30 bg-cyan-500/10 text-cyan-200'
              }`}
            >
              {navStatus.text}
            </div>
          )}

          {/* Waypoint List */}
          <div className="flex items-center justify-between border-t border-white/10 pt-2 text-[10px] text-neutral-400">
            <span>Waypoints ({waypoints.length})</span>
            <span className="font-mono text-cyan-300">
              Total {(totalRouteDistM / 1000).toFixed(2)} km
            </span>
          </div>
          <div className="flex max-h-40 flex-col gap-1 overflow-y-auto">
            {waypoints.map((wp, idx) => {
              const [lat, lon] = enuToGeodetic(wp[0], wp[1], wp[2], realWorldScene.origin)
              return (
                <div
                  key={`${idx}_${wp[0]}_${wp[1]}`}
                  className="flex items-center justify-between gap-2 rounded-lg border border-white/10 bg-white/[0.03] px-2 py-1 text-[10px]"
                >
                  <div className="min-w-0 font-mono">
                    <span className="mr-1.5 font-bold text-cyan-300">W{idx + 1}</span>
                    <span className="text-neutral-200">
                      {lat.toFixed(4)}, {lon.toFixed(4)}
                    </span>
                    <span className="ml-1.5 text-emerald-300">{wp[2].toFixed(0)}m</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => removeWaypoint(idx)}
                    className="cursor-pointer rounded px-1 text-rose-300 transition-colors duration-150 hover:bg-rose-500/20"
                    aria-label={`Remove waypoint ${idx + 1}`}
                  >
                    ✕
                  </button>
                </div>
              )
            })}
            {waypoints.length === 0 && (
              <div className="py-3 text-center text-[11px] text-neutral-500">
                Enable click-to-add or search an address above.
              </div>
            )}
          </div>
        </div>
      )}

      {/* Middle In-Flow Zone: AI Progress Card (center) */}
      <div className="relative flex min-h-0 flex-1 flex-col items-center justify-center gap-3 py-1">
        {aiProgress.active && (
          <div className="w-full max-w-md rounded-xl border border-white/12 bg-panel/88 p-4 backdrop-blur-md">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="h-2 w-2 rounded-full bg-cyan-400" />
                <span className="text-xs font-bold tracking-wide text-cyan-200 uppercase">
                  {aiProgress.stage || 'Lucia'}
                </span>
              </div>
              <span className="font-mono text-[11px] font-semibold text-white/80">
                {Math.round(aiProgress.progress_pct ?? 0)}%
              </span>
            </div>
            <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full rounded-full bg-gradient-to-r from-cyan-400 via-blue-500 to-emerald-400 transition-all duration-300"
                style={{ width: `${Math.max(5, Math.min(100, aiProgress.progress_pct ?? 10))}%` }}
              />
            </div>
            {aiProgress.thought && (
              <p className="mt-2 line-clamp-2 text-[11px] leading-relaxed text-white/75">
                {aiProgress.thought}
              </p>
            )}
          </div>
        )}
      </div>

      {/* Bottom Row: Telemetry Card & Keycaps (hidden in serene Device studio stage) | Attribution + FPV PiP */}
      {activeStage !== 'device' && (
      <div className="flex w-full flex-col gap-1.5">
        {survey ? (
          <div className="flex w-fit flex-wrap items-center gap-2 rounded-xl border border-white/10 bg-panel/85 px-3 py-2 text-[11px]">
            {realWorldScene?.bathymetry && <>
              <span>Depth</span>
              <span>{Math.round(realWorldScene.bathymetry.min_depth_m)} m</span>
              <span className="h-1.5 w-20 rounded-full bg-gradient-to-r from-[#cfebb3] via-[#1ab3c2] to-[#173878]" />
              <span>{Math.round(realWorldScene.bathymetry.max_depth_m)} m</span>
              <span className="text-muted">·</span>
            </>}
            {realWorldScene?.bathymetry?.regional_source_label && <span>{realWorldScene.bathymetry.regional_source_label}</span>}
            <span className="text-muted">Drag to rotate · Scroll to zoom</span>
          </div>
        ) : (
        <div className="flex w-full items-end justify-between gap-3">
          <div className="flex min-w-0 flex-1 flex-col items-start gap-1.5">
            {isOverride && (
              <div className="flex flex-wrap items-center gap-2.5 rounded-xl border border-amber-400/50 bg-amber-950/88 px-3.5 py-1.5 text-amber-100 backdrop-blur-md">
                <span className="h-2 w-2 shrink-0 rounded-full bg-amber-400" />
                <span className="text-[11px] font-bold tracking-wider whitespace-nowrap uppercase">
                  Manual Keyboard Override
                </span>
                <span className="flex gap-2 font-mono text-[10px] text-amber-200/90">
                  <span>T {manual.throttle.toFixed(2)}</span>
                  <span>P {manual.pitch.toFixed(2)}</span>
                  <span>R {manual.roll.toFixed(2)}</span>
                  <span>Y {manual.yaw.toFixed(2)}</span>
                </span>
                <StatusPill label="BC REC" className="border-amber-300/45 bg-amber-400/20 text-amber-100" />
              </div>
            )}

            <div
              className="pointer-events-auto w-fit max-w-full min-w-[308px] rounded-2xl border border-white/[0.11] bg-panel/88 px-3.5 py-2.5 backdrop-blur-xl"
              style={{
                boxShadow:
                  'inset 0 1px 0 color-mix(in srgb, var(--color-white) 10%, transparent), 0 12px 30px -14px rgba(0, 0, 0, 0.65)',
              }}
            >
            {(showMarineBadge || showRoadSlopeBadge) && (
              <div className="mb-1.5 flex flex-wrap items-center gap-1.5 border-b border-white/10 pb-1.5 font-mono text-[10px]">
                {showMarineBadge && (
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-cyan-400/35 bg-cyan-500/12 px-2 py-0.5 text-[9.5px] font-semibold text-cyan-200">
                    Depth {marineDepthM.toFixed(1)}m · {hydrostaticBar.toFixed(2)} bar
                  </span>
                )}
                {showRoadSlopeBadge && (
                  <span
                    className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[9.5px] font-semibold ${
                      onBridge
                        ? 'border-amber-400/35 bg-amber-500/12 text-amber-200'
                        : onRoad
                          ? 'border-emerald-400/35 bg-emerald-500/12 text-emerald-200'
                          : 'border-sky-400/35 bg-sky-500/12 text-sky-200'
                    }`}
                  >
                    {roadLabel} · {surfaceSlopeDeg.toFixed(1)}°
                  </span>
                )}
              </div>
            )}

            {/* Row 1: Flight Kinematics */}
            <div className="grid grid-cols-4 gap-x-4 gap-y-1 font-mono text-[11px] whitespace-nowrap">
              <div>
                <div className="text-[9px] text-white/45 uppercase">{surface ? 'Sounding' : isAuv ? 'Clearance' : 'Alt'}</div>
                <div className="font-semibold text-white">
                  {surface ? (sensors?.sounder_depth_m != null ? `${sensors.sounder_depth_m.toFixed(1)}m` : '—') : isAuv ? (typeof dvlClearance === 'number' ? `${dvlClearance.toFixed(2)}m` : '—') : `${alt.toFixed(2)}m`}
                </div>
              </div>
              <div>
                <div className="text-[9px] text-white/45 uppercase">Spd</div>
                <div className="font-semibold text-cyan-300">{speed.toFixed(2)}m/s</div>
              </div>
              <div>
                <div className="text-[9px] text-white/45 uppercase">{surface ? 'Immersed' : isAuv ? 'Wrench DOF' : 'TWR / Nᵤ'}</div>
                <div className="font-semibold text-white">
                  {surface ? `${(Number(domainCtx?.hull_submerged_fraction ?? 0)*100).toFixed(0)}%` : isAuv ? (robot.derived_metrics?.allocation_rank ?? numInputs) : `${twr.toFixed(2)} / ${numInputs}`}
                </div>
              </div>
              <div>
                <div className="text-[9px] text-white/45 uppercase">{surface ? 'Radar' : isAuv ? 'Sonar' : 'LiDAR'}</div>
                <div
                  className={`font-semibold ${
                    typeof minLidarM === 'number' && minLidarM < 1.5
                      ? 'text-rose-400'
                      : typeof minLidarM === 'number' && minLidarM < 3.5
                        ? 'text-amber-300'
                        : 'text-emerald-300'
                  }`}
                >
                  {typeof minLidarM === 'number' ? `${minLidarM.toFixed(2)}m` : '—'}
                </div>
              </div>
            </div>

            {/* Row 2: Battery BMS (SoC %, V, A, W, Failsafe Badge) */}
            <div className="mt-1.5 flex flex-wrap items-center justify-between gap-x-2.5 gap-y-1 border-t border-white/10 pt-1.5 font-mono text-[10px]">
              <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-white/75">
                <span className="inline-flex items-center gap-1.5">
                  <HugeiconsIcon
                    icon={
                      bms.socPct <= 20
                        ? BatteryLowIcon
                        : bms.socPct <= 55
                          ? BatteryMediumIcon
                          : BatteryFullIcon
                    }
                    className={`size-3.5 ${
                      bms.failsafe === 'critical'
                        ? 'text-rose-400'
                        : bms.failsafe === 'rtl' || bms.failsafe === 'low'
                          ? 'text-amber-300'
                          : 'text-emerald-300'
                    }`}
                  />
                  <strong
                    className={
                      bms.failsafe === 'critical'
                        ? 'text-rose-300'
                        : bms.failsafe === 'rtl' || bms.failsafe === 'low'
                          ? 'text-amber-300'
                          : 'text-emerald-300'
                    }
                  >
                    {Math.round(bms.socPct)}%
                  </strong>
                  <span
                    aria-hidden
                    className="inline-block h-1.5 w-6 overflow-hidden rounded-full bg-white/12"
                  >
                    <span
                      className={`block h-full rounded-full transition-[width] duration-200 ${
                        bms.failsafe === 'critical'
                          ? 'bg-rose-400'
                          : bms.failsafe === 'rtl' || bms.failsafe === 'low'
                            ? 'bg-amber-400'
                            : 'bg-emerald-400'
                      }`}
                      style={{ width: `${Math.max(4, Math.min(100, bms.socPct))}%` }}
                    />
                  </span>
                </span>
                <span className="text-white/90">{bms.voltageV.toFixed(1)}V</span>
                <span className="text-white/75">{bms.currentA.toFixed(1)}A</span>
                <span className="text-cyan-200">{Math.round(bms.powerW)}W</span>
              </div>

              <span
                className={`inline-flex items-center rounded-full border px-1.5 py-0.5 text-[8.5px] font-bold tracking-wider uppercase ${
                  bms.failsafe === 'critical'
                    ? 'border-rose-400/55 bg-rose-500/20 text-rose-200'
                    : bms.failsafe === 'rtl'
                      ? 'border-amber-400/55 bg-amber-500/25 text-amber-200'
                      : bms.failsafe === 'low'
                        ? 'border-amber-400/40 bg-amber-500/12 text-amber-300'
                        : 'border-emerald-400/35 bg-emerald-500/12 text-emerald-300'
                }`}
              >
                {bms.failsafeLabel}
              </span>
            </div>

            {/* Row 3: 3-Node Thermal Status (Motor °C, Battery °C, Compute SoC/NPU °C + Throttle Warning) */}
            <div className="mt-1.5 flex flex-wrap items-center justify-between gap-x-2.5 gap-y-1 border-t border-white/10 pt-1.5 font-mono text-[10px]">
              <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-white/60">
                <span className="inline-flex items-center gap-1">
                  <HugeiconsIcon
                    icon={thermal.throttled ? ThermometerWarmIcon : ThermometerIcon}
                    className={`size-3.5 ${thermal.throttled ? 'text-amber-300' : 'text-white/55'}`}
                  />
                  <span>Mot</span>{' '}
                  <strong className={tempToneClass(thermal.motorC, 70, 92)}>
                    {Math.round(thermal.motorC)}°C
                  </strong>
                </span>
                <span>
                  Batt{' '}
                  <strong className={tempToneClass(thermal.batteryC, 42, 55)}>
                    {Math.round(thermal.batteryC)}°C
                  </strong>
                </span>
                <span>
                  SoC{' '}
                  <strong className={tempToneClass(thermal.computeC, 72, 85)}>
                    {Math.round(thermal.computeC)}°C
                  </strong>
                </span>
              </div>

              {thermal.throttled && (
                <span className="inline-flex items-center gap-1 rounded-full border border-amber-400/50 bg-amber-500/20 px-1.5 py-0.5 text-[8.5px] font-bold tracking-wider text-amber-200 uppercase">
                  <span className="size-1 rounded-full bg-amber-300" />
                  {thermal.throttlePct > 0 ? `Throttle -${thermal.throttlePct}%` : 'Throttled'}
                </span>
              )}
            </div>

            {/* Row 4: Onboard Compute Budget & Remote SSH Execution Badge */}
            <div className="mt-1.5 flex flex-wrap items-center justify-between gap-x-2.5 gap-y-1 border-t border-white/10 pt-1.5 font-mono text-[10px]">
              <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 text-white/70">
                <HugeiconsIcon
                  icon={compute.remoteSsh ? ServerStack01Icon : CpuIcon}
                  className={`size-3.5 shrink-0 ${
                    compute.remoteSsh ? 'text-emerald-300' : 'text-cyan-300/80'
                  }`}
                />
                <span className="max-w-[120px] truncate text-white/85" title={compute.chipLabel}>
                  {compute.chipLabel}
                </span>
                <strong
                  className={thermal.throttled ? 'text-amber-300' : 'text-cyan-300'}
                  title={`Effective onboard NPU/GPU budget (${compute.ratedTops} TOPS nominal)`}
                >
                  {compute.effectiveTops < 1
                    ? compute.effectiveTops.toFixed(2)
                    : compute.effectiveTops.toFixed(1)}{' '}
                  TOPS
                </strong>
                <span className="text-white/60">{compute.latencyMs.toFixed(1)}ms</span>
              </div>

              {compute.remoteSsh ? (
                <span
                  title={
                    compute.remoteHost
                      ? `Remote SSH (${compute.remoteHost}) — 0% local compute`
                      : 'Remote SSH (0% local compute)'
                  }
                  className="inline-flex items-center gap-1 rounded-full border border-emerald-400/45 bg-emerald-500/18 px-2 py-0.5 text-[8.5px] font-bold tracking-wider text-emerald-200 uppercase"
                >
                  <span className="size-1.5 animate-pulse rounded-full bg-emerald-400" />
                  Remote SSH (0% local compute)
                </span>
              ) : (
                <span className="rounded-full border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[8.5px] font-semibold tracking-wider text-white/55 uppercase">
                  Onboard Cap
                </span>
              )}
            </div>

            {/* Row 5: Sensors, Contacts & RL Episode Counters */}
            <div className="mt-1.5 flex flex-wrap items-center gap-x-2.5 gap-y-0.5 border-t border-white/10 pt-1.5 font-mono text-[9.5px] text-white/60">
              <span
                className={
                  contactCount > 0 || contactImpulse > 0.05
                    ? 'rounded bg-rose-500/20 px-1 text-rose-300'
                    : ''
                }
              >
                Cnt{' '}
                <strong className={contactCount > 0 ? 'text-rose-300' : 'text-white/85'}>
                  {contactCount}
                  {contactImpulse > 0.01 ? ` (${contactImpulse.toFixed(1)}Ns)` : ''}
                </strong>
              </span>
              <span>
                <strong className={(isAuv ? sensors?.dvl_bottom_lock : gpsValid) ? 'text-cyan-300' : 'text-amber-300'}>
                  {isAuv
                    ? `IMU · ${showMarineBadge ? 'DEPTH' : 'SURFACE'} · ${sensors?.dvl_bottom_lock ? 'DVL LOCK' : 'DVL SEARCH'}`
                    : `${hasImu ? 'IMU' : 'imu'}·${hasBaro ? 'BARO' : 'baro'}·${gpsValid ? 'GPS' : 'JAM'}`}
                </strong>
              </span>
              <span>
                Ep <strong className="text-white">{simFrame?.episode ?? 0}</strong>
              </span>
              <span>
                Step <strong className="text-white">{simFrame?.step ?? 0}</strong>
              </span>
              <span>
                Rew{' '}
                <strong className={(simFrame?.episode_reward ?? 0) >= 0 ? 'text-emerald-300' : 'text-rose-300'}>
                  {(simFrame?.episode_reward ?? 0).toFixed(1)}
                </strong>
              </span>
              <span>
                Tr <strong className="text-cyan-300">{simFrame?.total_transitions ?? 0}</strong>
              </span>
              <span>
                Hum <strong className="text-amber-300">{simFrame?.human_transitions ?? 0}</strong>
              </span>
              <span>
                FPS <strong className="text-white">{Math.round(simFrame?.fps ?? 0)}</strong>
              </span>
            </div>
          </div>

          </div>
        </div>

        )}
        {/* Bottom Micro Bar: Keycaps + non-overlapping Data Attribution */}
        <div
          className="flex w-full flex-wrap items-center justify-between gap-x-3 gap-y-1"
          style={showFpvPip ? { paddingRight: 'calc(clamp(168px, 27%, 260px) + 12px)' } : undefined}
        >
          <div className={survey ? 'hidden' : "flex min-w-0 flex-wrap items-center gap-1.5 rounded-xl border border-white/10 bg-panel/80 px-2.5 py-1 text-[10px] text-white/55 backdrop-blur-sm"}>
            {[
              [cameraMode === 'freefly' && !manual.sticky ? 'WASD+Drag' : 'WASD', cameraMode === 'freefly' && !manual.sticky ? 'Free-Fly' : glider ? 'Steer A/D' : steering ? 'Surge/Turn' : isAuv ? 'Surge/Sway' : 'Pitch/Roll'],
              ['Space/Shift', cameraMode === 'freefly' && !manual.sticky ? 'Up/Down' : surface ? '—' : glider ? 'Buoyancy' : isAuv ? 'Heave' : 'Thr'],
              ['Q/E', 'Yaw'],
              ['H', 'Hover'],
              ['M', 'Manual'],
              ['R', 'Reset'],
              ['B', 'Incident'],
              ['?', 'Guide'],
            ].filter(([k,v]) => v !== '—' && !(robot.control_mode === 'auv_wrench' && k === 'H')).map(([k, v]) => (
              <span key={k} className="inline-flex items-center gap-1 whitespace-nowrap">
                <kbd className="rounded border border-white/15 bg-white/[0.07] px-1 py-0.5 font-mono text-[9px] text-white/85">
                  {k}
                </kbd>
                <span>{v}</span>
              </span>
            ))}
          </div>

          {isRealWorld && attributionLine && (
            <div
              className="pointer-events-auto ml-auto max-w-full truncate rounded-lg border border-white/10 bg-panel/80 px-2.5 py-1 text-[9px] text-white/60 backdrop-blur-sm"
              title={attributionLine}
            >
              {attributionLine}
            </div>
          )}
        </div>

        {/* FPV PiP Framing Border anchored 1:1 with SceneEngine scissor rect (bottom: 14px, right: 14px) */}
        {showFpvPip && (
          <div
            className="pointer-events-none absolute right-[14px] bottom-[14px] flex shrink-0 flex-col justify-between overflow-hidden rounded-xl border border-cyan-400/50"
            style={{ width: 'clamp(168px, 27%, 260px)', aspectRatio: '1 / 0.62' }}
          >
            <div className="flex items-center justify-between bg-gradient-to-b from-[#000]/70 to-transparent px-2 py-1 font-mono text-[9px] text-[#67e8f9]">
              <span>FPV CAM · {robot.sensors?.camera_fov_deg ?? 90}°</span>
              <span className="h-1.5 w-1.5 rounded-full bg-rose-500" />
            </div>
            <div className="flex items-center justify-center opacity-50">
              <div className="h-px w-8 bg-[#67e8f9]" />
              <div className="mx-1 h-2 w-2 rounded-full border border-[#67e8f9]" />
              <div className="h-px w-8 bg-[#67e8f9]" />
            </div>
            <div className="flex justify-between bg-gradient-to-t from-[#000]/70 to-transparent px-2 py-0.5 font-mono text-[9px] text-[#fff]/70">
              <span>{alt.toFixed(1)}m</span>
              <span>{speed.toFixed(1)}m/s</span>
            </div>
          </div>
        )}
      </div>
      )}
    </div>
  )
}
