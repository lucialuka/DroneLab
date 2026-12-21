import { GlassButton, GlassCard } from '@/components/liquid-glass'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type { CameraMode, DebugGizmos, ShaderMode } from '@/types/dronelab'

const CAMERA_MODES: { id: CameraMode; label: string }[] = [
  { id: 'orbit', label: 'Orbit' },
  { id: 'chase', label: 'Chase' },
  { id: 'fpv', label: 'FPV' },
  { id: 'topdown', label: 'Top' },
]

const SHADER_MODES: { id: ShaderMode; label: string }[] = [
  { id: 'pbr', label: 'PBR' },
  { id: 'wireframe', label: 'Wire' },
  { id: 'contour', label: 'Contour' },
  { id: 'thermal', label: 'Thermal' },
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

export function HudOverlay({ onResetCamera }: { onResetCamera: () => void }) {
  const activeStage = useDroneLabStore((s) => s.activeStage)
  const cameraMode = useDroneLabStore((s) => s.cameraMode)
  const setCameraMode = useDroneLabStore((s) => s.setCameraMode)
  const shaderMode = useDroneLabStore((s) => s.shaderMode)
  const setShaderMode = useDroneLabStore((s) => s.setShaderMode)
  const showFpvPip = useDroneLabStore((s) => s.showFpvPip)
  const setShowFpvPip = useDroneLabStore((s) => s.setShowFpvPip)
  const debugGizmos = useDroneLabStore((s) => s.debugGizmos)
  const toggleGizmo = useDroneLabStore((s) => s.toggleGizmo)
  const robot = useDroneLabStore((s) => s.robot)
  const simFrame = useDroneLabStore((s) => s.simFrame)
  const manual = useDroneLabStore((s) => s.manualControlState)
  const aiProgress = useDroneLabStore((s) => s.aiProgress)

  const state = simFrame?.state
  const isOverride = manual.active || simFrame?.control_source === 'human_override'
  const speed = state
    ? Math.hypot(state.velocity[0] ?? 0, state.velocity[1] ?? 0, state.velocity[2] ?? 0)
    : 0
  const alt = state ? (state.position[2] ?? 0) : 0
  const battPct = state ? Math.round((state.battery_soc ?? 1) * 100) : 100
  const twr = robot.derived_metrics?.hover_twr ?? 2.0
  const numInputs = robot.derived_metrics?.num_control_inputs ?? robot.actuators.length

  const badgeText = isOverride
    ? 'MANUAL'
    : simFrame?.mode === 'training'
      ? 'LIVE RL'
      : simFrame?.mode === 'preview'
        ? 'SIM'
        : 'IDLE'
  const badgeClass = isOverride
    ? 'border-amber-400/60 bg-amber-500/25 text-amber-200'
    : simFrame?.mode === 'training'
      ? 'border-emerald-400/60 bg-emerald-500/25 text-emerald-200'
      : simFrame?.mode === 'preview'
        ? 'border-sky-400/55 bg-sky-500/20 text-sky-200'
        : 'border-white/15 bg-black/55 text-white/75'

  const stageLabel =
    activeStage === 'device' ? 'STUDIO' : activeStage === 'world' ? 'WORLD' : 'FLIGHT'

  return (
    <div className="pointer-events-none absolute inset-0 z-10 flex flex-col justify-between gap-2 overflow-hidden p-3 select-none">
      {/* Top Toolbar Stack (in-flow flex rows — zero overlap at 1440x900 or narrow widths) */}
      <div className="pointer-events-auto flex w-full flex-col gap-1.5">
        {/* Row 1: Camera modes (left) | Static status pills (right) */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <div className="flex items-center gap-0.5 rounded-full border border-white/12 bg-black/60 p-0.5 backdrop-blur-md">
              {CAMERA_MODES.map((cm) => (
                <button
                  key={cm.id}
                  type="button"
                  onClick={() => setCameraMode(cm.id)}
                  className={`rounded-full px-2.5 py-1 text-[11px] font-semibold whitespace-nowrap transition ${
                    cameraMode === cm.id
                      ? 'bg-[#3291ff] text-white shadow-sm'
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
              className="h-7 bg-zinc-800 px-3 text-[11px] text-white"
              onClick={onResetCamera}
              aria-label="Reset camera view"
            >
              Reset
            </GlassButton>
          </div>

          <div className="flex shrink-0 items-center gap-1.5">
            <StatusPill label={stageLabel} className="border-white/15 bg-black/55 text-white/80" />
            <StatusPill label={badgeText} className={badgeClass} />
          </div>
        </div>

        {/* Row 2: Shader modes (left) | Debug gizmo toggles wrapping cleanly (right) */}
        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <div className="flex items-center gap-0.5 rounded-full border border-white/12 bg-black/60 p-0.5 backdrop-blur-md">
            {SHADER_MODES.map((sm) => (
              <button
                key={sm.id}
                type="button"
                onClick={() => setShaderMode(sm.id)}
                className={`rounded-full px-2.5 py-1 text-[11px] font-semibold whitespace-nowrap transition ${
                  shaderMode === sm.id
                    ? 'bg-cyan-500/85 text-white shadow-sm'
                    : 'text-white/65 hover:bg-white/10 hover:text-white'
                }`}
              >
                {sm.label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-1 rounded-full border border-white/10 bg-black/60 p-0.5 backdrop-blur-md">
            {GIZMO_ITEMS.map((g) => (
              <button
                key={g.key}
                type="button"
                onClick={() => toggleGizmo(g.key)}
                className={`rounded-full px-2 py-0.5 text-[10px] font-semibold whitespace-nowrap transition ${
                  debugGizmos[g.key]
                    ? 'bg-white/18 text-cyan-300 ring-1 ring-cyan-400/40'
                    : 'text-white/50 hover:text-white/85'
                }`}
              >
                {g.label}
              </button>
            ))}
            <button
              type="button"
              onClick={() => setShowFpvPip(!showFpvPip)}
              className={`rounded-full px-2 py-0.5 text-[10px] font-semibold whitespace-nowrap transition ${
                showFpvPip
                  ? 'bg-emerald-500/25 text-emerald-300 ring-1 ring-emerald-400/45'
                  : 'text-white/50 hover:text-white/85'
              }`}
            >
              PIP
            </button>
          </div>
        </div>
      </div>

      {/* Middle In-Flow Zone: Manual Override Banner & AI Progress Card (never overlaps toolbar!) */}
      <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-3 py-1">
        {aiProgress.active && (
          <GlassCard
            tint={0.72}
            blur={6}
            optics={{ borderAlpha: 0.28, borderColor: '#38bdf8', outlineAlpha: 0.3 }}
            className="w-full max-w-md rounded-2xl p-4 shadow-[0_24px_60px_rgba(0,0,0,0.65)]"
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="h-2 w-2 animate-pulse rounded-full bg-cyan-400" />
                <span className="text-xs font-bold tracking-wide text-cyan-200 uppercase">
                  {aiProgress.stage || 'AI Orchestrating'}
                </span>
              </div>
              <span className="font-mono text-[11px] font-semibold text-white/80">
                {Math.round(aiProgress.progress_pct ?? 0)}%
              </span>
            </div>
            <div className="mt-1 text-[11px] font-medium text-white/70">
              Model: <span className="text-white">{aiProgress.model || 'Triad'}</span>
              {aiProgress.fallback_mode && (
                <span className="ml-2 rounded bg-amber-500/25 px-1.5 py-0.5 text-[10px] text-amber-300">
                  fallback
                </span>
              )}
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
          </GlassCard>
        )}
      </div>

      {/* Bottom Row: Manual banner (when active) + Telemetry Card & Keycaps (left) | FPV PiP frame (right) */}
      <div className="flex w-full items-end justify-between gap-3">
        <div className="flex min-w-0 flex-col items-start gap-2">
          {isOverride && (
            <div className="flex flex-wrap items-center gap-2.5 rounded-2xl border border-amber-400/60 bg-amber-500/20 px-3.5 py-1.5 text-amber-100 shadow-[0_0_24px_rgba(245,158,11,0.28)] backdrop-blur-md">
              <span className="h-2 w-2 shrink-0 animate-pulse rounded-full bg-amber-400" />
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

          <GlassCard
            tint={0.58}
            blur={3}
            optics={{ borderAlpha: 0.16, borderColor: '#ffffff', outlineAlpha: 0.35 }}
            className="rounded-2xl px-3.5 py-2.5"
          >
            <div className="grid grid-cols-4 gap-x-4 gap-y-1 font-mono text-[11px]">
              <div>
                <div className="text-[9px] text-white/45 uppercase">Alt</div>
                <div className="font-semibold text-white">{alt.toFixed(2)}m</div>
              </div>
              <div>
                <div className="text-[9px] text-white/45 uppercase">Spd</div>
                <div className="font-semibold text-cyan-300">{speed.toFixed(2)}m/s</div>
              </div>
              <div>
                <div className="text-[9px] text-white/45 uppercase">Batt</div>
                <div className={`font-semibold ${battPct < 25 ? 'text-rose-400' : 'text-emerald-300'}`}>
                  {battPct}%
                </div>
              </div>
              <div>
                <div className="text-[9px] text-white/45 uppercase">TWR / Nᵤ</div>
                <div className="font-semibold text-white">
                  {twr.toFixed(2)} / {numInputs}
                </div>
              </div>
            </div>

            <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-0.5 border-t border-white/10 pt-1.5 font-mono text-[10px] text-white/65">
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
                Trans <strong className="text-cyan-300">{simFrame?.total_transitions ?? 0}</strong>
              </span>
              <span>
                Hum <strong className="text-amber-300">{simFrame?.human_transitions ?? 0}</strong>
              </span>
              <span>
                FPS <strong className="text-white">{Math.round(simFrame?.fps ?? 0)}</strong>
              </span>
            </div>
          </GlassCard>

          {/* Compact Keycap Legend */}
          <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-white/8 bg-black/55 px-2.5 py-1 text-[10px] text-white/55 backdrop-blur-sm">
            {[
              ['WASD', 'Pitch/Roll'],
              ['Space/Shift', 'Thr'],
              ['Q/E', 'Yaw'],
              ['H', 'Hover'],
              ['M', 'Manual'],
              ['R', 'Reset'],
              ['B', 'Incident'],
            ].map(([k, v]) => (
              <span key={k} className="inline-flex items-center gap-1 whitespace-nowrap">
                <kbd className="rounded border border-white/18 bg-white/8 px-1 py-0.5 font-mono text-[9px] text-white/85">
                  {k}
                </kbd>
                <span>{v}</span>
              </span>
            ))}
          </div>
        </div>

        {/* FPV PiP Framing Border synced with SceneEngine scissor rect (bottom: 14px, right: 14px) */}
        {showFpvPip && activeStage !== 'device' && (
          <div
            className="pointer-events-none mr-[2px] mb-[2px] flex shrink-0 flex-col justify-between overflow-hidden rounded-xl border border-cyan-400/55 shadow-[0_8px_28px_rgba(0,0,0,0.6)]"
            style={{ width: 'clamp(168px, 27%, 260px)', aspectRatio: '1 / 0.62' }}
          >
            <div className="flex items-center justify-between bg-gradient-to-b from-black/70 to-transparent px-2 py-1 font-mono text-[9px] text-cyan-300">
              <span>FPV CAM · {robot.sensors?.camera_fov_deg ?? 90}°</span>
              <span className="h-1.5 w-1.5 rounded-full bg-rose-500" />
            </div>
            <div className="flex items-center justify-center opacity-50">
              <div className="h-px w-8 bg-cyan-300" />
              <div className="mx-1 h-2 w-2 rounded-full border border-cyan-300" />
              <div className="h-px w-8 bg-cyan-300" />
            </div>
            <div className="flex justify-between bg-gradient-to-t from-black/70 to-transparent px-2 py-0.5 font-mono text-[9px] text-white/70">
              <span>{alt.toFixed(1)}m</span>
              <span>{speed.toFixed(1)}m/s</span>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
