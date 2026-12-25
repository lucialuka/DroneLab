import { useMemo, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import { CheckmarkCircle02Icon, RefreshIcon, SparklesIcon } from '@hugeicons/core-free-icons'
import { RangeSlider } from '@/components/liquid-glass/controls/RangeSlider'
import { Switch } from '@/components/liquid-glass/controls/Switch'
import { CollapsibleSection, StepHeader } from './PanelPrimitives'
import { formatNum } from '@/lib/utils'
import type {
  RewardComponentCategory,
  RewardConfig,
  RewardPreviewResponse,
  RewardProfileSpec,
  TrainingCaseId,
} from '@/types/dronelab'

const CATEGORY_STYLE: Record<RewardComponentCategory, { label: string; cls: string }> = {
  task: { label: 'Task', cls: 'border-cyan-400/35 bg-cyan-500/12 text-cyan-300' },
  safety: { label: 'Safety', cls: 'border-rose-400/35 bg-rose-500/12 text-rose-300' },
  energy: { label: 'Battery', cls: 'border-emerald-400/35 bg-emerald-500/12 text-emerald-300' },
  thermal: { label: 'Thermal', cls: 'border-amber-400/35 bg-amber-500/12 text-amber-300' },
  smoothness: { label: 'Smooth', cls: 'border-white/15 bg-white/[0.06] text-muted' },
}

const SHAPING_LABELS: Record<string, string> = {
  target_speed_mps: 'Target Speed (m/s)',
  clearance_m: 'Clearance Margin (m)',
  min_soc_reserve_pct: 'Min SoC Reserve (%)',
  max_temp_c: 'Max Temp Limit (°C)',
  hover_radius_m: 'Hover Radius (m)',
  max_tilt_deg: 'Max Tilt (°)',
  standoff_m: 'Standoff Radius (m)',
  min_agl_m: 'Min AGL Floor (m)',
}

export interface RewardBuilderProps {
  profiles: RewardProfileSpec[]
  reward: RewardConfig
  liveBreakdown?: Record<string, number> | null
  preview?: RewardPreviewResponse | null
  onSelectCase: (profile: RewardProfileSpec) => void
  onUpdateReward: (next: RewardConfig) => void
  onPreviewRequest?: () => void
}

/**
 * Req #12 — Tailored Per-Case Reward Model Configurator:
 * Replaces generic one-size-fits-all weights with 8 physics-grounded training
 * cases, per-component toggles & weights, shaping targets, and a live
 * formula / signed contribution breakdown preview.
 */
export function RewardBuilder({
  profiles,
  reward,
  liveBreakdown,
  preview,
  onSelectCase,
  onUpdateReward,
  onPreviewRequest,
}: RewardBuilderProps) {
  const [weightsOpen, setWeightsOpen] = useState(false)

  const activeCaseId: TrainingCaseId =
    reward.case_id ??
    (profiles.find((p) => p.id === reward.preset_name)?.id as TrainingCaseId | undefined) ??
    'obstacle_avoidance'

  const activeProfile =
    profiles.find((p) => p.id === activeCaseId) ?? profiles[0]

  const componentWeights = reward.component_weights ?? {}
  const componentEnabled = reward.component_enabled ?? {}
  const shapingParams = {
    ...(activeProfile?.shaping_params ?? {}),
    ...(reward.shaping_params ?? {}),
  }

  const getWeight = (id: string, fallback: number) =>
    typeof componentWeights[id] === 'number' ? componentWeights[id] : fallback

  const isEnabled = (id: string, fallback: boolean) =>
    typeof componentEnabled[id] === 'boolean' ? componentEnabled[id] : fallback

  const handleWeightChange = (id: string, value: number) => {
    const nextWeights = { ...componentWeights, [id]: value }
    // Keep legacy RewardConfig fields synchronized for backwards compatibility
    const legacyPatch: Partial<RewardConfig> = {}
    if (id.includes('progress') || id === 'position_hold' || id === 'standoff_accuracy') {
      legacyPatch.goal_progress_weight = value
    } else if (id.includes('clearance') || id.includes('buffer')) {
      legacyPatch.obstacle_clearance_weight = value
    } else if (id.includes('attitude') || id.includes('sway') || id.includes('gimbal')) {
      legacyPatch.stability_weight = value
    } else if (id.includes('energy') || id.includes('wh_') || id.includes('hover_eff')) {
      legacyPatch.energy_weight = Number((value * 0.25).toFixed(3))
    } else if (id.includes('jerk') || id.includes('smooth')) {
      legacyPatch.jerk_weight = Number((value * 0.35).toFixed(3))
    }
    onUpdateReward({
      ...reward,
      ...legacyPatch,
      case_id: activeProfile.id,
      preset_name: activeProfile.id,
      component_weights: nextWeights,
    })
  }

  const handleToggleComponent = (id: string, enabled: boolean) => {
    onUpdateReward({
      ...reward,
      case_id: activeProfile.id,
      preset_name: activeProfile.id,
      component_enabled: { ...componentEnabled, [id]: enabled },
    })
  }

  const handleShapingChange = (key: string, value: number) => {
    onUpdateReward({
      ...reward,
      case_id: activeProfile.id,
      preset_name: activeProfile.id,
      shaping_params: { ...shapingParams, [key]: value },
    })
  }

  const handleResetProfile = () => {
    if (!activeProfile) return
    onSelectCase(activeProfile)
  }

  // Compute instant client-side sample step breakdown when backend preview/live isn't active yet
  const breakdownEntries = useMemo(() => {
    const source = liveBreakdown && Object.keys(liveBreakdown).length > 0
      ? liveBreakdown
      : preview?.components && Object.keys(preview.components).length > 0
        ? preview.components
        : null

    if (source) {
      return Object.entries(source).map(([key, val]) => ({
        id: key,
        label:
          activeProfile?.components.find((c) => c.id === key)?.label ??
          key.replace(/_/g, ' '),
        value: Number(val) || 0,
      }))
    }

    if (!activeProfile) return []
    return activeProfile.components
      .filter((c) => isEnabled(c.id, c.enabled_by_default))
      .map((c) => {
        const w = getWeight(c.id, c.default_weight)
        // Representative nominal step contribution for immediate visual intuition
        const sampleUnit =
          c.category === 'task'
            ? 0.45
            : c.category === 'safety'
              ? 0.25
              : c.category === 'energy'
                ? -0.18
                : c.category === 'thermal'
                  ? -0.06
                  : -0.12
        return {
          id: c.id,
          label: c.label,
          value: Number((w * sampleUnit).toFixed(2)),
        }
      })
  }, [activeProfile, liveBreakdown, preview, componentWeights, componentEnabled])

  const totalSampleReward = useMemo(
    () => breakdownEntries.reduce((sum, item) => sum + item.value, 0),
    [breakdownEntries],
  )
  const maxAbsContribution = useMemo(
    () => Math.max(0.25, ...breakdownEntries.map((e) => Math.abs(e.value))),
    [breakdownEntries],
  )

  const enabledCount = activeProfile
    ? activeProfile.components.filter((c) => isEnabled(c.id, c.enabled_by_default)).length
    : 0

  return (
    <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
      <StepHeader
        step={2}
        title="Training Case & Reward"
        badge={
          <span className="rounded-full border border-accent/35 bg-accent/12 px-2 py-0.5 font-mono text-[9.5px] font-semibold text-accent">
            {activeProfile?.name ?? 'Custom'}
          </span>
        }
      />

      {/* 8 Specific Training Case Cards (compact 2-col grid) */}
      <div className="grid grid-cols-2 gap-1.5">
        {profiles.map((prof) => {
          const active = prof.id === activeProfile?.id
          return (
            <button
              key={prof.id}
              type="button"
              onClick={() => onSelectCase(prof)}
              className={`flex cursor-pointer flex-col gap-0.5 rounded-xl border px-2.5 py-2 text-left transition-all duration-150 ${
                active
                  ? 'border-accent/70 bg-accent/12'
                  : 'border-white/[0.08] bg-white/[0.025] hover:border-white/20 hover:bg-white/[0.05]'
              }`}
            >
              <div className="flex items-center justify-between gap-1">
                <span className="truncate text-[11.5px] font-semibold tracking-[-0.01em] text-ink">
                  {prof.name}
                </span>
                {active && (
                  <HugeiconsIcon
                    icon={CheckmarkCircle02Icon}
                    className="size-3.5 shrink-0 text-accent"
                  />
                )}
              </div>
              <p className="line-clamp-2 text-[10px] leading-snug text-muted">{prof.tagline}</p>
            </button>
          )
        })}
      </div>

      {/* Live Formula & Signed Term Breakdown */}
      {activeProfile && (
        <div className="flex flex-col gap-2 rounded-xl border border-white/[0.08] bg-white/[0.02] p-2.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <HugeiconsIcon icon={SparklesIcon} className="size-3.5 text-cyan-400" />
              <span className="text-[10.5px] font-semibold text-ink">
                {liveBreakdown ? 'Live Step Breakdown' : 'Reward Breakdown Preview'}
              </span>
            </div>
            <span
              className={`font-mono text-[11px] font-semibold tabular-nums ${
                totalSampleReward >= 0 ? 'text-emerald-400' : 'text-rose-400'
              }`}
            >
              {totalSampleReward >= 0 ? '+' : ''}
              {formatNum(totalSampleReward, 2)} / step
            </span>
          </div>

          <div className="truncate rounded-md bg-black/35 px-2 py-1 font-mono text-[9.5px] text-cyan-200/90" title={activeProfile.formula_summary}>
            R = {preview?.formula_summary || activeProfile.formula_summary}
          </div>

          <div className="flex flex-col gap-1">
            {breakdownEntries.map((item) => {
              const pct = Math.min(100, (Math.abs(item.value) / maxAbsContribution) * 100)
              const positive = item.value >= 0
              return (
                <div key={item.id} className="flex items-center gap-2 text-[10px]">
                  <span className="w-[104px] shrink-0 truncate text-muted" title={item.label}>
                    {item.label}
                  </span>
                  <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-white/[0.08]">
                    <div
                      className={`h-full rounded-full transition-[width] duration-200 ${
                        positive ? 'bg-emerald-400/85' : 'bg-amber-400/85'
                      }`}
                      style={{ width: `${Math.max(4, pct)}%` }}
                    />
                  </div>
                  <span
                    className={`w-11 shrink-0 text-right font-mono tabular-nums ${
                      positive ? 'text-emerald-300' : 'text-amber-300'
                    }`}
                  >
                    {positive ? '+' : ''}
                    {formatNum(item.value, 2)}
                  </span>
                </div>
              )
            })}
          </div>
        </div>
      )}

      {/* Progressive Disclosure: Tune Tailored Components & Shaping Targets */}
      {activeProfile && (
        <CollapsibleSection
          title="Tune Reward Weights & Targets"
          subtitle={`${enabledCount}/${activeProfile.components.length} active terms · shaping targets`}
          open={weightsOpen}
          onOpenChange={setWeightsOpen}
        >
          <div className="flex items-center justify-between gap-2">
            <span className="text-[10px] text-faint">
              Tailored terms for {activeProfile.name}
            </span>
            <div className="flex items-center gap-2">
              {onPreviewRequest && (
                <button
                  type="button"
                  onClick={onPreviewRequest}
                  className="cursor-pointer text-[10px] font-medium text-cyan-300 hover:underline"
                >
                  Validate Formula
                </button>
              )}
              <button
                type="button"
                onClick={handleResetProfile}
                className="inline-flex cursor-pointer items-center gap-1 text-[10px] text-muted hover:text-ink"
              >
                <HugeiconsIcon icon={RefreshIcon} className="size-3" />
                Defaults
              </button>
            </div>
          </div>

          {/* Per-Component Controls */}
          <div className="flex flex-col gap-2.5">
            {activeProfile.components.map((comp) => {
              const on = isEnabled(comp.id, comp.enabled_by_default)
              const w = getWeight(comp.id, comp.default_weight)
              const badge = CATEGORY_STYLE[comp.category] ?? CATEGORY_STYLE.task
              return (
                <div
                  key={comp.id}
                  className={`flex flex-col gap-1.5 rounded-lg border p-2 transition-opacity ${
                    on
                      ? 'border-white/[0.09] bg-white/[0.02]'
                      : 'border-white/[0.05] bg-white/[0.01] opacity-55'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-1.5">
                      <span
                        className={`shrink-0 rounded border px-1.5 py-0.2 text-[9px] font-semibold uppercase ${badge.cls}`}
                      >
                        {badge.label}
                      </span>
                      <span className="truncate text-[11px] font-medium text-ink">
                        {comp.label}
                      </span>
                    </div>
                    <Switch
                      size="sm"
                      label=""
                      checked={on}
                      onChange={(checked) => handleToggleComponent(comp.id, checked)}
                    />
                  </div>
                  <div className="flex items-center justify-between gap-2 text-[9.5px] text-faint">
                    <span className="truncate">{comp.description}</span>
                    <span className="shrink-0 font-mono text-cyan-300/80">{comp.formula}</span>
                  </div>
                  {on && (
                    <RangeSlider
                      label={`Weight (${formatNum(w, 2)})`}
                      size="sm"
                      showValue={false}
                      min={comp.min_weight}
                      max={comp.max_weight}
                      step={comp.step ?? 0.1}
                      value={w}
                      onChange={(val) => handleWeightChange(comp.id, val)}
                    />
                  )}
                </div>
              )
            })}
          </div>

          {/* Shaping Parameters */}
          {Object.keys(shapingParams).length > 0 && (
            <div className="flex flex-col gap-1.5 border-t border-white/[0.08] pt-2.5">
              <span className="text-[10px] font-semibold tracking-[0.05em] text-muted uppercase">
                Case Targets &amp; Safety Bounds
              </span>
              <div className="grid grid-cols-2 gap-2">
                {Object.entries(shapingParams).map(([k, v]) => (
                  <label key={k} className="flex flex-col gap-0.5 text-[10px] text-muted">
                    {SHAPING_LABELS[k] ?? k.replace(/_/g, ' ')}
                    <input
                      type="number"
                      step="0.5"
                      value={v}
                      onChange={(e) => handleShapingChange(k, Number(e.target.value) || 0)}
                      className="studio-input h-7 px-2 font-mono text-[11px]"
                    />
                  </label>
                ))}
              </div>
            </div>
          )}

          {/* Optional Custom Python Expression */}
          <div className="flex flex-col gap-1 border-t border-white/[0.08] pt-2.5">
            <label className="text-[10px] font-semibold tracking-[0.05em] text-muted uppercase">
              Custom Python Bonus Expression (optional)
            </label>
            <textarea
              rows={2}
              value={reward.custom_expression}
              onChange={(e) =>
                onUpdateReward({ ...reward, custom_expression: e.target.value })
              }
              placeholder="e.g. 2.0 * progress - 0.3 * max(0, compute_temp_c - 80)"
              className="studio-textarea w-full font-mono text-[10.5px]"
            />
          </div>
        </CollapsibleSection>
      )}
    </div>
  )
}
