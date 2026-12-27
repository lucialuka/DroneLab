import { useMemo } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import { Cancel01Icon, CheckmarkCircle02Icon, SparklesIcon } from '@hugeicons/core-free-icons'
import { RangeSlider } from '@/components/liquid-glass/controls/RangeSlider'
import { formatNum } from '@/lib/utils'
import type {
  RewardConfig,
  RewardPreviewResponse,
  RewardProfileSpec,
  TrainingCaseId,
} from '@/types/dronelab'

export interface RewardBuilderProps {
  profiles: RewardProfileSpec[]
  reward: RewardConfig
  liveBreakdown?: Record<string, number> | null
  preview?: RewardPreviewResponse | null
  onSelectCase?: (profile: RewardProfileSpec) => void
  onUpdateReward: (next: RewardConfig) => void
  onPreviewRequest?: () => void
}

/**
 * Req #9 — Minimal Multi-Goal Reward Selector & Directly-Under-Bar Objective Weights.
 * Users can toggle multiple training goals ON/OFF (minimum 1 always active) and
 * immediately tune each selected objective's weight directly underneath.
 */
export function RewardBuilder({
  profiles,
  reward,
  liveBreakdown,
  preview,
  onUpdateReward,
  onPreviewRequest,
}: RewardBuilderProps) {
  const selectedCases = useMemo<TrainingCaseId[]>(() => {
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
  }, [reward.selected_cases, reward.case_id, reward.preset_name, profiles])

  const caseWeights = reward.case_weights ?? {}
  const getCaseWeight = (id: string) => {
    const raw = caseWeights[id]
    return typeof raw === 'number' && Number.isFinite(raw) ? raw : 1.0
  }

  const profileById = useMemo(
    () => new Map(profiles.map((p) => [p.id, p])),
    [profiles],
  )

  const commitSelection = (nextSelected: TrainingCaseId[], nextWeights: Record<string, number>) => {
    const primaryId = nextSelected[0]
    const primaryProfile = profileById.get(primaryId)
    const legacyPatch = primaryProfile?.legacy_weights ?? {}
    onUpdateReward({
      ...reward,
      ...legacyPatch,
      case_id: primaryId,
      preset_name: primaryId,
      selected_cases: nextSelected,
      case_weights: nextWeights,
    })
  }

  const handleToggleCase = (caseId: TrainingCaseId) => {
    const isSelected = selectedCases.includes(caseId)
    if (isSelected) {
      if (selectedCases.length <= 1) return
      const nextSelected = selectedCases.filter((id) => id !== caseId)
      commitSelection(nextSelected, { ...caseWeights })
      return
    }
    const nextSelected = [...selectedCases, caseId]
    const nextWeights = {
      ...caseWeights,
      [caseId]: typeof caseWeights[caseId] === 'number' ? caseWeights[caseId] : 1.0,
    }
    commitSelection(nextSelected, nextWeights)
  }

  const handleObjectiveWeightChange = (caseId: TrainingCaseId, value: number) => {
    const rounded = Number(Math.max(0.1, Math.min(5.0, value)).toFixed(1))
    onUpdateReward({
      ...reward,
      case_id: selectedCases[0],
      preset_name: selectedCases[0],
      selected_cases: selectedCases,
      case_weights: {
        ...caseWeights,
        [caseId]: rounded,
      },
    })
  }

  const formulaLine = useMemo(() => {
    return selectedCases
      .map((id) => {
        const name = profileById.get(id)?.name ?? id.replace(/_/g, ' ')
        return `${getCaseWeight(id).toFixed(1)}× ${name}`
      })
      .join(' + ')
  }, [selectedCases, profileById, caseWeights])

  const liveTotal = useMemo(() => {
    if (liveBreakdown && Object.keys(liveBreakdown).length > 0) {
      return Object.values(liveBreakdown).reduce((sum, v) => sum + (Number(v) || 0), 0)
    }
    if (typeof preview?.total_reward === 'number') {
      return preview.total_reward
    }
    return null
  }, [liveBreakdown, preview])

  return (
    <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
      {/* Header */}
      <div className="flex items-center justify-between gap-2">
        <span className="text-[12px] font-semibold tracking-[-0.01em] text-ink">
          Training Case &amp; Reward
        </span>
        <span className="rounded-full border border-accent/35 bg-accent/12 px-2 py-0.5 font-mono text-[9.5px] font-semibold tabular-nums text-accent">
          {selectedCases.length} goal{selectedCases.length === 1 ? '' : 's'}
        </span>
      </div>

      {/* Multi-Goal Selector Grid */}
      <div className="grid grid-cols-2 gap-1.5" role="group" aria-label="Training goals">
        {profiles.map((prof) => {
          const active = selectedCases.includes(prof.id)
          const isLastActive = active && selectedCases.length === 1
          return (
            <button
              key={prof.id}
              type="button"
              aria-pressed={active}
              title={
                isLastActive
                  ? 'At least one training goal must stay active'
                  : active
                    ? `Click to remove ${prof.name}`
                    : `Click to add ${prof.name}`
              }
              onClick={() => handleToggleCase(prof.id)}
              className={`flex cursor-pointer flex-col gap-0.5 rounded-xl border px-2.5 py-2 text-left transition-all duration-150 ${
                active
                  ? 'border-accent/70 bg-accent/12'
                  : 'border-white/[0.08] bg-white/[0.025] hover:border-white/20 hover:bg-white/[0.05]'
              }`}
            >
              <div className="flex items-center justify-between gap-1">
                <span className="truncate text-[11px] font-semibold tracking-[-0.01em] text-ink">
                  {prof.name}
                </span>
                {active && (
                  <HugeiconsIcon
                    icon={CheckmarkCircle02Icon}
                    className="size-3.5 shrink-0 text-accent"
                  />
                )}
              </div>
              <div className="flex items-center justify-between gap-1">
                <p className="min-w-0 flex-1 truncate text-[9.5px] text-muted">{prof.tagline}</p>
                {active && (
                  <span className="shrink-0 font-mono text-[9.5px] font-semibold tabular-nums text-accent">
                    {getCaseWeight(prof.id).toFixed(1)}×
                  </span>
                )}
              </div>
            </button>
          )
        })}
      </div>

      {/* Always-Visible Objective Weights Directly Under Goal Selector Bar */}
      <div className="flex flex-col gap-2 rounded-xl border border-white/[0.08] bg-white/[0.02] p-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[10.5px] font-semibold tracking-[0.04em] text-muted uppercase">
            Objective Weights
          </span>
          {onPreviewRequest && (
            <button
              type="button"
              onClick={onPreviewRequest}
              className="cursor-pointer font-mono text-[9.5px] font-medium text-cyan-300 hover:underline"
            >
              Preview
            </button>
          )}
        </div>

        <div className="flex flex-col gap-2.5">
          {selectedCases.map((caseId) => {
            const label = profileById.get(caseId)?.name ?? caseId.replace(/_/g, ' ')
            const weight = getCaseWeight(caseId)
            const canRemove = selectedCases.length > 1
            return (
              <div key={caseId} className="flex flex-col gap-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="min-w-0 flex-1 truncate text-[11px] font-medium text-ink">
                    {label}
                  </span>
                  <div className="flex shrink-0 items-center gap-1.5">
                    <span className="font-mono text-[10.5px] font-semibold tabular-nums text-accent">
                      {weight.toFixed(1)}×
                    </span>
                    {canRemove && (
                      <button
                        type="button"
                        aria-label={`Remove ${label} goal`}
                        onClick={() => handleToggleCase(caseId)}
                        className="flex size-4 cursor-pointer items-center justify-center rounded text-faint transition-colors hover:bg-white/[0.08] hover:text-ink"
                      >
                        <HugeiconsIcon icon={Cancel01Icon} className="size-3" />
                      </button>
                    )}
                  </div>
                </div>
                <RangeSlider
                  label={`${label} weight`}
                  size="sm"
                  showValue={false}
                  min={0.1}
                  max={5.0}
                  step={0.1}
                  value={weight}
                  onChange={(val) => handleObjectiveWeightChange(caseId, val)}
                />
              </div>
            )
          })}
        </div>

        {/* Compact Combined Reward Preview / Formula Line */}
        <div className="flex items-center justify-between gap-2 border-t border-white/[0.07] pt-2">
          <div className="flex min-w-0 flex-1 items-center gap-1.5">
            <HugeiconsIcon icon={SparklesIcon} className="size-3 shrink-0 text-cyan-400" />
            <span
              className="min-w-0 flex-1 truncate font-mono text-[9.5px] text-cyan-200/90"
              title={`R = ${formulaLine}`}
            >
              R = {formulaLine}
            </span>
          </div>
          {liveTotal !== null && (
            <span
              className={`shrink-0 font-mono text-[10px] font-semibold tabular-nums ${
                liveTotal >= 0 ? 'text-emerald-400' : 'text-rose-400'
              }`}
            >
              {liveTotal >= 0 ? '+' : ''}
              {formatNum(liveTotal, 2)}
            </span>
          )}
        </div>
      </div>
    </div>
  )
}
