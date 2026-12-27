import { useMemo, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import { CheckmarkCircle02Icon } from '@hugeicons/core-free-icons'
import {
  estimateModelRequirements,
  evaluateModelFitLevel,
  formatParamSize,
  type FitLevel,
  type HardwareRealismValidationWithFit,
  type ModelFitEvaluation,
} from './realismEngine'
import { formatNum } from '@/lib/utils'
import type {
  EdgeHardwareTarget,
  ModelCatalogEntry,
  RobotSpec,
} from '@/types/dronelab'

export { estimateModelRequirements, formatParamSize }

export function quickModelFit(
  model: ModelCatalogEntry,
  edge: EdgeHardwareTarget,
  robot?: RobotSpec,
): 'compatible' | 'warning' | 'rejected' {
  const res = evaluateModelFitLevel(model, edge, robot)
  if (res.level === 'not_fit') return 'rejected'
  if (res.level === 'barely_fit') return 'warning'
  return 'compatible'
}

const FIT_BADGE_STYLE: Record<
  FitLevel,
  { pill: string; dot: string; label: string }
> = {
  fit: {
    pill: 'border-emerald-400/35 bg-emerald-500/12 text-emerald-300',
    dot: 'bg-emerald-400',
    label: 'Fit',
  },
  barely_fit: {
    pill: 'border-amber-400/40 bg-amber-500/12 text-amber-300',
    dot: 'bg-amber-400',
    label: 'Tight',
  },
  not_fit: {
    pill: 'border-white/15 bg-white/[0.06] text-muted',
    dot: 'bg-rose-400/80',
    label: 'Heavy',
  },
}

export interface ModelSelectorProps {
  models: ModelCatalogEntry[]
  selectedModelId: string
  edgeTarget: EdgeHardwareTarget
  robot?: RobotSpec
  controlHz?: number
  backendDeviceName?: string | null
  validation: HardwareRealismValidationWithFit | null
  busy?: boolean
  onSelectModel: (model: ModelCatalogEntry) => void
}

type ModelWithBackendFit = ModelCatalogEntry & {
  fit_level?: FitLevel
  fit_label?: string
  fit_ratios?: Record<string, number>
  warnings?: string[]
  compatibility_reason?: string
}

function isFitLevel(val: unknown): val is FitLevel {
  return val === 'fit' || val === 'barely_fit' || val === 'not_fit'
}

/**
 * Req #9 — Clean ranked RL Model selector with compact informational
 * Fit / Tight / Heavy badges (never blocking training).
 */
export function ModelSelector({
  models,
  selectedModelId,
  edgeTarget,
  robot,
  controlHz,
  backendDeviceName,
  validation,
  busy = false,
  onSelectModel,
}: ModelSelectorProps) {
  const [onlyFit, setOnlyFit] = useState(false)

  const backendFitMatchesDevice =
    !backendDeviceName ||
    backendDeviceName.trim().toLowerCase() === edgeTarget.device_name.trim().toLowerCase()

  const evaluatedModels = useMemo(() => {
    const sorted = [...models].sort((a, b) => (b.param_count ?? 0) - (a.param_count ?? 0))
    return sorted.map((model) => {
      const localFit = evaluateModelFitLevel(model, edgeTarget, robot, controlHz)
      const remote = model as ModelWithBackendFit
      if (backendFitMatchesDevice && isFitLevel(remote.fit_level)) {
        const level = remote.fit_level
        const r = remote.fit_ratios
        const fit: ModelFitEvaluation = {
          ...localFit,
          level,
          label:
            level === 'fit' ? 'Fit' : level === 'barely_fit' ? 'Barely Fit' : 'Not Fit',
          reason: remote.compatibility_reason || localFit.reason,
          vramRatio: typeof r?.vram_ratio === 'number' ? r.vram_ratio : localFit.vramRatio,
          topsRatio: typeof r?.tops_ratio === 'number' ? r.tops_ratio : localFit.topsRatio,
          latencyRatio: typeof r?.latency_ratio === 'number' ? r.latency_ratio : localFit.latencyRatio,
          tdpRatio: typeof r?.tdp_ratio === 'number' ? r.tdp_ratio : localFit.tdpRatio,
          warnings: Array.isArray(remote.warnings) ? remote.warnings : localFit.warnings,
        }
        return { model, fit }
      }
      return { model, fit: localFit }
    })
  }, [models, edgeTarget, robot, controlHz, backendFitMatchesDevice])

  const visibleModels = useMemo(
    () => (onlyFit ? evaluatedModels.filter((item) => item.fit.level === 'fit') : evaluatedModels),
    [evaluatedModels, onlyFit],
  )

  const selectedEntry = useMemo(
    () => evaluatedModels.find((item) => item.model.model_id === selectedModelId) ?? null,
    [evaluatedModels, selectedModelId],
  )

  const effectiveLevel: FitLevel =
    validation?.fit_level === 'fit' ||
    validation?.fit_level === 'barely_fit' ||
    validation?.fit_level === 'not_fit'
      ? validation.fit_level
      : selectedEntry?.fit.level ?? 'fit'

  return (
    <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[12px] font-semibold tracking-[-0.01em] text-ink">
          RL Model
        </span>
        <div className="flex items-center gap-1" role="group" aria-label="Filter models">
          <button
            type="button"
            onClick={() => setOnlyFit(false)}
            className={`cursor-pointer rounded-md border px-1.5 py-0.5 font-mono text-[9.5px] font-medium transition-colors ${
              !onlyFit
                ? 'border-white/25 bg-white/[0.12] text-ink'
                : 'border-transparent bg-white/[0.03] text-muted hover:text-ink'
            }`}
          >
            All ({evaluatedModels.length})
          </button>
          <button
            type="button"
            onClick={() => setOnlyFit(true)}
            className={`cursor-pointer rounded-md border px-1.5 py-0.5 font-mono text-[9.5px] font-medium transition-colors ${
              onlyFit
                ? 'border-emerald-400/50 bg-emerald-500/18 text-emerald-200'
                : 'border-transparent bg-white/[0.03] text-muted hover:text-ink'
            }`}
          >
            Fit
          </button>
        </div>
      </div>

      {effectiveLevel !== 'fit' && selectedEntry && (
        <div className="rounded-lg border border-white/[0.08] bg-white/[0.03] px-2.5 py-1.5 text-[10.5px] text-muted">
          {effectiveLevel === 'not_fit' ? 'Heavy' : 'Tight'} for{' '}
          <span className="text-ink">{edgeTarget.device_name}</span> — training is still enabled.
        </div>
      )}

      {/* Ranked Model List (Largest -> Smallest) */}
      <div className="flex max-h-[260px] flex-col gap-1.5 overflow-y-auto pr-0.5">
        {visibleModels.length === 0 ? (
          <div className="rounded-lg border border-dashed border-white/12 px-3 py-4 text-center text-[10.5px] text-faint">
            No Fit models for {edgeTarget.device_name}.{' '}
            <button
              type="button"
              onClick={() => setOnlyFit(false)}
              className="cursor-pointer font-medium text-accent hover:underline"
            >
              Show all
            </button>
          </div>
        ) : (
          visibleModels.map(({ model, fit }) => {
            const isSelected = model.model_id === selectedModelId
            const badgeStyle = FIT_BADGE_STYLE[fit.level]
            const sizeTag = formatParamSize(model.param_count, model.size_label)
            const summary = model.one_line_summary || model.description
            const reqs = estimateModelRequirements(model, edgeTarget.precision)

            return (
              <button
                key={model.model_id}
                type="button"
                disabled={busy}
                onClick={() => onSelectModel(model)}
                className={`group flex w-full cursor-pointer flex-col gap-1 rounded-xl border px-2.5 py-2 text-left transition-all duration-150 ${
                  isSelected
                    ? 'border-accent/70 bg-accent/12'
                    : 'border-white/[0.08] bg-white/[0.025] hover:border-white/20 hover:bg-white/[0.05]'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-1.5">
                    <span className="truncate text-[12px] font-semibold tracking-[-0.01em] text-ink">
                      {model.display_name}
                    </span>
                    <span
                      className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-1.5 py-0.2 font-mono text-[9px] font-semibold ${badgeStyle.pill}`}
                      title={fit.reason}
                    >
                      <span className={`size-1.5 rounded-full ${badgeStyle.dot}`} />
                      {badgeStyle.label}
                    </span>
                  </div>
                  <div className="flex shrink-0 items-center gap-1.5">
                    <span className="rounded-md bg-white/[0.07] px-1.5 py-0.5 font-mono text-[10px] font-semibold tabular-nums text-ink">
                      {sizeTag}
                    </span>
                    {isSelected && (
                      <HugeiconsIcon
                        icon={CheckmarkCircle02Icon}
                        className="size-3.5 text-accent"
                      />
                    )}
                  </div>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <p className="min-w-0 flex-1 truncate text-[10.5px] text-muted" title={summary}>
                    {summary}
                  </p>
                  <span className="shrink-0 font-mono text-[9px] tabular-nums text-faint">
                    {reqs.vramMb >= 1024
                      ? `${formatNum(reqs.vramMb / 1024, 1)}GB`
                      : `${reqs.vramMb}MB`}
                  </span>
                </div>
              </button>
            )
          })
        )}
      </div>
    </div>
  )
}
