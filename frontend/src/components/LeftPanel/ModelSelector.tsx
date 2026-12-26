import { useMemo, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import { Alert02Icon, CheckmarkCircle02Icon, Shield01Icon } from '@hugeicons/core-free-icons'
import { StepHeader } from './PanelPrimitives'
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

type FitFilter = 'all' | 'fit' | 'barely_fit'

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
    label: 'Barely Fit',
  },
  not_fit: {
    pill: 'border-rose-400/40 bg-rose-500/12 text-rose-300',
    dot: 'bg-rose-400',
    label: 'Not Fit',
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
 * Req #2 & Req #8 — HuggingFace-style 3-level Fit / Barely Fit / Not Fit RL Model Selector.
 * Strictly sorted largest-to-smallest by parameter size with instant compatibility badges,
 * count summary, filter pills, non-blocking Barely Fit advisories, and Not Fit switch cards.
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
  const [fitFilter, setFitFilter] = useState<FitFilter>('all')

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
        const label =
          level === 'fit' ? 'Fit' : level === 'barely_fit' ? 'Barely Fit' : 'Not Fit'
        const r = remote.fit_ratios
        const fit: ModelFitEvaluation = {
          ...localFit,
          level,
          label:
            (remote.fit_label === 'Fit' ||
            remote.fit_label === 'Barely Fit' ||
            remote.fit_label === 'Not Fit'
              ? remote.fit_label
              : label),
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

  const counts = useMemo(() => {
    let fit = 0
    let barelyFit = 0
    let notFit = 0
    for (const item of evaluatedModels) {
      if (item.fit.level === 'fit') fit += 1
      else if (item.fit.level === 'barely_fit') barelyFit += 1
      else notFit += 1
    }
    return { fit, barelyFit, notFit }
  }, [evaluatedModels])

  const visibleModels = useMemo(() => {
    if (fitFilter === 'all') return evaluatedModels
    return evaluatedModels.filter((item) => item.fit.level === fitFilter)
  }, [evaluatedModels, fitFilter])

  const selectedEntry = useMemo(
    () => evaluatedModels.find((item) => item.model.model_id === selectedModelId) ?? null,
    [evaluatedModels, selectedModelId],
  )

  const effectiveLevel: FitLevel =
    validation?.fit_level === 'fit' ||
    validation?.fit_level === 'barely_fit' ||
    validation?.fit_level === 'not_fit'
      ? validation.fit_level
      : validation?.rejected
        ? 'not_fit'
        : validation?.status === 'warning'
          ? 'barely_fit'
          : selectedEntry?.fit.level ?? 'fit'

  const isNotFit = effectiveLevel === 'not_fit'
  const isBarelyFit = effectiveLevel === 'barely_fit'

  const switchCandidates = useMemo(() => {
    const byId = new Map(evaluatedModels.map((item) => [item.model.model_id, item]))
    const picked: { model: ModelCatalogEntry; fit: ModelFitEvaluation }[] = []
    const seen = new Set<string>([selectedModelId])

    for (const recId of validation?.recommended_model_ids ?? []) {
      if (seen.has(recId)) continue
      const match = byId.get(recId)
      if (match && match.fit.level !== 'not_fit') {
        picked.push(match)
        seen.add(recId)
      }
    }

    // Ensure at least a couple Fit / Barely Fit switches are offered even without backend hints
    const fitFallbacks = evaluatedModels.filter((i) => !seen.has(i.model.model_id) && i.fit.level === 'fit')
    const barelyFallbacks = evaluatedModels.filter(
      (i) => !seen.has(i.model.model_id) && i.fit.level === 'barely_fit',
    )
    for (const item of [...fitFallbacks.slice(0, 2), ...barelyFallbacks.slice(0, 1)]) {
      if (picked.length >= 4) break
      picked.push(item)
      seen.add(item.model.model_id)
    }

    return picked
      .sort((a, b) => (a.fit.level === b.fit.level ? 0 : a.fit.level === 'fit' ? -1 : 1))
      .slice(0, 4)
  }, [evaluatedModels, selectedModelId, validation?.recommended_model_ids])

  const selectedRatios = validation?.fit_ratios
  const selectedFitMetrics = selectedEntry?.fit

  return (
    <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
      <StepHeader
        step={3}
        title="RL Model"
        badge={
          <span className="font-mono text-[9.5px] text-faint">
            Largest → Smallest ({evaluatedModels.length})
          </span>
        }
      />

      {/* HuggingFace-style 3-Tier Compatibility Summary + Filter Pills */}
      <div className="flex flex-wrap items-center justify-between gap-1.5 rounded-lg border border-white/[0.07] bg-white/[0.02] px-2 py-1.5">
        <div className="flex items-center gap-2 font-mono text-[9.5px] tabular-nums">
          <span className="inline-flex items-center gap-1 text-emerald-300">
            <span className="size-1.5 rounded-full bg-emerald-400" />
            {counts.fit} Fit
          </span>
          <span className="text-faint">·</span>
          <span className="inline-flex items-center gap-1 text-amber-300">
            <span className="size-1.5 rounded-full bg-amber-400" />
            {counts.barelyFit} Barely Fit
          </span>
          <span className="text-faint">·</span>
          <span className="inline-flex items-center gap-1 text-rose-300">
            <span className="size-1.5 rounded-full bg-rose-400" />
            {counts.notFit} Not Fit
          </span>
        </div>
        <div className="flex items-center gap-1" role="group" aria-label="Filter models by fit">
          {(
            [
              { id: 'all', label: 'All' },
              { id: 'fit', label: 'Fit' },
              { id: 'barely_fit', label: 'Barely Fit' },
            ] as const
          ).map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => setFitFilter(opt.id)}
              className={`cursor-pointer rounded-md border px-1.5 py-0.5 text-[9.5px] font-medium transition-colors ${
                fitFilter === opt.id
                  ? opt.id === 'fit'
                    ? 'border-emerald-400/50 bg-emerald-500/18 text-emerald-200'
                    : opt.id === 'barely_fit'
                      ? 'border-amber-400/50 bg-amber-500/18 text-amber-200'
                      : 'border-white/25 bg-white/[0.12] text-ink'
                  : 'border-transparent bg-white/[0.03] text-muted hover:text-ink'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Not Fit Card with bottleneck metrics and 1-click Fit / Barely Fit switches */}
      {isNotFit && (validation || selectedFitMetrics) && (
        <div
          role="alert"
          className="flex flex-col gap-2 rounded-xl border border-rose-500/45 bg-rose-500/12 p-2.5 text-[11px] leading-snug text-rose-200"
        >
          <div className="flex items-start gap-2">
            <HugeiconsIcon icon={Alert02Icon} className="mt-0.5 size-4 shrink-0 text-rose-400" />
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-1.5 font-semibold text-rose-100">
                <span>Not Fit for {edgeTarget.device_name}</span>
                <span className="rounded-full border border-rose-400/40 bg-rose-500/20 px-1.5 py-0.2 font-mono text-[9px] text-rose-200">
                  Blocked
                </span>
              </div>
              <p className="mt-0.5 text-[10.5px] text-rose-200/90">
                {validation?.reason || selectedFitMetrics?.reason}
              </p>
            </div>
          </div>

          {validation && validation.issues.length > 0 && (
            <div className="flex flex-col gap-1 border-t border-rose-400/20 pt-1.5 font-mono text-[9.5px]">
              {validation.issues.slice(0, 3).map((iss, idx) => (
                <div key={`${iss.code}_${idx}`} className="flex items-center justify-between gap-2">
                  <span className="truncate text-rose-200/85">{iss.metric}</span>
                  <span className="shrink-0 text-rose-100">
                    {iss.required !== undefined && iss.available !== undefined
                      ? `needs ${iss.required} · has ${iss.available}`
                      : iss.message}
                  </span>
                </div>
              ))}
            </div>
          )}

          {switchCandidates.length > 0 && (
            <div className="flex flex-col gap-1 border-t border-rose-400/20 pt-1.5">
              <span className="text-[10px] font-medium text-rose-100">
                1-click switch for {edgeTarget.device_name}:
              </span>
              <div className="flex flex-wrap gap-1">
                {switchCandidates.map(({ model: rec, fit: recFit }) => (
                  <button
                    key={rec.model_id}
                    type="button"
                    onClick={() => onSelectModel(rec)}
                    className={`inline-flex cursor-pointer items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[9.5px] font-semibold transition-colors ${
                      recFit.level === 'fit'
                        ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25'
                        : 'border-amber-400/40 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25'
                    }`}
                  >
                    <span
                      className={`size-1.5 rounded-full ${
                        recFit.level === 'fit' ? 'bg-emerald-400' : 'bg-amber-400'
                      }`}
                    />
                    <span>{rec.display_name}</span>
                    <span className="opacity-75">
                      {formatParamSize(rec.param_count, rec.size_label)} · {recFit.label}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Barely Fit Advisory Callout (does NOT block training!) */}
      {isBarelyFit && (
        <div className="flex flex-col gap-1.5 rounded-xl border border-amber-500/40 bg-amber-500/10 px-2.5 py-2 text-[10.5px] leading-snug text-amber-100">
          <div className="flex items-start gap-2">
            <HugeiconsIcon icon={Shield01Icon} className="mt-0.5 size-3.5 shrink-0 text-amber-400" />
            <div className="min-w-0 flex-1">
              <div className="flex items-center justify-between gap-2 font-semibold text-amber-100">
                <span>Barely Fit on {edgeTarget.device_name}</span>
                <span className="rounded-full border border-amber-400/35 bg-amber-500/18 px-1.5 py-0.2 font-mono text-[9px] text-amber-200">
                  Training Allowed
                </span>
              </div>
              <p className="mt-0.5 text-[10px] text-amber-200/90">
                {validation?.warnings?.[0] ||
                  selectedFitMetrics?.warnings[0] ||
                  validation?.reason ||
                  selectedFitMetrics?.reason}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 border-t border-amber-400/20 pt-1.5 font-mono text-[9px] text-amber-200/90">
            {(() => {
              const vramR = selectedRatios?.vram_ratio ?? selectedFitMetrics?.vramRatio ?? 0
              const topsR = selectedRatios?.tops_ratio ?? selectedFitMetrics?.topsRatio ?? 0
              const latR = selectedRatios?.latency_ratio ?? selectedFitMetrics?.latencyRatio ?? 0
              const tdpR = selectedRatios?.tdp_ratio ?? selectedFitMetrics?.tdpRatio ?? 0
              return (
                <>
                  <span className={vramR > 0.7 ? 'font-semibold text-amber-100' : 'opacity-75'}>
                    VRAM {Math.round(vramR * 100)}%
                  </span>
                  <span>·</span>
                  <span className={topsR > 0.85 ? 'font-semibold text-amber-100' : 'opacity-75'}>
                    TOPS {topsR.toFixed(2)}×
                  </span>
                  <span>·</span>
                  <span
                    className={
                      latR > (selectedFitMetrics?.isLLM ? 4.0 : 1.0)
                        ? 'font-semibold text-amber-100'
                        : 'opacity-75'
                    }
                  >
                    Latency {latR.toFixed(2)}×
                  </span>
                  {tdpR > 0 && (
                    <>
                      <span>·</span>
                      <span className={tdpR > 1.0 ? 'font-semibold text-amber-100' : 'opacity-75'}>
                        TDP {tdpR.toFixed(2)}×
                      </span>
                    </>
                  )}
                </>
              )
            })()}
          </div>
          <p className="text-[9.5px] text-amber-200/80">
            Tip: switch precision to INT8 or lower control Hz / use strided inference for extra headroom.
          </p>
        </div>
      )}

      {/* Ranked Model List (Largest -> Smallest, HuggingFace 3-tier pill on every row) */}
      <div className="flex max-h-[280px] flex-col gap-1.5 overflow-y-auto pr-0.5">
        {visibleModels.length === 0 ? (
          <div className="rounded-lg border border-dashed border-white/12 px-3 py-4 text-center text-[10.5px] text-faint">
            No {fitFilter === 'fit' ? 'Fit' : 'Barely Fit'} models for {edgeTarget.device_name}.{' '}
            <button
              type="button"
              onClick={() => setFitFilter('all')}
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
                    ? fit.level === 'not_fit'
                      ? 'border-rose-500/60 bg-rose-500/12'
                      : fit.level === 'barely_fit'
                        ? 'border-amber-400/60 bg-amber-500/12'
                        : 'border-accent/70 bg-accent/12'
                    : fit.level === 'not_fit'
                      ? 'border-white/[0.06] bg-white/[0.015] opacity-75 hover:border-rose-500/35 hover:opacity-100'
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
                        icon={
                          fit.level === 'not_fit'
                            ? Alert02Icon
                            : fit.level === 'barely_fit'
                              ? Shield01Icon
                              : CheckmarkCircle02Icon
                        }
                        className={`size-3.5 ${
                          fit.level === 'not_fit'
                            ? 'text-rose-400'
                            : fit.level === 'barely_fit'
                              ? 'text-amber-400'
                              : 'text-accent'
                        }`}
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
                      : `${reqs.vramMb}MB`}{' '}
                    · {reqs.minTops < 1 ? `${reqs.minTops}` : Math.round(reqs.minTops)}T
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
