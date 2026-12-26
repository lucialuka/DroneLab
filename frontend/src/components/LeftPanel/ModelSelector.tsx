import { HugeiconsIcon } from '@hugeicons/react'
import { Alert02Icon, CheckmarkCircle02Icon, Shield01Icon } from '@hugeicons/core-free-icons'
import { StepHeader } from './PanelPrimitives'
import { formatNum } from '@/lib/utils'
import type {
  EdgeHardwareTarget,
  HardwareRealismValidation,
  ModelCatalogEntry,
} from '@/types/dronelab'

export function formatParamSize(count: number, sizeLabel?: string): string {
  if (sizeLabel) return sizeLabel
  if (!Number.isFinite(count) || count <= 0) return '—'
  if (count >= 1e9) return `${(count / 1e9).toFixed(2)}B`
  if (count >= 1e6) return `${Math.round(count / 1e6)}M`
  if (count >= 1e3) return `${Math.round(count / 1e3)}K`
  return String(count)
}

export function estimateModelRequirements(
  model: ModelCatalogEntry,
  precision: EdgeHardwareTarget['precision'],
): { vramMb: number; minTops: number; estLatencyMs: number } {
  const bytesPerParam = precision === 'int8' ? 1.15 : precision === 'fp16' ? 2.15 : 4.2
  const vramMb =
    model.memory_mb ?? Math.max(2, Math.round((model.param_count * bytesPerParam) / (1024 * 1024) + 8))

  // Realistic TOPS demand scales with parameter count & family
  const defaultTops =
    model.min_tops_required ??
    (model.param_count >= 1_200_000_000
      ? 45
      : model.param_count >= 600_000_000
        ? 24
        : model.param_count >= 300_000_000
          ? 14
          : model.param_count >= 150_000
            ? 0.4
            : model.param_count >= 80_000
              ? 0.15
              : 0.02)

  const precisionMult = precision === 'int8' ? 0.65 : precision === 'fp16' ? 1.0 : 1.75
  const minTops = Number((defaultTops * precisionMult).toFixed(2))
  const estLatencyMs = model.est_latency_ms ?? (model.param_count >= 300_000_000 ? 42 : 1.5)
  return { vramMb, minTops, estLatencyMs }
}

export function quickModelFit(
  model: ModelCatalogEntry,
  edge: EdgeHardwareTarget,
): 'compatible' | 'warning' | 'rejected' {
  const { vramMb, minTops } = estimateModelRequirements(model, edge.precision)
  if (vramMb > edge.vram_mb * 0.92 || minTops > edge.tops * 1.05) {
    return 'rejected'
  }
  const periodMs = 1000 / Math.max(1, edge.target_hz)
  const scaledLatencyMs =
    model.param_count >= 300_000_000
      ? (minTops / Math.max(0.05, edge.tops)) * 38
      : (minTops / Math.max(0.05, edge.tops)) * 2.2
  if (scaledLatencyMs > periodMs * 1.5) return 'rejected'
  if (vramMb > edge.vram_mb * 0.7 || minTops > edge.tops * 0.75 || scaledLatencyMs > periodMs * 0.85) {
    return 'warning'
  }
  return 'compatible'
}

export interface ModelSelectorProps {
  models: ModelCatalogEntry[]
  selectedModelId: string
  edgeTarget: EdgeHardwareTarget
  validation: HardwareRealismValidation | null
  busy?: boolean
  onSelectModel: (model: ModelCatalogEntry) => void
}

/**
 * Req #2 & Req #8 — Simple RL Model Selector:
 * Strictly sorted largest-to-smallest by parameter size, with a crisp 1-line
 * description per model and instant inline Hardware Realism validation +
 * rejection alert with 1-click compatible fallback recommendations.
 */
export function ModelSelector({
  models,
  selectedModelId,
  edgeTarget,
  validation,
  busy = false,
  onSelectModel,
}: ModelSelectorProps) {
  // Enforce strict descending order by param_count (largest -> smallest)
  const rankedModels = [...models].sort((a, b) => (b.param_count ?? 0) - (a.param_count ?? 0))

  const rejected = Boolean(validation?.rejected)
  const recommendedModels = (validation?.recommended_model_ids ?? [])
    .map((id) => rankedModels.find((m) => m.model_id === id))
    .filter((m): m is ModelCatalogEntry => Boolean(m))
    .slice(0, 3)

  return (
    <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
      <StepHeader
        step={3}
        title="RL Model"
        badge={
          <span className="font-mono text-[9.5px] text-faint">
            Largest → Smallest ({rankedModels.length})
          </span>
        }
      />

      {/* Hardware Realism Rejection Banner (Req #8) */}
      {rejected && validation && (
        <div
          role="alert"
          className="flex flex-col gap-2 rounded-xl border border-rose-500/45 bg-rose-500/12 p-2.5 text-[11px] leading-snug text-rose-200"
        >
          <div className="flex items-start gap-2">
            <HugeiconsIcon icon={Alert02Icon} className="mt-0.5 size-4 shrink-0 text-rose-400" />
            <div className="min-w-0 flex-1">
              <div className="font-semibold text-rose-100">
                Unrealistic Hardware / Model Pairing Rejected
              </div>
              <p className="mt-0.5 text-[10.5px] text-rose-200/90">{validation.reason}</p>
            </div>
          </div>

          {validation.issues.length > 0 && (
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

          {recommendedModels.length > 0 && (
            <div className="flex flex-col gap-1 border-t border-rose-400/20 pt-1.5">
              <span className="text-[10px] font-medium text-rose-100">
                Switch to compatible model for {edgeTarget.device_name}:
              </span>
              <div className="flex flex-wrap gap-1">
                {recommendedModels.map((rec) => (
                  <button
                    key={rec.model_id}
                    type="button"
                    onClick={() => onSelectModel(rec)}
                    className="cursor-pointer rounded-md border border-emerald-400/40 bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-200 transition-colors hover:bg-emerald-500/25"
                  >
                    {rec.display_name} ({formatParamSize(rec.param_count, rec.size_label)})
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Warning banner when compatible but tight */}
      {!rejected && validation?.status === 'warning' && (
        <div className="flex items-start gap-2 rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-2 text-[10.5px] leading-snug text-amber-200">
          <HugeiconsIcon icon={Shield01Icon} className="mt-0.5 size-3.5 shrink-0 text-amber-400" />
          <span>{validation.reason}</span>
        </div>
      )}

      {/* Simple Ranked Model List (Largest -> Smallest, 1-line description each) */}
      <div className="flex max-h-[272px] flex-col gap-1.5 overflow-y-auto pr-0.5">
        {rankedModels.map((model) => {
          const isSelected = model.model_id === selectedModelId
          const fit = quickModelFit(model, edgeTarget)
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
                  ? fit === 'rejected'
                    ? 'border-rose-500/60 bg-rose-500/12'
                    : 'border-accent/70 bg-accent/12'
                  : fit === 'rejected'
                    ? 'border-white/[0.06] bg-white/[0.015] opacity-70 hover:border-rose-500/35 hover:opacity-100'
                    : 'border-white/[0.08] bg-white/[0.025] hover:border-white/20 hover:bg-white/[0.05]'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-1.5">
                  <span
                    className={`size-1.5 shrink-0 rounded-full ${
                      fit === 'rejected'
                        ? 'bg-rose-400'
                        : fit === 'warning'
                          ? 'bg-amber-400'
                          : 'bg-emerald-400'
                    }`}
                    title={
                      fit === 'rejected'
                        ? `Exceeds ${edgeTarget.device_name} (${edgeTarget.tops} TOPS / ${edgeTarget.vram_mb} MB)`
                        : fit === 'warning'
                          ? 'Tight fit — may throttle or lower Hz'
                          : `Fits ${edgeTarget.device_name}`
                    }
                  />
                  <span className="truncate text-[12px] font-semibold tracking-[-0.01em] text-ink">
                    {model.display_name}
                  </span>
                </div>
                <div className="flex shrink-0 items-center gap-1.5">
                  <span className="rounded-md bg-white/[0.07] px-1.5 py-0.5 font-mono text-[10px] font-semibold tabular-nums text-ink">
                    {sizeTag}
                  </span>
                  {isSelected && (
                    <HugeiconsIcon
                      icon={fit === 'rejected' ? Alert02Icon : CheckmarkCircle02Icon}
                      className={`size-3.5 ${fit === 'rejected' ? 'text-rose-400' : 'text-accent'}`}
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
        })}
      </div>
    </div>
  )
}
