import { useId, useState, type ReactNode } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import { ArrowDown01Icon, Cancel01Icon } from '@hugeicons/core-free-icons'

export function SectionLabel({
  title,
  badge,
  action,
}: {
  title: string
  badge?: ReactNode
  action?: ReactNode
}) {
  return (
    <div className="flex items-center justify-between gap-2">
      <div className="flex min-w-0 items-center gap-2">
        <span className="text-[11px] font-semibold tracking-[0.06em] text-muted uppercase">
          {title}
        </span>
        {badge}
      </div>
      {action}
    </div>
  )
}

export function MetricTile({
  label,
  value,
  sub,
  tone = 'default',
  onClick,
  title,
}: {
  label: string
  value: string
  sub?: string
  tone?: 'default' | 'good' | 'warn' | 'danger' | 'accent'
  onClick?: () => void
  title?: string
}) {
  const toneClass =
    tone === 'good'
      ? 'text-emerald-400'
      : tone === 'warn'
        ? 'text-amber-400'
        : tone === 'danger'
          ? 'text-rose-400'
          : tone === 'accent'
            ? 'text-accent'
            : 'text-ink'

  const base =
    'studio-section flex flex-col justify-between rounded-xl px-2.5 py-2 text-left transition-all duration-150'
  const interactive = onClick
    ? 'cursor-pointer hover:border-white/20 hover:bg-white/[0.045] active:scale-[0.98]'
    : ''

  if (onClick) {
    return (
      <button type="button" onClick={onClick} title={title} className={`${base} ${interactive}`}>
        <span className="text-[9.5px] font-medium tracking-[0.05em] text-faint uppercase">
          {label}
        </span>
        <span className={`mt-0.5 font-mono text-[13px] font-semibold leading-tight tabular-nums ${toneClass}`}>
          {value}
        </span>
        {sub && <span className="truncate font-mono text-[9px] text-faint">{sub}</span>}
      </button>
    )
  }

  return (
    <div title={title} className={base}>
      <span className="text-[9.5px] font-medium tracking-[0.05em] text-faint uppercase">
        {label}
      </span>
      <span className={`mt-0.5 font-mono text-[13px] font-semibold leading-tight tabular-nums ${toneClass}`}>
        {value}
      </span>
      {sub && <span className="truncate font-mono text-[9px] text-faint">{sub}</span>}
    </div>
  )
}

export function SegmentedBar<T extends string>({
  value,
  onChange,
  options,
  ariaLabel,
  columns,
}: {
  value: T
  onChange: (next: T) => void
  options: { id: T; label: string; badge?: string | number }[]
  ariaLabel: string
  columns?: number
}) {
  const cols = columns ?? options.length
  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      className="grid gap-1 rounded-xl border border-white/[0.09] bg-white/[0.03] p-1"
      style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}
    >
      {options.map((opt) => {
        const active = opt.id === value
        return (
          <button
            key={opt.id}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => onChange(opt.id)}
            className={`flex min-h-8 cursor-pointer items-center justify-center gap-1 rounded-lg px-1.5 text-[11.5px] font-medium whitespace-nowrap transition-colors duration-150 active:opacity-75 focus-visible:outline-2 focus-visible:outline-accent motion-reduce:transition-none ${
              active
                ? 'bg-ink text-canvas shadow-xs'
                : 'text-muted hover:bg-white/[0.06] hover:text-ink'
            }`}
          >
            <span className="truncate">{opt.label}</span>
            {opt.badge !== undefined && (
              <span
                className={`rounded-full px-1 font-mono text-[9.5px] tabular-nums ${
                  active ? 'bg-canvas/15 text-canvas' : 'bg-white/[0.08] text-faint'
                }`}
              >
                {opt.badge}
              </span>
            )}
          </button>
        )
      })}
    </div>
  )
}

export function CollapsibleSection({
  title,
  subtitle,
  badge,
  defaultOpen = false,
  open: controlledOpen,
  onOpenChange,
  children,
  className = '',
}: {
  title: string
  subtitle?: string
  badge?: ReactNode
  defaultOpen?: boolean
  open?: boolean
  onOpenChange?: (open: boolean) => void
  children: ReactNode
  className?: string
}) {
  const [uncontrolledOpen, setUncontrolledOpen] = useState(defaultOpen)
  const panelId = useId()
  const isOpen = controlledOpen !== undefined ? controlledOpen : uncontrolledOpen
  const toggle = () => {
    const next = !isOpen
    if (controlledOpen === undefined) setUncontrolledOpen(next)
    onOpenChange?.(next)
  }

  return (
    <div className={`studio-section overflow-hidden rounded-xl ${className}`}>
      <button
        type="button"
        aria-expanded={isOpen}
        aria-controls={panelId}
        onClick={toggle}
        className="flex w-full cursor-pointer items-center justify-between gap-2 px-3 py-2.5 text-left transition-colors hover:bg-white/[0.03]"
      >
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <span className="truncate text-[12px] font-semibold tracking-[-0.01em] text-ink">
              {title}
            </span>
            {badge}
          </div>
          {subtitle && (
            <div className="mt-0.5 truncate text-[10.5px] text-faint">{subtitle}</div>
          )}
        </div>
        <HugeiconsIcon
          icon={ArrowDown01Icon}
          className={`size-4 shrink-0 text-faint transition-transform duration-200 ease-[var(--ease-spring)] ${
            isOpen ? 'rotate-180 text-ink' : ''
          }`}
        />
      </button>
      {isOpen && (
        <div
          id={panelId}
          className="flex flex-col gap-3 border-t border-white/[0.07] px-3 py-3"
        >
          {children}
        </div>
      )}
    </div>
  )
}

export function InlineNotice({
  notice,
  onDismiss,
}: {
  notice: { kind: 'success' | 'error' | 'warning'; text: string } | null
  onDismiss: () => void
}) {
  const [expanded, setExpanded] = useState(false)
  const [prevText, setPrevText] = useState<string | null>(null)
  if ((notice?.text ?? null) !== prevText) {
    setPrevText(notice?.text ?? null)
    if (expanded) setExpanded(false)
  }
  if (!notice) return null
  const isLong = notice.text.length > 140
  const displayedText = isLong && !expanded ? `${notice.text.slice(0, 140).trimEnd()}…` : notice.text
  const styles =
    notice.kind === 'error'
      ? 'border-rose-500/35 bg-rose-500/10 text-rose-200'
      : notice.kind === 'warning'
        ? 'border-amber-500/35 bg-amber-500/10 text-amber-200'
        : 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
  return (
    <div
      role={notice.kind === 'error' ? 'alert' : 'status'}
      className={`flex items-start justify-between gap-2 rounded-xl border px-3 py-2 text-[11px] leading-snug ${styles}`}
    >
      <div className="min-w-0 flex-1">
        <div className="max-h-48 overflow-y-auto whitespace-pre-wrap break-words select-text">
          {displayedText}
        </div>
        {isLong && (
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="mt-1 cursor-pointer font-mono text-[10px] font-semibold underline underline-offset-2 opacity-85 hover:opacity-100"
          >
            {expanded ? 'Show less' : 'Show full'}
          </button>
        )}
      </div>
      <button
        type="button"
        onClick={onDismiss}
        aria-label="Dismiss notice"
        className="shrink-0 cursor-pointer rounded p-0.5 opacity-70 transition-opacity hover:opacity-100"
      >
        <HugeiconsIcon icon={Cancel01Icon} className="size-3.5" />
      </button>
    </div>
  )
}

export function StepHeader({
  step,
  title,
  badge,
}: {
  step: number
  title: string
  badge?: ReactNode
}) {
  return (
    <div className="flex items-center justify-between gap-2">
      <div className="flex min-w-0 items-center gap-2">
        <span className="flex size-5 shrink-0 items-center justify-center rounded-full bg-white/[0.09] font-mono text-[10px] font-semibold tabular-nums text-ink">
          {step}
        </span>
        <span className="truncate text-[12px] font-semibold tracking-[-0.01em] text-ink">
          {title}
        </span>
      </div>
      {badge}
    </div>
  )
}
