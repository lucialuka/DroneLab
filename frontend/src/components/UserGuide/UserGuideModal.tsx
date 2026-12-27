import { useEffect, useMemo, useRef, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  AlertCircleIcon,
  ArrowLeft01Icon,
  ArrowRight01Icon,
  Award01Icon,
  BatteryFullIcon,
  BookOpen01Icon,
  Cancel01Icon,
  CheckmarkCircle02Icon,
  Copy01Icon,
  CpuIcon,
  DroneIcon,
  Globe02Icon,
  KeyboardIcon,
  McpServerIcon,
  Rocket01Icon,
  Search01Icon,
  ServerStack01Icon,
  SparklesIcon,
  ThermometerWarmIcon,
} from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import {
  GUIDE_CHAPTERS,
  type GuideActionTarget,
  type GuideCardItem,
  type GuideChapter,
  type GuideChapterId,
  type GuideCodeTab,
} from './guideContent'

interface UserGuideModalProps {
  open: boolean
  initialChapter?: GuideChapterId
  onClose: () => void
  onNavigateAction?: (target: GuideActionTarget) => void
}

const CHAPTER_ICONS: Record<GuideChapterId, typeof Rocket01Icon> = {
  'quick-start': Rocket01Icon,
  'drone-catalog': DroneIcon,
  'battery-thermal': BatteryFullIcon,
  'world-earth': Globe02Icon,
  'rl-compute': CpuIcon,
  'reward-models': Award01Icon,
  'remote-ssh': ServerStack01Icon,
  'lucia-mcp': McpServerIcon,
}

const CARD_TONES: Record<NonNullable<GuideCardItem['tone']>, string> = {
  default: 'border-white/[0.09] bg-white/[0.03]',
  emerald: 'border-emerald-400/25 bg-emerald-500/[0.06]',
  amber: 'border-amber-400/25 bg-amber-500/[0.06]',
  rose: 'border-rose-400/25 bg-rose-500/[0.06]',
  cyan: 'border-cyan-400/25 bg-cyan-500/[0.06]',
  accent: 'border-[#d97757]/30 bg-[#d97757]/[0.07]',
}

const TAG_TONES: Record<NonNullable<GuideCardItem['tone']>, string> = {
  default: 'bg-white/[0.08] text-muted',
  emerald: 'bg-emerald-500/15 text-emerald-300',
  amber: 'bg-amber-500/15 text-amber-300',
  rose: 'bg-rose-500/15 text-rose-300',
  cyan: 'bg-cyan-500/15 text-cyan-300',
  accent: 'bg-[#d97757]/15 text-accent',
}

const ROW_TONE_DOT: Record<string, string> = {
  default: 'bg-white/40',
  emerald: 'bg-emerald-400',
  amber: 'bg-amber-400',
  rose: 'bg-rose-400',
  cyan: 'bg-cyan-400',
}

const FLIGHT_INTERCEPT_CODES = new Set([
  'KeyW',
  'KeyA',
  'KeyS',
  'KeyD',
  'KeyQ',
  'KeyE',
  'KeyM',
  'KeyH',
  'KeyR',
  'KeyB',
  'Space',
  'ArrowUp',
  'ArrowDown',
  'ArrowLeft',
  'ArrowRight',
])

function CodeSnippetTabs({
  caption,
  tabs,
}: {
  caption: string
  tabs: GuideCodeTab[]
}) {
  const [activeId, setActiveId] = useState(tabs[0]?.id ?? '')
  const [copied, setCopied] = useState(false)
  const copyTimerRef = useRef<number | null>(null)

  const currentTab = tabs.find((t) => t.id === activeId) ?? tabs[0]

  useEffect(() => {
    setCopied(false)
  }, [activeId])

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current)
    }
  }, [])

  const handleCopy = async () => {
    if (!currentTab) return
    try {
      await navigator.clipboard.writeText(currentTab.code)
      setCopied(true)
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current)
      copyTimerRef.current = window.setTimeout(() => setCopied(false), 2000)
    } catch {
      // Fallback copy via textarea for restricted webviews
      const ta = document.createElement('textarea')
      ta.value = currentTab.code
      ta.style.position = 'fixed'
      ta.style.opacity = '0'
      document.body.appendChild(ta)
      ta.select()
      try {
        document.execCommand('copy')
        setCopied(true)
        if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current)
        copyTimerRef.current = window.setTimeout(() => setCopied(false), 2000)
      } finally {
        document.body.removeChild(ta)
      }
    }
  }

  if (!currentTab) return null

  return (
    <div className="overflow-hidden rounded-2xl border border-white/[0.1] bg-black/40">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] bg-white/[0.03] px-3.5 py-2">
        <div className="flex flex-wrap items-center gap-1">
          {tabs.map((tab) => {
            const active = tab.id === currentTab.id
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveId(tab.id)}
                className={`cursor-pointer rounded-lg px-2.5 py-1 text-[11.5px] font-medium transition-colors duration-150 ${
                  active
                    ? 'bg-ink text-black shadow-xs'
                    : 'text-muted hover:bg-white/[0.07] hover:text-ink'
                }`}
              >
                {tab.label}
              </button>
            )
          })}
        </div>

        <button
          type="button"
          onClick={() => void handleCopy()}
          className={`inline-flex cursor-pointer items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] font-medium transition-colors duration-150 ${
            copied
              ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-300'
              : 'border-white/[0.12] bg-white/[0.05] text-ink hover:bg-white/[0.11]'
          }`}
        >
          <HugeiconsIcon
            icon={copied ? CheckmarkCircle02Icon : Copy01Icon}
            className="size-3.5"
          />
          {copied ? 'Copied' : 'Copy snippet'}
        </button>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 border-b border-white/[0.06] px-3.5 py-1.5 text-[10.5px] text-faint">
        <span className="shrink-0 font-medium">{caption}</span>
        <span className="truncate font-mono text-muted" title={currentTab.filename}>
          {currentTab.filename}
        </span>
      </div>

      <pre className="overflow-x-auto p-3.5 font-mono text-[11.5px] leading-[1.55] text-ink/90">
        <code>{currentTab.code}</code>
      </pre>

      {currentTab.note && (
        <div className="border-t border-white/[0.06] bg-white/[0.02] px-3.5 py-2 text-[11px] text-muted">
          {currentTab.note}
        </div>
      )}
    </div>
  )
}

export function UserGuideModal({
  open,
  initialChapter = 'quick-start',
  onClose,
  onNavigateAction,
}: UserGuideModalProps) {
  const [rendered, setRendered] = useState(open)
  const [visible, setVisible] = useState(false)
  const [activeId, setActiveId] = useState<GuideChapterId>(initialChapter)
  const [visitedIds, setVisitedIds] = useState<Set<GuideChapterId>>(
    () => new Set([initialChapter]),
  )
  const [searchQuery, setSearchQuery] = useState('')

  const contentScrollRef = useRef<HTMLDivElement>(null)
  const dialogRef = useRef<HTMLDivElement>(null)
  const previousFocusRef = useRef<HTMLElement | null>(null)

  // Sync mount/unmount with smooth spring enter & symmetric exit
  useEffect(() => {
    if (open) {
      previousFocusRef.current =
        document.activeElement instanceof HTMLElement ? document.activeElement : null
      setRendered(true)
      setActiveId(initialChapter)
      setVisitedIds((prev) => {
        const next = new Set(prev)
        next.add(initialChapter)
        return next
      })
      const raf = window.requestAnimationFrame(() => {
        setVisible(true)
      })
      return () => window.cancelAnimationFrame(raf)
    }

    setVisible(false)
    const timer = window.setTimeout(() => {
      setRendered(false)
      previousFocusRef.current?.focus?.()
    }, 220)
    return () => window.clearTimeout(timer)
  }, [open, initialChapter])

  // Focus dialog surface on open
  useEffect(() => {
    if (open && visible) {
      dialogRef.current?.focus({ preventScroll: true })
    }
  }, [open, visible])

  const filteredChapters = useMemo<GuideChapter[]>(() => {
    const q = searchQuery.trim().toLowerCase()
    if (!q) return GUIDE_CHAPTERS
    return GUIDE_CHAPTERS.filter((ch) => {
      const hay = [
        ch.title,
        ch.shortTitle,
        ch.subtitle,
        ch.category,
        ...ch.highlights,
        ...(ch.steps?.flatMap((s) => [s.title, s.detail]) ?? []),
        ...(ch.cards?.flatMap((c) => [c.title, c.body, c.tag ?? '']) ?? []),
        ...(ch.table?.rows.flatMap((r) => [r.col1, r.col2, r.col3]) ?? []),
        ...(ch.shortcuts?.flatMap((s) => [s.keys, s.action]) ?? []),
        ch.callout?.title ?? '',
        ch.callout?.body ?? '',
      ]
        .join(' ')
        .toLowerCase()
      return hay.includes(q)
    })
  }, [searchQuery])

  const activeIndex = useMemo(() => {
    const idx = GUIDE_CHAPTERS.findIndex((c) => c.id === activeId)
    return idx >= 0 ? idx : 0
  }, [activeId])

  const activeChapter = GUIDE_CHAPTERS[activeIndex] ?? GUIDE_CHAPTERS[0]
  const prevChapter = activeIndex > 0 ? GUIDE_CHAPTERS[activeIndex - 1] : null
  const nextChapter =
    activeIndex < GUIDE_CHAPTERS.length - 1 ? GUIDE_CHAPTERS[activeIndex + 1] : null

  const selectChapter = (id: GuideChapterId) => {
    setActiveId(id)
    setVisitedIds((prev) => {
      if (prev.has(id)) return prev
      const next = new Set(prev)
      next.add(id)
      return next
    })
    if (contentScrollRef.current) {
      contentScrollRef.current.scrollTo({ top: 0, behavior: 'smooth' })
    }
  }

  // Capture-phase keyboard handling: Esc, Left/Right arrows, 1-8 jump, AND isolate drone flight keys!
  useEffect(() => {
    if (!open) return

    const onKeyDownCapture = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      const inInput =
        target instanceof HTMLElement &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.isContentEditable)

      if (e.key === 'Escape') {
        e.preventDefault()
        e.stopImmediatePropagation()
        onClose()
        return
      }

      if (inInput) {
        // Still isolate from global flight keys if needed (useKeyboardControl ignores INPUT)
        return
      }

      if (e.key === 'ArrowRight') {
        e.preventDefault()
        e.stopImmediatePropagation()
        if (nextChapter) selectChapter(nextChapter.id)
        return
      }

      if (e.key === 'ArrowLeft') {
        e.preventDefault()
        e.stopImmediatePropagation()
        if (prevChapter) selectChapter(prevChapter.id)
        return
      }

      if (!e.metaKey && !e.ctrlKey && !e.altKey && e.key >= '1' && e.key <= '8') {
        const idx = Number(e.key) - 1
        const targetCh = GUIDE_CHAPTERS[idx]
        if (targetCh) {
          e.preventDefault()
          e.stopImmediatePropagation()
          selectChapter(targetCh.id)
          return
        }
      }

      // Prevent background drone flight / reset / incident hotkeys from firing while reading guide
      if (FLIGHT_INTERCEPT_CODES.has(e.code)) {
        e.stopImmediatePropagation()
      }
    }

    window.addEventListener('keydown', onKeyDownCapture, true)
    return () => window.removeEventListener('keydown', onKeyDownCapture, true)
  }, [open, onClose, prevChapter, nextChapter])

  if (!rendered) return null

  const ActiveIcon = CHAPTER_ICONS[activeChapter.id] ?? BookOpen01Icon
  const progressPct = Math.round((visitedIds.size / GUIDE_CHAPTERS.length) * 100)

  return (
    <div
      className="user-guide-overlay fixed inset-0 z-50 flex items-center justify-center p-3 sm:p-5"
      role="presentation"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
      style={{
        backgroundColor: visible ? 'rgba(0, 0, 0, 0.56)' : 'rgba(0, 0, 0, 0)',
        backdropFilter: visible ? 'blur(12px)' : 'blur(0px)',
        transition: 'background-color 240ms ease, backdrop-filter 260ms ease',
      }}
    >
      <style>{`
        .user-guide-sheet {
          transition:
            transform 340ms cubic-bezier(0.22, 1, 0.36, 1),
            opacity 220ms ease,
            filter 280ms ease;
        }
        .user-guide-scroll {
          mask-image: linear-gradient(
            to bottom,
            transparent 0px,
            black 14px,
            black calc(100% - 18px),
            transparent 100%
          );
          -webkit-mask-image: linear-gradient(
            to bottom,
            transparent 0px,
            black 14px,
            black calc(100% - 18px),
            transparent 100%
          );
        }
        @media (prefers-reduced-motion: reduce) {
          .user-guide-overlay,
          .user-guide-sheet {
            transition: opacity 160ms ease !important;
            transform: none !important;
            filter: none !important;
          }
        }
        @media (prefers-reduced-transparency: reduce) {
          .user-guide-overlay {
            backdrop-filter: none !important;
          }
          .user-guide-sheet {
            background: var(--color-panel) !important;
            backdrop-filter: none !important;
          }
        }
        @media (prefers-contrast: more) {
          .user-guide-sheet {
            border-color: color-mix(in srgb, var(--color-white) 38%, transparent) !important;
          }
        }
      `}</style>

      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="dronelab-guide-title"
        tabIndex={-1}
        className="user-guide-sheet flex h-[min(86vh,740px)] w-full max-w-[980px] flex-col overflow-hidden rounded-3xl border outline-none md:flex-row"
        style={{
          opacity: visible ? 1 : 0,
          transform: visible ? 'translateY(0px) scale(1)' : 'translateY(10px) scale(0.968)',
          filter: visible ? 'blur(0px)' : 'blur(4px)',
          borderColor: 'color-mix(in srgb, var(--color-white) 13%, transparent)',
          background: 'color-mix(in srgb, var(--color-panel) 90%, transparent)',
          backdropFilter: 'blur(34px) saturate(185%)',
          boxShadow:
            'inset 0 1px 0 color-mix(in srgb, var(--color-white) 12%, transparent), 0 32px 84px -18px rgba(0, 0, 0, 0.72)',
        }}
      >
        {/* Left Navigation Rail (Chapter Wayfinding) */}
        <aside
          className="flex shrink-0 flex-col border-b md:w-[258px] md:border-r md:border-b-0"
          style={{
            borderColor: 'color-mix(in srgb, var(--color-white) 9%, transparent)',
            background: 'color-mix(in srgb, var(--color-canvas) 44%, transparent)',
          }}
        >
          {/* Guide Title & Progress */}
          <div className="flex items-center justify-between gap-2 px-4 pt-4 pb-3">
            <div className="flex items-center gap-2.5">
              <div
                className="flex size-8 items-center justify-center rounded-xl border"
                style={{
                  borderColor: 'color-mix(in srgb, var(--color-accent) 34%, transparent)',
                  background: 'color-mix(in srgb, var(--color-accent) 14%, transparent)',
                  color: 'var(--color-accent)',
                }}
              >
                <HugeiconsIcon icon={BookOpen01Icon} className="size-4" />
              </div>
              <div>
                <div className="font-serif-display text-[15px] leading-tight tracking-tight text-ink">
                  DroneLab Guide <span className="font-mono text-[10px] text-faint">v{__DRONELAB_VERSION__}</span>
                </div>
                <div className="font-mono text-[10px] tracking-wide text-faint">
                  {visitedIds.size}/{GUIDE_CHAPTERS.length} chapters · {progressPct}%
                </div>
              </div>
            </div>

            <button
              type="button"
              onClick={onClose}
              aria-label="Close User Guide"
              className="flex size-7 cursor-pointer items-center justify-center rounded-full border border-white/[0.08] bg-white/[0.04] text-muted transition-colors hover:bg-white/[0.1] hover:text-ink md:hidden"
            >
              <HugeiconsIcon icon={Cancel01Icon} className="size-3.5" />
            </button>
          </div>

          {/* Chapter Progress Hairline */}
          <div className="px-4 pb-3">
            <div className="h-1 w-full overflow-hidden rounded-full bg-white/[0.08]">
              <div
                className="h-full rounded-full transition-[width] duration-300"
                style={{
                  width: `${progressPct}%`,
                  background: 'var(--color-accent)',
                }}
              />
            </div>
          </div>

          {/* Search Filter */}
          <div className="px-3 pb-2.5">
            <div className="relative">
              <HugeiconsIcon
                icon={Search01Icon}
                className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-faint"
              />
              <input
                type="search"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search guide, BMS, SSH, MCP…"
                aria-label="Search User Guide chapters"
                className="studio-input h-8 w-full rounded-xl pl-8 pr-3 text-[12px]"
              />
            </div>
          </div>

          {/* Chapter List (Horizontal scrollable pills on small viewports, vertical rail on desktop) */}
          <nav
            aria-label="Guide chapters"
            className="flex flex-1 gap-1 overflow-x-auto px-2.5 pb-3 md:flex-col md:overflow-x-hidden md:overflow-y-auto"
          >
            {filteredChapters.map((ch) => {
              const Icon = CHAPTER_ICONS[ch.id] ?? BookOpen01Icon
              const isActive = ch.id === activeChapter.id
              const isVisited = visitedIds.has(ch.id)
              return (
                <button
                  key={ch.id}
                  type="button"
                  onClick={() => selectChapter(ch.id)}
                  aria-current={isActive ? 'step' : undefined}
                  className={`group flex shrink-0 cursor-pointer items-center gap-2.5 rounded-xl px-2.5 py-2 text-left transition-colors duration-150 md:w-full ${
                    isActive
                      ? 'border border-white/[0.14] bg-white/[0.11] text-ink shadow-xs'
                      : 'border border-transparent text-muted hover:bg-white/[0.05] hover:text-ink'
                  }`}
                >
                  <span
                    className={`flex size-6 shrink-0 items-center justify-center rounded-lg text-[11px] transition-colors ${
                      isActive
                        ? 'bg-ink text-black'
                        : 'bg-white/[0.06] text-muted group-hover:text-ink'
                    }`}
                  >
                    <HugeiconsIcon icon={Icon} className="size-3.5" />
                  </span>

                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5">
                      <span className="font-mono text-[10px] text-faint">0{ch.number}</span>
                      <span className="truncate text-[12.5px] font-medium leading-tight">
                        {ch.shortTitle}
                      </span>
                    </div>
                    <div className="hidden truncate text-[10.5px] text-faint md:block">
                      {ch.category}
                    </div>
                  </div>

                  {isVisited && !isActive && (
                    <span
                      aria-hidden
                      className="hidden size-1.5 shrink-0 rounded-full bg-emerald-400/75 md:inline-block"
                    />
                  )}
                </button>
              )
            })}

            {filteredChapters.length === 0 && (
              <div className="px-3 py-6 text-center text-[12px] text-faint">
                No chapters matching “{searchQuery}”.
              </div>
            )}
          </nav>

          {/* Rail Footer Keyboard Hints */}
          <div className="hidden items-center justify-between border-t border-white/[0.07] px-3.5 py-2.5 font-mono text-[10px] text-faint md:flex">
            <span className="inline-flex items-center gap-1">
              <kbd className="rounded border border-white/15 bg-white/[0.06] px-1 py-0.5 text-[9px] text-muted">
                ←
              </kbd>
              <kbd className="rounded border border-white/15 bg-white/[0.06] px-1 py-0.5 text-[9px] text-muted">
                →
              </kbd>
              <span>Navigate</span>
            </span>
            <span className="inline-flex items-center gap-1">
              <kbd className="rounded border border-white/15 bg-white/[0.06] px-1 py-0.5 text-[9px] text-muted">
                1–8
              </kbd>
              <span>Jump</span>
            </span>
            <span className="inline-flex items-center gap-1">
              <kbd className="rounded border border-white/15 bg-white/[0.06] px-1 py-0.5 text-[9px] text-muted">
                Esc
              </kbd>
              <span>Close</span>
            </span>
          </div>
        </aside>

        {/* Right Main Content Column */}
        <div className="flex min-h-0 min-w-0 flex-1 flex-col">
          {/* Chapter Header */}
          <div className="flex shrink-0 items-start justify-between gap-4 border-b border-white/[0.08] px-6 pt-5 pb-4">
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2 text-[11px]">
                <span className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.1] bg-white/[0.05] px-2.5 py-0.5 font-mono text-[10px] font-medium text-ink">
                  <HugeiconsIcon icon={ActiveIcon} className="size-3 text-accent" />
                  Chapter {activeChapter.number} of {GUIDE_CHAPTERS.length}
                </span>
                <span className="text-faint">·</span>
                <span className="font-medium text-muted">{activeChapter.category}</span>
                <span className="text-faint">·</span>
                <span className="font-mono text-[10.5px] text-faint">
                  {activeChapter.readTime} read
                </span>
              </div>

              <h2
                id="dronelab-guide-title"
                className="font-serif-display mt-2 text-[22px] leading-[1.15] tracking-[-0.02em] text-ink sm:text-[25px]"
              >
                {activeChapter.title}
              </h2>

              <p className="mt-1.5 max-w-2xl text-[13.5px] leading-[1.55] text-muted">
                {activeChapter.subtitle}
              </p>

              <div className="mt-2.5 flex flex-wrap gap-1.5">
                {activeChapter.highlights.map((tag) => (
                  <span
                    key={tag}
                    className="rounded-full border border-white/[0.08] bg-white/[0.03] px-2.5 py-0.5 text-[10.5px] font-medium text-muted"
                  >
                    {tag}
                  </span>
                ))}
              </div>
            </div>

            <button
              type="button"
              onClick={onClose}
              aria-label="Close User Guide"
              title="Close (Esc)"
              className="hidden size-8 shrink-0 cursor-pointer items-center justify-center rounded-full border border-white/[0.1] bg-white/[0.05] text-muted transition-colors duration-150 hover:border-white/[0.2] hover:bg-white/[0.12] hover:text-ink md:flex"
            >
              <HugeiconsIcon icon={Cancel01Icon} className="size-4" />
            </button>
          </div>

          {/* Scrollable Chapter Body with Apple Scroll-Edge Fade */}
          <div
            ref={contentScrollRef}
            className="user-guide-scroll min-h-0 flex-1 space-y-5 overflow-y-auto px-6 py-5"
          >
            {/* Numbered Steps */}
            {activeChapter.steps && activeChapter.steps.length > 0 && (
              <section className="space-y-2.5">
                {activeChapter.steps.map((step, idx) => (
                  <div
                    key={step.title}
                    className="flex items-start gap-3.5 rounded-2xl border border-white/[0.09] bg-white/[0.03] p-4"
                  >
                    <div className="flex size-7 shrink-0 items-center justify-center rounded-full border border-white/[0.14] bg-white/[0.08] font-mono text-[11.5px] font-semibold text-ink">
                      {idx + 1}
                    </div>
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <h3 className="font-sans text-[13.5px] font-semibold tracking-[-0.01em] text-ink">
                          {step.title}
                        </h3>
                        {step.badge && (
                          <span className="rounded-full bg-white/[0.07] px-2 py-0.5 font-mono text-[10px] font-medium text-muted">
                            {step.badge}
                          </span>
                        )}
                      </div>
                      <p className="mt-1 text-[12.5px] leading-[1.58] text-muted">{step.detail}</p>
                    </div>
                  </div>
                ))}
              </section>
            )}

            {/* Concept Cards Grid */}
            {activeChapter.cards && activeChapter.cards.length > 0 && (
              <section className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                {activeChapter.cards.map((card) => {
                  const tone = card.tone ?? 'default'
                  return (
                    <div
                      key={card.title}
                      className={`flex flex-col rounded-2xl border p-4 ${CARD_TONES[tone]}`}
                    >
                      {card.tag && (
                        <span
                          className={`mb-2 w-fit rounded-full px-2 py-0.5 font-mono text-[9.5px] font-semibold tracking-wide ${TAG_TONES[tone]}`}
                        >
                          {card.tag}
                        </span>
                      )}
                      <h3 className="font-sans text-[13.5px] leading-snug font-semibold tracking-[-0.01em] text-ink">
                        {card.title}
                      </h3>
                      <p className="mt-1.5 text-[12.5px] leading-[1.58] text-muted">{card.body}</p>
                    </div>
                  )
                })}
              </section>
            )}

            {/* Keyboard Shortcuts Grid */}
            {activeChapter.shortcuts && activeChapter.shortcuts.length > 0 && (
              <section className="rounded-2xl border border-white/[0.09] bg-white/[0.025] p-4">
                <div className="mb-3 flex items-center gap-2 text-[12px] font-semibold text-ink">
                  <HugeiconsIcon icon={KeyboardIcon} className="size-4 text-accent" />
                  <span>3D Viewport & Live Flight Shortcuts</span>
                </div>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {activeChapter.shortcuts.map((sc) => (
                    <div
                      key={sc.keys}
                      className="flex items-center justify-between gap-3 rounded-xl border border-white/[0.07] bg-white/[0.03] px-3 py-2"
                    >
                      <div className="min-w-0">
                        <div className="text-[12px] font-medium text-ink">{sc.action}</div>
                        {sc.note && <div className="text-[10.5px] text-faint">{sc.note}</div>}
                      </div>
                      <kbd className="shrink-0 rounded-lg border border-white/[0.15] bg-white/[0.08] px-2 py-1 font-mono text-[10.5px] font-semibold text-ink">
                        {sc.keys}
                      </kbd>
                    </div>
                  ))}
                </div>
              </section>
            )}

            {/* Reference Table */}
            {activeChapter.table && (
              <section className="overflow-hidden rounded-2xl border border-white/[0.09] bg-white/[0.02]">
                <div className="border-b border-white/[0.08] bg-white/[0.03] px-4 py-2.5 text-[12px] font-semibold text-ink">
                  {activeChapter.table.caption}
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-left text-[12px]">
                    <thead>
                      <tr className="border-b border-white/[0.07] text-[10.5px] font-semibold tracking-wider text-faint uppercase">
                        <th className="px-4 py-2">{activeChapter.table.headers[0]}</th>
                        <th className="px-4 py-2">{activeChapter.table.headers[1]}</th>
                        <th className="px-4 py-2">{activeChapter.table.headers[2]}</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/[0.06]">
                      {activeChapter.table.rows.map((row) => (
                        <tr key={row.col1} className="hover:bg-white/[0.025]">
                          <td className="px-4 py-2.5 font-medium text-ink whitespace-nowrap">
                            <span className="inline-flex items-center gap-2">
                              <span
                                className={`size-1.5 rounded-full ${
                                  ROW_TONE_DOT[row.tone ?? 'default'] ?? ROW_TONE_DOT.default
                                }`}
                              />
                              {row.col1}
                            </span>
                          </td>
                          <td className="px-4 py-2.5 text-muted">{row.col2}</td>
                          <td className="px-4 py-2.5 text-muted">{row.col3}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}

            {/* Copyable Code Snippets (MCP Server Configs) */}
            {activeChapter.codeTabs && (
              <section>
                <CodeSnippetTabs
                  caption={activeChapter.codeTabs.caption}
                  tabs={activeChapter.codeTabs.tabs}
                />
              </section>
            )}

            {/* Callout */}
            {activeChapter.callout && (
              <section
                className={`flex items-start gap-3 rounded-2xl border p-4 ${
                  activeChapter.callout.tone === 'warning'
                    ? 'border-amber-400/30 bg-amber-500/[0.07]'
                    : activeChapter.callout.tone === 'sim2real'
                      ? 'border-cyan-400/30 bg-cyan-500/[0.07]'
                      : 'border-[#d97757]/30 bg-[#d97757]/[0.07]'
                }`}
              >
                <HugeiconsIcon
                  icon={
                    activeChapter.callout.tone === 'warning'
                      ? AlertCircleIcon
                      : activeChapter.callout.tone === 'sim2real'
                        ? ThermometerWarmIcon
                        : SparklesIcon
                  }
                  className={`mt-0.5 size-4 shrink-0 ${
                    activeChapter.callout.tone === 'warning'
                      ? 'text-amber-300'
                      : activeChapter.callout.tone === 'sim2real'
                        ? 'text-cyan-300'
                        : 'text-accent'
                  }`}
                />
                <div className="min-w-0">
                  <div className="text-[12.5px] font-semibold text-ink">
                    {activeChapter.callout.title}
                  </div>
                  <p className="mt-0.5 text-[12px] leading-[1.55] text-muted">
                    {activeChapter.callout.body}
                  </p>
                </div>
              </section>
            )}

            {/* Interactive Jump Action */}
            {activeChapter.action && onNavigateAction && (
              <section className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/[0.11] bg-white/[0.04] px-4 py-3">
                <div className="min-w-0">
                  <div className="text-[12.5px] font-semibold text-ink">Ready to try it?</div>
                  <div className="text-[11.5px] text-muted">
                    {activeChapter.action.description}
                  </div>
                </div>
                <GlassButton
                  size="sm"
                  material="tinted"
                  onClick={() => {
                    onNavigateAction(activeChapter.action!.target)
                    onClose()
                  }}
                  icon={<HugeiconsIcon icon={ArrowRight01Icon} />}
                  iconPosition="end"
                  className="rounded-full border-ink bg-ink px-4 text-black"
                >
                  {activeChapter.action.label}
                </GlassButton>
              </section>
            )}
          </div>

          {/* Sticky Wayfinding Footer */}
          <div className="flex shrink-0 items-center justify-between gap-3 border-t border-white/[0.08] px-5 py-3">
            <GlassButton
              size="sm"
              material="tinted"
              disabled={!prevChapter}
              onClick={() => prevChapter && selectChapter(prevChapter.id)}
              icon={<HugeiconsIcon icon={ArrowLeft01Icon} />}
              iconPosition="start"
              className="rounded-full bg-white/[0.05] text-ink"
            >
              <span className="hidden sm:inline">
                {prevChapter ? prevChapter.shortTitle : 'Previous'}
              </span>
              <span className="sm:hidden">Back</span>
            </GlassButton>

            {/* Step Dots */}
            <div className="flex items-center gap-1.5" aria-label="Chapter progress">
              {GUIDE_CHAPTERS.map((ch) => {
                const active = ch.id === activeChapter.id
                return (
                  <button
                    key={ch.id}
                    type="button"
                    onClick={() => selectChapter(ch.id)}
                    aria-label={`Jump to chapter ${ch.number}: ${ch.shortTitle}`}
                    title={`${ch.number}. ${ch.shortTitle}`}
                    className={`h-1.5 cursor-pointer rounded-full transition-all duration-200 ${
                      active
                        ? 'w-5 bg-ink'
                        : visitedIds.has(ch.id)
                          ? 'w-1.5 bg-white/40 hover:bg-white/65'
                          : 'w-1.5 bg-white/18 hover:bg-white/40'
                    }`}
                  />
                )
              })}
            </div>

            {nextChapter ? (
              <GlassButton
                size="sm"
                material="tinted"
                onClick={() => selectChapter(nextChapter.id)}
                icon={<HugeiconsIcon icon={ArrowRight01Icon} />}
                iconPosition="end"
                className="rounded-full border-ink bg-ink text-black"
              >
                <span className="hidden sm:inline">Next: {nextChapter.shortTitle}</span>
                <span className="sm:hidden">Next</span>
              </GlassButton>
            ) : (
              <GlassButton
                size="sm"
                material="tinted"
                onClick={onClose}
                icon={<HugeiconsIcon icon={CheckmarkCircle02Icon} />}
                iconPosition="end"
                className="rounded-full border-ink bg-ink text-black"
              >
                Start Flying
              </GlassButton>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
