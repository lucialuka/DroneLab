import { Cancel01Icon, Maximize01Icon } from '@hugeicons/core-free-icons'
import { HugeiconsIcon } from '@hugeicons/react'
import { useState } from 'react'

import {
  GlassButton,
  GlassCard,
  GlassTabs,
} from '@/components/liquid-glass'
import {
  GlassDialog,
  GlassDialogClose,
  GlassDialogContent,
  GlassDialogDescription,
  GlassDialogFooter,
  GlassDialogTitle,
} from '@/components/liquid-glass/glass-dialog'
import { METRICS, SHOWCASE_ITEMS, type ShowcaseItem } from '@/data/siteContent'

type ShowcaseId = ShowcaseItem['id']

const SHOWCASE_TAB_OPTIONS = SHOWCASE_ITEMS.map((item) => ({
  value: item.id,
  label: item.label,
}))

export function DemoShowcaseSection() {
  const [activeId, setActiveId] = useState<ShowcaseId>('demo')
  const [lightboxOpen, setLightboxOpen] = useState(false)

  const activeIndex = SHOWCASE_ITEMS.findIndex((item) => item.id === activeId)
  const activeItem = SHOWCASE_ITEMS[activeIndex >= 0 ? activeIndex : 0]
  const assetSrc = `${import.meta.env.BASE_URL}${activeItem.src}`

  const stepItem = (delta: -1 | 1) => {
    const nextIndex = (activeIndex + delta + SHOWCASE_ITEMS.length) % SHOWCASE_ITEMS.length
    setActiveId(SHOWCASE_ITEMS[nextIndex].id)
  }

  return (
    <section
      id="demo"
      aria-labelledby="demo-heading"
      className="relative z-10 px-5 py-20 sm:px-8 sm:py-28"
    >
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-10 sm:gap-12">
        {/* Compact visual header */}
        <div className="relative flex flex-col gap-5">
          <div
            aria-hidden="true"
            className="pointer-events-none absolute -inset-x-6 -inset-y-6 -z-10 rounded-[32px]"
            style={{
              background:
                'radial-gradient(ellipse 80% 85% at 28% 45%, color-mix(in srgb, var(--color-canvas) 84%, transparent) 0%, color-mix(in srgb, var(--color-canvas) 48%, transparent) 60%, transparent 100%)',
            }}
          />
          <div className="flex flex-col gap-3">
            <div className="flex items-center gap-3">
              <span className="inline-flex items-center rounded-full bg-[#a64a2a] px-3 py-1 font-sans text-[0.875rem] leading-none font-semibold text-[#faf6ed] dark:bg-[#d97757] dark:text-[#000000]">
                3D
              </span>
              <span className="font-sans text-[0.95rem] font-medium text-ink-secondary">
                Studio walkthrough
              </span>
            </div>
            <h2
              id="demo-heading"
              className="font-serif text-[clamp(2.25rem,4.4vw,3.5rem)] leading-[1.06] font-normal tracking-[-0.025em] text-ink"
            >
              Studio in motion.
            </h2>
          </div>

          <div className="max-w-full overflow-x-auto pb-1">
            <GlassTabs<ShowcaseId>
              aria-label="DroneLab showcase views"
              size="lg"
              value={activeId}
              onValueChange={setActiveId}
              options={SHOWCASE_TAB_OPTIONS}
              className="font-sans"
            />
          </div>
        </div>

        {/* Main 16:10 showcase stage + 6-tile thumbnail filmstrip */}
        <GlassCard live className="overflow-hidden p-3 !text-ink sm:p-5">
          <div className="flex flex-col gap-4 sm:gap-5">
            <div className="group relative aspect-[16/10] w-full overflow-hidden rounded-[20px] bg-black/90">
              <img
                key={activeItem.id}
                src={assetSrc}
                alt={activeItem.alt}
                loading={activeItem.id === 'demo' ? 'eager' : 'lazy'}
                decoding="async"
                className="h-full w-full object-cover object-center transition-opacity duration-300"
              />

              <button
                type="button"
                onClick={() => setLightboxOpen(true)}
                aria-label={`Inspect ${activeItem.title} in full view`}
                className="absolute inset-0 cursor-zoom-in outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent"
              />

              <div className="pointer-events-none absolute right-3 bottom-3 sm:right-4 sm:bottom-4">
                <GlassButton
                  size="md"
                  onClick={() => setLightboxOpen(true)}
                  icon={<HugeiconsIcon icon={Maximize01Icon} strokeWidth={1.8} />}
                  className="pointer-events-auto font-sans"
                >
                  Inspect
                </GlassButton>
              </div>
            </div>

            {/* Single-line technical caption */}
            <div className="flex flex-col gap-1 px-1 sm:flex-row sm:items-baseline sm:justify-between sm:gap-6">
              <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
                <h3 className="font-serif text-[1.4rem] leading-[1.2] font-normal sm:text-[1.55rem]">
                  {activeItem.title}
                </h3>
                <span className="font-mono text-[0.875rem] opacity-80">
                  {activeItem.caption}
                </span>
              </div>
              <span className="shrink-0 font-mono text-[0.875rem] font-medium tabular-nums opacity-75">
                {String(activeIndex + 1).padStart(2, '0')} / {String(SHOWCASE_ITEMS.length).padStart(2, '0')}
              </span>
            </div>

            {/* 6-tile thumbnail filmstrip */}
            <div
              role="group"
              aria-label="Showcase thumbnails"
              className="grid grid-cols-3 gap-2.5 sm:grid-cols-6 sm:gap-3"
            >
              {SHOWCASE_ITEMS.map((item) => {
                const isActive = item.id === activeItem.id
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setActiveId(item.id)}
                    aria-pressed={isActive}
                    aria-label={`View ${item.title}`}
                    className={`group/thumb flex cursor-pointer flex-col gap-1.5 rounded-xl p-1 text-left transition-opacity outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                      isActive ? 'opacity-100' : 'opacity-72 hover:opacity-100'
                    }`}
                  >
                    <div
                      className={`relative aspect-[16/10] w-full overflow-hidden rounded-lg bg-black/90 transition-[box-shadow,transform] duration-200 ${
                        isActive
                          ? 'ring-2 ring-accent ring-offset-2 ring-offset-transparent'
                          : 'border border-current/15 group-hover/thumb:scale-[1.02] motion-reduce:group-hover/thumb:scale-100'
                      }`}
                    >
                      <img
                        src={`${import.meta.env.BASE_URL}${item.src}`}
                        alt=""
                        loading="lazy"
                        decoding="async"
                        className="h-full w-full object-cover object-center"
                      />
                    </div>
                    <span
                      className={`truncate px-0.5 font-sans text-[0.8125rem] leading-tight ${
                        isActive ? 'font-semibold' : 'font-medium opacity-85'
                      }`}
                    >
                      {item.label}
                    </span>
                  </button>
                )
              })}
            </div>
          </div>
        </GlassCard>

        {/* Full-screen GlassDialog lightbox inspector */}
        <GlassDialog open={lightboxOpen} onOpenChange={setLightboxOpen}>
          <GlassDialogContent className="!w-[min(72rem,calc(100vw-2rem))] !rounded-[28px] !p-4 !text-ink sm:!p-6">
            <div className="flex items-start justify-between gap-4">
              <div className="flex flex-col gap-1">
                <GlassDialogTitle className="!font-serif !text-[1.5rem] !leading-[1.2] !font-normal sm:!text-[1.8rem]">
                  {activeItem.title}
                </GlassDialogTitle>
                <GlassDialogDescription className="!mt-0 !font-mono !text-[0.875rem] !leading-[1.4] !opacity-80">
                  {activeItem.caption}
                </GlassDialogDescription>
              </div>
              <GlassDialogClose
                aria-label="Close preview"
                className="!h-10 !w-10 shrink-0 !px-0"
              >
                <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.8} className="size-4" />
              </GlassDialogClose>
            </div>

            <div className="min-h-0 overflow-hidden rounded-[20px] bg-black/90">
              <img
                src={assetSrc}
                alt={activeItem.alt}
                className="max-h-[68vh] w-full object-contain"
              />
            </div>

            <GlassDialogFooter stack={false} className="!mx-0 !mt-0 justify-between">
              <div className="flex flex-wrap items-center gap-2 !grow-0 !basis-auto">
                <GlassButton
                  size="md"
                  onClick={() => stepItem(-1)}
                  className="font-sans"
                >
                  Previous
                </GlassButton>
                <GlassButton
                  size="md"
                  onClick={() => stepItem(1)}
                  className="font-sans"
                >
                  Next
                </GlassButton>
              </div>
              <GlassDialogClose variant="quiet" className="!grow-0 !basis-auto font-sans">
                Done
              </GlassDialogClose>
            </GlassDialogFooter>
          </GlassDialogContent>
        </GlassDialog>

        {/* Compact 6-metric strip */}
        <div
          aria-label="DroneLab platform numbers"
          className="grid grid-cols-2 gap-3.5 sm:grid-cols-3 lg:grid-cols-6"
        >
          {METRICS.map((metric) => (
            <GlassCard key={metric.label} live className="p-5 !text-ink">
              <div className="flex flex-col gap-1.5">
                <span className="font-serif text-[2.1rem] leading-none font-normal tracking-[-0.03em] tabular-nums sm:text-[2.45rem]">
                  {metric.value}
                </span>
                <span className="font-sans text-[0.95rem] font-semibold">
                  {metric.label}
                </span>
                <span className="font-mono text-[0.8125rem] leading-tight opacity-78">
                  {metric.detail}
                </span>
              </div>
            </GlassCard>
          ))}
        </div>
      </div>
    </section>
  )
}

export default DemoShowcaseSection
