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
      className="relative z-10 px-5 py-24 sm:px-8 sm:py-32"
    >
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-12 sm:gap-14">
        {/* Editorial header */}
        <div className="relative flex flex-col gap-6">
          <div
            aria-hidden="true"
            className="pointer-events-none absolute -inset-x-6 -inset-y-6 -z-10 rounded-[32px]"
            style={{
              background:
                'radial-gradient(ellipse 80% 85% at 28% 45%, color-mix(in srgb, var(--color-canvas) 84%, transparent) 0%, color-mix(in srgb, var(--color-canvas) 48%, transparent) 60%, transparent 100%)',
            }}
          />
          <div className="flex max-w-3xl flex-col gap-4">
            <div className="flex items-center gap-3">
              <span className="inline-flex items-center rounded-full bg-[#a64a2a] px-3 py-1 font-sans text-[0.875rem] leading-none font-semibold text-[#faf6ed] dark:bg-[#d97757] dark:text-[#000000]">
                3D
              </span>
              <span className="font-sans text-[0.95rem] font-medium text-ink-secondary">
                Live studio walkthrough
              </span>
            </div>
            <h2
              id="demo-heading"
              className="font-serif text-[clamp(2.25rem,4.4vw,3.6rem)] leading-[1.08] font-normal tracking-[-0.025em] text-ink"
            >
              See the full studio in motion.
            </h2>
            <p className="font-serif text-[1.2rem] leading-[1.6] text-ink-secondary sm:text-[1.32rem]">
              From part-level airframe editing to spinning the 3D Earth, flying Monterey Canyon,
              and watching reinforcement learning curves converge in real time.
            </p>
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

        {/* Main 16:10 showcase stage */}
        <GlassCard live className="overflow-hidden p-3 !text-ink sm:p-5">
          <div className="flex flex-col gap-5">
            <div className="group relative aspect-[16/10] w-full overflow-hidden rounded-[20px] bg-black/85">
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

            <div className="flex flex-col gap-2 px-1.5 pb-1 sm:flex-row sm:items-baseline sm:justify-between sm:gap-8">
              <div className="flex flex-col gap-1.5">
                <h3 className="font-serif text-[1.45rem] leading-[1.2] font-normal sm:text-[1.65rem]">
                  {activeItem.title}
                </h3>
                <p className="max-w-3xl font-serif text-[1.1rem] leading-[1.58] opacity-85 sm:text-[1.18rem]">
                  {activeItem.caption}
                </p>
              </div>
              <span className="shrink-0 font-sans text-[0.95rem] font-medium tabular-nums opacity-75">
                {String(activeIndex + 1).padStart(2, '0')} / {String(SHOWCASE_ITEMS.length).padStart(2, '0')}
              </span>
            </div>
          </div>
        </GlassCard>

        {/* Full-screen GlassDialog lightbox inspector */}
        <GlassDialog open={lightboxOpen} onOpenChange={setLightboxOpen}>
          <GlassDialogContent className="!w-[min(72rem,calc(100vw-2rem))] !rounded-[28px] !p-4 !text-ink sm:!p-6">
            <div className="flex items-start justify-between gap-4">
              <div className="flex flex-col gap-1.5">
                <GlassDialogTitle className="!font-serif !text-[1.5rem] !leading-[1.2] !font-normal sm:!text-[1.8rem]">
                  {activeItem.title}
                </GlassDialogTitle>
                <GlassDialogDescription className="!mt-0 !font-serif !text-[1.05rem] !leading-[1.5] !opacity-85">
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

        {/* 6-metric strip */}
        <div
          aria-label="DroneLab platform numbers"
          className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3"
        >
          {METRICS.map((metric) => (
            <GlassCard key={metric.label} live className="p-6 !text-ink sm:p-7">
              <div className="flex flex-col gap-2">
                <span className="font-serif text-[2.6rem] leading-none font-normal tracking-[-0.03em] tabular-nums sm:text-[3.1rem]">
                  {metric.value}
                </span>
                <span className="font-sans text-[1rem] font-semibold">
                  {metric.label}
                </span>
                <p className="font-serif text-[1rem] leading-[1.5] opacity-80">
                  {metric.detail}
                </p>
              </div>
            </GlassCard>
          ))}
        </div>
      </div>
    </section>
  )
}

export default DemoShowcaseSection
