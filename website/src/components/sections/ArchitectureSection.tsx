import {
  GlassAccordion,
  GlassAccordionContent,
  GlassAccordionItem,
  GlassAccordionTrigger,
} from '@/components/liquid-glass/glass-accordion'
import { SystemArchitectureVisual } from '@/components/sections/SystemArchitectureVisual'
import { ARCHITECTURE_ITEMS } from '@/data/siteContent'

export function ArchitectureSection() {
  return (
    <section
      id="architecture"
      aria-labelledby="architecture-heading"
      className="relative z-10 px-5 py-20 sm:px-8 sm:py-28"
    >
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-10 sm:gap-12">
        {/* Compact header — zero intro paragraph */}
        <div className="relative flex max-w-3xl flex-col gap-3">
          <div
            aria-hidden="true"
            className="pointer-events-none absolute -inset-x-6 -inset-y-6 -z-10 rounded-[32px]"
            style={{
              background:
                'radial-gradient(ellipse 84% 88% at 32% 45%, color-mix(in srgb, var(--color-canvas) 84%, transparent) 0%, color-mix(in srgb, var(--color-canvas) 48%, transparent) 60%, transparent 100%)',
            }}
          />
          <div className="flex items-center gap-3">
            <span className="inline-flex items-center rounded-full bg-[#a64a2a] px-3 py-1 font-sans text-[0.875rem] leading-none font-semibold text-[#faf6ed] dark:bg-[#d97757] dark:text-[#000000]">
              Engine
            </span>
            <span className="font-sans text-[0.95rem] font-medium text-ink-secondary">
              6-DoF · GIS · RL
            </span>
          </div>
          <h2
            id="architecture-heading"
            className="font-serif text-[clamp(2.25rem,4.4vw,3.5rem)] leading-[1.06] font-normal tracking-[-0.025em] text-ink"
          >
            Physics to policy.
          </h2>
        </div>

        {/* Full-width interactive system dataflow diagram */}
        <SystemArchitectureVisual />

        {/* Compact 4-item spec accordion (starts collapsed) */}
        <div className="max-w-4xl">
          <GlassAccordion variant="tiles" collapsible>
            {ARCHITECTURE_ITEMS.map((item) => (
              <GlassAccordionItem key={item.id} value={item.id} className="py-2 !text-ink">
                <GlassAccordionTrigger className="!py-4 !font-serif !text-[1.35rem] !leading-[1.25] !font-normal !no-underline hover:!opacity-90 sm:!text-[1.5rem]">
                  <span className="flex flex-col items-start gap-1 pr-4">
                    <span>{item.title}</span>
                    <span className="font-mono text-[0.8125rem] font-medium opacity-75">
                      {item.subtitle}
                    </span>
                  </span>
                </GlassAccordionTrigger>
                <GlassAccordionContent className="!pb-5">
                  <dl className="grid grid-cols-1 gap-4 border-t border-current/12 pt-4 sm:grid-cols-2">
                    {item.specs.map((spec) => (
                      <div key={spec.k} className="flex flex-col gap-1">
                        <dt className="font-mono text-[0.8125rem] leading-none font-medium opacity-75">
                          {spec.k}
                        </dt>
                        <dd className="font-serif text-[1.08rem] leading-[1.35]">
                          {spec.v}
                        </dd>
                      </div>
                    ))}
                  </dl>
                </GlassAccordionContent>
              </GlassAccordionItem>
            ))}
          </GlassAccordion>
        </div>
      </div>
    </section>
  )
}

export default ArchitectureSection
