import {
  GlassAccordion,
  GlassAccordionContent,
  GlassAccordionItem,
  GlassAccordionTrigger,
} from '@/components/liquid-glass/glass-accordion'
import { ARCHITECTURE_ITEMS } from '@/data/siteContent'

export function ArchitectureSection() {
  return (
    <section
      id="architecture"
      aria-labelledby="architecture-heading"
      className="relative z-10 px-5 py-24 sm:px-8 sm:py-32"
    >
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-12 sm:gap-14">
        <div className="relative flex max-w-3xl flex-col gap-4">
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
              RL
            </span>
            <span className="font-sans text-[0.95rem] font-medium text-ink-secondary">
              Engine &amp; architecture
            </span>
          </div>
          <h2
            id="architecture-heading"
            className="font-serif text-[clamp(2.25rem,4.4vw,3.6rem)] leading-[1.08] font-normal tracking-[-0.025em] text-ink"
          >
            Designed from physics up, verifiable down to the checksum.
          </h2>
          <p className="font-serif text-[1.2rem] leading-[1.6] text-ink-secondary sm:text-[1.32rem]">
            Inspect how DroneLab couples its fixed-step 6-DoF solver, shared GIS heightfields,
            bathymetric ocean model, online reinforcement learning loop, and desktop packaging.
          </p>
        </div>

        <div className="max-w-4xl">
          <GlassAccordion variant="tiles" defaultValue={['physics']} collapsible>
            {ARCHITECTURE_ITEMS.map((item) => (
              <GlassAccordionItem key={item.id} value={item.id} className="py-2 !text-ink">
                <GlassAccordionTrigger className="!py-4 !font-serif !text-[1.35rem] !leading-[1.25] !font-normal !no-underline hover:!opacity-90 sm:!text-[1.55rem]">
                  <span className="flex flex-col items-start gap-1 pr-4">
                    <span>{item.title}</span>
                    <span className="font-sans text-[0.92rem] font-medium opacity-75">
                      {item.subtitle}
                    </span>
                  </span>
                </GlassAccordionTrigger>
                <GlassAccordionContent className="!pb-5">
                  <div className="flex flex-col gap-4 pt-1">
                    <p className="font-serif text-[1.12rem] leading-[1.65] opacity-90 sm:text-[1.18rem]">
                      {item.body}
                    </p>
                    <ul className="flex flex-col gap-2.5 border-t border-current/12 pt-4">
                      {item.highlights.map((highlight) => (
                        <li
                          key={highlight}
                          className="flex items-start gap-3 font-serif text-[1rem] leading-[1.55] opacity-85"
                        >
                          <span
                            aria-hidden="true"
                            className="mt-2.5 size-1.5 shrink-0 rounded-full bg-accent"
                          />
                          <span>{highlight}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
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
