import {
  AiMagicIcon,
  CompassIcon,
  CpuIcon,
  DroneIcon,
  Globe02Icon,
  KeyboardIcon,
  WaterEnergyIcon,
} from '@hugeicons/core-free-icons'
import { HugeiconsIcon, type IconSvgElement } from '@hugeicons/react'

import { GlassCard } from '@/components/liquid-glass'
import { CAPABILITIES, FLIGHT_CONTROLS } from '@/data/siteContent'

const CAPABILITY_ICONS: Record<string, IconSvgElement> = {
  'airframe-studio': DroneIcon,
  'real-world-playgrounds': Globe02Icon,
  'marine-surveys': WaterEnergyIcon,
  'lucia-copilot': AiMagicIcon,
  'rl-training': CpuIcon,
  'onboard-supervisor': CompassIcon,
}

export function CapabilitiesSection() {
  return (
    <section
      id="capabilities"
      aria-labelledby="capabilities-heading"
      className="relative z-10 px-5 py-24 sm:px-8 sm:py-32"
    >
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-12 sm:gap-16">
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
              Marine
            </span>
            <span className="font-sans text-[0.95rem] font-medium text-ink-secondary">
              Air, ground, legged, and underwater
            </span>
          </div>
          <h2
            id="capabilities-heading"
            className="font-serif text-[clamp(2.25rem,4.4vw,3.6rem)] leading-[1.08] font-normal tracking-[-0.025em] text-ink"
          >
            Built for serious simulation across every domain.
          </h2>
          <p className="font-serif text-[1.2rem] leading-[1.6] text-ink-secondary sm:text-[1.32rem]">
            One cohesive workspace connects multi-domain CAD imports, real-world heightfields,
            bathymetric ocean surveys, AI-assisted design, and reproducible RL training.
          </p>
        </div>

        {/* 2×3 / 3×2 editorial capability cards */}
        <div className="grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-3">
          {CAPABILITIES.map((cap) => {
            const icon = CAPABILITY_ICONS[cap.id] ?? DroneIcon
            return (
              <GlassCard key={cap.id} live className="flex h-full flex-col gap-5 p-7 !text-ink sm:p-8">
                <div
                  aria-hidden="true"
                  className="inline-flex size-12 shrink-0 items-center justify-center rounded-2xl bg-current/8"
                >
                  <HugeiconsIcon icon={icon} strokeWidth={1.7} className="size-6" />
                </div>

                <div className="flex flex-1 flex-col gap-3">
                  <h3 className="font-serif text-[1.45rem] leading-[1.2] font-normal sm:text-[1.62rem]">
                    {cap.title}
                  </h3>
                  <p className="font-serif text-[1.15rem] leading-[1.52] opacity-95">
                    {cap.summary}
                  </p>
                  <p className="mt-auto pt-1 font-serif text-[1rem] leading-[1.6] opacity-80">
                    {cap.detail}
                  </p>
                </div>
              </GlassCard>
            )
          })}
        </div>

        {/* Compact Quick Flight Controls key-cap strip */}
        <GlassCard live className="p-6 !text-ink sm:p-8">
          <div className="flex flex-col gap-6">
            <div className="flex flex-wrap items-center gap-3">
              <span
                aria-hidden="true"
                className="inline-flex size-10 shrink-0 items-center justify-center rounded-xl bg-current/8"
              >
                <HugeiconsIcon icon={KeyboardIcon} strokeWidth={1.7} className="size-5" />
              </span>
              <div className="flex flex-col">
                <h3 className="font-serif text-[1.4rem] leading-[1.2] font-normal">
                  Quick Flight Controls
                </h3>
                <p className="font-sans text-[0.95rem] opacity-80">
                  Manual keyboard flying adapts seamlessly across quadrotors, USVs, ROVs, and gliders.
                </p>
              </div>
            </div>

            <dl className="grid grid-cols-1 gap-x-8 gap-y-4 sm:grid-cols-2 lg:grid-cols-4">
              {FLIGHT_CONTROLS.map((control) => (
                <div key={control.action} className="flex flex-col gap-1.5">
                  <dt className="flex flex-wrap items-center gap-1.5">
                    {control.keys.map((keyLabel) => (
                      <kbd
                        key={keyLabel}
                        className="inline-flex min-w-[2rem] items-center justify-center rounded-lg border border-current/20 bg-current/8 px-2 py-1 font-mono text-[0.875rem] leading-none font-medium"
                      >
                        {keyLabel}
                      </kbd>
                    ))}
                  </dt>
                  <dd className="flex flex-col gap-0.5">
                    <span className="font-sans text-[0.95rem] font-semibold">
                      {control.action}
                    </span>
                    {control.note && (
                      <span className="font-serif text-[0.92rem] leading-[1.45] opacity-80">
                        {control.note}
                      </span>
                    )}
                  </dd>
                </div>
              ))}
            </dl>
          </div>
        </GlassCard>
      </div>
    </section>
  )
}

export default CapabilitiesSection
