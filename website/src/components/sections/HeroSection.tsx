import { ArrowDown01Icon, ArrowUpRight01Icon } from '@hugeicons/core-free-icons'
import { HugeiconsIcon } from '@hugeicons/react'

import { InteractiveAsciiLogo } from '@/components/ascii/InteractiveAsciiLogo'
import { GlassActionButton, GlassButton } from '@/components/liquid-glass'
import { STUDIO_URL } from '@/data/siteContent'
import { formatBytes, type ReleaseArch, type ReleaseInfo } from '@/lib/release'
import type { ThemeName } from '@/lib/theme'

export interface HeroSectionProps {
  theme: ThemeName
  release: ReleaseInfo
  detectedArch: ReleaseArch
  onDirectDownload: (arch: ReleaseArch) => void
  onNavigateSection: (sectionId: string) => void
}

const ARCH_ORDER: readonly ReleaseArch[] = ['universal', 'arm64', 'x64']

export function HeroSection({
  theme,
  release,
  detectedArch,
  onDirectDownload,
  onNavigateSection,
}: HeroSectionProps) {
  const recommendedAsset = release.assets[detectedArch]

  const handlePrimaryDownload = async () => {
    // Trigger synchronously inside the click gesture so browsers never block the download.
    onDirectDownload(detectedArch)
    await new Promise<void>((resolve) => {
      window.setTimeout(resolve, 360)
    })
  }

  return (
    <section
      id="overview"
      aria-labelledby="hero-heading"
      className="relative flex min-h-[100svh] w-full flex-col justify-center overflow-x-clip px-5 pt-24 pb-10 sm:min-h-[90vh] sm:px-8 sm:pt-24 sm:pb-12"
    >
      {/* Soft edge-preserving veil for effortless serif contrast above the live 3D render */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0"
        style={{
          background:
            theme === 'dark'
              ? 'radial-gradient(ellipse 76% 62% at 32% 46%, rgba(0, 0, 0, 0.72) 0%, rgba(0, 0, 0, 0.32) 56%, rgba(0, 0, 0, 0) 100%)'
              : 'radial-gradient(ellipse 78% 64% at 32% 46%, rgba(243, 238, 227, 0.86) 0%, rgba(243, 238, 227, 0.45) 56%, rgba(243, 238, 227, 0) 100%)',
        }}
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 sm:hidden"
        style={{
          background:
            theme === 'dark'
              ? 'radial-gradient(ellipse 98% 64% at 50% 48%, rgba(0, 0, 0, 0.78) 0%, rgba(0, 0, 0, 0.56) 62%, rgba(0, 0, 0, 0.14) 100%)'
              : 'radial-gradient(ellipse 98% 64% at 50% 48%, rgba(243, 238, 227, 0.90) 0%, rgba(243, 238, 227, 0.74) 62%, rgba(243, 238, 227, 0.22) 100%)',
        }}
      />

      <div className="relative z-10 mx-auto flex w-full max-w-6xl flex-col gap-5 sm:gap-6">
        {/* Kicker row */}
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center rounded-full bg-[#a64a2a] px-3 py-1 font-sans text-[0.875rem] leading-none font-semibold text-[#faf6ed] dark:bg-[#d97757] dark:text-[#000000]">
            macOS
          </span>
          <span className="font-sans text-[0.95rem] font-medium tracking-[-0.01em] text-ink-secondary">
            DroneLab v{release.version} · Universal &amp; Apple silicon
          </span>
        </div>

        {/* Verbatim mouse-reactive DRONELAB ANSI ASCII logo */}
        <div className="w-full max-w-[760px]">
          <InteractiveAsciiLogo theme={theme} />
        </div>

        {/* Editorial headline + lead */}
        <div className="flex max-w-4xl flex-col gap-3.5 sm:gap-4">
          <h1
            id="hero-heading"
            className="font-serif text-[clamp(2.5rem,5.2vw,4.35rem)] leading-[1.05] font-normal tracking-[-0.025em] text-ink text-balance"
          >
            Fly, train, and reshape robots in a living 3D studio.
          </h1>
          <p className="max-w-3xl font-serif text-[clamp(1.15rem,1.65vw,1.38rem)] leading-[1.52] font-normal text-ink-secondary text-pretty">
            Explore DroneLab on macOS or launch the live Web Studio at{' '}
            <a
              href={STUDIO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="underline decoration-current/35 underline-offset-4 transition-colors hover:text-ink hover:decoration-current"
            >
              dronelab-web.lucaf.me
            </a>{' '}
            — 104 airframes, real Earth bathymetry, online RL, and Lucia AI.
          </p>
        </div>

        {/* Single page-wide GlassActionButton + Open Web Studio CTA */}
        <div className="flex flex-col gap-4 pt-1">
          <div className="flex flex-wrap items-center gap-3">
            <GlassActionButton
              material="tinted"
              size="lg"
              pendingLabel="Starting"
              successLabel="Downloading"
              resetAfter={4500}
              onAction={handlePrimaryDownload}
              className="font-sans bg-[#a64a2a] text-[#faf6ed] dark:bg-[#d97757] dark:text-[#000000]"
            >
              Download for Mac
            </GlassActionButton>

            <GlassButton
              asChild
              size="lg"
              icon={<HugeiconsIcon icon={ArrowUpRight01Icon} strokeWidth={1.8} />}
              className="font-sans"
            >
              <a href={STUDIO_URL} target="_blank" rel="noopener noreferrer">
                Open Web Studio
              </a>
            </GlassButton>
          </div>

          {/* Direct binary architecture links */}
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1.5 font-sans text-[0.95rem] text-ink-secondary">
            {ARCH_ORDER.map((arch, idx) => {
              const asset = release.assets[arch]
              const isDetected = arch === detectedArch
              return (
                <span key={arch} className="inline-flex items-center gap-2">
                  {idx > 0 && (
                    <span aria-hidden="true" className="text-ink-muted">
                      ·
                    </span>
                  )}
                  <button
                    type="button"
                    onClick={() => onDirectDownload(arch)}
                    className={`cursor-pointer rounded-sm underline decoration-transparent underline-offset-4 transition-colors hover:text-ink hover:decoration-current focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent ${
                      isDetected ? 'font-semibold text-ink decoration-current/40' : ''
                    }`}
                  >
                    {arch === 'arm64' ? 'Apple Silicon' : asset.label}
                    <span className="ml-1.5 text-ink-muted">({formatBytes(asset.sizeBytes)})</span>
                  </button>
                </span>
              )
            })}
            <span aria-hidden="true" className="hidden text-ink-muted sm:inline">
              —
            </span>
            <span className="text-ink-muted">
              v{release.version} direct DMG ({recommendedAsset.label})
            </span>
          </div>
        </div>

        {/* Scroll cue */}
        <div className="pt-3 sm:pt-5">
          <button
            type="button"
            onClick={() => onNavigateSection('demo')}
            className="group inline-flex cursor-pointer items-center gap-2 rounded-full py-1.5 font-sans text-[0.95rem] font-medium text-ink-secondary transition-colors hover:text-ink focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-accent"
          >
            <span>Explore studio demo</span>
            <HugeiconsIcon
              icon={ArrowDown01Icon}
              strokeWidth={1.8}
              className="size-4 transition-transform duration-200 group-hover:translate-y-0.5 motion-reduce:transition-none"
            />
          </button>
        </div>
      </div>
    </section>
  )
}

export default HeroSection
