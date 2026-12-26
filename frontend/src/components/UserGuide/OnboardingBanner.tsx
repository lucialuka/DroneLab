import { HugeiconsIcon } from '@hugeicons/react'
import {
  ArrowRight01Icon,
  BookOpen01Icon,
  Cancel01Icon,
  SparklesIcon,
} from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import type { GuideChapterId } from './guideContent'

interface OnboardingBannerProps {
  visible: boolean
  onOpenGuide: (chapterId?: GuideChapterId) => void
  onDismiss: () => void
}

const QUICK_JUMPS: { id: GuideChapterId; label: string }[] = [
  { id: 'quick-start', label: '3-Min Flight' },
  { id: 'battery-thermal', label: 'Battery & Thermal' },
  { id: 'remote-ssh', label: 'Remote SSH' },
  { id: 'lucia-mcp', label: 'MCP Agents' },
]

export function OnboardingBanner({ visible, onOpenGuide, onDismiss }: OnboardingBannerProps) {
  if (!visible) return null

  return (
    <div
      role="region"
      aria-label="First-time user guide welcome"
      className="onboarding-banner-enter relative z-20 mx-3 mt-2.5 shrink-0 overflow-hidden rounded-2xl border px-3.5 py-2.5 shadow-lg"
      style={{
        borderColor: 'color-mix(in srgb, var(--color-white) 12%, transparent)',
        background:
          'linear-gradient(135deg, color-mix(in srgb, var(--color-raised) 88%, transparent), color-mix(in srgb, var(--color-panel) 84%, transparent))',
        backdropFilter: 'blur(24px) saturate(180%)',
        boxShadow:
          'inset 0 1px 0 color-mix(in srgb, var(--color-white) 10%, transparent), 0 10px 28px -14px rgba(0, 0, 0, 0.55)',
      }}
    >
      <style>{`
        @keyframes dronelabBannerIn {
          from {
            opacity: 0;
            transform: translateY(-6px) scale(0.99);
          }
          to {
            opacity: 1;
            transform: translateY(0) scale(1);
          }
        }
        .onboarding-banner-enter {
          animation: dronelabBannerIn 320ms cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        @media (prefers-reduced-motion: reduce) {
          .onboarding-banner-enter {
            animation: none !important;
          }
        }
        @media (prefers-reduced-transparency: reduce) {
          .onboarding-banner-enter {
            background: var(--color-raised) !important;
            backdrop-filter: none !important;
          }
        }
        @media (prefers-contrast: more) {
          .onboarding-banner-enter {
            border-color: color-mix(in srgb, var(--color-white) 34%, transparent) !important;
          }
        }
      `}</style>

      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        {/* Left: Welcome & 3-Step Workflow Summary */}
        <div className="flex min-w-0 items-center gap-3">
          <div
            className="flex size-8 shrink-0 items-center justify-center rounded-xl border"
            style={{
              borderColor: 'color-mix(in srgb, var(--color-accent) 36%, transparent)',
              background: 'color-mix(in srgb, var(--color-accent) 14%, transparent)',
              color: 'var(--color-accent)',
            }}
          >
            <HugeiconsIcon icon={SparklesIcon} className="size-4" />
          </div>

          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-serif-display text-[14.5px] leading-tight tracking-tight text-ink">
                Welcome to DroneLab Studio
              </span>
              <span className="hidden rounded-full border border-white/10 bg-white/[0.05] px-2 py-0.5 font-mono text-[10px] font-medium text-muted sm:inline-flex">
                Drone → World → Train
              </span>
            </div>
            <p className="mt-0.5 truncate text-[12px] text-muted">
              New here? Take a 3-minute guided tour of Sim2Real BMS, thermal throttling, Earth
              weather, Remote SSH, and MCP agents.
            </p>
          </div>
        </div>

        {/* Right: Quick-Jump Pills + Primary Guide CTA + Dismiss */}
        <div className="flex flex-wrap items-center gap-1.5">
          <div className="hidden items-center gap-1 xl:flex">
            {QUICK_JUMPS.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => onOpenGuide(item.id)}
                className="cursor-pointer rounded-full border border-white/[0.09] bg-white/[0.04] px-2.5 py-1 text-[11px] font-medium text-muted transition-colors duration-150 hover:border-white/[0.2] hover:bg-white/[0.09] hover:text-ink"
              >
                {item.label}
              </button>
            ))}
          </div>

          <GlassButton
            size="sm"
            material="tinted"
            onClick={() => onOpenGuide('quick-start')}
            icon={<HugeiconsIcon icon={ArrowRight01Icon} />}
            iconPosition="end"
            className="rounded-full border-ink bg-ink px-3.5 text-black"
          >
            <span className="inline-flex items-center gap-1.5">
              <HugeiconsIcon icon={BookOpen01Icon} className="size-3.5" />
              Open User Guide
            </span>
          </GlassButton>

          <button
            type="button"
            onClick={onDismiss}
            aria-label="Dismiss welcome banner"
            title="Dismiss (reopen anytime via Guide in top bar or ?)"
            className="flex size-7 cursor-pointer items-center justify-center rounded-full border border-white/[0.08] bg-white/[0.04] text-muted transition-colors duration-150 hover:border-white/[0.18] hover:bg-white/[0.1] hover:text-ink"
          >
            <HugeiconsIcon icon={Cancel01Icon} className="size-3.5" />
          </button>
        </div>
      </div>
    </div>
  )
}
