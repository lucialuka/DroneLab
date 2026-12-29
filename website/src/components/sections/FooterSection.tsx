import {
  ArrowUpRight01Icon,
  Download04Icon,
  Moon02Icon,
  Sun02Icon,
} from '@hugeicons/core-free-icons'
import { HugeiconsIcon } from '@hugeicons/react'

import { GlassButton } from '@/components/liquid-glass'
import { REPO_URL, STUDIO_URL } from '@/data/siteContent'
import type { ThemeName } from '@/lib/theme'

export interface FooterSectionProps {
  theme: ThemeName
  latestVersion: string
  onToggleTheme: () => void
}

export function FooterSection({
  theme,
  latestVersion,
  onToggleTheme,
}: FooterSectionProps) {
  return (
    <footer className="relative z-10 border-t border-ink/12 px-5 py-14 sm:px-8 sm:py-16">
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-10">
        <div className="flex flex-col gap-8 md:flex-row md:items-start md:justify-between">
          {/* Brand & separation note */}
          <div className="flex max-w-xl flex-col gap-3">
            <div className="flex items-center gap-3">
              <span
                aria-hidden="true"
                className="inline-flex size-8 items-center justify-center rounded-lg border border-ink/18 bg-surface-elevated"
              >
                <svg
                  viewBox="0 0 1024 1024"
                  fill="none"
                  aria-hidden="true"
                  className="size-5 text-ink"
                >
                  <g transform="translate(512 512) scale(1.3) translate(-512 -512)">
                    <path
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="44"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      d="M373.1 398.7A105.4 105.4 0 1 1 397.6 374.3C440 410 475 429 512 429C549 429 584 410 625.3 374.3A105.4 105.4 0 1 1 649.9 398.8C615 436 595 476 595 512C595 548 615 590 649.3 626.4A105.4 105.4 0 1 1 625.3 650.6C584 615 548 595 512 595C476 595 440 615 397.7 650.6A105.4 105.4 0 1 1 373.7 626.4C408 590 429 548 429 512C429 476 408 436 373.1 398.7Z"
                    />
                    <circle cx="512" cy="512" r="34" fill="currentColor" />
                  </g>
                </svg>
              </span>
              <span className="font-serif text-[1.45rem] leading-none font-normal tracking-[-0.02em] text-ink">
                DroneLab
              </span>
              <span className="font-sans text-[0.9rem] font-medium text-ink-muted">
                v{latestVersion}
              </span>
            </div>

            <p className="font-serif text-[1.08rem] leading-[1.58] text-ink-secondary">
              A 3D robotics, marine survey, and online reinforcement learning studio for macOS and
              the browser.
            </p>

            <p className="font-sans text-[0.92rem] leading-[1.55] text-ink-muted">
              Project page ·{' '}
              <span className="text-ink-secondary">lucaf.me/DroneLab</span>
              <span aria-hidden="true" className="mx-2">
                |
              </span>
              Web Studio ·{' '}
              <a
                href={STUDIO_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="text-ink-secondary underline decoration-current/35 underline-offset-4 transition-colors hover:text-ink"
              >
                dronelab-web.lucaf.me
              </a>
            </p>
          </div>

          {/* Trailing actions — uniform md (40px) row height, gap-2 */}
          <div className="flex flex-wrap items-center gap-2">
            <GlassButton
              asChild
              material="tinted"
              size="md"
              icon={<HugeiconsIcon icon={Download04Icon} strokeWidth={1.8} />}
              className="font-sans border border-black/10 bg-[#f6f1e6] text-[#181613] dark:border-white/15 dark:bg-[#1c1c1f] dark:text-[#f5f4f0]"
            >
              <a href={`${import.meta.env.BASE_URL}download/`}>Direct Download</a>
            </GlassButton>

            <GlassButton
              asChild
              material="tinted"
              size="md"
              icon={<HugeiconsIcon icon={ArrowUpRight01Icon} strokeWidth={1.8} />}
              className="font-sans border border-black/10 bg-[#f6f1e6] text-[#181613] dark:border-white/15 dark:bg-[#1c1c1f] dark:text-[#f5f4f0]"
            >
              <a href={STUDIO_URL} target="_blank" rel="noopener noreferrer">
                Open Web Studio
              </a>
            </GlassButton>

            <GlassButton
              size="md"
              onClick={onToggleTheme}
              aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              className="w-10 !px-0"
            >
              <HugeiconsIcon
                icon={theme === 'dark' ? Sun02Icon : Moon02Icon}
                strokeWidth={1.8}
              />
            </GlassButton>

            <GlassButton
              asChild
              size="md"
              className="w-10 !px-0"
            >
              <a
                href={REPO_URL}
                target="_blank"
                rel="noopener noreferrer"
                aria-label="DroneLab on GitHub"
              >
                <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                  <path d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0 1 12 6.844a9.59 9.59 0 0 1 2.504.337c1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.02 10.02 0 0 0 22 12.017C22 6.484 17.522 2 12 2Z" />
                </svg>
              </a>
            </GlassButton>
          </div>
        </div>

        <div className="flex flex-col gap-2 border-t border-ink/10 pt-6 font-sans text-[0.875rem] text-ink-muted sm:flex-row sm:items-center sm:justify-between">
          <span>DroneLab open-source robotics studio</span>
          <span>macOS 12+ desktop app &amp; live browser studio</span>
        </div>
      </div>
    </footer>
  )
}

export default FooterSection
