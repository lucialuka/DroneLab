import {
  ArrowUpRight01Icon,
  Download01Icon,
  Moon02Icon,
  Sun02Icon,
} from '@hugeicons/core-free-icons'
import { HugeiconsIcon } from '@hugeicons/react'

import { GlassButton, GlassTabs, type GlassTabOption } from '@/components/liquid-glass'
import type { ThemeName } from '@/lib/theme'

export interface TopNavBarProps {
  theme: ThemeName
  onToggleTheme: () => void
  activeSection: string
  onNavigateSection: (sectionId: string) => void
  latestVersion: string
  onDirectDownload: () => void
  studioUrl: string
  repoUrl: string
}

type NavSectionId = 'overview' | 'demo' | 'capabilities' | 'architecture' | 'download'

const NAV_OPTIONS: readonly GlassTabOption<NavSectionId>[] = [
  { value: 'overview', label: 'Overview' },
  { value: 'demo', label: 'Demo' },
  { value: 'capabilities', label: 'Features' },
  { value: 'architecture', label: 'Engine' },
  { value: 'download', label: 'Mac' },
]

const VALID_SECTIONS = new Set<string>(NAV_OPTIONS.map((item) => item.value))

function DroneLabMark({ className }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 1024 1024"
      fill="none"
      aria-hidden="true"
      className={className}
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
  )
}

function GitHubMark() {
  return (
    <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0 1 12 6.844a9.59 9.59 0 0 1 2.504.337c1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.02 10.02 0 0 0 22 12.017C22 6.484 17.522 2 12 2Z" />
    </svg>
  )
}

export function TopNavBar({
  theme,
  onToggleTheme,
  activeSection,
  onNavigateSection,
  latestVersion,
  onDirectDownload,
  studioUrl,
  repoUrl,
}: TopNavBarProps) {
  const selectedNav = (
    VALID_SECTIONS.has(activeSection) ? activeSection : 'overview'
  ) as NavSectionId

  const trimmedVersion = latestVersion.trim()
  const versionBadge = (
    trimmedVersion.startsWith('v') ? trimmedVersion : `v${trimmedVersion}`
  ).slice(0, 6)

  return (
    <header className="pointer-events-none fixed inset-x-3 top-3 z-40 mx-auto max-w-6xl">
      <nav
        aria-label="Primary navigation"
        className="flex h-10 items-center justify-between gap-2"
      >
        {/* Leading brand + compact version badge */}
        <div className="pointer-events-auto flex h-10 shrink-0 items-center gap-2">
          <a
            href="#overview"
            onClick={(e) => {
              e.preventDefault()
              onNavigateSection('overview')
            }}
            className="inline-flex h-10 shrink-0 items-center gap-2 rounded-full border border-black/10 bg-[#faf6ed]/78 px-3 sm:px-4 text-ink shadow-sm backdrop-blur-md transition-colors hover:bg-[#faf6ed]/92 focus-visible:ring-2 focus-visible:ring-accent dark:border-white/15 dark:bg-[#141416]/76 dark:text-white dark:hover:bg-[#1c1c20]/90"
            aria-label="DroneLab Home"
          >
            <DroneLabMark className="size-4 shrink-0" />
            <span className="font-editorial text-[1.02rem] font-semibold leading-none tracking-[-0.02em] sm:text-[1.08rem]">
              DroneLab
            </span>
          </a>

          <div className="hidden sm:flex items-center">
            <span className="font-ui inline-flex h-[26px] items-center rounded-full bg-[#a64a2a] px-2.5 text-[0.875rem] font-semibold leading-none text-[#faf6ed] tabular-nums shadow-sm dark:bg-[#d97757] dark:text-[#000000]">
              {versionBadge}
            </span>
          </div>
        </div>

        {/* Center floating travelling-lens section navigation (40px exact height matches md buttons) */}
        <div className="pointer-events-auto hidden lg:flex items-center">
          <GlassTabs<NavSectionId>
            aria-label="Page sections"
            size="md"
            value={selectedNav}
            onValueChange={onNavigateSection}
            options={NAV_OPTIONS}
            className="font-ui"
          />
        </div>

        {/* Trailing actions: uniform 40px md heights with >= 8px (gap-2) separation */}
        <div className="pointer-events-auto flex shrink-0 items-center gap-2">
          <div className="hidden sm:flex items-center">
            <GlassButton
              asChild
              size="md"
              icon={<HugeiconsIcon icon={ArrowUpRight01Icon} strokeWidth={2} />}
              className="font-ui"
            >
              <a href={studioUrl} target="_blank" rel="noopener noreferrer">
                Open Studio
              </a>
            </GlassButton>
          </div>

          {/* Icon-only GitHub button — no visible text */}
          <GlassButton asChild size="md" className="w-10 !px-0">
            <a
              href={repoUrl}
              target="_blank"
              rel="noopener noreferrer"
              aria-label="DroneLab on GitHub"
              title="DroneLab on GitHub"
            >
              <GitHubMark />
            </a>
          </GlassButton>

          {/* Icon-only theme toggle */}
          <GlassButton
            size="md"
            className="w-10 !px-0"
            onClick={onToggleTheme}
            aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
          >
            <HugeiconsIcon
              icon={theme === 'dark' ? Sun02Icon : Moon02Icon}
              strokeWidth={1.8}
            />
          </GlassButton>

          {/* Primary zero-redirect direct macOS download trigger */}
          <GlassButton
            size="md"
            material="tinted"
            onClick={onDirectDownload}
            icon={<HugeiconsIcon icon={Download01Icon} strokeWidth={2} />}
            className="font-ui !px-3.5 sm:!px-5 bg-[#a64a2a] text-[#faf6ed] dark:bg-[#d97757] dark:text-[#000000]"
          >
            Download
          </GlassButton>
        </div>
      </nav>
    </header>
  )
}

export default TopNavBar
