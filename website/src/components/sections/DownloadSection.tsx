import {
  ArrowDown01Icon,
  ArrowUpRight01Icon,
  Copy01Icon,
  Download04Icon,
  File01Icon,
  Shield01Icon,
  Tick02Icon,
} from '@hugeicons/core-free-icons'
import { HugeiconsIcon } from '@hugeicons/react'
import { useState } from 'react'

import {
  GlassButton,
  GlassCard,
  GlassTabs,
} from '@/components/liquid-glass'
import {
  GlassDropdownMenu,
  GlassDropdownMenuContent,
  GlassDropdownMenuItem,
  GlassDropdownMenuSeparator,
  GlassDropdownMenuTrigger,
} from '@/components/liquid-glass/glass-dropdown-menu'
import { toast } from '@/components/liquid-glass/glass-toast'
import {
  INSTALL_COMMANDS,
  REPO_URL,
  STUDIO_URL,
} from '@/data/siteContent'
import {
  formatBytes,
  type ReleaseArch,
  type ReleaseInfo,
} from '@/lib/release'

type InstallMethod = 'dmg' | 'homebrew' | 'curl'

export interface DownloadSectionProps {
  release: ReleaseInfo
  detectedArch: ReleaseArch
  loading: boolean
  onDirectDownload: (arch: ReleaseArch) => void
}

const INSTALL_TABS = [
  { value: 'dmg' as const, label: 'Direct DMG' },
  { value: 'homebrew' as const, label: 'Homebrew' },
  { value: 'curl' as const, label: 'curl' },
]

const ARCH_DESCRIPTIONS: Record<ReleaseArch, string> = {
  universal: 'Works on both Apple silicon and Intel Macs in a single disk image.',
  arm64: 'Smallest native download for M1, M2, M3, and M4 Macs.',
  x64: 'Native x86_64 disk image for Intel-based Mac hardware.',
}

const ARCH_ORDER: readonly ReleaseArch[] = ['universal', 'arm64', 'x64']

export function DownloadSection({
  release,
  detectedArch,
  loading,
  onDirectDownload,
}: DownloadSectionProps) {
  const [method, setMethod] = useState<InstallMethod>('dmg')
  const [copiedKey, setCopiedKey] = useState<string | null>(null)

  const recommended = release.assets[detectedArch]
  const curlCommand = INSTALL_COMMANDS.curlForTag(release.tag)
  const badgeLabel = `v${release.version}`.slice(0, 6)

  const copyText = async (value: string, key: string, label: string) => {
    try {
      await navigator.clipboard.writeText(value)
      setCopiedKey(key)
      toast.success('Copied to clipboard', {
        description: label,
      })
      window.setTimeout(() => {
        setCopiedKey((current) => (current === key ? null : current))
      }, 2000)
    } catch {
      toast.error('Copy failed', {
        description: 'Select the command text and copy it manually.',
      })
    }
  }

  return (
    <section
      id="download"
      aria-labelledby="download-heading"
      className="relative z-10 px-5 py-24 sm:px-8 sm:py-32"
    >
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-10 sm:gap-12">
        <div className="relative flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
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
                {badgeLabel}
              </span>
              <span className="font-sans text-[0.95rem] font-medium text-ink-secondary">
                {loading
                  ? 'Checking latest GitHub release…'
                  : release.isFallback
                    ? 'Direct GitHub latest binary links'
                    : `Latest release · ${release.tag}`}
              </span>
            </div>
            <h2
              id="download-heading"
              className="font-serif text-[clamp(2.25rem,4.4vw,3.6rem)] leading-[1.08] font-normal tracking-[-0.025em] text-ink"
            >
              Download DroneLab for Mac.
            </h2>
            <p className="font-serif text-[1.2rem] leading-[1.6] text-ink-secondary sm:text-[1.32rem]">
              Every download resolves to the latest macOS release binary and begins immediately in
              your browser — no redirects to release index pages.
            </p>
          </div>

          <GlassTabs<InstallMethod>
            aria-label="macOS installation method"
            size="lg"
            value={method}
            onValueChange={setMethod}
            options={INSTALL_TABS}
            className="font-sans"
          />
        </div>

        {method === 'dmg' && (
          <div className="flex flex-col gap-6">
            {/* Primary uniform-height lg (48px) action row */}
            <div className="flex flex-wrap items-center gap-3">
              <GlassButton
                material="tinted"
                size="lg"
                onClick={() => onDirectDownload(detectedArch)}
                icon={<HugeiconsIcon icon={Download04Icon} strokeWidth={1.8} />}
                className="font-sans bg-[#a64a2a] text-[#faf6ed] dark:bg-[#d97757] dark:text-[#000000]"
              >
                Download {recommended.arch === 'arm64' ? 'Apple Silicon' : recommended.label} DMG
              </GlassButton>

              <GlassDropdownMenu>
                <GlassDropdownMenuTrigger className="!h-12 !px-6 !text-[15px] font-sans">
                  Checksum &amp; Notes
                  <HugeiconsIcon icon={ArrowDown01Icon} strokeWidth={1.8} />
                </GlassDropdownMenuTrigger>
                <GlassDropdownMenuContent align="start">
                  <GlassDropdownMenuItem
                    onSelect={() => {
                      void copyText(release.checksumsUrl, 'checksums-url', 'SHA256SUMS.txt URL')
                    }}
                  >
                    <HugeiconsIcon icon={Copy01Icon} strokeWidth={1.8} />
                    Copy SHA256SUMS URL
                  </GlassDropdownMenuItem>
                  <GlassDropdownMenuItem
                    onSelect={() => {
                      window.open(release.checksumsUrl, '_blank', 'noopener,noreferrer')
                    }}
                  >
                    <HugeiconsIcon icon={Shield01Icon} strokeWidth={1.8} />
                    Open SHA256SUMS.txt
                  </GlassDropdownMenuItem>
                  <GlassDropdownMenuItem
                    onSelect={() => {
                      window.open(release.releaseNotesUrl, '_blank', 'noopener,noreferrer')
                    }}
                  >
                    <HugeiconsIcon icon={File01Icon} strokeWidth={1.8} />
                    Release notes ({release.tag})
                  </GlassDropdownMenuItem>
                  <GlassDropdownMenuItem
                    onSelect={() => {
                      window.location.href = `${import.meta.env.BASE_URL}download/`
                    }}
                  >
                    <HugeiconsIcon icon={Download04Icon} strokeWidth={1.8} />
                    Auto-download page
                  </GlassDropdownMenuItem>
                  <GlassDropdownMenuSeparator />
                  {ARCH_ORDER.map((arch) => (
                    <GlassDropdownMenuItem
                      key={arch}
                      onSelect={() => onDirectDownload(arch)}
                    >
                      <HugeiconsIcon icon={Download04Icon} strokeWidth={1.8} />
                      {arch === 'arm64' ? 'Apple Silicon' : release.assets[arch].label} (
                      {formatBytes(release.assets[arch].sizeBytes)})
                    </GlassDropdownMenuItem>
                  ))}
                </GlassDropdownMenuContent>
              </GlassDropdownMenu>

              <GlassButton
                asChild
                material="tinted"
                size="lg"
                icon={<HugeiconsIcon icon={ArrowUpRight01Icon} strokeWidth={1.8} />}
                className="font-sans border border-black/10 bg-[#f6f1e6] text-[#181613] dark:border-white/15 dark:bg-[#1c1c1f] dark:text-[#f5f4f0]"
              >
                <a href={STUDIO_URL} target="_blank" rel="noopener noreferrer">
                  Open Web Studio
                </a>
              </GlassButton>
            </div>

            {/* 3 direct architecture cards */}
            <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
              {ARCH_ORDER.map((arch) => {
                const asset = release.assets[arch]
                const isRecommended = arch === detectedArch
                return (
                  <GlassCard key={arch} live className="flex h-full flex-col gap-5 p-6 !text-ink sm:p-7">
                    <div className="flex items-start justify-between gap-3">
                      <div className="flex flex-col gap-1">
                        <h3 className="font-serif text-[1.5rem] leading-[1.2] font-normal">
                          {arch === 'arm64' ? 'Apple Silicon' : asset.label}
                        </h3>
                        <span className="font-sans text-[0.95rem] font-medium tabular-nums opacity-80">
                          {formatBytes(asset.sizeBytes)} · DMG
                        </span>
                      </div>
                      {isRecommended && (
                        <span className="inline-flex shrink-0 items-center rounded-full border border-current/20 bg-current/10 px-3 py-1 font-sans text-[0.875rem] leading-none font-medium">
                          Matched
                        </span>
                      )}
                    </div>

                    <p className="font-serif text-[1.02rem] leading-[1.55] opacity-85">
                      {ARCH_DESCRIPTIONS[arch]}
                    </p>

                    <div className="mt-auto flex flex-col gap-4">
                      <code className="block truncate rounded-xl border border-current/12 bg-current/6 px-3 py-2 font-mono text-[0.875rem]">
                        {asset.filename}
                      </code>
                      <GlassButton
                        material="tinted"
                        size="md"
                        onClick={() => onDirectDownload(arch)}
                        icon={<HugeiconsIcon icon={Download04Icon} strokeWidth={1.8} />}
                        className="w-full justify-center font-sans border border-black/10 bg-[#f6f1e6] text-[#181613] dark:border-white/15 dark:bg-[#1c1c1f] dark:text-[#f5f4f0]"
                      >
                        Download {arch === 'universal' ? 'Universal' : arch}
                      </GlassButton>
                    </div>
                  </GlassCard>
                )
              })}
            </div>

            {/* Community ad-hoc signing note */}
            <GlassCard live className="p-6 !text-ink sm:p-7">
              <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:gap-5">
                <span
                  aria-hidden="true"
                  className="inline-flex size-10 shrink-0 items-center justify-center rounded-xl bg-current/8"
                >
                  <HugeiconsIcon icon={Shield01Icon} strokeWidth={1.8} className="size-5" />
                </span>
                <div className="flex flex-col gap-2">
                  <h3 className="font-serif text-[1.35rem] leading-[1.2] font-normal">
                    macOS 12+ community build · verify before first launch
                  </h3>
                  <p className="font-serif text-[1.02rem] leading-[1.6] opacity-85">
                    DroneLab v{release.version} desktop binaries are ad-hoc signed and not yet
                    Apple-notarized. Verify the digest against{' '}
                    <a
                      href={release.checksumsUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="underline decoration-current/40 underline-offset-4 hover:decoration-current"
                    >
                      SHA256SUMS.txt
                    </a>{' '}
                    and review first-launch approval steps in{' '}
                    <a
                      href={`${REPO_URL}/blob/main/docs/DESKTOP.md`}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="underline decoration-current/40 underline-offset-4 hover:decoration-current"
                    >
                      docs/DESKTOP.md
                    </a>
                    . Not on macOS? Launch the browser studio at{' '}
                    <a
                      href={STUDIO_URL}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="underline decoration-current/40 underline-offset-4 hover:decoration-current"
                    >
                      dronelab-web.lucaf.me
                    </a>
                    .
                  </p>
                </div>
              </div>
            </GlassCard>
          </div>
        )}

        {method === 'homebrew' && (
          <GlassCard live className="p-6 !text-ink sm:p-8">
            <div className="flex flex-col gap-5">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div className="flex flex-col gap-1">
                  <h3 className="font-serif text-[1.45rem] leading-[1.2] font-normal">
                    Install via Homebrew Cask
                  </h3>
                  <p className="font-serif text-[1.05rem] opacity-80">
                    Verifies the SHA-256 digest automatically before installing DroneLab into{' '}
                    <code className="font-mono text-[0.9rem]">/Applications</code>.
                  </p>
                </div>
                <GlassButton
                  size="md"
                  onClick={() =>
                    void copyText(INSTALL_COMMANDS.homebrew, 'homebrew', 'Homebrew install command')
                  }
                  icon={
                    <HugeiconsIcon
                      icon={copiedKey === 'homebrew' ? Tick02Icon : Copy01Icon}
                      strokeWidth={1.8}
                    />
                  }
                  className="font-sans"
                >
                  {copiedKey === 'homebrew' ? 'Copied' : 'Copy'}
                </GlassButton>
              </div>
              <pre className="overflow-x-auto rounded-2xl border border-current/15 bg-black/80 p-5 font-mono text-[0.95rem] leading-[1.7] text-[#f5f4f0]">
                <code>{INSTALL_COMMANDS.homebrew}</code>
              </pre>
            </div>
          </GlassCard>
        )}

        {method === 'curl' && (
          <GlassCard live className="p-6 !text-ink sm:p-8">
            <div className="flex flex-col gap-5">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div className="flex flex-col gap-1">
                  <h3 className="font-serif text-[1.45rem] leading-[1.2] font-normal">
                    Install with SHA-256 verification script
                  </h3>
                  <p className="font-serif text-[1.05rem] opacity-80">
                    Fetches {release.tag}, detects your Mac architecture, verifies SHA-256, and
                    installs cleanly.
                  </p>
                </div>
                <GlassButton
                  size="md"
                  onClick={() => void copyText(curlCommand, 'curl', 'curl installer command')}
                  icon={
                    <HugeiconsIcon
                      icon={copiedKey === 'curl' ? Tick02Icon : Copy01Icon}
                      strokeWidth={1.8}
                    />
                  }
                  className="font-sans"
                >
                  {copiedKey === 'curl' ? 'Copied' : 'Copy'}
                </GlassButton>
              </div>
              <pre className="overflow-x-auto rounded-2xl border border-current/15 bg-black/80 p-5 font-mono text-[0.95rem] leading-[1.7] text-[#f5f4f0]">
                <code>{curlCommand}</code>
              </pre>
            </div>
          </GlassCard>
        )}
      </div>
    </section>
  )
}

export default DownloadSection
