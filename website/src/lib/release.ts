import { useEffect, useState } from 'react'

export type ReleaseArch = 'universal' | 'arm64' | 'x64'

export interface ReleaseAsset {
  arch: ReleaseArch
  filename: string
  url: string
  sizeBytes: number
  label: string
}

export interface ReleaseInfo {
  tag: string
  version: string
  name: string
  publishedAt: string | null
  releaseNotesUrl: string
  checksumsUrl: string
  assets: Record<ReleaseArch, ReleaseAsset>
  isFallback: boolean
}

interface GitHubReleaseAsset {
  name?: string
  browser_download_url?: string
  size?: number
}

interface GitHubReleaseResponse {
  tag_name?: string
  name?: string
  published_at?: string
  html_url?: string
  assets?: GitHubReleaseAsset[]
}

interface CachedReleaseEntry {
  fetchedAt: number
  release: ReleaseInfo
}

const RELEASE_API_URL = 'https://api.github.com/repos/lucialuka/DroneLab/releases/latest'
const RELEASES_BASE_URL = 'https://github.com/lucialuka/DroneLab/releases'
const CACHE_KEY = 'dronelab.latestRelease.v1'
const CACHE_TTL_MS = 15 * 60 * 1000
const FALLBACK_VERSION = typeof __DRONELAB_VERSION__ === 'string' && __DRONELAB_VERSION__ ? __DRONELAB_VERSION__ : '1.4.1'
const FALLBACK_TAG = `v${FALLBACK_VERSION.replace(/^v/, '')}`

const ARCH_FILENAMES: Record<ReleaseArch, string> = {
  universal: 'DroneLab-macOS-universal.dmg',
  arm64: 'DroneLab-macOS-arm64.dmg',
  x64: 'DroneLab-macOS-x64.dmg',
}

const ARCH_LABELS: Record<ReleaseArch, string> = {
  universal: 'Universal',
  arm64: 'Apple silicon',
  x64: 'Intel',
}

const FALLBACK_SIZES: Record<ReleaseArch, number> = {
  universal: 834806359,
  arm64: 396244722,
  x64: 472422703,
}

export function createFallbackRelease(): ReleaseInfo {
  return {
    tag: FALLBACK_TAG,
    version: FALLBACK_VERSION.replace(/^v/, ''),
    name: `DroneLab ${FALLBACK_TAG}`,
    publishedAt: null,
    releaseNotesUrl: `${RELEASES_BASE_URL}/tag/${FALLBACK_TAG}`,
    checksumsUrl: `${RELEASES_BASE_URL}/latest/download/SHA256SUMS.txt`,
    assets: {
      universal: {
        arch: 'universal',
        filename: ARCH_FILENAMES.universal,
        url: `${RELEASES_BASE_URL}/latest/download/${ARCH_FILENAMES.universal}`,
        sizeBytes: FALLBACK_SIZES.universal,
        label: ARCH_LABELS.universal,
      },
      arm64: {
        arch: 'arm64',
        filename: ARCH_FILENAMES.arm64,
        url: `${RELEASES_BASE_URL}/latest/download/${ARCH_FILENAMES.arm64}`,
        sizeBytes: FALLBACK_SIZES.arm64,
        label: ARCH_LABELS.arm64,
      },
      x64: {
        arch: 'x64',
        filename: ARCH_FILENAMES.x64,
        url: `${RELEASES_BASE_URL}/latest/download/${ARCH_FILENAMES.x64}`,
        sizeBytes: FALLBACK_SIZES.x64,
        label: ARCH_LABELS.x64,
      },
    },
    isFallback: true,
  }
}

function isValidGitHubDownloadUrl(url: string | undefined): url is string {
  if (!url) return false
  try {
    const parsed = new URL(url)
    return parsed.protocol === 'https:' && parsed.hostname === 'github.com' && parsed.pathname.includes('/releases/download/')
  } catch {
    return false
  }
}

function parseRelease(payload: GitHubReleaseResponse): ReleaseInfo {
  const fallback = createFallbackRelease()
  const rawTag = typeof payload.tag_name === 'string' && payload.tag_name.trim() ? payload.tag_name.trim() : fallback.tag
  const normalizedVersion = rawTag.replace(/^v/, '')
  const rawAssets = Array.isArray(payload.assets) ? payload.assets : []

  const findAsset = (arch: ReleaseArch): ReleaseAsset => {
    const exactName = ARCH_FILENAMES[arch]
    const matched =
      rawAssets.find((item) => item.name === exactName) ??
      rawAssets.find((item) => typeof item.name === 'string' && item.name.endsWith(`-${arch}.dmg`))

    const url = isValidGitHubDownloadUrl(matched?.browser_download_url)
      ? matched.browser_download_url
      : `${RELEASES_BASE_URL}/latest/download/${exactName}`

    const sizeBytes = typeof matched?.size === 'number' && matched.size > 0 ? matched.size : FALLBACK_SIZES[arch]

    return {
      arch,
      filename: matched?.name || exactName,
      url,
      sizeBytes,
      label: ARCH_LABELS[arch],
    }
  }

  const checksumAsset = rawAssets.find((item) => item.name === 'SHA256SUMS.txt')
  const checksumsUrl = isValidGitHubDownloadUrl(checksumAsset?.browser_download_url)
    ? checksumAsset.browser_download_url
    : `${RELEASES_BASE_URL}/latest/download/SHA256SUMS.txt`

  const releaseNotesUrl =
    typeof payload.html_url === 'string' && payload.html_url.startsWith('https://github.com/')
      ? payload.html_url
      : `${RELEASES_BASE_URL}/tag/${rawTag}`

  return {
    tag: rawTag,
    version: normalizedVersion,
    name: typeof payload.name === 'string' && payload.name.trim() ? payload.name.trim() : `DroneLab ${rawTag}`,
    publishedAt: typeof payload.published_at === 'string' ? payload.published_at : null,
    releaseNotesUrl,
    checksumsUrl,
    assets: {
      universal: findAsset('universal'),
      arm64: findAsset('arm64'),
      x64: findAsset('x64'),
    },
    isFallback: false,
  }
}

function readCachedRelease(): ReleaseInfo | null {
  if (typeof window === 'undefined') return null
  try {
    const raw = window.sessionStorage.getItem(CACHE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as CachedReleaseEntry
    if (!parsed || typeof parsed.fetchedAt !== 'number' || !parsed.release) return null
    if (Date.now() - parsed.fetchedAt > CACHE_TTL_MS) return null
    if (!parsed.release.assets?.universal?.url || !parsed.release.assets?.arm64?.url || !parsed.release.assets?.x64?.url) {
      return null
    }
    return parsed.release
  } catch {
    return null
  }
}

function writeCachedRelease(release: ReleaseInfo): void {
  if (typeof window === 'undefined') return
  try {
    const entry: CachedReleaseEntry = { fetchedAt: Date.now(), release }
    window.sessionStorage.setItem(CACHE_KEY, JSON.stringify(entry))
  } catch {
    // Ignore storage failures in restricted browsing contexts.
  }
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '—'
  const mib = bytes / (1024 * 1024)
  if (mib >= 1024) {
    return `${(mib / 1024).toFixed(2)} GiB`
  }
  return `${Math.round(mib)} MiB`
}

export function detectMacArch(): ReleaseArch {
  if (typeof navigator === 'undefined') return 'universal'
  const ua = navigator.userAgent || ''
  const platform =
    (navigator as Navigator & { userAgentData?: { platform?: string; architecture?: string } }).userAgentData?.platform ||
    navigator.platform ||
    ''
  const isTouchMac = navigator.maxTouchPoints > 1 && /Macintosh/i.test(ua)
  const isMac = /^mac/i.test(platform) && !isTouchMac
  if (!isMac) return 'universal'

  const uaArch = (navigator as Navigator & { userAgentData?: { architecture?: string } }).userAgentData?.architecture
  if (uaArch === 'arm') return 'arm64'
  if (uaArch === 'x86') return 'x64'

  try {
    const canvas = document.createElement('canvas')
    const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl')
    if (gl && 'getExtension' in gl && 'getParameter' in gl) {
      const webgl = gl as WebGLRenderingContext
      const debugInfo = webgl.getExtension('WEBGL_debug_renderer_info')
      const renderer = debugInfo
        ? String(webgl.getParameter(debugInfo.UNMASKED_RENDERER_WEBGL) || '')
        : String(webgl.getParameter(webgl.RENDERER) || '')
      if (/Apple\s+(M\d|GPU)/i.test(renderer)) return 'arm64'
      if (/Intel|AMD|Radeon|NVIDIA/i.test(renderer)) return 'x64'
    }
  } catch {
    // Ignore WebGL probe failures and fall back to universal.
  }

  return 'universal'
}

export function triggerDirectDownload(asset: ReleaseAsset): void {
  if (typeof document === 'undefined') return
  const link = document.createElement('a')
  link.href = asset.url
  link.download = asset.filename
  link.rel = 'noopener'
  link.style.display = 'none'
  document.body.appendChild(link)
  link.click()
  window.setTimeout(() => {
    if (link.parentNode) {
      link.parentNode.removeChild(link)
    }
  }, 150)
}

export function useLatestRelease(): { release: ReleaseInfo; loading: boolean; error: string | null } {
  const [release, setRelease] = useState<ReleaseInfo>(() => readCachedRelease() ?? createFallbackRelease())
  const [loading, setLoading] = useState<boolean>(() => readCachedRelease() === null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const cached = readCachedRelease()
    if (cached) {
      setRelease(cached)
      setLoading(false)
      return
    }

    const controller = new AbortController()
    let active = true

    fetch(RELEASE_API_URL, {
      headers: { Accept: 'application/vnd.github+json' },
      signal: controller.signal,
    })
      .then((res) => {
        if (!res.ok) {
          throw new Error(`GitHub API responded with ${res.status}`)
        }
        return res.json() as Promise<GitHubReleaseResponse>
      })
      .then((payload) => {
        if (!active) return
        const parsed = parseRelease(payload)
        writeCachedRelease(parsed)
        setRelease(parsed)
        setError(null)
      })
      .catch((err: unknown) => {
        if (!active || (err instanceof DOMException && err.name === 'AbortError')) return
        setError(err instanceof Error ? err.message : 'Unable to reach GitHub releases API')
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => {
      active = false
      controller.abort()
    }
  }, [])

  return { release, loading, error }
}
