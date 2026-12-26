/**
 * Runtime API / WebSocket base URL configuration.
 *
 * - Local dev (`VITE_API_BASE_URL` unset): keeps same-origin relative URLs so Vite's
 *   dev proxy (`/api` and `/ws` -> `127.0.0.1:8420`) works without extra setup.
 * - Railway (`https://dronelab-web.lucaf.me`): the container serves both the UI and
 *   the API, so same-origin relative URLs are correct.
 * - GitHub Pages: set `VITE_API_BASE_URL=https://dronelab-web.lucaf.me` at build time.
 *   If that variable is missing, `*.github.io` still targets the Railway backend.
 */

const HOSTED_API_BASE = 'https://dronelab-web.lucaf.me'

function hostedApiBase(): string {
  if (typeof window === 'undefined') return ''
  const host = window.location.hostname
  if (host === 'lucialuka.github.io' || host.endsWith('.github.io')) {
    return HOSTED_API_BASE
  }
  // Older planned Pages hostname; the live API is on the Railway custom domain.
  if (host === 'dronelab.lucaf.me') {
    return HOSTED_API_BASE
  }
  return ''
}

const rawBase = (import.meta.env.VITE_API_BASE_URL ?? '').trim() || hostedApiBase()

export const API_BASE = rawBase.replace(/\/+$/, '')

export function apiUrl(path: string): string {
  if (!path) return API_BASE
  if (/^(?:https?:|data:|blob:|__fixture__)/i.test(path)) return path
  const normalized = path.startsWith('/') ? path : `/${path}`
  return `${API_BASE}${normalized}`
}

export function resolveAssetUrl(url?: string | null): string {
  if (!url) return ''
  if (url.startsWith('/models/drones/')) return `${import.meta.env.BASE_URL}${url.slice(1)}`
  return apiUrl(url)
}

export function wsUrl(path: string): string {
  const normalized = path.startsWith('/') ? path : `/${path}`
  if (API_BASE) {
    try {
      const parsed = new URL(API_BASE)
      const proto = parsed.protocol === 'https:' ? 'wss:' : 'ws:'
      return `${proto}//${parsed.host}${parsed.pathname.replace(/\/+$/, '')}${normalized}`
    } catch {
      // fall through to window.location
    }
  }
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${protocol}//${window.location.host}${normalized}`
}
