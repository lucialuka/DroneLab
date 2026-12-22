/**
 * Runtime API / WebSocket base URL configuration.
 *
 * - Local dev (`VITE_API_BASE_URL` unset): keeps same-origin relative URLs so Vite's
 *   dev proxy (`/api` and `/ws` -> `127.0.0.1:8420`) works without extra setup.
 * - Hosted production (e.g. GitHub Pages at `https://dronelab.lucaf.me`): set
 *   `VITE_API_BASE_URL=https://api.dronelab.lucaf.me` at build time so all REST,
 *   SSE, tile proxy, asset, and WebSocket calls target the hardened backend.
 */

const rawBase = (import.meta.env.VITE_API_BASE_URL ?? '').trim()

export const API_BASE = rawBase.replace(/\/+$/, '')

export function apiUrl(path: string): string {
  if (!path) return API_BASE
  if (/^(?:https?:|data:|blob:|__fixture__)/i.test(path)) return path
  const normalized = path.startsWith('/') ? path : `/${path}`
  return `${API_BASE}${normalized}`
}

export function resolveAssetUrl(url?: string | null): string {
  if (!url) return ''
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
