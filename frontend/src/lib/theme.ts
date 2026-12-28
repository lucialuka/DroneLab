import { useSyncExternalStore } from 'react'
import type { StageId } from '@/types/dronelab'

export type ThemeName = 'dark' | 'light'

interface DesktopBridge {
  getInfo: () => Promise<{ platform: string; theme: ThemeName; fullscreen: boolean }>
  setTheme: (theme: ThemeName) => Promise<void>
  onFullscreen: (handler: (fullscreen: boolean) => void) => () => void
  onThemeChanged?: (handler: (theme: ThemeName) => void) => () => void
  onNavigateStage?: (handler: (stage: StageId) => void) => () => void
}

declare global {
  interface Window {
    dronelabDesktop?: DesktopBridge
  }
}

const STORAGE_KEY = 'dronelab.theme'
const listeners = new Set<() => void>()

function stored(): ThemeName | null {
  try {
    const value = window.localStorage.getItem(STORAGE_KEY)
    return value === 'light' || value === 'dark' ? value : null
  } catch {
    return null
  }
}

export function getTheme(): ThemeName {
  return document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'
}

export function getCanvasBackground(): string {
  return getComputedStyle(document.documentElement).getPropertyValue('--color-canvas').trim()
}

function paint(theme: ThemeName) {
  const root = document.documentElement
  root.dataset.theme = theme
  root.classList.toggle('dark', theme === 'dark')
  listeners.forEach((listener) => listener())
}

export function setTheme(theme: ThemeName) {
  paint(theme)
  try {
    window.localStorage.setItem(STORAGE_KEY, theme)
  } catch {
    // Private windows may refuse storage; the choice still applies now.
  }
  window.dronelabDesktop?.setTheme(theme).catch(() => {})
}

export function subscribeTheme(listener: () => void) {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

export function useTheme(): ThemeName {
  return useSyncExternalStore(subscribeTheme, getTheme)
}

/** Dark is the default. Also marks the page when it runs inside the Mac app. */
export function initTheme() {
  const saved = stored()
  paint(saved ?? 'dark')
  const desktop = window.dronelabDesktop
  if (!desktop) return
  const root = document.documentElement
  desktop.onFullscreen((full) => root.toggleAttribute('data-fullscreen', full))
  desktop.onThemeChanged?.((next) => {
    const normalized: ThemeName = next === 'light' ? 'light' : 'dark'
    if (getTheme() === normalized) return
    paint(normalized)
    try {
      window.localStorage.setItem(STORAGE_KEY, normalized)
    } catch {
      // Private windows may refuse storage; the choice still applies now.
    }
  })
  desktop
    .getInfo()
    .then((info) => {
      root.dataset.desktop = info.platform
      root.toggleAttribute('data-fullscreen', info.fullscreen)
      if (!saved) paint(info.theme)
      else desktop.setTheme(saved).catch(() => {})
    })
    .catch(() => {})
}
