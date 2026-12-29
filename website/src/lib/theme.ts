import { useSyncExternalStore } from 'react'

export type ThemeName = 'dark' | 'light'

const STORAGE_KEY = 'dronelab.theme'
const THEME_COLORS: Record<ThemeName, string> = {
  dark: '#000000',
  light: '#f3eee3',
}

const listeners = new Set<() => void>()

function readStoredTheme(): ThemeName | null {
  if (typeof window === 'undefined') return null
  try {
    const value = window.localStorage.getItem(STORAGE_KEY)
    return value === 'light' || value === 'dark' ? value : null
  } catch {
    return null
  }
}

function applyTheme(theme: ThemeName): void {
  if (typeof document === 'undefined') return
  const root = document.documentElement
  root.dataset.theme = theme
  root.classList.toggle('dark', theme === 'dark')
  const meta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]')
  if (meta) {
    meta.content = THEME_COLORS[theme]
  }
  listeners.forEach((listener) => listener())
}

export function getTheme(): ThemeName {
  if (typeof document === 'undefined') return 'dark'
  return document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'
}

export function setTheme(theme: ThemeName): void {
  applyTheme(theme)
  if (typeof window === 'undefined') return
  try {
    window.localStorage.setItem(STORAGE_KEY, theme)
  } catch {
    // Ignore storage quota or privacy-mode failures; DOM theme is already updated.
  }
}

export function toggleTheme(): ThemeName {
  const next: ThemeName = getTheme() === 'dark' ? 'light' : 'dark'
  setTheme(next)
  return next
}

export function subscribeTheme(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

export function useTheme(): ThemeName {
  return useSyncExternalStore(subscribeTheme, getTheme, () => 'dark')
}

export function initTheme(): ThemeName {
  const initial = readStoredTheme() ?? 'dark'
  applyTheme(initial)
  return initial
}
