'use client'

import { useSyncExternalStore, type ReactNode } from 'react'

import { onGlassTempo, tempoOf, TEMPO_CSS, type GlassTempo } from './engine'

export type GlassMaterial = 'clear' | 'tinted'
export type GlassDroplet = 'none' | 'apart' | 'merged'

export type GlassOptics = {
  tintColor?: string
  borderColor?: string
  borderAlpha?: number
  borderWidth?: number
  outlineColor?: string
  outlineAlpha?: number
  outlineWidth?: number
  frostMix?: number
  frostEdge?: number
  saturation?: number
  clearBlur?: number
  clearBlurEdge?: number
  refraction?: number
  bendMode?: 'edge' | 'radial' | 'bezel'
  bendDepth?: number
  bendCurve?: number
  dispersion?: number
  magnify?: number
  zoom?: number
  rimShine?: number
  light?: number
  rim?: number
  rimWidth?: number
  bevel?: number
  fresnel?: number
  inner?: number
  reflection?: number
  caustic?: number
  mirror?: number
  cursorLight?: boolean
  shadow?: number
  shadowSoftness?: number
  shadowOffset?: number
  shadowFlush?: boolean
  dark?: {
    tint?: number
    tintColor?: string
    borderColor?: string
    borderAlpha?: number
    outlineColor?: string
    outlineAlpha?: number
  }
}

export type GlassLayerProps = {
  material?: GlassMaterial
  droplet?: GlassDroplet
  tint?: number
  blur?: number
  backdrop?: string
  live?: boolean
  slack?: number | { x?: number; y?: number; fixedWidth?: boolean }
  except?: string
  trigger?: string
  disabled?: boolean
  swell?: boolean
  pulse?: unknown
  pulseHold?: number
  pull?: boolean
  restHeight?: number
  optics?: GlassOptics
}

export const GLASS_CSS = `
${TEMPO_CSS}
[data-glass-host],[data-glass-anchor]{-webkit-tap-highlight-color:transparent}
@keyframes glass-marquee{to{transform:translateX(-50%)}}
[data-glass-marquee]{animation:glass-marquee var(--glass-marquee-duration,5s) linear infinite}
@keyframes glass-draw{from{stroke-dashoffset:25}}
[data-glass-draw]{stroke-dasharray:25;animation:glass-draw .28s ease-out both}
@keyframes glass-spin{to{transform:rotate(1turn)}}
[data-glass-spin]{animation:glass-spin .8s linear infinite}
@keyframes glass-fade{from{opacity:0}}
@keyframes glass-breathe{50%{opacity:.4}}
@media (prefers-reduced-motion:reduce){[data-glass-marquee],[data-glass-draw]{animation:none}[data-glass-spin]{animation:glass-breathe 1.6s ease-in-out infinite}}
`

export const GLASS_REVEAL = 'duration-150 ease-out motion-reduce:transition-none'

export const lightGlass = (_host: Element) => {}

export function whenSettled(hold: (timer: number) => void, take: () => void) {
  hold(
    window.setTimeout(() => {
      hold(0)
      take()
    }, 120),
  )
}

export function followGlass(_root: Element) {}

export function useGlassTempo(own?: GlassTempo): GlassTempo {
  return useSyncExternalStore(onGlassTempo, () => tempoOf(own), () => own ?? 'default')
}

export function GlassSwap({ children }: { children?: ReactNode }) {
  return <>{children}</>
}

export function GlassReveal({
  word,
  shown,
  keep = false,
  children,
}: {
  word: ReactNode
  shown: boolean
  keep?: boolean
  children?: ReactNode
}) {
  if (keep) {
    return (
      <span className="inline-flex items-center">
        {children}
        {shown && (
          <span className="ps-[var(--glass-gap,0.45em)] whitespace-nowrap transition-opacity duration-150">
            {word}
          </span>
        )}
      </span>
    )
  }
  return (
    <span className="inline-flex items-center whitespace-nowrap transition-opacity duration-150">
      {shown ? word : children}
    </span>
  )
}

export function GlassStyles() {
  return (
    <style href="liquid-glass" precedence="default">
      {GLASS_CSS}
    </style>
  )
}

export function GlassLayer(_props: GlassLayerProps) {
  return <GlassStyles />
}

export default GlassLayer
