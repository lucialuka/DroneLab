import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import type { ThemeName } from '@/lib/theme'
import { cn } from '@/lib/utils'

export interface InteractiveAsciiLogoProps {
  theme: ThemeName
  className?: string
}

interface AsciiCell {
  char: string
  fg: string
  fgRgb: [number, number, number]
  bg: string | null
  bgRgb: [number, number, number] | null
  row: number
  col: number
  isSpace: boolean
  isShade: boolean
}

// Exact verbatim 7-line DRONELAB ANSI/HTML logo. Do not alter any glyph, space, or color.
const VERBATIM_ASCII_LINES: readonly string[] = [
  '<span style="color:#5555FF">░▒▓▀▀</span><span style="color:#FFFFFF;background-color:#AAAAAA">░  </span><span style="color:#555555;background-color:#AAAAAA">░</span><span style="color:#AAAAAA">▄  </span><span style="color:#5555FF">░▒▓▀▀</span><span style="color:#FFFFFF;background-color:#AAAAAA">░</span><span style="color:#AAAAAA">██</span><span style="color:#555555;background-color:#AAAAAA">░░▒</span><span style="color:#AAAAAA"> </span><span style="color:#5555FF">░▒▓▀▀</span><span style="color:#FFFFFF;background-color:#AAAAAA">░  </span><span style="color:#555555;background-color:#AAAAAA">░░▒</span><span style="color:#AAAAAA"> </span><span style="color:#5555FF">░▒▓▀▀</span><span style="color:#FFFFFF;background-color:#AAAAAA">░  </span><span style="color:#555555;background-color:#AAAAAA">░░▒</span><span style="color:#AAAAAA"> </span><span style="color:#5555FF">░▒▓▀▀</span><span style="color:#FFFFFF;background-color:#AAAAAA">░░░</span><span style="color:#555555;background-color:#AAAAAA">░░▒</span><span style="color:#AAAAAA"> </span><span style="color:#5555FF">░▒▓▀▀</span><span style="color:#AAAAAA">       </span><span style="color:#5555FF">░▒▓▀▀</span><span style="color:#FFFFFF;background-color:#AAAAAA">░</span><span style="color:#AAAAAA">██</span><span style="color:#555555;background-color:#AAAAAA">░░▒</span><span style="color:#AAAAAA"> </span><span style="color:#5555FF">░▒▓▀▀</span><span style="color:#FFFFFF;background-color:#AAAAAA">░░░</span><span style="color:#555555;background-color:#AAAAAA">░░▒</span>',
  '<span style="color:#5555FF">▒▀</span><span style="color:#AAAAAA">▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">░▒</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">░░</span><span style="color:#555555;background-color:#AAAAAA">  </span><span style="color:#AAAAAA">▄ </span><span style="color:#5555FF">▒▀</span><span style="color:#AAAAAA">▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">░▒</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">░░</span><span style="color:#555555;background-color:#AAAAAA">  ░</span><span style="color:#AAAAAA"> </span><span style="color:#5555FF">▒▀</span><span style="color:#AAAAAA">▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">░▒</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">░░</span><span style="color:#555555;background-color:#AAAAAA">  ░</span><span style="color:#AAAAAA"> </span><span style="color:#5555FF">▒▀</span><span style="color:#AAAAAA">▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">░▒</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">░░</span><span style="color:#555555;background-color:#AAAAAA">  ░</span><span style="color:#AAAAAA"> </span><span style="color:#5555FF">▒▀</span><span style="color:#AAAAAA">▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">░▒</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">░░</span><span style="color:#555555;background-color:#AAAAAA">  ░</span><span style="color:#AAAAAA"> </span><span style="color:#5555FF">▒▀</span><span style="color:#AAAAAA">▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">░▒</span><span style="color:#AAAAAA">       </span><span style="color:#5555FF">▒▀</span><span style="color:#AAAAAA">▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">░▒</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">░░</span><span style="color:#555555;background-color:#AAAAAA">  ░</span><span style="color:#AAAAAA"> </span><span style="color:#5555FF">▒▀</span><span style="color:#AAAAAA">▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">░▒</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">░░</span><span style="color:#555555;background-color:#AAAAAA">  ░</span>',
  '<span style="color:#AAAAAA">▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">░░▒▓</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒▒░░</span><span style="color:#555555;background-color:#AAAAAA"> </span><span style="color:#AAAAAA"> ▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">░░▒▓</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒▒░░ </span><span style="color:#AAAAAA"> ▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">░░▒▓</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒▒░░</span><span style="color:#555555;background-color:#AAAAAA"> </span><span style="color:#AAAAAA"> ▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">░░▒▓</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒▒░░</span><span style="color:#555555;background-color:#AAAAAA"> </span><span style="color:#AAAAAA"> ▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">░░▒▓</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒▒░░</span><span style="color:#555555;background-color:#AAAAAA"> </span><span style="color:#AAAAAA"> ▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">░░▒▓</span><span style="color:#AAAAAA">       ▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">░░▒▓</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒▒░░ </span><span style="color:#AAAAAA"> ▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">░░▒▓</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒▒░░</span><span style="color:#555555;background-color:#AAAAAA"> </span>',
  '<span style="color:#FFFFFF;background-color:#AAAAAA">▒░▓▓▒</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">██▓▓▒</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒░▓▓▒</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▓▓▓▓▒</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒░▓▓▒</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">██▓▓▒</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒░▓▓▒</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">██▓▓▒</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒░▓▓▒</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">██▓▓▒</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒░▓▓▒</span><span style="color:#AAAAAA">       </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒░▓▓▒</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▓▓▓▓▒</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒░▓▓▒</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">██▓▓▒</span>',
  '<span style="color:#FFFFFF;background-color:#AAAAAA">▒▓▓██</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">██▓▓▒</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒▓▓██</span><span style="color:#FFFFFF">█</span><span style="color:#FFFFFF;background-color:#AAAAAA">██▓▓▒</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒▓▓██</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">██▓▓▒</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒▓▓██</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">██▓▓▒</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒▓▓██</span><span style="color:#FFFFFF">▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">██▓▓▒</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒▓▓██</span><span style="color:#FFFFFF">▄▄▄</span><span style="color:#AAAAAA">▄██ </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒▓▓██</span><span style="color:#FFFFFF">█</span><span style="color:#FFFFFF;background-color:#AAAAAA">██▓▓▒</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▒▓▓██</span><span style="color:#FFFFFF">▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">██▓▓</span><span style="color:#AAAAAA">▀</span>',
  '<span style="color:#FFFFFF;background-color:#AAAAAA">▓████</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">████▓</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▓████</span><span style="color:#FFFFFF">▀</span><span style="color:#FFFFFF;background-color:#AAAAAA">▓███</span><span style="color:#AAAAAA">  </span><span style="color:#FFFFFF;background-color:#AAAAAA">▓████</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">████▓</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▓████</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▓███▓</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▓████</span><span style="color:#AAAAAA">       </span><span style="color:#FFFFFF;background-color:#AAAAAA">▓█████▓▓▒░░</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▓████</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▓████</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▓████</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">▓████</span>',
  '<span style="color:#FFFFFF;background-color:#AAAAAA">█████</span><span style="color:#FFFFFF">▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">███</span><span style="color:#FFFFFF">▀</span><span style="color:#AAAAAA">  </span><span style="color:#FFFFFF;background-color:#AAAAAA">█████</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">█████</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">█████</span><span style="color:#FFFFFF">▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">█████</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">█████</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">█████</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">█████</span><span style="color:#FFFFFF">▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">█████</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">█████▓▒▒░░ </span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">█████</span><span style="color:#FFFFFF"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">█████</span><span style="color:#AAAAAA"> </span><span style="color:#FFFFFF;background-color:#AAAAAA">█████</span><span style="color:#FFFFFF">▄</span><span style="color:#FFFFFF;background-color:#AAAAAA">█████</span>',
]

const SHADE_RAMP = ['░', '▒', '▓', '█'] as const
const SHADE_CHARS = new Set<string>(SHADE_RAMP)
const SPAN_REGEX = /<span style="([^"]+)">([^<]*)<\/span>/g

const COBALT_RGB: [number, number, number] = [85, 85, 255]
const TERRACOTTA_RGB: [number, number, number] = [217, 119, 87]
const SPECULAR_WHITE_RGB: [number, number, number] = [255, 255, 255]

const BASE_FONT_SIZE = 12
const BASE_LINE_HEIGHT = 1.17
const MAX_SCALE = 1.2
const MIN_SCALE = 0.25
const MAX_TILT_DEG = 5.5
const CHAR_ASPECT_X = 0.52 // Courier New advance width vs line-height so ripple looks circular.
const EFFECT_RADIUS = 11.5

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '')
  const r = Number.parseInt(clean.slice(0, 2), 16)
  const g = Number.parseInt(clean.slice(2, 4), 16)
  const b = Number.parseInt(clean.slice(4, 6), 16)
  return [r, g, b]
}

function mixRgb(
  a: [number, number, number],
  b: [number, number, number],
  t: number,
): string {
  const u = Math.max(0, Math.min(1, t))
  const r = Math.round(a[0] + (b[0] - a[0]) * u)
  const g = Math.round(a[1] + (b[1] - a[1]) * u)
  const bl = Math.round(a[2] + (b[2] - a[2]) * u)
  return `rgb(${r}, ${g}, ${bl})`
}

function mixRgbTuple(
  a: [number, number, number],
  b: [number, number, number],
  t: number,
): [number, number, number] {
  const u = Math.max(0, Math.min(1, t))
  return [
    Math.round(a[0] + (b[0] - a[0]) * u),
    Math.round(a[1] + (b[1] - a[1]) * u),
    Math.round(a[2] + (b[2] - a[2]) * u),
  ]
}

function parseAsciiGrid(lines: readonly string[]): AsciiCell[][] {
  return lines.map((line, row) => {
    const cells: AsciiCell[] = []
    let col = 0
    SPAN_REGEX.lastIndex = 0
    let match: RegExpExecArray | null
    while ((match = SPAN_REGEX.exec(line)) !== null) {
      const styleStr = match[1]
      const text = match[2]
      const fgMatch = /(?:^|;)\s*color:(#[0-9A-Fa-f]{6})/.exec(styleStr)
      const bgMatch = /background-color:(#[0-9A-Fa-f]{6})/.exec(styleStr)
      const fg = fgMatch ? fgMatch[1] : '#FFFFFF'
      const bg = bgMatch ? bgMatch[1] : null
      const fgRgb = hexToRgb(fg)
      const bgRgb = bg ? hexToRgb(bg) : null
      for (const char of text) {
        cells.push({
          char,
          fg,
          fgRgb,
          bg,
          bgRgb,
          row,
          col,
          isSpace: char === ' ',
          isShade: SHADE_CHARS.has(char),
        })
        col += 1
      }
    }
    return cells
  })
}

const ASCII_GRID = parseAsciiGrid(VERBATIM_ASCII_LINES)
const ASCII_CELLS: readonly AsciiCell[] = ASCII_GRID.flat()
const ROW_COUNT = ASCII_GRID.length
const COL_COUNT = ASCII_GRID.reduce((max, row) => Math.max(max, row.length), 0)

export function InteractiveAsciiLogo({ theme, className }: InteractiveAsciiLogoProps) {
  const outerRef = useRef<HTMLDivElement>(null)
  const stageRef = useRef<HTMLDivElement>(null)
  const glowRef = useRef<HTMLDivElement>(null)
  const preRef = useRef<HTMLPreElement>(null)
  const cellRefs = useRef<(HTMLSpanElement | null)[]>([])

  const [metrics, setMetrics] = useState({ natW: 684, natH: 98, scale: 1 })

  const cellsByIndex = useMemo(() => ASCII_CELLS, [])

  // Measure unscaled <pre> size and fit all 95 columns cleanly on 7 lines with zero overflow.
  useLayoutEffect(() => {
    const outer = outerRef.current
    const pre = preRef.current
    if (!outer || !pre) return

    let disposed = false

    const computeLayout = () => {
      if (disposed) return
      const natW = pre.scrollWidth || 684
      const natH = pre.scrollHeight || 98
      const outerStyle = window.getComputedStyle(outer)
      const padX =
        Number.parseFloat(outerStyle.paddingLeft || '0') +
        Number.parseFloat(outerStyle.paddingRight || '0')
      const available = Math.max(180, outer.clientWidth - padX)
      const rawScale = available / natW
      const scale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, rawScale))
      setMetrics((prev) =>
        Math.abs(prev.natW - natW) < 0.5 &&
        Math.abs(prev.natH - natH) < 0.5 &&
        Math.abs(prev.scale - scale) < 0.002
          ? prev
          : { natW, natH, scale },
      )
    }

    computeLayout()

    const ro = new ResizeObserver(computeLayout)
    ro.observe(outer)

    if (document.fonts?.ready) {
      document.fonts.ready.then(computeLayout).catch(() => {})
    }

    return () => {
      disposed = true
      ro.disconnect()
    }
  }, [])

  // Spring-damped mouse reactivity with direct DOM updates (zero React re-renders per frame).
  useEffect(() => {
    const outer = outerRef.current
    const stage = stageRef.current
    const glow = glowRef.current
    if (!outer || !stage || !glow) return

    const reducedQuery = window.matchMedia('(prefers-reduced-motion: reduce)')
    const dirtyFlags = new Uint8Array(cellsByIndex.length)

    let active = false
    let targetX = 0.5
    let targetY = 0.5
    let currentX = 0.5
    let currentY = 0.5
    let intensity = 0
    let targetIntensity = 0
    let rafId = 0
    let lastTime = 0
    let phase = 0

    const setWrapperAttrs = (isActive: boolean, nx: number, ny: number) => {
      outer.setAttribute('data-pointer-active', isActive ? 'true' : 'false')
      outer.setAttribute('data-cursor-x', nx.toFixed(2))
      outer.setAttribute('data-cursor-y', ny.toFixed(2))
    }

    const restoreCell = (index: number) => {
      const el = cellRefs.current[index]
      if (!el) return
      const cell = cellsByIndex[index]
      if (el.textContent !== cell.char) el.textContent = cell.char
      el.style.color = cell.fg
      el.style.backgroundColor = cell.bg ?? ''
      el.style.textShadow = ''
      dirtyFlags[index] = 0
    }

    const resetAll = () => {
      for (let i = 0; i < cellsByIndex.length; i += 1) {
        if (dirtyFlags[i]) restoreCell(i)
      }
      stage.style.transform = ''
      glow.style.opacity = '0'
    }

    const tick = (now: number) => {
      rafId = 0
      const dt = lastTime ? Math.min(0.05, (now - lastTime) / 1000) : 0.016
      lastTime = now
      phase += dt * 4.4

      const follow = 1 - Math.exp(-dt * 12)
      const fade = 1 - Math.exp(-dt * (targetIntensity > intensity ? 10 : 5.5))

      currentX += (targetX - currentX) * follow
      currentY += (targetY - currentY) * follow
      intensity += (targetIntensity - intensity) * fade

      if (intensity <= 0.004 && targetIntensity === 0) {
        intensity = 0
        resetAll()
        lastTime = 0
        return
      }

      // Subtle 3D perspective tilt capped at ~5.5deg.
      const tiltY = (currentX - 0.5) * 2 * MAX_TILT_DEG * intensity
      const tiltX = (0.5 - currentY) * 2 * MAX_TILT_DEG * intensity
      stage.style.transform = `perspective(900px) rotateX(${tiltX.toFixed(2)}deg) rotateY(${tiltY.toFixed(2)}deg)`

      // Ambient chromatic spotlight behind the ASCII cells.
      const gx = (currentX * 100).toFixed(1)
      const gy = (currentY * 100).toFixed(1)
      glow.style.opacity = (intensity * 0.85).toFixed(3)
      glow.style.background = `radial-gradient(280px circle at ${gx}% ${gy}%, rgba(217,119,87,0.22), rgba(85,85,255,0.20) 42%, transparent 74%)`

      const cursorCol = currentX * (COL_COUNT - 1)
      const cursorRow = currentY * (ROW_COUNT - 1)

      for (let i = 0; i < cellsByIndex.length; i += 1) {
        const cell = cellsByIndex[i]
        const dx = (cell.col - cursorCol) * CHAR_ASPECT_X
        const dy = cell.row - cursorRow
        const dist = Math.hypot(dx, dy)

        if (dist > EFFECT_RADIUS) {
          if (dirtyFlags[i]) restoreCell(i)
          continue
        }

        const el = cellRefs.current[i]
        if (!el) continue

        const falloff = 1 - dist / EFFECT_RADIUS
        const strength = falloff * falloff * intensity
        const wave = Math.sin(dist * 1.15 - phase) * 0.5 + 0.5

        // Chromatic wave: original ANSI -> cobalt -> terracotta -> specular white core.
        let targetColor: [number, number, number]
        if (falloff > 0.68) {
          targetColor = mixRgbTuple(TERRACOTTA_RGB, SPECULAR_WHITE_RGB, (falloff - 0.68) / 0.32)
        } else if (falloff > 0.32) {
          targetColor = mixRgbTuple(COBALT_RGB, TERRACOTTA_RGB, (falloff - 0.32) / 0.36)
        } else {
          targetColor = mixRgbTuple(cell.fgRgb, COBALT_RGB, falloff / 0.32)
        }

        const fgMix = Math.min(1, strength * 1.45 + wave * falloff * 0.22 * intensity)
        el.style.color = mixRgb(cell.fgRgb, targetColor, fgMix)

        if (cell.bgRgb) {
          const bgAccent = falloff > 0.45 ? TERRACOTTA_RGB : COBALT_RGB
          el.style.backgroundColor = mixRgb(cell.bgRgb, bgAccent, strength * 0.34)
        } else if (!cell.isSpace && strength > 0.14) {
          el.style.backgroundColor = `rgba(85, 85, 255, ${(strength * 0.18).toFixed(3)})`
        } else {
          el.style.backgroundColor = cell.bg ?? ''
        }

        if (!cell.isSpace && strength > 0.26) {
          el.style.textShadow = `0 0 ${(strength * 10).toFixed(1)}px rgba(217, 119, 87, ${(strength * 0.55).toFixed(2)})`
        } else {
          el.style.textShadow = ''
        }

        // Gently ripple shade glyphs inside the cursor crest, restoring exact char as it relaxes.
        if (cell.isShade && !cell.isSpace) {
          const ripplePower = strength * (0.65 + wave * 0.7)
          if (ripplePower > 0.22) {
            const origIdx = SHADE_RAMP.indexOf(cell.char as (typeof SHADE_RAMP)[number])
            const step = Math.round(ripplePower * 2.2)
            const nextChar = SHADE_RAMP[Math.min(SHADE_RAMP.length - 1, origIdx + step)]
            if (el.textContent !== nextChar) el.textContent = nextChar
          } else if (el.textContent !== cell.char) {
            el.textContent = cell.char
          }
        } else if (el.textContent !== cell.char) {
          el.textContent = cell.char
        }

        dirtyFlags[i] = 1
      }

      rafId = window.requestAnimationFrame(tick)
    }

    const schedule = () => {
      if (!rafId && !reducedQuery.matches) {
        rafId = window.requestAnimationFrame(tick)
      }
    }

    const updateFromClient = (clientX: number, clientY: number, isDirect: boolean) => {
      const rect = outer.getBoundingClientRect()
      if (rect.width <= 0 || rect.height <= 0) return

      const inside =
        clientX >= rect.left &&
        clientX <= rect.right &&
        clientY >= rect.top &&
        clientY <= rect.bottom

      const haloMargin = 96
      const near =
        clientX >= rect.left - haloMargin &&
        clientX <= rect.right + haloMargin &&
        clientY >= rect.top - haloMargin &&
        clientY <= rect.bottom + haloMargin

      const nx = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width))
      const ny = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height))

      if (inside || isDirect) {
        active = true
        targetX = nx
        targetY = ny
        targetIntensity = 1
        setWrapperAttrs(true, nx, ny)
        schedule()
      } else if (near) {
        active = false
        targetX = nx
        targetY = ny
        targetIntensity = 0.48
        setWrapperAttrs(false, nx, ny)
        schedule()
      } else if (targetIntensity !== 0 || active) {
        active = false
        targetIntensity = 0
        setWrapperAttrs(false, targetX, targetY)
        schedule()
      }
    }

    const onPointerMove = (e: PointerEvent) => {
      if (reducedQuery.matches) return
      updateFromClient(e.clientX, e.clientY, true)
    }

    const onPointerLeave = () => {
      active = false
      targetIntensity = 0
      setWrapperAttrs(false, targetX, targetY)
      schedule()
    }

    const onWindowPointerMove = (e: PointerEvent) => {
      if (reducedQuery.matches) return
      if (e.pointerType === 'touch') return
      updateFromClient(e.clientX, e.clientY, false)
    }

    const onReducedChange = () => {
      if (reducedQuery.matches) {
        if (rafId) {
          window.cancelAnimationFrame(rafId)
          rafId = 0
        }
        active = false
        intensity = 0
        targetIntensity = 0
        resetAll()
        setWrapperAttrs(false, 0.5, 0.5)
      }
    }

    outer.addEventListener('pointermove', onPointerMove, { passive: true })
    outer.addEventListener('pointerenter', onPointerMove, { passive: true })
    outer.addEventListener('pointerleave', onPointerLeave, { passive: true })
    window.addEventListener('pointermove', onWindowPointerMove, { passive: true })
    reducedQuery.addEventListener('change', onReducedChange)

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId)
      outer.removeEventListener('pointermove', onPointerMove)
      outer.removeEventListener('pointerenter', onPointerMove)
      outer.removeEventListener('pointerleave', onPointerLeave)
      window.removeEventListener('pointermove', onWindowPointerMove)
      reducedQuery.removeEventListener('change', onReducedChange)
      resetAll()
    }
  }, [cellsByIndex])

  const scaledW = Math.ceil(metrics.natW * metrics.scale)
  const scaledH = Math.ceil(metrics.natH * metrics.scale)

  return (
    <div
      ref={outerRef}
      data-pointer-active="false"
      data-cursor-x="0.50"
      data-cursor-y="0.50"
      className={cn(
        'relative isolate w-full max-w-[960px] overflow-hidden rounded-[22px] bg-black px-3 py-4 sm:rounded-[26px] sm:px-6 sm:py-6 select-none',
        theme === 'dark'
          ? 'border border-white/[0.12] shadow-[0_0_0_1px_rgba(255,255,255,0.03)_inset,0_24px_70px_rgba(0,0,0,0.75)]'
          : 'border border-[#181613]/20 shadow-[0_20px_54px_rgba(24,22,19,0.18),0_2px_6px_rgba(24,22,19,0.1)]',
        className,
      )}
    >
      {/* Subtle radial chromatic bloom driven by rAF */}
      <div
        ref={glowRef}
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 z-0 opacity-0 transition-opacity duration-200"
      />

      {/* Crisp minimal top specular hairline inside the obsidian frame */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-6 top-0 z-10 h-px bg-gradient-to-r from-transparent via-white/20 to-transparent"
      />

      {/* Centered, proportionally scaled stage preserving all 95 cols x 7 lines verbatim */}
      <div
        ref={stageRef}
        className="relative z-10 mx-auto will-change-transform"
        style={{ width: `${scaledW}px`, height: `${scaledH}px` }}
      >
        <pre
          ref={preRef}
          role="img"
          aria-label="DRONELAB"
          className="m-0 p-0 text-left origin-top-left"
          style={{
            fontFamily: "'Courier New', Courier, monospace",
            fontSize: `${BASE_FONT_SIZE}px`,
            lineHeight: BASE_LINE_HEIGHT,
            whiteSpace: 'pre',
            letterSpacing: '0px',
            fontVariantLigatures: 'none',
            width: 'max-content',
            transform: `scale(${metrics.scale})`,
            transformOrigin: 'top left',
          }}
        >
          {ASCII_GRID.map((row, rowIndex) => (
            <span key={rowIndex} aria-hidden="true" className="block">
              {row.map((cell) => {
                const flatIndex = rowIndex * COL_COUNT + cell.col
                return (
                  <span
                    key={cell.col}
                    ref={(node) => {
                      cellRefs.current[flatIndex] = node
                    }}
                    style={{
                      color: cell.fg,
                      backgroundColor: cell.bg ?? undefined,
                    }}
                  >
                    {cell.char}
                  </span>
                )
              })}
            </span>
          ))}
        </pre>
      </div>
    </div>
  )
}

export default InteractiveAsciiLogo
