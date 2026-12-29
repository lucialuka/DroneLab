import { Cancel01Icon, SlidersHorizontalIcon } from '@hugeicons/core-free-icons'
import { HugeiconsIcon } from '@hugeicons/react'
import { useEffect, useId, useState } from 'react'

import type {
  SceneChapterId,
  SceneControlsState,
} from '@/components/background/DroneLabBackdrop3D'
import { GlassButton, GlassCard } from '@/components/liquid-glass'
import { RangeSlider } from '@/components/liquid-glass/controls/RangeSlider'
import { Switch } from '@/components/liquid-glass/controls/Switch'
import { useTheme, type ThemeName } from '@/lib/theme'
import { cn } from '@/lib/utils'

export type { SceneChapterId, SceneControlsState }

export interface SceneControlDockProps {
  controls: SceneControlsState
  onChange: (next: SceneControlsState) => void
  activeChapter: Exclude<SceneChapterId, 'auto'>
  scrollProgress: number
  theme?: ThemeName
}

const CHAPTER_ITEMS: readonly { id: SceneChapterId; label: string }[] = [
  { id: 'auto', label: 'Auto' },
  { id: 'airframe', label: 'Craft' },
  { id: 'fleet', label: 'Fleet' },
  { id: 'globe', label: 'Globe' },
  { id: 'seafloor', label: 'Canyon' },
  { id: 'orbit', label: 'Orbit' },
]

const CHAPTER_LABELS: Record<Exclude<SceneChapterId, 'auto'>, string> = {
  airframe: 'Craft',
  fleet: 'Fleet',
  globe: 'Globe',
  seafloor: 'Canyon',
  orbit: 'Orbit',
}

export function SceneControlDock({
  controls,
  onChange,
  activeChapter,
  scrollProgress,
  theme: themeOverride,
}: SceneControlDockProps) {
  const systemTheme = useTheme()
  const theme = themeOverride ?? systemTheme
  const [open, setOpen] = useState(false)
  const panelId = useId()

  useEffect(() => {
    if (!open) return
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [open])

  const clampedProgress = Math.max(0, Math.min(1, scrollProgress))
  const progressPercent = Math.round(clampedProgress * 100)
  const activeLabel = CHAPTER_LABELS[activeChapter]
  const accentColor = theme === 'dark' ? '#d97757' : '#b85532'

  const updateControls = (patch: Partial<SceneControlsState>) => {
    onChange({ ...controls, ...patch })
  }

  return (
    <aside
      aria-label="3D scene controls"
      className="fixed bottom-4 right-4 z-30 flex flex-col items-end sm:bottom-5 sm:right-5"
    >
      {open ? (
        <GlassCard
          id={panelId}
          live
          surface="hybrid"
          className="font-ui w-[292px] max-w-[calc(100vw-2rem)] rounded-[24px] p-4"
        >
          <div className="flex flex-col gap-4">
            {/* Header */}
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <span className="text-[0.9375rem] font-semibold leading-none tracking-[-0.01em] text-neutral-900 dark:text-white">
                  3D Scene
                </span>
                <span className="truncate rounded-full bg-black/[0.06] px-2 py-0.5 text-[0.875rem] font-medium leading-tight text-neutral-700 dark:bg-white/[0.1] dark:text-neutral-200">
                  {activeLabel}
                </span>
              </div>

              <GlassButton
                size="sm"
                className="w-8 !px-0"
                onClick={() => setOpen(false)}
                aria-label="Collapse 3D scene inspector"
              >
                <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} />
              </GlassButton>
            </div>

            {/* Chapter Selector */}
            <div className="flex flex-col gap-1.5">
              <span className="text-[0.875rem] font-medium text-neutral-600 dark:text-neutral-300">
                Chapter
              </span>
              <div
                role="radiogroup"
                aria-label="3D camera chapter"
                className="grid grid-cols-3 gap-1.5"
              >
                {CHAPTER_ITEMS.map((item) => {
                  const selected = controls.chapter === item.id
                  return (
                    <button
                      key={item.id}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      onClick={() => updateControls({ chapter: item.id })}
                      className={cn(
                        'h-9 cursor-pointer rounded-full px-2 text-[0.875rem] font-semibold transition-colors outline-none focus-visible:ring-2 focus-visible:ring-[#3291FF]',
                        selected
                          ? 'bg-[#b85532] text-white shadow-sm dark:bg-[#d97757] dark:text-black'
                          : 'bg-black/[0.06] text-neutral-800 hover:bg-black/[0.11] dark:bg-white/[0.09] dark:text-neutral-100 dark:hover:bg-white/[0.16]',
                      )}
                    >
                      {item.label}
                    </button>
                  )
                })}
              </div>
            </div>

            {/* Hairline divider */}
            <div className="h-px bg-black/10 dark:bg-white/12" />

            {/* Mesh / Ray toggles via genuine Liquid Glass Switch */}
            <div className="flex flex-col gap-3">
              <div className="[&>div]:flex [&>div]:w-full [&>div]:items-center [&>div]:justify-between [&_label>span]:text-[0.875rem] [&_label>span]:font-medium">
                <Switch
                  label="Wireframe"
                  labelSide="left"
                  size="sm"
                  theme={theme}
                  color={accentColor}
                  checked={controls.wireframe}
                  onChange={(wireframe) => updateControls({ wireframe })}
                />
              </div>
              <div className="[&>div]:flex [&>div]:w-full [&>div]:items-center [&>div]:justify-between [&_label>span]:text-[0.875rem] [&_label>span]:font-medium">
                <Switch
                  label="Sensor Rays"
                  labelSide="left"
                  size="sm"
                  theme={theme}
                  color={accentColor}
                  checked={controls.rays}
                  onChange={(rays) => updateControls({ rays })}
                />
              </div>
            </div>

            {/* Rotor speed via genuine Liquid Glass RangeSlider */}
            <div className="pt-0.5 [&_.text-neutral-500]:!text-neutral-800 dark:[&_.text-neutral-500]:!text-neutral-100 [&_.text-neutral-500]:font-mono [&_.text-neutral-500]:tabular-nums">
              <RangeSlider
                label="Rotor Speed"
                min={0}
                max={2.5}
                step={0.1}
                size="sm"
                theme={theme}
                color={accentColor}
                value={controls.rotorSpeed}
                onChange={(next) =>
                  updateControls({
                    rotorSpeed: Math.round(next * 10) / 10,
                  })
                }
              />
            </div>

            {/* Live Scroll Depth Readout */}
            <div className="flex flex-col gap-1.5 border-t border-black/10 pt-3 dark:border-white/12">
              <div className="flex items-center justify-between text-[0.875rem] text-neutral-700 dark:text-neutral-200">
                <span className="font-medium">
                  {controls.chapter === 'auto' ? 'Scroll Sync' : 'Locked View'}
                </span>
                <span className="font-mono tabular-nums font-medium">
                  {progressPercent}%
                </span>
              </div>
              <div
                aria-hidden="true"
                className="h-1.5 w-full overflow-hidden rounded-full bg-black/10 dark:bg-white/12"
              >
                <div
                  className="h-full rounded-full bg-[#b85532] transition-[width] duration-150 dark:bg-[#d97757]"
                  style={{ width: `${progressPercent}%` }}
                />
              </div>
            </div>
          </div>
        </GlassCard>
      ) : (
        <GlassButton
          size="md"
          material="tinted"
          tempo="quick"
          onClick={() => setOpen(true)}
          aria-expanded={false}
          aria-controls={panelId}
          aria-label={`Open 3D Scene controls (${activeLabel})`}
          icon={<HugeiconsIcon icon={SlidersHorizontalIcon} strokeWidth={1.8} />}
          iconPosition="start"
          className="font-ui !px-3.5 sm:!px-5 border border-black/10 bg-[#faf6ed] text-[#181613] shadow-sm dark:border-white/15 dark:bg-[#1a1a1e] dark:text-[#f5f4f0]"
        >
          {[
            <span
              key="label"
              className="hidden sm:inline [color:#181613] dark:[color:#f5f4f0]"
            >
              3D Scene
            </span>,
            <span
              key="dot"
              aria-hidden="true"
              className="hidden sm:inline-block size-1.5 rounded-full bg-[#a64a2a] dark:bg-[#d97757]"
            />,
            <span
              key="chapter"
              className="hidden sm:inline [color:#181613] dark:[color:#f5f4f0]"
            >
              {activeLabel}
            </span>,
            <span
              key="mobile"
              className="sm:hidden [color:#181613] dark:[color:#f5f4f0]"
            >
              3D
            </span>,
          ]}
        </GlassButton>
      )}
    </aside>
  )
}

export default SceneControlDock
