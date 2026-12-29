import { useCallback, useEffect, useMemo, useState } from 'react'

import {
  DroneLabBackdrop3D,
  type SceneChapterId,
  type SceneControlsState,
} from '@/components/background/DroneLabBackdrop3D'
import { GlassStyles, GlassSurfaceProvider } from '@/components/liquid-glass'
import { GlassToaster, toast } from '@/components/liquid-glass/glass-toast'
import { SceneControlDock } from '@/components/navigation/SceneControlDock'
import { TopNavBar } from '@/components/navigation/TopNavBar'
import { ArchitectureSection } from '@/components/sections/ArchitectureSection'
import { CapabilitiesSection } from '@/components/sections/CapabilitiesSection'
import { DemoShowcaseSection } from '@/components/sections/DemoShowcaseSection'
import { DownloadSection } from '@/components/sections/DownloadSection'
import { FooterSection } from '@/components/sections/FooterSection'
import { HeroSection } from '@/components/sections/HeroSection'
import { REPO_URL, STUDIO_URL } from '@/data/siteContent'
import {
  detectMacArch,
  formatBytes,
  triggerDirectDownload,
  useLatestRelease,
  type ReleaseArch,
} from '@/lib/release'
import { toggleTheme, useTheme } from '@/lib/theme'

const SECTION_IDS = ['overview', 'demo', 'capabilities', 'architecture', 'download'] as const

const INITIAL_SCENE_CONTROLS: SceneControlsState = {
  chapter: 'auto',
  wireframe: false,
  rays: true,
  rotorSpeed: 1,
}

export function App() {
  const theme = useTheme()
  const { release, loading } = useLatestRelease()
  const detectedArch = useMemo<ReleaseArch>(() => detectMacArch(), [])

  const [activeSection, setActiveSection] = useState<string>('overview')
  const [sceneControls, setSceneControls] = useState<SceneControlsState>(INITIAL_SCENE_CONTROLS)
  const [activeChapter, setActiveChapter] = useState<Exclude<SceneChapterId, 'auto'>>('airframe')
  const [scrollProgress, setScrollProgress] = useState<number>(0)

  // Track visible chapter section via IntersectionObserver for TopNavBar highlighting.
  useEffect(() => {
    const sections = SECTION_IDS.map((id) => document.getElementById(id)).filter(
      (el): el is HTMLElement => el !== null,
    )
    if (sections.length === 0) return

    const ratios = new Map<string, number>()

    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          ratios.set(entry.target.id, entry.isIntersecting ? entry.intersectionRatio : 0)
        }
        let bestId: string | null = null
        let bestRatio = 0
        for (const id of SECTION_IDS) {
          const ratio = ratios.get(id) ?? 0
          if (ratio > bestRatio) {
            bestRatio = ratio
            bestId = id
          }
        }
        if (bestId) {
          setActiveSection(bestId)
        }
      },
      {
        rootMargin: '-18% 0px -32% 0px',
        threshold: [0, 0.15, 0.35, 0.55, 0.75, 1],
      },
    )

    sections.forEach((section) => observer.observe(section))
    return () => observer.disconnect()
  }, [])

  const handleToggleTheme = useCallback(() => {
    toggleTheme()
  }, [])

  const handleNavigateSection = useCallback((sectionId: string) => {
    const target = document.getElementById(sectionId)
    if (!target) return
    setActiveSection(sectionId)
    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches
    target.scrollIntoView({
      behavior: prefersReducedMotion ? 'auto' : 'smooth',
      block: 'start',
    })
  }, [])

  const handleDirectDownload = useCallback(
    (arch: ReleaseArch = detectedArch) => {
      const asset = release.assets[arch]
      triggerDirectDownload(asset)
      toast.success(`Downloading DroneLab ${release.version}`, {
        description: `${asset.filename} · ${formatBytes(asset.sizeBytes)} — starting in your browser`,
      })
    },
    [detectedArch, release],
  )

  const handleScrollChapterChange = useCallback(
    (chapter: Exclude<SceneChapterId, 'auto'>, progress: number) => {
      setActiveChapter(chapter)
      setScrollProgress(progress)
    },
    [],
  )

  return (
    <GlassSurfaceProvider surface="hybrid">
      <GlassStyles />
      <GlassToaster side="bottom" align="start" title="DroneLab" />

      <div className="relative min-h-screen w-full overflow-x-clip bg-canvas text-ink">
        <a
          href="#main-content"
          className="sr-only focus:not-sr-only focus:fixed focus:top-4 focus:left-4 focus:z-50 focus:rounded-full focus:bg-surface-elevated focus:px-4 focus:py-2 focus:font-sans focus:text-sm focus:font-semibold focus:text-ink focus:ring-2 focus:ring-accent"
        >
          Skip to content
        </a>

        {/* Fixed full-viewport WebGL2 3D robotics backdrop */}
        <DroneLabBackdrop3D
          theme={theme}
          controls={sceneControls}
          onScrollChapterChange={handleScrollChapterChange}
        />

        {/* Floating Liquid Glass navigation bar */}
        <TopNavBar
          theme={theme}
          onToggleTheme={handleToggleTheme}
          activeSection={activeSection}
          onNavigateSection={handleNavigateSection}
          latestVersion={release.version}
          onDirectDownload={() => handleDirectDownload(detectedArch)}
          studioUrl={STUDIO_URL}
          repoUrl={REPO_URL}
        />

        {/* Editorial scrolling chapters */}
        <main id="main-content" className="relative z-10 w-full">
          <HeroSection
            theme={theme}
            release={release}
            detectedArch={detectedArch}
            onDirectDownload={handleDirectDownload}
            onNavigateSection={handleNavigateSection}
          />
          <DemoShowcaseSection />
          <CapabilitiesSection />
          <ArchitectureSection />
          <DownloadSection
            release={release}
            detectedArch={detectedArch}
            loading={loading}
            onDirectDownload={handleDirectDownload}
          />
        </main>

        <FooterSection
          theme={theme}
          latestVersion={release.version}
          onToggleTheme={handleToggleTheme}
        />

        {/* Collapsible Generative-UI 3D scene inspector */}
        <SceneControlDock
          controls={sceneControls}
          onChange={setSceneControls}
          activeChapter={activeChapter}
          scrollProgress={scrollProgress}
        />
      </div>
    </GlassSurfaceProvider>
  )
}

export default App
