import { Component, type ErrorInfo, type ReactNode, useEffect } from 'react'
import { GlassStyles } from '@/components/liquid-glass'
import { TopBar } from '@/components/TopBar'
import { DevicePanel, EnvironmentPanel, RLModelPanel } from '@/components/LeftPanel'
import { LuciaPanel } from '@/components/RightPanel'
import { DatasetExplorer } from '@/components/DatasetView'
import { GlobeMapPicker, Viewport3D } from '@/components/Viewport3D'
import { useKeyboardControl } from '@/hooks/useKeyboardControl'
import { wsUrl } from '@/lib/runtimeConfig'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type { SimFrame, StageId } from '@/types/dronelab'

const VALID_STAGES = new Set<StageId>(['device', 'world', 'train', 'dataset'])

class ViewportErrorBoundary extends Component<
  { children: ReactNode },
  { hasError: boolean; message: string }
> {
  state = { hasError: false, message: '' }

  static getDerivedStateFromError(error: Error) {
    return { hasError: true, message: error.message || '3D Viewport rendering error' }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('[ViewportErrorBoundary]', error, info)
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="flex h-full w-full flex-col items-center justify-center gap-3 bg-black p-6 text-center">
          <div className="font-serif-display text-[18px] text-ink">3D Viewport recovery</div>
          <p className="max-w-md font-mono text-[11px] text-[#FF453A]">{this.state.message}</p>
          <button
            type="button"
            onClick={() => this.setState({ hasError: false, message: '' })}
            className="cursor-pointer rounded-full bg-ink px-4 py-1.5 text-[12px] font-medium text-black transition-opacity hover:opacity-90"
          >
            Reload Viewport
          </button>
        </div>
      )
    }
    return this.props.children
  }
}

function useSimWebSocket() {
  useEffect(() => {
    let alive = true
    let ws: WebSocket | null = null
    let retryTimer: number | null = null
    let retryDelay = 1000

    const connect = () => {
      if (!alive) return
      const url = wsUrl('/ws/sim')
      try {
        ws = new WebSocket(url)
      } catch {
        retryTimer = window.setTimeout(connect, retryDelay)
        return
      }

      ws.onopen = () => {
        retryDelay = 1000
        useDroneLabStore.getState().setWsConnection(ws, true)
      }

      ws.onmessage = (evt) => {
        try {
          const data = JSON.parse(evt.data) as SimFrame
          if (data && data.type === 'sim_frame') {
            useDroneLabStore.getState().ingestSimFrame(data)
          }
        } catch {
          // ignore non-JSON frames
        }
      }

      ws.onclose = () => {
        useDroneLabStore.getState().setWsConnection(null, false)
        if (!alive) return
        retryTimer = window.setTimeout(connect, retryDelay)
        retryDelay = Math.min(5000, retryDelay * 1.5)
      }

      ws.onerror = () => {
        ws?.close()
      }
    }

    connect()
    return () => {
      alive = false
      if (retryTimer !== null) window.clearTimeout(retryTimer)
      ws?.close()
      useDroneLabStore.getState().setWsConnection(null, false)
    }
  }, [])
}

export function App() {
  const activeStage = useDroneLabStore((s) => s.activeStage)
  const mapPickerOpen = useDroneLabStore((s) => s.mapPickerOpen)
  const setMapPickerOpen = useDroneLabStore((s) => s.setMapPickerOpen)
  const leftPanelOpen = useDroneLabStore((s) => s.leftPanelOpen)
  const rightPanelOpen = useDroneLabStore((s) => s.rightPanelOpen)
  const bootstrap = useDroneLabStore((s) => s.bootstrap)
  const setActiveStage = useDroneLabStore((s) => s.setActiveStage)

  useKeyboardControl()
  useSimWebSocket()

  useEffect(() => {
    bootstrap()
  }, [bootstrap])

  useEffect(() => {
    const initial = new URLSearchParams(window.location.search).get('stage')
    if (initial && VALID_STAGES.has(initial as StageId)) {
      setActiveStage(initial as StageId)
    }
    return window.dronelabDesktop?.onNavigateStage?.((stage) => {
      if (VALID_STAGES.has(stage)) setActiveStage(stage)
    })
  }, [setActiveStage])

  return (
    <div className="flex h-dvh w-screen flex-col overflow-hidden bg-black text-ink">
      <GlassStyles />
      <TopBar />

      <main className="flex min-h-0 min-w-0 flex-1 gap-3 p-3">
        {/* Left Inspector Column (responsive width, collapses for full-workspace Map Picker) */}
        {!mapPickerOpen && leftPanelOpen && (
          <aside className="studio-panel min-h-0 w-[clamp(276px,25vw,348px)] shrink-0 overflow-x-hidden overflow-y-auto rounded-2xl p-4">
            {activeStage === 'device' && <DevicePanel />}
            {activeStage === 'world' && <EnvironmentPanel />}
            {(activeStage === 'train' || activeStage === 'dataset') && <RLModelPanel />}
          </aside>
        )}

        {/* Center 3D Viewport / Full-Workspace World Picker / Dataset Explorer */}
        <section className="relative min-h-0 min-w-0 flex-1 overflow-hidden rounded-2xl border border-white/[0.08] bg-black">
          {mapPickerOpen ? (
            <GlobeMapPicker open={mapPickerOpen} onClose={() => setMapPickerOpen(false)} />
          ) : (
            <>
              <div
                className={
                  activeStage === 'dataset'
                    ? 'invisible absolute inset-0'
                    : 'h-full w-full'
                }
                aria-hidden={activeStage === 'dataset'}
              >
                <ViewportErrorBoundary>
                  <Viewport3D className="h-full w-full" />
                </ViewportErrorBoundary>
              </div>
              {activeStage === 'dataset' && (
                <div className="absolute inset-0">
                  <DatasetExplorer />
                </div>
              )}
            </>
          )}
        </section>

        {/* Right column: Lucia (collapses for Map Picker) */}
        {!mapPickerOpen && rightPanelOpen && (
          <aside className="studio-panel min-h-0 w-[clamp(272px,23vw,336px)] shrink-0 overflow-hidden rounded-2xl">
            <LuciaPanel />
          </aside>
        )}
      </main>
    </div>
  )
}

export default App
