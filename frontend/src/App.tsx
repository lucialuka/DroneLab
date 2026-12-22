import { Component, type ErrorInfo, type ReactNode, useEffect } from 'react'
import { GlassStyles } from '@/components/liquid-glass'
import { GlassToaster } from '@/components/liquid-glass/glass-toast'
import { TopBar } from '@/components/TopBar'
import { DevicePanel, EnvironmentPanel, RLModelPanel } from '@/components/LeftPanel'
import { AIConnectionPanel } from '@/components/RightPanel'
import { DatasetExplorer } from '@/components/DatasetView'
import { GlobeMapPicker, Viewport3D } from '@/components/Viewport3D'
import { useKeyboardControl } from '@/hooks/useKeyboardControl'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type { SimFrame } from '@/types/dronelab'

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
        <div className="flex h-full w-full flex-col items-center justify-center gap-3 bg-[#050608] p-6 text-center">
          <div className="text-[14px] font-semibold text-white">3D Viewport recovery</div>
          <p className="max-w-md font-mono text-[11px] text-rose-300">{this.state.message}</p>
          <button
            type="button"
            onClick={() => this.setState({ hasError: false, message: '' })}
            className="cursor-pointer rounded-full bg-[#3291ff] px-4 py-1.5 text-[12px] font-medium text-white"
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
      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      const url = `${protocol}//${window.location.host}/ws/sim`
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

  useKeyboardControl()
  useSimWebSocket()

  useEffect(() => {
    bootstrap()
  }, [bootstrap])

  return (
    <div className="flex h-dvh w-screen flex-col overflow-hidden bg-black text-[#f5f5f7]">
      <GlassStyles />
      <TopBar />

      <main className="flex min-h-0 flex-1 gap-3 p-3">
        {/* Left Inspector Column (auto-collapses while full-workspace Globe/Map Picker is open) */}
        {!mapPickerOpen && leftPanelOpen && (
          <aside className="studio-panel min-h-0 w-[360px] shrink-0 overflow-y-auto rounded-2xl p-4">
            {activeStage === 'device' && <DevicePanel />}
            {activeStage === 'world' && <EnvironmentPanel />}
            {(activeStage === 'train' || activeStage === 'dataset') && <RLModelPanel />}
          </aside>
        )}

        {/* Center 3D Viewport / Full-Workspace World Picker / Dataset Explorer */}
        <section className="relative min-h-0 min-w-0 flex-1 overflow-hidden rounded-2xl border border-white/10 bg-black">
          {mapPickerOpen ? (
            <GlobeMapPicker open={mapPickerOpen} onClose={() => setMapPickerOpen(false)} />
          ) : activeStage === 'dataset' ? (
            <DatasetExplorer />
          ) : (
            <ViewportErrorBoundary>
              <Viewport3D className="h-full w-full" />
            </ViewportErrorBoundary>
          )}
        </section>

        {/* Right AI Service & Copilot Column (auto-collapses while Globe/Map Picker is open) */}
        {!mapPickerOpen && rightPanelOpen && (
          <aside className="studio-panel min-h-0 w-[340px] shrink-0 overflow-hidden rounded-2xl">
            <AIConnectionPanel />
          </aside>
        )}
      </main>

      <GlassToaster side="top" align="start" offset={68} title="DroneLab" />
    </div>
  )
}

export default App
