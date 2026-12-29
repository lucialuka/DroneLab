import { Component, useCallback, useEffect, useRef, useState, type ErrorInfo, type ReactNode } from 'react'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import { DeviceStageCustomizer } from './DeviceStageCustomizer'
import { HudOverlay } from './HudOverlay'
import { getBodyComponentId } from './RobotBuilder3D'
import { SceneEngine } from './SceneEngine'

class ViewportErrorBoundary extends Component<
  { children: ReactNode },
  { hasError: boolean; message: string }
> {
  state = { hasError: false, message: '' }

  static getDerivedStateFromError(error: Error) {
    return { hasError: true, message: error.message || '3D viewport failed to render.' }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('[Viewport3D] Render error:', error, info)
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="flex h-full w-full flex-col items-center justify-center gap-3 bg-black p-6 text-center">
          <div className="text-sm font-semibold text-amber-300">3D Viewport Recovery</div>
          <p className="max-w-md text-xs text-white/60">{this.state.message}</p>
          <button
            type="button"
            onClick={() => this.setState({ hasError: false, message: '' })}
            className="rounded-full bg-zinc-800 px-4 py-1.5 text-xs font-semibold text-white hover:bg-zinc-700"
          >
            Reload Viewport
          </button>
        </div>
      )
    }
    return this.props.children
  }
}

function Viewport3DInner({ className = '' }: { className?: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const engineRef = useRef<SceneEngine | null>(null)
  const [initError, setInitError] = useState<string | null>(null)
  const [selectedComponentId, setSelectedComponentId] = useState<string | null>(null)
  const [studioOpen, setStudioOpen] = useState(true)
  const [forceParametric, setForceParametric] = useState(false)

  const activeStage = useDroneLabStore((s) => s.activeStage)
  const robot = useDroneLabStore((s) => s.robot)
  const env = useDroneLabStore((s) => s.env)
  const shaderMode = useDroneLabStore((s) => s.shaderMode)
  const cameraMode = useDroneLabStore((s) => s.cameraMode)
  const showFpvPip = useDroneLabStore((s) => s.showFpvPip)
  const debugGizmos = useDroneLabStore((s) => s.debugGizmos)

  const realWorldScene = useDroneLabStore((s) => s.realWorldScene)
  const realWorldTerrain = useDroneLabStore((s) => s.realWorldTerrain)
  const realWorldRenderMode = useDroneLabStore((s) => s.realWorldRenderMode)
  const realWorldQuality = useDroneLabStore((s) => s.realWorldQuality)
  const timeOfDayHours = useDroneLabStore((s) => s.timeOfDayHours)
  const showCollisionOverlay = useDroneLabStore((s) => s.showCollisionOverlay)
  const showRoadLabels = useDroneLabStore((s) => s.showRoadLabels)
  const navToolActive = useDroneLabStore((s) => s.navToolActive)
  const navWaypointAglM = useDroneLabStore((s) => s.navWaypointAglM)
  const plannedRoadRoute = useDroneLabStore((s) => s.plannedRoadRoute)

  // Mount single WebGLRenderer SceneEngine once
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const initial = useDroneLabStore.getState()
    let engine: SceneEngine
    try {
      engine = new SceneEngine({
        canvas,
        stage: initial.activeStage === 'dataset' ? 'train' : initial.activeStage,
        robot: initial.robot,
        env: initial.env,
        shaderMode: initial.shaderMode,
        cameraMode: initial.cameraMode,
        showFpvPip: initial.showFpvPip,
        debugGizmos: initial.debugGizmos,
        realWorldScene: initial.realWorldScene,
        realWorldTerrain: initial.realWorldTerrain,
        realWorldRenderMode: initial.realWorldRenderMode,
        realWorldQuality: initial.realWorldQuality,
        timeOfDayHours: initial.timeOfDayHours,
        showCollisionOverlay: initial.showCollisionOverlay,
        showRoadLabels: initial.showRoadLabels,
        navToolActive: initial.navToolActive,
        navWaypointAglM: initial.navWaypointAglM,
        plannedRoadRoute: initial.plannedRoadRoute,
        isManualDroneLocked: () => {
          const st = useDroneLabStore.getState()
          return st.manualControlState.sticky || st.manualControlState.hoverHold
        },
        onNavClickWaypoint: (enu) => {
          useDroneLabStore
            .getState()
            .addWaypoint(enu)
            .catch(() => {})
        },
        onSelectComponent: (componentId) => {
          setSelectedComponentId(componentId)
        },
        onGoogleAttribution: (attributions) => {
          useDroneLabStore.getState().setGoogleAttributions(attributions)
        },
      })
    } catch (err) {
      setInitError(err instanceof Error ? err.message : 'Unable to initialize WebGL renderer.')
      return
    }
    setInitError(null)
    engineRef.current = engine
    if (initial.simFrame) {
      engine.ingestFrame(initial.simFrame)
    }
    if (initial.activeStage === 'dataset') {
      engine.setPausedRendering(true)
    }

    // Push 30-60Hz WebSocket telemetry directly into SceneEngine without React re-renders
    const unsubscribe = useDroneLabStore.subscribe((state, prev) => {
      if (state.simFrame !== prev.simFrame) {
        engine.ingestFrame(state.simFrame)
      }
    })

    return () => {
      unsubscribe()
      engine.dispose()
      engineRef.current = null
    }
  }, [])

  useEffect(() => {
    const engine = engineRef.current
    if (!engine) return
    if (activeStage === 'dataset') {
      engine.setPausedRendering(true)
      return
    }
    engine.setStage(activeStage)
    engine.setPausedRendering(false)
  }, [activeStage])

  useEffect(() => {
    engineRef.current?.setRobot(robot)
  }, [robot])

  useEffect(() => {
    engineRef.current?.setEnv(env)
  }, [env])

  useEffect(() => {
    engineRef.current?.setShaderMode(shaderMode)
  }, [shaderMode])

  useEffect(() => {
    engineRef.current?.setCameraMode(cameraMode)
  }, [cameraMode])

  useEffect(() => {
    engineRef.current?.setShowFpvPip(showFpvPip)
  }, [showFpvPip])

  useEffect(() => {
    engineRef.current?.setDebugGizmos(debugGizmos)
  }, [debugGizmos])

  useEffect(() => {
    engineRef.current?.setRealWorldScene(realWorldScene, realWorldTerrain)
  }, [realWorldScene, realWorldTerrain])

  useEffect(() => {
    engineRef.current?.setRealWorldRenderMode(realWorldRenderMode)
  }, [realWorldRenderMode])

  useEffect(() => {
    engineRef.current?.setRealWorldQuality(realWorldQuality)
  }, [realWorldQuality])

  useEffect(() => {
    engineRef.current?.setTimeOfDayHours(timeOfDayHours)
  }, [timeOfDayHours])

  useEffect(() => {
    engineRef.current?.setShowCollisionOverlay(showCollisionOverlay)
  }, [showCollisionOverlay])

  useEffect(() => {
    engineRef.current?.setShowRoadLabels(showRoadLabels)
  }, [showRoadLabels])

  useEffect(() => {
    engineRef.current?.setNavTool(navToolActive, navWaypointAglM)
  }, [navToolActive, navWaypointAglM])

  useEffect(() => {
    engineRef.current?.setPlannedRoadRoute(plannedRoadRoute)
  }, [plannedRoadRoute])

  // Clear selection whenever switching active robot or leaving the Device stage
  useEffect(() => {
    setSelectedComponentId(null)
    setForceParametric(false)
  }, [robot.id])

  useEffect(() => {
    if (activeStage === 'device') {
      setStudioOpen(true)
    } else {
      setSelectedComponentId(null)
    }
  }, [activeStage])

  useEffect(() => {
    engineRef.current?.setSelectedComponent(selectedComponentId)
  }, [selectedComponentId])

  useEffect(() => {
    engineRef.current?.setForceParametric(forceParametric)
  }, [forceParametric])

  const handleResetCamera = useCallback(() => {
    engineRef.current?.resetCamera()
  }, [])

  const handleOpenStudio = useCallback(() => {
    setStudioOpen(true)
    setSelectedComponentId((prev) => prev ?? getBodyComponentId(useDroneLabStore.getState().robot.category))
  }, [])

  return (
    <div className={`relative h-full w-full overflow-hidden bg-black ${className}`}>
      <canvas ref={canvasRef} className="block h-full w-full outline-none" />
      {initError && (
        <div className="absolute inset-0 z-20 flex flex-col items-center justify-center gap-2 bg-black/90 p-6 text-center">
          <div className="text-sm font-semibold text-amber-300">WebGL Unavailable</div>
          <div className="max-w-sm text-xs text-white/60">{initError}</div>
        </div>
      )}
      {activeStage !== 'dataset' && (
        <HudOverlay
          onResetCamera={handleResetCamera}
          studioOpen={studioOpen && selectedComponentId !== null}
          onOpenStudio={handleOpenStudio}
        />
      )}
      {activeStage === 'device' && (
        <DeviceStageCustomizer
          studioOpen={studioOpen}
          selectedComponentId={selectedComponentId}
          onSelectComponent={setSelectedComponentId}
          forceParametric={forceParametric}
          onToggleForceParametric={setForceParametric}
        />
      )}
    </div>
  )
}

export function Viewport3D({ className = '' }: { className?: string }) {
  return (
    <ViewportErrorBoundary>
      <Viewport3DInner className={className} />
    </ViewportErrorBoundary>
  )
}
