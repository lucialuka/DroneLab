import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type {
  CameraMode,
  DebugGizmos,
  EnvironmentSpec,
  RobotSpec,
  ShaderMode,
  SimFrame,
  StageId,
} from '@/types/dronelab'
import type {
  RealWorldQuality,
  RealWorldRenderMode,
  RealWorldScene,
} from '@/types/realworld'
import { waveVector } from '@/realworld/oceanWave'
import { RealWorldRenderer } from '@/realworld/RealWorldRenderer'
import { buildRobotRig, type RobotRig } from './RobotBuilder3D'
import { buildWorldRig, type WorldRig } from './WorldBuilder3D'
import {
  createStudioFloorMaterial,
  disposeObject3D,
  enuQuatToThree,
  enuToThree,
  getWeatherPalette,
} from './Shaders'
import { getCanvasBackground, getTheme, subscribeTheme } from '@/lib/theme'

const IGNORED_INPUT_TAGS = new Set(['INPUT', 'TEXTAREA', 'SELECT'])

export interface SceneEngineOptions {
  canvas: HTMLCanvasElement
  stage: StageId
  robot: RobotSpec
  env: EnvironmentSpec
  shaderMode: ShaderMode
  cameraMode: CameraMode
  showFpvPip: boolean
  debugGizmos: DebugGizmos
  realWorldScene?: RealWorldScene | null
  realWorldTerrain?: Float32Array | null
  realWorldRenderMode?: RealWorldRenderMode
  realWorldQuality?: RealWorldQuality
  timeOfDayHours?: number
  showCollisionOverlay?: boolean
  showRoadLabels?: boolean
  navToolActive?: boolean
  navWaypointAglM?: number
  plannedRoadRoute?: [number, number, number][]
  isManualDroneLocked?: () => boolean
  onNavClickWaypoint?: (enu: [number, number, number]) => void
  onSelectComponent?: (componentId: string | null) => void
  onGoogleAttribution?: (attributions: string[]) => void
}

/**
 * Single-WebGLRenderer Three.js engine managing:
 * - Isolated engineering studio (`device` stage)
 * - Real-World 3D environments via RealWorldRenderer (Reconstructed + Google Photorealistic 3D Tiles)
 * - Legacy synthetic preset arenas via WorldBuilder3D
 * - Live 60fps interpolated flight telemetry (`train` stage)
 * - Camera modes: orbit, chase, fpv, topdown, freefly (WASD + mouse look)
 * - Click-to-place navigation waypoints & A* road route polyline
 * - Optional FPV Picture-in-Picture corner viewport using scissor test on the SAME WebGLRenderer
 */
export class SceneEngine {
  private canvas: HTMLCanvasElement
  private renderer: THREE.WebGLRenderer
  private scene: THREE.Scene
  private readonly backdrop = new THREE.Color(0x000000)
  private camera: THREE.PerspectiveCamera
  private pipCamera: THREE.PerspectiveCamera
  private controls: OrbitControls
  private resizeObserver: ResizeObserver
  private rafId: number | null = null
  private lastTime = 0
  private elapsed = 0
  private width = 800
  private height = 600
  private disposed = false
  private pausedRendering = false
  private contextLost = false
  private reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')

  // Lighting & studio rig
  private studioGroup: THREE.Group
  private studioFloorMat: THREE.ShaderMaterial
  private shadowMat!: THREE.ShadowMaterial
  private unsubscribeTheme: () => void = () => {}
  private studioLights: THREE.Group
  private worldLights: THREE.Group
  private sunLight: THREE.DirectionalLight
  private hemiLight: THREE.HemisphereLight

  // Active rigs
  private robotRig: RobotRig | null = null
  private worldRig: WorldRig | null = null
  private realWorldRenderer: RealWorldRenderer | null = null
  private routeOverlayGroup: THREE.Group

  // State
  private stage: StageId
  private robotSpec: RobotSpec
  private envSpec: EnvironmentSpec
  private shaderMode: ShaderMode
  private cameraMode: CameraMode
  private showFpvPip: boolean
  private debugGizmos: DebugGizmos
  private latestFrame: SimFrame | null = null
  private isUserDragging = false

  // Real-World state
  private rwSceneData: RealWorldScene | null = null
  private rwHeights: Float32Array | null = null
  private rwRenderMode: RealWorldRenderMode = 'reconstructed'
  private rwQuality: RealWorldQuality = 'high'
  private rwTimeOfDayHours = 14.5
  private rwCollisionOverlay = false
  private rwShowLabels = false
  private navToolActive = false
  private navWaypointAglM = 25
  private selectedComponentId: string | null = null
  private forceParametric = false
  private robotBaseDims: [number, number, number] | null = null
  private isManualDroneLocked: () => boolean
  private onNavClickWaypoint?: (enu: [number, number, number]) => void
  private onSelectComponent?: (componentId: string | null) => void
  private onGoogleAttribution?: (attributions: string[]) => void

  // Free-Fly camera state
  private freeflyKeys = new Set<string>()
  private freeflyYaw = 0
  private freeflyPitch = -0.35
  private freeflyTargetYaw = 0
  private freeflyTargetPitch = -0.35
  private freeflyVelocity = new THREE.Vector3()
  private freeflySpeedMultiplier = 1.0
  private freeflyLooking = false
  private lastPointerX = 0
  private lastPointerY = 0

  // Smooth double-click target glide animation
  private camAnimActive = false
  private camAnimStart = 0
  private readonly camAnimDurationMs = 450
  private camAnimFromTarget = new THREE.Vector3()
  private camAnimToTarget = new THREE.Vector3()
  private camAnimFromPos = new THREE.Vector3()
  private camAnimToPos = new THREE.Vector3()
  private groundPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0)
  private groundHitPoint = new THREE.Vector3()

  // Pointer click detection for nav raycasting
  private downX = 0
  private downPointerId: number | null = null
  private downY = 0
  private raycaster = new THREE.Raycaster()
  private pointerNdc = new THREE.Vector2()

  // Smooth interpolation targets for 60fps flight
  private targetPos = new THREE.Vector3(0, 2.5, 0)
  private targetQuat = new THREE.Quaternion()
  private currentPos = new THREE.Vector3(0, 2.5, 0)
  private currentQuat = new THREE.Quaternion()
  private hasTelemetryPose = false

  // Reusable math objects
  private tmpOffset = new THREE.Vector3()
  private tmpLook = new THREE.Vector3()
  private tmpForward = new THREE.Vector3()
  private tmpUp = new THREE.Vector3()
  private tmpRight = new THREE.Vector3()
  private tmpCamTarget = new THREE.Vector3()
  private tmpVec = new THREE.Vector3()
  private tmpEuler = new THREE.Euler(0, 0, 0, 'YXZ')

  constructor(opts: SceneEngineOptions) {
    this.canvas = opts.canvas
    this.stage = opts.stage
    this.robotSpec = opts.robot
    this.envSpec = opts.env
    this.shaderMode = opts.shaderMode
    this.cameraMode = opts.cameraMode
    this.showFpvPip = opts.showFpvPip
    this.debugGizmos = { ...opts.debugGizmos }

    this.rwRenderMode = opts.realWorldRenderMode ?? 'reconstructed'
    this.rwQuality = opts.realWorldQuality ?? 'high'
    this.rwTimeOfDayHours = opts.timeOfDayHours ?? 14.5
    this.rwCollisionOverlay = opts.showCollisionOverlay ?? false
    this.rwShowLabels = opts.showRoadLabels ?? false
    this.navToolActive = opts.navToolActive ?? false
    this.navWaypointAglM = opts.navWaypointAglM ?? 25
    this.isManualDroneLocked = opts.isManualDroneLocked ?? (() => false)
    this.onNavClickWaypoint = opts.onNavClickWaypoint
    this.onSelectComponent = opts.onSelectComponent
    this.onGoogleAttribution = opts.onGoogleAttribution

    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping
    this.renderer.toneMappingExposure = 1.15
    this.renderer.shadowMap.enabled = true
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap
    this.renderer.outputColorSpace = THREE.SRGBColorSpace
    this.scene = new THREE.Scene()
    this.scene.background = this.backdrop

    this.camera = new THREE.PerspectiveCamera(50, 16 / 9, 0.04, 18000)
    this.camera.position.set(1.25, 0.72, 1.35)

    this.pipCamera = new THREE.PerspectiveCamera(85, 16 / 10, 0.06, 8000)

    this.canvas.style.touchAction = 'none'

    this.controls = new OrbitControls(this.camera, this.canvas)
    this.controls.enableDamping = true
    this.controls.dampingFactor = 0.08
    this.controls.rotateSpeed = 0.72
    this.controls.zoomSpeed = 1.15
    this.controls.panSpeed = 1.0
    this.controls.zoomToCursor = true
    this.controls.maxDistance = 320
    this.controls.minDistance = 0.12
    this.controls.addEventListener('start', () => {
      this.isUserDragging = true
      this.camAnimActive = false
    })
    this.controls.addEventListener('end', () => {
      this.isUserDragging = false
    })
    this.applyControlsConfigForStage()

    // --- Studio Lighting & Calibrated Turntable Floor (for `device` stage) ---
    this.studioLights = new THREE.Group()
    const keyLight = new THREE.DirectionalLight(0xffffff, 2.2)
    keyLight.position.set(3.5, 5.2, 3.0)
    keyLight.castShadow = true
    keyLight.shadow.mapSize.set(1024, 1024)
    keyLight.shadow.camera.near = 0.5
    keyLight.shadow.camera.far = 16
    keyLight.shadow.camera.left = -2.5
    keyLight.shadow.camera.right = 2.5
    keyLight.shadow.camera.top = 2.5
    keyLight.shadow.camera.bottom = -2.5
    keyLight.shadow.bias = -0.0005
    this.studioLights.add(keyLight)

    const rimCyan = new THREE.DirectionalLight(0x38bdf8, 1.8)
    rimCyan.position.set(-3.2, 1.8, -2.8)
    this.studioLights.add(rimCyan)

    const rimViolet = new THREE.DirectionalLight(0x818cf8, 0.9)
    rimViolet.position.set(2.5, 1.0, -3.5)
    this.studioLights.add(rimViolet)

    const studioAmbient = new THREE.AmbientLight(0xd8e4f5, 0.52)
    this.studioLights.add(studioAmbient)
    this.scene.add(this.studioLights)

    this.studioGroup = new THREE.Group()
    this.studioFloorMat = createStudioFloorMaterial()
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(10, 10, 1, 1), this.studioFloorMat)
    floor.rotation.x = -Math.PI / 2
    floor.position.y = -0.35
    this.studioGroup.add(floor)

    this.shadowMat = new THREE.ShadowMaterial({ opacity: 0.45 })
    const shadowCatcher = new THREE.Mesh(new THREE.CircleGeometry(3.2, 48), this.shadowMat)
    shadowCatcher.rotation.x = -Math.PI / 2
    shadowCatcher.position.y = -0.348
    shadowCatcher.receiveShadow = true
    this.studioGroup.add(shadowCatcher)
    this.scene.add(this.studioGroup)

    // --- World Lighting (for synthetic presets in `world` & `train` stages) ---
    this.worldLights = new THREE.Group()
    this.hemiLight = new THREE.HemisphereLight(0x6da7e8, 0x0f172a, 0.85)
    this.worldLights.add(this.hemiLight)

    this.sunLight = new THREE.DirectionalLight(0xfff4df, 2.0)
    this.sunLight.position.set(60, 85, 50)
    this.sunLight.castShadow = true
    this.sunLight.shadow.mapSize.set(2048, 2048)
    this.sunLight.shadow.camera.near = 5
    this.sunLight.shadow.camera.far = 360
    const d = 110
    this.sunLight.shadow.camera.left = -d
    this.sunLight.shadow.camera.right = d
    this.sunLight.shadow.camera.top = d
    this.sunLight.shadow.camera.bottom = -d
    this.sunLight.shadow.bias = -0.0005
    this.worldLights.add(this.sunLight)

    const fillRim = new THREE.DirectionalLight(0x38bdf8, 0.45)
    fillRim.position.set(-70, 30, -55)
    this.worldLights.add(fillRim)
    this.scene.add(this.worldLights)

    // --- Planned A* Road Route Overlay ---
    this.routeOverlayGroup = new THREE.Group()
    this.routeOverlayGroup.name = 'PlannedRoadRouteOverlay'
    this.scene.add(this.routeOverlayGroup)

    // WebGL context loss safety guard
    this.canvas.addEventListener('webglcontextlost', this.handleContextLost)
    this.canvas.addEventListener('webglcontextrestored', this.handleContextRestored)

    // Pointer & keyboard listeners for Free-Fly camera, double-click glide, wheel speed & Nav waypoint raycasting
    this.canvas.addEventListener('pointerdown', this.handlePointerDown)
    this.canvas.addEventListener('dblclick', this.handleDoubleClick)
    this.canvas.addEventListener('wheel', this.handleWheel, { passive: false })
    window.addEventListener('pointermove', this.handlePointerMove)
    window.addEventListener('pointerup', this.handlePointerUp)
    window.addEventListener('pointercancel', this.handlePointerCancel)
    window.addEventListener('keydown', this.handleKeyDown)
    window.addEventListener('keyup', this.handleKeyUp)
    window.addEventListener('blur', this.handleBlur)

    // Build initial rigs
    this.rebuildWorld(this.envSpec)
    this.rebuildRobot(this.robotSpec)
    if (opts.realWorldScene && opts.realWorldTerrain) {
      this.setRealWorldScene(opts.realWorldScene, opts.realWorldTerrain)
    }
    if (opts.plannedRoadRoute && opts.plannedRoadRoute.length > 0) {
      this.setPlannedRoadRoute(opts.plannedRoadRoute)
    }
    this.applyStageVisibility()
    this.resetCameraForStage(this.stage)
    this.unsubscribeTheme = subscribeTheme(() => this.syncTheme())
    this.syncTheme()

    // Observe container resize
    this.resizeObserver = new ResizeObserver(() => this.handleResize())
    const parent = this.canvas.parentElement ?? this.canvas
    this.resizeObserver.observe(parent)
    this.handleResize()

    this.lastTime = performance.now()
    this.scheduleFrame()
  }

  private handleContextLost = (e: Event) => {
    e.preventDefault()
    this.contextLost = true
    this.cancelFrame()
  }

  private cancelFrame(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId)
      this.rafId = null
    }
  }

  private handleContextRestored = () => {
    this.contextLost = false
    this.lastTime = performance.now()
    this.scheduleFrame()
  }

  private scheduleFrame(): void {
    if (!this.disposed && !this.contextLost && !this.pausedRendering && this.rafId === null) {
      this.rafId = requestAnimationFrame(this.tick)
    }
  }

  private handleKeyDown = (e: KeyboardEvent) => {
    if (this.cameraMode !== 'freefly' || this.stage === 'device') return
    if (this.stage !== 'world' && this.isManualDroneLocked()) return
    if (e.target instanceof HTMLElement && (IGNORED_INPUT_TAGS.has(e.target.tagName) || e.target.isContentEditable)) {
      return
    }
    if (
      e.code === 'KeyW' ||
      e.code === 'KeyA' ||
      e.code === 'KeyS' ||
      e.code === 'KeyD' ||
      e.code === 'KeyQ' ||
      e.code === 'KeyE' ||
      e.code === 'Space' ||
      e.code === 'ShiftLeft' ||
      e.code === 'ShiftRight'
    ) {
      this.freeflyKeys.add(e.code)
    }
  }

  private handleKeyUp = (e: KeyboardEvent) => {
    this.freeflyKeys.delete(e.code)
  }

  private handleBlur = () => {
    this.freeflyKeys.clear()
    this.freeflyVelocity.set(0, 0, 0)
    this.freeflyLooking = false
    this.downPointerId = null
  }

  private handlePointerDown = (e: PointerEvent) => {
    if (!e.isPrimary) return
    this.downPointerId = e.pointerId
    this.downX = e.clientX
    this.downY = e.clientY
    this.camAnimActive = false
    if (this.cameraMode === 'freefly' && this.stage !== 'device' && (!this.navToolActive || e.button === 2)) {
      this.freeflyLooking = true
      this.lastPointerX = e.clientX
      this.lastPointerY = e.clientY
    }
  }

  private handlePointerMove = (e: PointerEvent) => {
    if (e.pointerId !== this.downPointerId || !this.freeflyLooking || this.cameraMode !== 'freefly') return
    const dx = e.clientX - this.lastPointerX
    const dy = e.clientY - this.lastPointerY
    this.lastPointerX = e.clientX
    this.lastPointerY = e.clientY
    this.freeflyTargetYaw -= dx * 0.0038
    this.freeflyTargetPitch = THREE.MathUtils.clamp(
      this.freeflyTargetPitch - dy * 0.0038,
      -Math.PI * 0.48,
      Math.PI * 0.48,
    )
  }

  private handleWheel = (e: WheelEvent) => {
    this.camAnimActive = false
    if (this.cameraMode === 'freefly' && this.stage !== 'device') {
      e.preventDefault()
      this.freeflySpeedMultiplier = THREE.MathUtils.clamp(
        this.freeflySpeedMultiplier * Math.exp(-e.deltaY * 0.0014),
        0.15,
        6.0,
      )
    }
  }

  private handleDoubleClick = (e: MouseEvent) => {
    if (this.stage === 'device' || this.navToolActive) return
    if (this.cameraMode === 'fpv' || this.cameraMode === 'chase') return

    const rect = this.canvas.getBoundingClientRect()
    if (
      e.clientX < rect.left ||
      e.clientX > rect.right ||
      e.clientY < rect.top ||
      e.clientY > rect.bottom
    ) {
      return
    }

    this.pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1
    this.pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1
    this.raycaster.setFromCamera(this.pointerNdc, this.camera)

    let hitPoint: THREE.Vector3 | null = null
    const targets: THREE.Object3D[] = this.realWorldRenderer
      ? this.realWorldRenderer.getRaycastTargets()
      : this.worldRig?.terrainMesh
        ? [this.worldRig.terrainMesh]
        : []
    if (targets.length > 0) {
      const hits = this.raycaster.intersectObjects(targets, true)
      if (hits.length > 0) hitPoint = hits[0].point.clone()
    }
    if (!hitPoint) {
      this.groundPlane.constant = -this.controls.target.y
      if (this.raycaster.ray.intersectPlane(this.groundPlane, this.groundHitPoint)) {
        hitPoint = this.groundHitPoint.clone()
      }
    }
    if (!hitPoint) return

    const delta = hitPoint.clone().sub(this.controls.target)
    this.camAnimFromTarget.copy(this.controls.target)
    this.camAnimToTarget.copy(hitPoint)
    this.camAnimFromPos.copy(this.camera.position)
    this.camAnimToPos.copy(this.camera.position).add(delta)
    if (this.stage === 'world') {
      const floorY = this.sampleGroundHeightAtThree(this.camAnimToPos.x, this.camAnimToPos.z) + 1.5
      if (this.camAnimToPos.y < floorY) this.camAnimToPos.y = floorY
    }
    this.camAnimStart = performance.now()
    this.camAnimActive = true
  }

  private handlePointerUp = (e: PointerEvent) => {
    if (e.pointerId !== this.downPointerId) return
    this.downPointerId = null
    this.freeflyLooking = false
    if (e.button !== 0) return
    if (Math.hypot(e.clientX - this.downX, e.clientY - this.downY) > 5) return

    const rect = this.canvas.getBoundingClientRect()
    if (
      e.clientX < rect.left ||
      e.clientX > rect.right ||
      e.clientY < rect.top ||
      e.clientY > rect.bottom
    ) {
      return
    }

    this.pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1
    this.pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1
    this.raycaster.setFromCamera(this.pointerNdc, this.camera)

    // Device stage click-to-select 3D component raycasting
    if (this.stage === 'device') {
      if (!this.robotRig) {
        this.onSelectComponent?.(null)
        return
      }
      const hits = this.raycaster.intersectObject(this.robotRig.modelRoot, true)
      let foundId: string | null = null
      for (const hit of hits) {
        const obj = hit.object
        if (!obj.visible || obj.userData.skipHighlight) continue
        if (obj.parent instanceof THREE.ArrowHelper) continue
        // Ensure every ancestor up to modelRoot is visible
        let hidden = false
        let visCur: THREE.Object3D | null = obj
        while (visCur && visCur !== this.robotRig.modelRoot) {
          if (!visCur.visible) {
            hidden = true
            break
          }
          visCur = visCur.parent
        }
        if (hidden) continue
        let cur: THREE.Object3D | null = obj
        while (cur && cur !== this.robotRig.modelRoot) {
          if (typeof cur.userData.componentId === 'string' && cur.userData.componentId.length > 0) {
            foundId = cur.userData.componentId
            break
          }
          cur = cur.parent
        }
        if (foundId) break
      }
      this.onSelectComponent?.(foundId)
      return
    }

    if (!this.navToolActive || e.shiftKey) return

    let targets: THREE.Object3D[] = []
    if (this.realWorldRenderer) {
      targets = this.realWorldRenderer.getRaycastTargets()
    } else if (this.worldRig?.terrainMesh) {
      targets = [this.worldRig.terrainMesh]
    }
    if (targets.length === 0) return

    const hits = this.raycaster.intersectObjects(targets, true)
    if (hits.length > 0) {
      const p = hits[0].point
      // Three.js [tx, ty, tz] -> ENU [tx, -tz, ty + AGL]
      const enu: [number, number, number] = [
        Number(p.x.toFixed(2)),
        Number((-p.z).toFixed(2)),
        Number((p.y + this.navWaypointAglM).toFixed(2)),
      ]
      this.onNavClickWaypoint?.(enu)
    }
  }

  private handlePointerCancel = (e: PointerEvent) => {
    if (e.pointerId !== this.downPointerId) return
    this.downPointerId = null
    this.freeflyLooking = false
  }

  private handleResize(): void {
    if (this.disposed) return
    const parent = this.canvas.parentElement
    const w = Math.max(120, parent ? parent.clientWidth : window.innerWidth)
    const h = Math.max(120, parent ? parent.clientHeight : window.innerHeight)
    this.width = w
    this.height = h
    this.renderer.setSize(w, h, false)
    this.camera.aspect = w / h
    this.camera.updateProjectionMatrix()
    this.realWorldRenderer?.handleResize(w, h)
  }

  private rebuildRobot(spec: RobotSpec, resetCam = true): void {
    const prevRotY = !resetCam && this.robotRig ? this.robotRig.root.rotation.y : 0
    if (resetCam || !this.robotBaseDims) {
      this.robotBaseDims = [
        spec.dimensions_m?.[0] ?? 0.5,
        spec.dimensions_m?.[1] ?? 0.5,
        spec.dimensions_m?.[2] ?? 0.2,
      ]
    }
    if (this.robotRig) {
      this.scene.remove(this.robotRig.root)
      this.robotRig.dispose()
    }
    this.previewSpawn = null
    this.robotSpec = spec
    this.robotRig = buildRobotRig(spec, this.debugGizmos, {
      selectedComponentId: this.selectedComponentId,
      forceParametric: this.forceParametric,
      baseDims: this.robotBaseDims,
    })
    this.robotRig.applyShaderMode(this.shaderMode)
    this.scene.add(this.robotRig.root)
    this.updateRobotPlacement()
    if (!resetCam && this.stage === 'device') {
      this.robotRig.root.rotation.y = prevRotY
    }
    if (this.stage === 'device' && resetCam) {
      this.resetCameraForStage('device')
    }
  }

  private rebuildWorld(env: EnvironmentSpec): void {
    if (this.worldRig) {
      this.scene.remove(this.worldRig.root)
      this.worldRig.dispose()
    }
    this.previewSpawn = null
    this.envSpec = env
    this.worldRig = buildWorldRig(env, this.shaderMode, this.rwCollisionOverlay)
    this.scene.add(this.worldRig.root)
    this.syncWeatherLighting()
    this.applyStageVisibility()
  }

  private isRealWorldActive(): boolean {
    return Boolean(this.realWorldRenderer && this.stage !== 'device')
  }

  private getMarineLevel(): number | null {
    const bathy = this.rwSceneData?.bathymetry
    if (bathy?.has_marine) return bathy.sea_level_z
    const metadata = this.envSpec.source_metadata?.bathymetry as { has_marine?: boolean } | undefined
    if (metadata?.has_marine || this.envSpec.id === 'deep_sea_trench' || this.envSpec.source_metadata?.domain === 'marine') return this.envSpec.physics.water_level_m ?? 0
    return null
  }

  private previewWave = new THREE.Vector4()
  private previewSpawn: THREE.Vector3 | null = null

  private getPreviewSpawn(): THREE.Vector3 {
    if (this.previewSpawn) return this.previewSpawn
    const spawn = enuToThree(this.envSpec.spawn_position ?? [0, 0, 2.5])
    const level = this.getMarineLevel()
    if (this.robotSpec.control_mode !== 'auv_wrench' || level === null) return spawn
    const robot = this.robotSpec
    const halfHeight = robot.dimensions_m[2] * .5
    const rating = Number(robot.structure_profile?.depth_rating_m) || 100
    const point = (x: number, z: number) => {
      const floor = this.sampleGroundHeightAtThree(x, z)
      if (robot.category === 'usv_surface') {
        if (level - floor < halfHeight + .2) return null
        const density = this.envSpec.physics.water_density_kgm3
        const f = (robot.mass_kg + robot.payload_kg) / (density * robot.buoyancy_volume_m3)
        // Invert the same submerged ellipsoid fraction as MarineCraft.waterline_offset.
        const ratio = 2 * Math.sin(Math.asin(THREE.MathUtils.clamp(2*f-1,-1,1))/3)
        return new THREE.Vector3(x, level - ratio*halfHeight, z)
      }
      const low = Math.max(floor + Math.max(1.5,halfHeight+1), level - rating*.9)
      const high = level - Math.max(1,2*halfHeight)
      if (low > high) return null
      return new THREE.Vector3(x, THREE.MathUtils.clamp(this.rwSceneData || spawn.y >= level ? floor + 5 : spawn.y, low, high), z)
    }
    this.previewSpawn = point(spawn.x, spawn.z)
    if (!this.previewSpawn && this.rwSceneData) {
      const [w,h] = this.rwSceneData.size_m
      let best = Infinity
      for (let i=-9; i<=9; i++) for (let j=-9; j<=9; j++) {
        const x=i*.42*w/9, z=-j*.42*h/9
        const dist = x*x+z*z
        if (dist >= best) continue
        const candidate = point(x,z)
        if (candidate) {
          best = dist
          this.previewSpawn = candidate
        }
      }
    }
    return this.previewSpawn ??= spawn
  }

  private syncTheme(): void {
    const light = getTheme() === 'light'
    this.backdrop.set(getCanvasBackground())
    this.renderer.setClearColor(this.backdrop, 1)
    this.studioFloorMat.uniforms.uLight.value = light ? 1 : 0
    this.shadowMat.opacity = light ? 0.2 : 0.45
    this.syncWeatherLighting()
  }

  private syncWeatherLighting(): void {
    if (this.stage === 'device') {
      this.scene.fog = null
      return
    }
    if (this.realWorldRenderer) {
      const fog = this.realWorldRenderer.getFogState()
      this.scene.fog = new THREE.FogExp2(fog.color, fog.density)
      return
    }
    const p = getWeatherPalette(this.envSpec.weather ?? 'clear')
    this.hemiLight.intensity = p.ambientIntensity
    this.sunLight.intensity = p.sunIntensity
    this.sunLight.color.copy(p.sunColor)
    this.sunLight.position.copy(p.sunDir).multiplyScalar(115)
    const light = getTheme() === 'light'
    const day = light && this.envSpec.weather !== 'night'
    this.scene.fog = new THREE.FogExp2(day ? this.backdrop : p.fogColor, p.fogDensity)
    if (this.worldRig) {
      const terrain = this.worldRig.terrainMat
      if (terrain) {
        terrain.uniforms.uDay.value = day ? 1 : 0
        // Custom shaders write raw sRGB, so the fog colour is set without conversion.
        if (day) this.backdrop.getRGB(terrain.uniforms.uFogColor.value, THREE.SRGBColorSpace)
        else terrain.uniforms.uFogColor.value.copy(p.fogColor)
      }
      // Additive rays glow on the dark world and wash out on the light one.
      const lidar = this.worldRig.lidarLines.material as THREE.LineBasicMaterial
      lidar.blending = light ? THREE.NormalBlending : THREE.AdditiveBlending
      lidar.opacity = light ? 0.9 : 0.68
      lidar.needsUpdate = true
    }
  }

  private applyStageVisibility(): void {
    const isDevice = this.stage === 'device'
    const rwActive = this.isRealWorldActive()

    this.studioGroup.visible = isDevice
    this.studioLights.visible = isDevice
    this.worldLights.visible = !isDevice && !rwActive
    this.routeOverlayGroup.visible = !isDevice

    if (this.realWorldRenderer) {
      this.realWorldRenderer.root.visible = rwActive
    }

    if (this.worldRig) {
      this.worldRig.root.visible = !isDevice
      // Real-world mode supplies its own terrain, water, and buildings.
      if (this.worldRig.terrainMesh) this.worldRig.terrainMesh.visible = !rwActive
      this.worldRig.waterMeshes.forEach((m) => {
        m.visible = !rwActive && !(this.cameraMode === 'seafloor' && this.getMarineLevel() !== null)
      })
      const synthBldg = this.worldRig.root.getObjectByName('Buildings')
      if (synthBldg) synthBldg.visible = !rwActive || (this.envSpec.buildings?.length ?? 0) > 0
      this.worldRig.setCollisionOverlay(this.rwCollisionOverlay)
    }

    // Tune camera near/far planes cleanly for large 5 km real-world scenes vs. tabletop studio
    if (isDevice) {
      const span = Math.max(
        0.06,
        ...this.robotSpec.dimensions_m.map(Math.abs),
        this.robotSpec.wheelbase_m || 0.25,
      )
      this.camera.near = span < 0.2 ? 0.01 : 0.04
      this.camera.far = 1500
      this.controls.maxDistance = 40
    } else if (rwActive && this.rwSceneData) {
      const span = Math.max(this.rwSceneData.size_m[0], this.rwSceneData.size_m[1], 1000)
      this.camera.near = this.robotSpec.control_mode === 'auv_wrench' ? .08 : .25
      this.camera.far = Math.max(12000, span * 4.5)
      this.controls.maxDistance = Math.max(2500, span * 3.5)
    } else {
      this.camera.near = 0.08
      this.camera.far = 2500
      this.controls.maxDistance = 420
    }
    this.camera.updateProjectionMatrix()

    this.applyControlsConfigForStage()
    this.syncWeatherLighting()
    this.updateRobotPlacement()
  }

  private applyControlsConfigForStage(): void {
    const isDevice = this.stage === 'device'
    const topView = this.stage === 'world' && this.cameraMode === 'topdown'
    this.controls.enableDamping = true
    this.controls.dampingFactor = isDevice ? 0.08 : 0.14
    this.controls.rotateSpeed = 0.72
    this.controls.zoomSpeed = 0.95
    this.controls.panSpeed = 1.0
    this.controls.zoomToCursor = true
    this.controls.screenSpacePanning = isDevice
    this.controls.mouseButtons.LEFT = topView ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE
    this.controls.touches.ONE = topView ? THREE.TOUCH.PAN : THREE.TOUCH.ROTATE
    this.controls.enableRotate = !topView
    this.controls.minPolarAngle = topView ? 0.001 : isDevice ? 0.05 : 0.02
    this.controls.maxPolarAngle = topView ? 0.001 : isDevice || this.getMarineLevel() !== null ? Math.PI * 0.92 : Math.PI * 0.492
  }

  private sampleGroundHeightAtThree(x: number, z: number): number {
    const xEnu = x
    const yEnu = -z
    if (this.realWorldRenderer && this.rwSceneData && this.rwHeights) {
      const cols = this.rwSceneData.terrain.cols
      const rows = this.rwSceneData.terrain.rows
      const sizeX = this.rwSceneData.size_m[0]
      const sizeY = this.rwSceneData.size_m[1]
      if (cols >= 2 && rows >= 2 && sizeX > 0 && sizeY > 0 && this.rwHeights.length >= cols * rows) {
        const u = Math.max(0, Math.min(1, (xEnu + sizeX * 0.5) / sizeX))
        const v = Math.max(0, Math.min(1, (yEnu + sizeY * 0.5) / sizeY))
        const fc = u * (cols - 1)
        const fr = v * (rows - 1)
        const c0 = Math.min(cols - 2, Math.floor(fc))
        const r0 = Math.min(rows - 2, Math.floor(fr))
        const tc = fc - c0
        const tr = fr - r0
        const h00 = this.rwHeights[r0 * cols + c0] || 0
        const h10 = this.rwHeights[r0 * cols + c0 + 1] || 0
        const h01 = this.rwHeights[(r0 + 1) * cols + c0] || 0
        const h11 = this.rwHeights[(r0 + 1) * cols + c0 + 1] || 0
        const h0 = h00 + (h10 - h00) * tc
        const h1 = h01 + (h11 - h01) * tc
        const h = h0 + (h1 - h0) * tr
        return Number.isFinite(h) ? h : 0
      }
    }
    const t = this.envSpec.terrain
    if (t && t.grid_size >= 2 && t.size_m > 0 && t.heights && t.heights.length >= t.grid_size * t.grid_size) {
      const g = t.grid_size
      const size = t.size_m
      const u = Math.max(0, Math.min(1, (xEnu + size * 0.5) / size))
      const v = Math.max(0, Math.min(1, (yEnu + size * 0.5) / size))
      const fc = u * (g - 1)
      const fr = v * (g - 1)
      const c0 = Math.min(g - 2, Math.floor(fc))
      const r0 = Math.min(g - 2, Math.floor(fr))
      const tc = fc - c0
      const tr = fr - r0
      const h00 = t.heights[r0 * g + c0] || 0
      const h10 = t.heights[r0 * g + c0 + 1] || 0
      const h01 = t.heights[(r0 + 1) * g + c0] || 0
      const h11 = t.heights[(r0 + 1) * g + c0 + 1] || 0
      const h0 = h00 + (h10 - h00) * tc
      const h1 = h01 + (h11 - h01) * tc
      const h = h0 + (h1 - h0) * tr
      return Number.isFinite(h) ? h : 0
    }
    return 0
  }

  private snapWorldTopDown(): void {
    const t = this.controls.target
    const [width, depth] = this.rwSceneData?.size_m ?? [100, 100]
    const halfVisibleSpan = Math.max(width / Math.max(this.camera.aspect, 0.25), depth) / 2
    const height = halfVisibleSpan / Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)) * 1.12
    const groundY = this.sampleGroundHeightAtThree(t.x, t.z)
    this.camAnimActive = false
    this.camera.position.set(t.x, Math.max(groundY + height, t.y + height), t.z + 0.01)
    this.camera.lookAt(t)
    this.controls.enabled = true
    this.controls.update()
  }

  private updateRobotPlacement(): void {
    if (!this.robotRig) return
    if (this.stage === 'device') {
      this.robotRig.root.position.set(0, 0.08, 0)
      this.robotRig.root.rotation.set(0, 0, 0)
    } else if (!this.hasTelemetryPose || this.stage === 'world') {
      this.currentPos.copy(this.getPreviewSpawn())
      this.targetPos.copy(this.currentPos)
      this.targetQuat.identity()
      this.currentQuat.identity()
      this.robotRig.root.position.copy(this.currentPos)
      this.robotRig.root.quaternion.copy(this.currentQuat)
    }
  }

  private resetCameraForStage(stage: StageId): void {
    this.camAnimActive = false
    this.freeflyVelocity.set(0, 0, 0)
    this.applyControlsConfigForStage()
    const marineLevel = this.getMarineLevel()
    if (stage !== 'device' && this.cameraMode === 'seafloor' && marineLevel !== null) {
      const terrain = this.rwSceneData?.terrain
      const minZ = terrain?.min_z ?? this.envSpec.terrain?.min_height_m ?? 0
      const maxZ = Math.max(marineLevel, terrain?.max_z ?? this.envSpec.terrain?.max_height_m ?? marineLevel)
      const presetSpan = this.envSpec.terrain?.size_m ?? 200
      const [width, height] = this.rwSceneData?.size_m ?? [presetSpan, presetSpan]
      const halfFov = THREE.MathUtils.degToRad(this.camera.fov * 0.5)
      const limitingFov = Math.min(halfFov, Math.atan(Math.tan(halfFov) * this.camera.aspect))
      const distance = 0.50 * Math.hypot(width, height, maxZ - minZ) / Math.sin(limitingFov)
      this.controls.target.set(0, (minZ + maxZ) * 0.5, 0)
      this.camera.position.copy(this.controls.target).addScaledVector(this.tmpOffset.set(0.64, 0.55, 0.70).normalize(), distance)
      this.camera.lookAt(this.controls.target)
      this.controls.update()
      this.syncFreeflyAnglesFromCamera()
    } else if (stage === 'device') {
      const span = Math.max(
        0.065,
        ...this.robotSpec.dimensions_m.map(Math.abs),
        this.robotSpec.wheelbase_m || 0.25,
      )
      const dist = THREE.MathUtils.clamp(span * 2.55, 0.2, 12)
      this.camera.position.set(dist * 0.57, dist * 0.65, dist * 0.94)
      this.controls.target.set(0, Math.min(0.08, span * 0.14), 0)
      this.camera.lookAt(this.controls.target)
      this.controls.update()
    } else if (this.robotSpec.control_mode === 'auv_wrench' && marineLevel !== null && this.cameraMode !== 'topdown') {
      const p = stage === 'train' && this.hasTelemetryPose ? this.currentPos : this.getPreviewSpawn()
      const d = Math.max(1.55, this.robotSpec.dimensions_m[0] * 1.9)
      const above = this.robotSpec.category === 'usv_surface'
      this.camera.position.set(p.x - d, above ? p.y + d*.75 : Math.min(p.y + d*.79, marineLevel - .22), p.z + d*.9)
      this.controls.target.copy(p)
      this.camera.lookAt(p)
      this.controls.update()
      this.syncFreeflyAnglesFromCamera()
    } else if (stage === 'world') {
      const spawn = this.getPreviewSpawn()
      if (this.cameraMode === 'topdown') {
        this.controls.target.set(spawn.x, spawn.y, spawn.z)
        this.snapWorldTopDown()
        this.syncFreeflyAnglesFromCamera()
        return
      }
      const rwSpan = this.rwSceneData
        ? Math.max(40, Math.max(this.rwSceneData.size_m[0], this.rwSceneData.size_m[1]) * 0.83)
        : Math.min(180, Math.max(60, (this.envSpec.terrain?.size_m ?? 200) * 0.48))
      this.camera.position.set(
        spawn.x + rwSpan * 0.52,
        Math.max(32, spawn.y + rwSpan * 0.38),
        spawn.z + rwSpan * 0.58,
      )
      this.controls.target.set(spawn.x, spawn.y + 4, spawn.z)
      this.camera.lookAt(this.controls.target)
      this.syncFreeflyAnglesFromCamera()
      this.controls.update()
    } else {
      const p = this.currentPos
      this.camera.position.set(p.x - 8, p.y + 5.2, p.z + 8)
      this.controls.target.copy(p)
      this.camera.lookAt(p)
      this.syncFreeflyAnglesFromCamera()
      this.controls.update()
    }
  }

  private syncFreeflyAnglesFromCamera(): void {
    this.tmpEuler.setFromQuaternion(this.camera.quaternion, 'YXZ')
    this.freeflyYaw = this.tmpEuler.y
    this.freeflyTargetYaw = this.freeflyYaw
    this.freeflyPitch = THREE.MathUtils.clamp(this.tmpEuler.x, -Math.PI * 0.48, Math.PI * 0.48)
    this.freeflyTargetPitch = this.freeflyPitch
  }

  // --- Public React integration API ---

  public setRealWorldScene(sceneData: RealWorldScene | null, heights: Float32Array | null): void {
    const sameId = this.rwSceneData?.id === sceneData?.id && this.rwHeights === heights
    if (sameId) return

    if (this.realWorldRenderer) {
      this.scene.remove(this.realWorldRenderer.root)
      this.realWorldRenderer.dispose()
      this.realWorldRenderer = null
    }

    this.previewSpawn = null
    this.rwSceneData = sceneData
    this.rwHeights = heights

    if (sceneData && heights) {
      this.realWorldRenderer = new RealWorldRenderer({
        sceneData,
        heights,
        renderMode: this.rwRenderMode,
        quality: this.rwQuality,
        timeOfDayHours: this.rwTimeOfDayHours,
        shaderMode: this.shaderMode,
        showLabels: this.rwShowLabels,
        collisionOverlay: this.rwCollisionOverlay,
        camera: this.camera,
        renderer: this.renderer,
        onGoogleAttribution: this.onGoogleAttribution,
      })
      this.scene.add(this.realWorldRenderer.root)
      this.realWorldRenderer.handleResize(this.width, this.height)
    }

    this.applyStageVisibility()
    if (this.stage !== 'device' && sceneData) {
      this.resetCameraForStage(this.stage)
    }
  }

  public setRealWorldRenderMode(mode: RealWorldRenderMode): void {
    this.rwRenderMode = mode
    this.realWorldRenderer?.setRenderMode(mode)
    this.syncWeatherLighting()
  }

  public setRealWorldQuality(quality: RealWorldQuality): void {
    this.rwQuality = quality
    this.realWorldRenderer?.setQuality(quality)
  }

  public setTimeOfDayHours(hours: number): void {
    this.rwTimeOfDayHours = hours
    if (this.realWorldRenderer) {
      this.realWorldRenderer.applySolarLighting(hours)
      this.syncWeatherLighting()
    }
  }

  public setShowCollisionOverlay(show: boolean): void {
    this.rwCollisionOverlay = show
    this.realWorldRenderer?.setCollisionOverlay(show)
    this.worldRig?.setCollisionOverlay(show)
  }

  public setShowRoadLabels(show: boolean): void {
    this.rwShowLabels = show
    this.realWorldRenderer?.setShowLabels(show)
  }

  public setNavTool(active: boolean, aglM: number): void {
    this.navToolActive = active
    this.navWaypointAglM = aglM
    this.canvas.style.cursor = active && this.stage !== 'device' ? 'crosshair' : ''
  }

  public setPlannedRoadRoute(route: [number, number, number][]): void {
    disposeObject3D(this.routeOverlayGroup)
    this.routeOverlayGroup.clear()
    if (!route || route.length < 2) return

    const pts = route.map((p) => enuToThree(p))
    const geo = new THREE.BufferGeometry().setFromPoints(pts)
    const mat = new THREE.LineBasicMaterial({
      color: 0x10b981,
      transparent: true,
      opacity: 0.92,
    })
    const line = new THREE.Line(geo, mat)
    line.renderOrder = 5
    this.routeOverlayGroup.add(line)

    // Highlight route nodes
    const nodeGeo = new THREE.SphereGeometry(0.65, 10, 10)
    const nodeMat = new THREE.MeshBasicMaterial({ color: 0x34d399 })
    const step = Math.max(1, Math.floor(pts.length / 24))
    for (let i = 0; i < pts.length; i += step) {
      const m = new THREE.Mesh(nodeGeo, nodeMat)
      m.position.copy(pts[i])
      this.routeOverlayGroup.add(m)
    }
  }

  public setStage(stage: StageId): void {
    if (stage === 'dataset' || this.stage === stage) return
    const prev = this.stage
    this.stage = stage
    this.canvas.style.cursor = this.navToolActive && stage !== 'device' ? 'crosshair' : ''
    if (stage === 'train' && !this.hasTelemetryPose) {
      enuToThree(this.envSpec.spawn_position ?? [0, 0, 2.5], this.currentPos)
      this.targetPos.copy(this.currentPos)
    }
    this.applyStageVisibility()
    if (stage === 'device' || prev === 'device' || (stage === 'world' && prev !== 'world')) {
      this.resetCameraForStage(stage)
    }
  }

  public setPausedRendering(paused: boolean): void {
    if (this.disposed || this.pausedRendering === paused) return
    this.pausedRendering = paused
    if (paused) {
      this.cancelFrame()
      this.freeflyKeys.clear()
      return
    }
    // The WebSocket keeps updating the target pose while Dataset is open.
    // Move the vehicle and its orbit camera together before the first visible frame.
    if (this.stage === 'train' && this.hasTelemetryPose) {
      if (this.cameraMode === 'orbit') {
        const delta = this.tmpVec.copy(this.targetPos).sub(this.currentPos)
        this.controls.target.add(delta)
        this.camera.position.add(delta)
      }
      this.currentPos.copy(this.targetPos)
      this.currentQuat.copy(this.targetQuat)
    }
    this.lastTime = performance.now()
    this.handleResize()
    this.scheduleFrame()
  }

  public setRobot(robot: RobotSpec): void {
    const sameId = robot.id === this.robotSpec.id && robot.category === this.robotSpec.category
    const changeDomain = !sameId && (this.robotSpec.control_mode === 'auv_wrench' || robot.control_mode === 'auv_wrench')
    this.rebuildRobot(robot, !sameId)
    if (changeDomain && this.stage !== 'device') {
      this.hasTelemetryPose = false
      this.updateRobotPlacement()
      this.resetCameraForStage(this.stage)
    }
  }

  public setSelectedComponent(componentId: string | null): void {
    this.selectedComponentId = componentId
    this.robotRig?.setSelectedComponent(componentId)
  }

  public setForceParametric(force: boolean): void {
    this.forceParametric = force
    this.robotRig?.setForceParametric(force)
  }

  public setEnv(env: EnvironmentSpec): void {
    const changed = env.id !== this.envSpec.id
    const previous = this.getMarineLevel()
    this.rebuildWorld(env)
    if (this.stage !== 'device' && (changed || previous !== this.getMarineLevel())) this.resetCameraForStage(this.stage)
  }

  public setShaderMode(mode: ShaderMode): void {
    this.shaderMode = mode
    this.studioFloorMat.uniforms.uMode.value = mode === 'thermal' ? 3 : mode === 'contour' ? 2 : 0
    this.robotRig?.applyShaderMode(mode)
    this.worldRig?.applyShaderMode(mode)
    this.realWorldRenderer?.applyShaderMode(mode)
  }

  public setCameraMode(mode: CameraMode): void {
    const previous = this.cameraMode
    this.cameraMode = mode
    this.camAnimActive = false
    this.freeflyVelocity.set(0, 0, 0)
    this.applyControlsConfigForStage()
    if (mode === 'seafloor' || previous === 'seafloor') {
      this.applyStageVisibility()
      this.resetCameraForStage(this.stage)
    }
    if (mode === 'freefly') {
      this.syncFreeflyAnglesFromCamera()
      this.controls.enabled = false
    } else if (mode === 'topdown' && this.stage === 'world') {
      this.snapWorldTopDown()
    } else if (mode === 'orbit' && this.stage !== 'device') {
      this.controls.enabled = true
      if (this.stage === 'train') {
        this.controls.target.copy(this.currentPos)
      }
    }
  }

  public setShowFpvPip(show: boolean): void {
    this.showFpvPip = show
  }

  public setDebugGizmos(gizmos: DebugGizmos): void {
    this.debugGizmos = { ...gizmos }
    this.robotRig?.setGizmos(this.debugGizmos)
  }

  public ingestFrame(frame: SimFrame | null): void {
    this.latestFrame = frame
    if (!frame?.state) return
    enuToThree(frame.state.position, this.targetPos)
    enuQuatToThree(frame.state.quaternion, this.targetQuat)
    if (!this.hasTelemetryPose) {
      this.currentPos.copy(this.targetPos)
      this.currentQuat.copy(this.targetQuat)
      this.hasTelemetryPose = true
    }
  }

  public resetCamera(): void {
    this.resetCameraForStage(this.stage)
  }

  private updateCamera(dt: number): void {
    if (this.stage === 'device') {
      this.controls.enabled = true
      this.controls.update()
      return
    }

    // Smooth cubic ease-out double-click camera glide
    if (this.camAnimActive) {
      const t = THREE.MathUtils.clamp(
        (performance.now() - this.camAnimStart) / this.camAnimDurationMs,
        0,
        1,
      )
      const eased = 1 - Math.pow(1 - t, 3)
      this.controls.target.lerpVectors(this.camAnimFromTarget, this.camAnimToTarget, eased)
      this.camera.position.lerpVectors(this.camAnimFromPos, this.camAnimToPos, eased)
      if (t >= 1) this.camAnimActive = false
    }

    if (this.cameraMode === 'seafloor' && this.getMarineLevel() !== null) {
      this.controls.enabled = true
      this.controls.update()
      return
    }

    // Free-Fly camera works in BOTH `world` and `train` stages with silky velocity & look damping
    if (this.cameraMode === 'freefly') {
      this.controls.enabled = false
      const lookAlpha = 1 - Math.exp(-dt * 18)
      this.freeflyYaw += (this.freeflyTargetYaw - this.freeflyYaw) * lookAlpha
      this.freeflyPitch += (this.freeflyTargetPitch - this.freeflyPitch) * lookAlpha
      this.tmpEuler.set(this.freeflyPitch, this.freeflyYaw, 0, 'YXZ')
      this.camera.quaternion.setFromEuler(this.tmpEuler)

      const desiredVel = this.tmpVec.set(0, 0, 0)
      if (this.stage === 'world' || !this.isManualDroneLocked()) {
        const groundAtCam = this.sampleGroundHeightAtThree(this.camera.position.x, this.camera.position.z)
        const altAbove = Math.max(10, Math.abs(this.camera.position.y - groundAtCam))
        const speed = THREE.MathUtils.clamp(altAbove * 0.65, 22, 180) * this.freeflySpeedMultiplier
        this.tmpForward.set(0, 0, -1).applyQuaternion(this.camera.quaternion).normalize()
        this.tmpRight.set(1, 0, 0).applyQuaternion(this.camera.quaternion).normalize()
        if (this.freeflyKeys.has('KeyW')) desiredVel.add(this.tmpForward)
        if (this.freeflyKeys.has('KeyS')) desiredVel.sub(this.tmpForward)
        if (this.freeflyKeys.has('KeyD')) desiredVel.add(this.tmpRight)
        if (this.freeflyKeys.has('KeyA')) desiredVel.sub(this.tmpRight)
        if (this.freeflyKeys.has('Space') || this.freeflyKeys.has('KeyE')) desiredVel.y += 1
        if (
          this.freeflyKeys.has('ShiftLeft') ||
          this.freeflyKeys.has('ShiftRight') ||
          this.freeflyKeys.has('KeyQ')
        ) {
          desiredVel.y -= 1
        }
        if (desiredVel.lengthSq() > 0) {
          desiredVel.normalize().multiplyScalar(speed)
        }
      }
      const accelRate = desiredVel.lengthSq() > 0 ? 9.0 : 6.5
      this.freeflyVelocity.lerp(desiredVel, 1 - Math.exp(-dt * accelRate))
      if (this.freeflyVelocity.lengthSq() < 0.0001) {
        this.freeflyVelocity.set(0, 0, 0)
      } else {
        this.camera.position.addScaledVector(this.freeflyVelocity, dt)
      }

      if (this.stage === 'world') {
        const floorY = this.sampleGroundHeightAtThree(this.camera.position.x, this.camera.position.z) + 1.5
        if (this.camera.position.y < floorY) {
          this.camera.position.y = floorY
          if (this.freeflyVelocity.y < 0) this.freeflyVelocity.y = 0
        }
      }

      this.controls.target.copy(this.camera.position).addScaledVector(
        this.tmpForward.set(0, 0, -1).applyQuaternion(this.camera.quaternion),
        30,
      )
      return
    }

    if (this.stage === 'world') {
      this.controls.enabled = true
      if (!this.camAnimActive) {
        this.controls.update()
      } else {
        this.camera.lookAt(this.controls.target)
      }
      const floorY = this.sampleGroundHeightAtThree(this.camera.position.x, this.camera.position.z) + 1.5
      if (this.camera.position.y < floorY) {
        this.camera.position.y = floorY
      }
      return
    }

    const pos = this.currentPos
    const quat = this.currentQuat

    if (this.cameraMode === 'orbit' || this.cameraMode === 'seafloor') {
      this.controls.enabled = true
      const delta = this.tmpVec.copy(pos).sub(this.controls.target)
      delta.multiplyScalar(Math.min(1, dt * 4.5))
      this.controls.target.add(delta)
      if (!this.isUserDragging) {
        this.camera.position.add(delta)
      }
      this.controls.update()
      const waterLevel = this.getMarineLevel()
      if (this.robotSpec.category === 'auv_underwater' && waterLevel !== null && pos.y < waterLevel) {
        const floor = this.sampleGroundHeightAtThree(this.camera.position.x, this.camera.position.z)
        if (floor < waterLevel - 0.36) {
          this.camera.position.y = THREE.MathUtils.clamp(this.camera.position.y, floor + 0.18, waterLevel - 0.18)
          this.camera.lookAt(this.controls.target)
        }
      }
    } else if (this.cameraMode === 'chase') {
      this.controls.enabled = false
      this.tmpForward.set(1, 0, 0).applyQuaternion(quat)
      this.tmpForward.y = 0
      if (this.tmpForward.lengthSq() < 1e-4) this.tmpForward.set(1, 0, 0)
      this.tmpForward.normalize()
      const span = Math.max(1.2, ...this.robotSpec.dimensions_m.map(Math.abs))
      const back = Math.max(3.8, span * 4.4)
      const up = Math.max(1.9, span * 2.1)
      this.tmpOffset.copy(pos).addScaledVector(this.tmpForward, -back).add(new THREE.Vector3(0, up, 0))
      const level = this.getMarineLevel()
      if (level !== null && this.robotSpec.category === 'auv_underwater' && pos.y < level) {
        this.tmpOffset.y = Math.min(this.tmpOffset.y, level - 0.22)
      }
      this.camera.position.lerp(this.tmpOffset, Math.min(1, dt * 6.5))
      this.tmpLook.copy(pos).addScaledVector(this.tmpForward, 2.5)
      this.camera.lookAt(this.tmpLook)
      this.controls.target.copy(pos)
    } else if (this.cameraMode === 'fpv') {
      this.controls.enabled = false
      this.tmpForward.set(1, 0, 0).applyQuaternion(quat).normalize()
      this.tmpUp.set(0, 1, 0).applyQuaternion(quat).normalize()
      this.tmpOffset.copy(pos).addScaledVector(this.tmpForward, 0.24).addScaledVector(this.tmpUp, 0.06)
      this.camera.position.copy(this.tmpOffset)
      this.tmpLook.copy(this.tmpOffset).addScaledVector(this.tmpForward, 20)
      this.camera.up.copy(this.tmpUp)
      this.camera.lookAt(this.tmpLook)
      this.camera.up.set(0, 1, 0)
    } else if (this.cameraMode === 'topdown') {
      this.controls.enabled = false
      const height = this.realWorldRenderer ? 95 : 32
      this.tmpCamTarget.set(pos.x, pos.y + height, pos.z + 0.01)
      this.camera.position.lerp(this.tmpCamTarget, Math.min(1, dt * 6.0))
      this.camera.lookAt(pos)
      this.controls.target.copy(pos)
    }
  }

  private tick = (now: number): void => {
    this.rafId = null
    if (this.disposed || this.contextLost || this.pausedRendering) return
    this.scheduleFrame()

    const dt = Math.min(0.05, Math.max(0.001, (now - this.lastTime) / 1000))
    this.lastTime = now
    this.elapsed += dt
    const animateIdle = !this.reducedMotion.matches

    this.scene.background = this.backdrop
    if (this.stage === 'device') {
      this.studioFloorMat.uniforms.uTime.value = this.elapsed
      if (this.robotRig) {
        if (animateIdle && !this.isUserDragging && this.selectedComponentId === null) {
          this.robotRig.root.rotation.y += dt * 0.28
        }
        const bob = animateIdle && this.selectedComponentId === null ? Math.sin(this.elapsed * 1.9) * 0.018 : 0
        this.robotRig.root.position.y = 0.08 + bob
        this.robotRig.update(dt, this.elapsed, { previewSpin: animateIdle })
      }
      this.updateCamera(dt)
    } else {
      const f = this.latestFrame
      const simTime = this.stage === 'train' && f?.state ? f.state.t : this.elapsed
      if (this.stage === 'train' && this.hasTelemetryPose && f?.state) {
        const alpha = 1 - Math.exp(-dt * 18)
        this.currentPos.lerp(this.targetPos, alpha)
        this.currentQuat.slerp(this.targetQuat, alpha)
        if (this.robotRig) {
          this.robotRig.root.position.copy(this.currentPos)
          this.robotRig.root.quaternion.copy(this.currentQuat)
          this.robotRig.update(dt, this.elapsed, {
            motorRpms: f.state.motor_rpms,
            actuatorOutputs: f.state.actuator_outputs,
            failedMotors: f.state.failed_motors,
            velocityEnu: f.state.velocity,
            previewSpin: false,
          })
        }
      } else if (this.robotRig) {
        const sp = this.getPreviewSpawn()
        this.currentPos.copy(sp)
        const wave = waveVector(this.envSpec.physics, this.previewWave)
        const bob = this.robotSpec.category === 'usv_surface'
          ? wave.x*Math.cos(wave.y*sp.x + wave.z*sp.z - wave.w*simTime)
          : animateIdle && this.robotSpec.control_mode !== 'auv_wrench' ? Math.sin(this.elapsed * 2) * .14 : 0
        this.robotRig.root.position.set(sp.x, sp.y + bob, sp.z)
        this.robotRig.root.quaternion.identity()
        this.robotRig.update(dt, this.elapsed, { previewSpin: animateIdle })
      }

      this.updateCamera(dt)

      if (this.realWorldRenderer) {
        this.realWorldRenderer.setSurveyView(this.cameraMode === 'seafloor')
        this.realWorldRenderer.update(dt, simTime, this.camera.position, this.controls.target, this.envSpec.physics)
        const waterBackdrop = this.realWorldRenderer.getMarineBackdrop()
        const fog = this.scene.fog
        if (fog instanceof THREE.FogExp2) {
          const settings = this.realWorldRenderer.getFogState()
          fog.color.copy(settings.color)
          fog.density = settings.density
        }
        if (waterBackdrop) this.scene.background = waterBackdrop
      }

      const marineRoute = f?.state?.domain_context?.marine_route
      this.worldRig?.setMissionWaypoints(this.robotSpec.control_mode === 'auv_wrench'
        ? (this.stage === 'train' && Array.isArray(marineRoute) ? marineRoute :
            this.rwSceneData || this.robotSpec.category === 'usv_surface' ? [] : this.envSpec.waypoints)
        : this.cameraMode === 'seafloor' ? [] : undefined)
      this.worldRig?.update(dt, simTime, this.camera.position, {
        goalIndex: f?.state?.goal_index ?? 0,
        activeIncidents: this.stage === 'train' ? f?.active_incidents : [],
        dronePosEnu: this.stage === 'train' ? f?.state?.position : this.envSpec.spawn_position,
        lidarRaysWorld: this.stage === 'train' ? f?.lidar_rays_world : undefined,
        lidarRanges: this.stage === 'train' ? f?.state?.lidar_ranges : undefined,
        lidarMaxRange: this.robotSpec.sensors?.lidar_max_range_m ?? 25,
        showLidar: this.debugGizmos.lidar && this.stage === 'train',
        trajectory: this.stage === 'train' ? f?.trajectory : undefined,
        showTrail: this.debugGizmos.trail && this.stage === 'train',
        controlSource: f?.control_source,
        windOverrideEnu: f?.state?.wind_mps ?? this.envSpec.physics?.wind_mps,
      })
    }

    // --- Main Viewport Pass ---
    this.renderer.setScissorTest(false)
    this.renderer.setViewport(0, 0, this.width, this.height)
    this.renderer.render(this.scene, this.camera)

    // --- Optional FPV Picture-in-Picture Pass on the EXACT SAME WebGLRenderer ---
    if (this.showFpvPip && this.stage !== 'device' && this.robotRig) {
      const pipW = Math.round(Math.min(260, Math.max(168, this.width * 0.27)))
      const pipH = Math.round(pipW * 0.62)
      const margin = 14
      const x = this.width - pipW - margin
      const y = margin

      const pos = this.robotRig.root.position
      const q = this.robotRig.root.quaternion
      this.tmpForward.set(1, 0, 0).applyQuaternion(q).normalize()
      this.tmpUp.set(0, 1, 0).applyQuaternion(q).normalize()
      this.pipCamera.aspect = pipW / pipH
      this.pipCamera.fov = Math.min(115, Math.max(60, this.robotSpec.sensors?.camera_fov_deg ?? 90))
      this.pipCamera.updateProjectionMatrix()
      this.pipCamera.position.copy(pos).addScaledVector(this.tmpForward, 0.24).addScaledVector(this.tmpUp, 0.04)
      this.pipCamera.up.copy(this.tmpUp)
      this.pipCamera.lookAt(this.tmpLook.copy(this.pipCamera.position).addScaledVector(this.tmpForward, 20))

      const prevVis = this.robotRig.root.visible
      this.robotRig.root.visible = false

      this.renderer.setScissorTest(true)
      this.renderer.setViewport(x, y, pipW, pipH)
      this.renderer.setScissor(x, y, pipW, pipH)
      this.renderer.clearDepth()
      this.renderer.render(this.scene, this.pipCamera)
      this.renderer.setScissorTest(false)

      this.robotRig.root.visible = prevVis
    }
  }

  public dispose(): void {
    this.disposed = true
    this.unsubscribeTheme()
    this.cancelFrame()
    this.resizeObserver.disconnect()
    this.controls.dispose()
    this.canvas.removeEventListener('webglcontextlost', this.handleContextLost)
    this.canvas.removeEventListener('webglcontextrestored', this.handleContextRestored)
    this.canvas.removeEventListener('pointerdown', this.handlePointerDown)
    this.canvas.removeEventListener('dblclick', this.handleDoubleClick)
    this.canvas.removeEventListener('wheel', this.handleWheel)
    window.removeEventListener('pointermove', this.handlePointerMove)
    window.removeEventListener('pointerup', this.handlePointerUp)
    window.removeEventListener('pointercancel', this.handlePointerCancel)
    window.removeEventListener('keydown', this.handleKeyDown)
    window.removeEventListener('keyup', this.handleKeyUp)
    window.removeEventListener('blur', this.handleBlur)
    this.realWorldRenderer?.dispose()
    this.realWorldRenderer = null
    this.robotRig?.dispose()
    this.worldRig?.dispose()
    this.studioFloorMat.dispose()
    disposeObject3D(this.studioGroup)
    disposeObject3D(this.routeOverlayGroup)
    this.renderer.dispose()
    this.canvas.width = 0
    this.canvas.height = 0
  }
}
