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
import { buildRobotRig, type RobotRig } from './RobotBuilder3D'
import { buildWorldRig, type WorldRig } from './WorldBuilder3D'
import {
  createStudioFloorMaterial,
  disposeObject3D,
  enuQuatToThree,
  enuToThree,
  getWeatherPalette,
} from './Shaders'

export interface SceneEngineOptions {
  canvas: HTMLCanvasElement
  stage: StageId
  robot: RobotSpec
  env: EnvironmentSpec
  shaderMode: ShaderMode
  cameraMode: CameraMode
  showFpvPip: boolean
  debugGizmos: DebugGizmos
}

/**
 * Single-WebGLRenderer Three.js engine managing:
 * - Isolated pure-black engineering studio (`device` stage)
 * - Full 3D environment preview (`world` stage)
 * - Live 60fps interpolated flight telemetry (`train` stage)
 * - Camera modes: orbit, chase, fpv, topdown
 * - Optional FPV Picture-in-Picture corner viewport using scissor test on the SAME WebGLRenderer!
 */
export class SceneEngine {
  private canvas: HTMLCanvasElement
  private renderer: THREE.WebGLRenderer
  private scene: THREE.Scene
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

  // Lighting & studio rig
  private studioGroup: THREE.Group
  private studioFloorMat: THREE.ShaderMaterial
  private studioLights: THREE.Group
  private worldLights: THREE.Group
  private sunLight: THREE.DirectionalLight
  private hemiLight: THREE.HemisphereLight

  // Active rigs
  private robotRig: RobotRig | null = null
  private worldRig: WorldRig | null = null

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

  constructor(opts: SceneEngineOptions) {
    this.canvas = opts.canvas
    this.stage = opts.stage
    this.robotSpec = opts.robot
    this.envSpec = opts.env
    this.shaderMode = opts.shaderMode
    this.cameraMode = opts.cameraMode
    this.showFpvPip = opts.showFpvPip
    this.debugGizmos = { ...opts.debugGizmos }

    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping
    this.renderer.toneMappingExposure = 1.18
    this.renderer.shadowMap.enabled = true
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap
    this.renderer.outputColorSpace = THREE.SRGBColorSpace
    this.renderer.setClearColor(0x000000, 1)

    this.scene = new THREE.Scene()
    this.scene.background = new THREE.Color(0x000000)

    this.camera = new THREE.PerspectiveCamera(50, 16 / 9, 0.04, 1500)
    this.camera.position.set(1.25, 0.72, 1.35)

    this.pipCamera = new THREE.PerspectiveCamera(85, 16 / 10, 0.06, 600)

    this.controls = new OrbitControls(this.camera, this.canvas)
    this.controls.enableDamping = true
    this.controls.dampingFactor = 0.075
    this.controls.maxDistance = 320
    this.controls.minDistance = 0.25
    this.controls.addEventListener('start', () => {
      this.isUserDragging = true
    })
    this.controls.addEventListener('end', () => {
      this.isUserDragging = false
    })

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

    // Subtle matte shadow catcher disk directly under robot
    const shadowCatcher = new THREE.Mesh(
      new THREE.CircleGeometry(3.2, 48),
      new THREE.ShadowMaterial({ opacity: 0.45 }),
    )
    shadowCatcher.rotation.x = -Math.PI / 2
    shadowCatcher.position.y = -0.348
    shadowCatcher.receiveShadow = true
    this.studioGroup.add(shadowCatcher)
    this.scene.add(this.studioGroup)

    // --- World Lighting (for `world` & `train` stages) ---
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

    // WebGL context loss safety guard
    this.canvas.addEventListener('webglcontextlost', this.handleContextLost)
    this.canvas.addEventListener('webglcontextrestored', this.handleContextRestored)

    // Build initial rigs
    this.rebuildWorld(this.envSpec)
    this.rebuildRobot(this.robotSpec)
    this.applyStageVisibility()
    this.resetCameraForStage(this.stage)

    // Observe container resize
    this.resizeObserver = new ResizeObserver(() => this.handleResize())
    const parent = this.canvas.parentElement ?? this.canvas
    this.resizeObserver.observe(parent)
    this.handleResize()

    this.lastTime = performance.now()
    this.tick(this.lastTime)
  }

  private handleContextLost = (e: Event) => {
    e.preventDefault()
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId)
      this.rafId = null
    }
  }

  private handleContextRestored = () => {
    if (!this.disposed && this.rafId === null) {
      this.lastTime = performance.now()
      this.tick(this.lastTime)
    }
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
  }

  private rebuildRobot(spec: RobotSpec, resetCam = true): void {
    if (this.robotRig) {
      this.scene.remove(this.robotRig.root)
      this.robotRig.dispose()
    }
    this.robotSpec = spec
    this.robotRig = buildRobotRig(spec, this.debugGizmos)
    this.robotRig.applyShaderMode(this.shaderMode)
    this.scene.add(this.robotRig.root)
    this.updateRobotPlacement()
    if (this.stage === 'device' && resetCam) {
      this.resetCameraForStage('device')
    }
  }

  private rebuildWorld(env: EnvironmentSpec): void {
    if (this.worldRig) {
      this.scene.remove(this.worldRig.root)
      this.worldRig.dispose()
    }
    this.envSpec = env
    this.worldRig = buildWorldRig(env, this.shaderMode)
    this.scene.add(this.worldRig.root)
    this.syncWeatherLighting()
    this.applyStageVisibility()
  }

  private syncWeatherLighting(): void {
    const p = getWeatherPalette(this.envSpec.weather ?? 'clear')
    this.hemiLight.intensity = p.ambientIntensity
    this.sunLight.intensity = p.sunIntensity
    this.sunLight.color.copy(p.sunColor)
    this.sunLight.position.copy(p.sunDir).multiplyScalar(115)
    if (this.stage === 'device') {
      this.scene.fog = null
      this.scene.background = new THREE.Color(0x000000)
    } else {
      this.scene.fog = new THREE.FogExp2(p.fogColor.getHex(), p.fogDensity)
      this.scene.background = p.fogColor.clone()
    }
  }

  private applyStageVisibility(): void {
    const isDevice = this.stage === 'device'
    this.studioGroup.visible = isDevice
    this.studioLights.visible = isDevice
    this.worldLights.visible = !isDevice
    if (this.worldRig) this.worldRig.root.visible = !isDevice
    this.syncWeatherLighting()
    this.updateRobotPlacement()
  }

  private updateRobotPlacement(): void {
    if (!this.robotRig) return
    if (this.stage === 'device') {
      this.robotRig.root.position.set(0, 0.08, 0)
      this.robotRig.root.rotation.set(0, 0, 0)
    } else if (!this.hasTelemetryPose || this.stage === 'world') {
      enuToThree(this.envSpec.spawn_position ?? [0, 0, 2.5], this.currentPos)
      this.targetPos.copy(this.currentPos)
      this.targetQuat.identity()
      this.currentQuat.identity()
      this.robotRig.root.position.copy(this.currentPos)
      this.robotRig.root.quaternion.copy(this.currentQuat)
    }
  }

  private resetCameraForStage(stage: StageId): void {
    this.controls.enableDamping = true
    if (stage === 'device') {
      const span = Math.max(0.45, ...this.robotSpec.dimensions_m.map(Math.abs), this.robotSpec.wheelbase_m || 0.5)
      const dist = THREE.MathUtils.clamp(span * 2.55, 0.85, 5.2)
      this.camera.position.set(dist * 0.88, dist * 0.56, dist * 0.92)
      this.controls.target.set(0, 0.04, 0)
      this.camera.lookAt(this.controls.target)
      this.controls.update()
    } else if (stage === 'world') {
      const spawn = enuToThree(this.envSpec.spawn_position ?? [0, 0, 2.5])
      const worldSpan = Math.min(180, Math.max(60, (this.envSpec.terrain?.size_m ?? 200) * 0.48))
      this.camera.position.set(spawn.x + worldSpan * 0.58, Math.max(24, spawn.y + worldSpan * 0.42), spawn.z + worldSpan * 0.62)
      this.controls.target.set(spawn.x, spawn.y + 2, spawn.z)
      this.camera.lookAt(this.controls.target)
      this.controls.update()
    } else {
      const p = this.currentPos
      this.camera.position.set(p.x - 8, p.y + 5.2, p.z + 8)
      this.controls.target.copy(p)
      this.camera.lookAt(p)
      this.controls.update()
    }
  }

  // --- Public React integration API ---

  public setStage(stage: StageId): void {
    if (this.stage === stage) return
    const prev = this.stage
    this.stage = stage
    if (stage === 'train' && !this.hasTelemetryPose) {
      enuToThree(this.envSpec.spawn_position ?? [0, 0, 2.5], this.currentPos)
      this.targetPos.copy(this.currentPos)
    }
    this.applyStageVisibility()
    if (stage === 'device' || prev === 'device' || (stage === 'world' && prev !== 'world')) {
      this.resetCameraForStage(stage)
    }
  }

  public setRobot(robot: RobotSpec): void {
    // Only reset studio camera when switching to a different robot platform;
    // keep the user's orbit angle when tweaking live mass/inertia/actuator sliders.
    const sameId = robot.id === this.robotSpec.id && robot.category === this.robotSpec.category
    this.rebuildRobot(robot, !sameId)
  }

  public setEnv(env: EnvironmentSpec): void {
    this.rebuildWorld(env)
  }

  public setShaderMode(mode: ShaderMode): void {
    this.shaderMode = mode
    this.studioFloorMat.uniforms.uMode.value = mode === 'thermal' ? 3 : mode === 'contour' ? 2 : 0
    this.robotRig?.applyShaderMode(mode)
    this.worldRig?.applyShaderMode(mode)
  }

  public setCameraMode(mode: CameraMode): void {
    this.cameraMode = mode
    if (mode === 'orbit' && this.stage !== 'device') {
      this.controls.target.copy(this.currentPos)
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
    if (this.stage === 'device' || this.stage === 'world') {
      this.controls.enabled = true
      this.controls.update()
      return
    }

    const pos = this.currentPos
    const quat = this.currentQuat

    if (this.cameraMode === 'orbit') {
      this.controls.enabled = true
      // Smoothly follow robot while allowing full user orbit
      const delta = this.tmpVec.copy(pos).sub(this.controls.target)
      delta.multiplyScalar(Math.min(1, dt * 4.5))
      this.controls.target.add(delta)
      if (!this.isUserDragging) {
        this.camera.position.add(delta)
      }
      this.controls.update()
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
      this.tmpCamTarget.set(pos.x, pos.y + 32, pos.z + 0.01)
      this.camera.position.lerp(this.tmpCamTarget, Math.min(1, dt * 6.0))
      this.camera.lookAt(pos)
      this.controls.target.copy(pos)
    }
  }

  private tick = (now: number): void => {
    if (this.disposed) return
    this.rafId = requestAnimationFrame(this.tick)

    const dt = Math.min(0.05, Math.max(0.001, (now - this.lastTime) / 1000))
    this.lastTime = now
    this.elapsed += dt

    if (this.stage === 'device') {
      this.studioFloorMat.uniforms.uTime.value = this.elapsed
      if (this.robotRig) {
        if (!this.isUserDragging) {
          this.robotRig.root.rotation.y += dt * 0.28
        }
        // Subtle floating hover bob in isolated studio
        this.robotRig.root.position.y = 0.08 + Math.sin(this.elapsed * 1.9) * 0.018
        this.robotRig.update(dt, this.elapsed, { previewSpin: true })
      }
      this.updateCamera(dt)
    } else {
      const f = this.latestFrame
      if (this.stage === 'train' && this.hasTelemetryPose && f?.state) {
        // Silky 60fps exponential interpolation toward latest 30Hz WS pose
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
        const sp = enuToThree(this.envSpec.spawn_position ?? [0, 0, 2.5], this.tmpRight)
        this.currentPos.copy(sp)
        this.robotRig.root.position.set(sp.x, sp.y + Math.sin(this.elapsed * 2.0) * 0.14, sp.z)
        this.robotRig.root.quaternion.identity()
        this.robotRig.update(dt, this.elapsed, { previewSpin: true })
      }

      this.updateCamera(dt)

      this.worldRig?.update(dt, this.elapsed, this.camera.position, {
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

      // Temporarily hide drone chassis so FPV camera doesn't clip nose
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
    if (this.rafId !== null) cancelAnimationFrame(this.rafId)
    this.resizeObserver.disconnect()
    this.controls.dispose()
    this.canvas.removeEventListener('webglcontextlost', this.handleContextLost)
    this.canvas.removeEventListener('webglcontextrestored', this.handleContextRestored)
    this.robotRig?.dispose()
    this.worldRig?.dispose()
    this.studioFloorMat.dispose()
    disposeObject3D(this.studioGroup)
    this.renderer.dispose()
    this.canvas.width = 0
    this.canvas.height = 0
  }
}
