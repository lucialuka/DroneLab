/**
 * Master Real-World 3D Scene Orchestrator.
 * Combines:
 * - NOAA solar lighting and atmospheric fog on scene geometry
 * - Camera-following shadow frustum DirectionalLight + HemisphereLight
 * - Reconstructed mode: satellite-draped terrain, footprint buildings with real roofs & façade shader,
 *   terrain-draped roads & bridges, Fresnel water, instanced trees & street furniture
 * - Photorealistic mode: Google 3D Tiles via 3d-tiles-renderer (hides reconstructed meshes,
 *   keeps physics collision wireframe overlay available)
 * - Raycastable surfaces for click-to-place navigation waypoints
 */

import * as THREE from 'three'
import type { PhysicsParams } from '@/types/dronelab'
import type { ShaderMode } from '@/types/dronelab'
import type {
  RealWorldQuality,
  RealWorldRenderMode,
  RealWorldScene,
} from '@/types/realworld'
import { computeSolarPosition, dateFromLocalHour } from './solar'
import { buildRealWorldTerrain, type RealWorldTerrainRig } from './terrainMesh'
import { buildRealWorldBuildings, type RealWorldBuildingsRig } from './buildingBuilder'
import { buildRealWorldRoads, type RealWorldRoadsRig } from './roadBuilder'
import { buildRealWorldWater, type RealWorldWaterRig } from './waterAndLand'
import { buildRealWorldVegetation, type RealWorldVegetationRig } from './vegetationBuilder'
import { createPhotorealisticTilesLayer, type PhotorealisticTilesRig } from './tiles3dLayer'

export interface RealWorldRendererOptions {
  sceneData: RealWorldScene
  heights: Float32Array
  renderMode: RealWorldRenderMode
  quality: RealWorldQuality
  timeOfDayHours: number
  shaderMode: ShaderMode
  showLabels: boolean
  collisionOverlay: boolean
  camera: THREE.PerspectiveCamera
  renderer: THREE.WebGLRenderer
  onGoogleAttribution?: (attributions: string[]) => void
}

export class RealWorldRenderer {
  public readonly root: THREE.Group
  public readonly sceneData: RealWorldScene

  private reconstructedGroup: THREE.Group
  private sunLight: THREE.DirectionalLight
  private hemiLight: THREE.HemisphereLight
  private terrainRig: RealWorldTerrainRig
  private buildingsRig: RealWorldBuildingsRig
  private roadsRig: RealWorldRoadsRig
  private waterRig: RealWorldWaterRig
  private vegRig: RealWorldVegetationRig
  private tilesRig: PhotorealisticTilesRig | null = null
  private marineSnow: THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial> | null = null
  private marineSnowPositions: Float32Array | null = null
  private marineSnowHalfSpan = 36

  private camera: THREE.PerspectiveCamera
  private webglRenderer: THREE.WebGLRenderer
  private renderMode: RealWorldRenderMode
  private quality: RealWorldQuality
  private timeOfDayHours: number
  private collisionOverlay: boolean
  private onGoogleAttribution?: (attributions: string[]) => void

  private sunDir = new THREE.Vector3(0.5, 0.75, 0.4).normalize()
  private nightFactor = 0
  private fogColor = new THREE.Color('#8db4d8')
  private fogDensity = 0.00035
  private underwaterFogColor = new THREE.Color('#062538')
  private underwaterFogDensity = 0.0085
  private activeFogColor = new THREE.Color('#8db4d8')
  private activeFogDensity = 0.00035
  private underwaterBlend = 0
  private hasMarine = false
  private surveyView = false
  private cameraForward = new THREE.Vector3()
  private seaLevelZ = 0
  private currentVelThree = new THREE.Vector3(0.18, 0.0, -0.06)

  constructor(opts: RealWorldRendererOptions) {
    this.sceneData = opts.sceneData
    this.camera = opts.camera
    this.webglRenderer = opts.renderer
    this.renderMode = opts.renderMode
    this.quality = opts.quality
    this.timeOfDayHours = opts.timeOfDayHours
    this.collisionOverlay = opts.collisionOverlay
    this.onGoogleAttribution = opts.onGoogleAttribution

    this.root = new THREE.Group()
    this.root.name = `RealWorldRoot_${opts.sceneData.id}`

    const span = Math.max(opts.sceneData.size_m[0], opts.sceneData.size_m[1], 1000)

    // Solar and hemisphere lighting with a camera-following shadow frustum.
    this.hemiLight = new THREE.HemisphereLight(0x8ec5fc, 0x263238, 0.9)
    this.root.add(this.hemiLight)

    this.sunLight = new THREE.DirectionalLight(0xfff5e4, 2.4)
    this.sunLight.castShadow = true
    const shadowRes = opts.quality === 'low' ? 1024 : opts.quality === 'ultra' ? 4096 : 2048
    this.sunLight.shadow.mapSize.set(shadowRes, shadowRes)
    this.sunLight.shadow.camera.near = 10
    this.sunLight.shadow.camera.far = 1400
    const d = 220
    this.sunLight.shadow.camera.left = -d
    this.sunLight.shadow.camera.right = d
    this.sunLight.shadow.camera.top = d
    this.sunLight.shadow.camera.bottom = -d
    this.sunLight.shadow.bias = -0.0006
    this.root.add(this.sunLight)
    this.root.add(this.sunLight.target)

    // 3. Reconstructed layers
    this.reconstructedGroup = new THREE.Group()
    this.reconstructedGroup.name = 'RealWorldReconstructed'
    this.root.add(this.reconstructedGroup)

    const bathy = opts.sceneData.bathymetry ?? null
    this.hasMarine = Boolean(bathy?.has_marine)
    this.seaLevelZ = bathy?.sea_level_z ?? 0.0
    if (bathy?.current_mps) {
      const [cx, cy, cz] = bathy.current_mps
      this.currentVelThree.set(cx || 0.15, cz || 0, -(cy || 0))
    }

    const maxAniso = opts.renderer.capabilities.getMaxAnisotropy()
    this.terrainRig = buildRealWorldTerrain(opts.sceneData, opts.heights, opts.quality, maxAniso, bathy)
    this.reconstructedGroup.add(this.terrainRig.group)

    this.buildingsRig = buildRealWorldBuildings(opts.sceneData.buildings, opts.quality)
    this.reconstructedGroup.add(this.buildingsRig.group)
    if (this.buildingsRig.collisionOverlay) {
      this.root.add(this.buildingsRig.collisionOverlay)
    }

    this.roadsRig = buildRealWorldRoads(opts.sceneData.roads, this.terrainRig.sampleZ)
    this.roadsRig.setLabelsVisible(opts.showLabels)
    this.reconstructedGroup.add(this.roadsRig.group)

    this.waterRig = buildRealWorldWater(opts.sceneData.water, this.seaLevelZ, this.hasMarine, this.hasMarine ? {
      heights: opts.heights,
      cols: opts.sceneData.terrain.cols,
      rows: opts.sceneData.terrain.rows,
      size: opts.sceneData.size_m,
    } : undefined)
    this.reconstructedGroup.add(this.waterRig.group)

    if (this.hasMarine) {
      const count = opts.quality === 'low' ? 180 : 420
      const half = this.marineSnowHalfSpan
      const posArr = new Float32Array(count * 3)
      for (let i = 0; i < count; i++) {
        posArr[i * 3 + 0] = (Math.random() * 2 - 1) * half
        posArr[i * 3 + 1] = (Math.random() * 2 - 1) * half * 0.65
        posArr[i * 3 + 2] = (Math.random() * 2 - 1) * half
      }
      const snowGeo = new THREE.BufferGeometry()
      snowGeo.setAttribute('position', new THREE.BufferAttribute(posArr, 3))
      const snowMat = new THREE.PointsMaterial({
        color: 0xa5e4f5,
        size: 0.24,
        transparent: true,
        opacity: 0.42,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        sizeAttenuation: true,
      })
      const snow = new THREE.Points(snowGeo, snowMat)
      snow.name = 'RealWorldMarineSnow'
      snow.visible = false
      snow.frustumCulled = false
      this.marineSnow = snow
      this.marineSnowPositions = posArr
      this.root.add(snow)
    }

    this.vegRig = buildRealWorldVegetation(
      opts.sceneData.trees,
      opts.sceneData.furniture,
      opts.quality,
    )
    this.reconstructedGroup.add(this.vegRig.group)

    // Tune fog density to scene size
    this.fogDensity = THREE.MathUtils.clamp(0.45 / Math.max(600, span), 0.00012, 0.0007)

    this.applySolarLighting(opts.timeOfDayHours)
    this.applyShaderMode(opts.shaderMode)
    this.setRenderMode(opts.renderMode)
    this.setCollisionOverlay(opts.collisionOverlay)
  }

  public sampleTerrainZ(xEnu: number, yEnu: number): number {
    return this.terrainRig.sampleZ(xEnu, yEnu)
  }

  public getRaycastTargets(): THREE.Object3D[] {
    if (this.tilesRig?.group.visible) {
      return [this.tilesRig.group, this.terrainRig.mesh]
    }
    return [this.terrainRig.mesh, ...this.buildingsRig.raycastMeshes]
  }

  public getFogState(): { color: THREE.Color; density: number } {
    return { color: this.activeFogColor, density: this.activeFogDensity }
  }

  public getMarineBackdrop(): THREE.Color | null {
    return this.hasMarine && !this.surveyView && (this.underwaterBlend > 0.01 || this.camera.position.y - this.seaLevelZ < 40) ? this.activeFogColor : null
  }

  public setSurveyView(enabled: boolean): void {
    if (this.surveyView === enabled) return
    this.surveyView = enabled
    this.waterRig.group.visible = !enabled
    this.setRenderMode(this.renderMode)
  }

  public applySolarLighting(localHour: number): void {
    this.timeOfDayHours = localHour
    const { lat, lon } = this.sceneData.origin
    const utcDate = dateFromLocalHour(localHour, lon)
    const solar = computeSolarPosition(lat, lon, utcDate)

    this.sunDir.set(solar.sunDirThree[0], solar.sunDirThree[1], solar.sunDirThree[2]).normalize()
    this.nightFactor = solar.nightFactor

    // Day / Golden Hour / Night color ramp
    const dayFog = new THREE.Color('#9ec0e0')
    const duskFog = new THREE.Color('#c8825b')
    const nightFog = new THREE.Color('#09111f')
    this.fogColor.copy(dayFog)
    this.fogColor.lerp(duskFog, solar.twilightFactor * 0.65)
    this.fogColor.lerp(nightFog, this.nightFactor)

    const sunDay = new THREE.Color('#fff7ea')
    const sunDusk = new THREE.Color('#ff9d5c')
    const sunNight = new THREE.Color('#6b8cff')
    this.sunLight.color.copy(sunDay).lerp(sunDusk, solar.twilightFactor * 0.8).lerp(sunNight, this.nightFactor)
    this.sunLight.intensity = THREE.MathUtils.lerp(2.5, 0.35, this.nightFactor)
    this.hemiLight.intensity = THREE.MathUtils.lerp(0.95, 0.28, this.nightFactor)
    this.hemiLight.color.set('#9ec5f8').lerp(new THREE.Color('#1d2c4a'), this.nightFactor)
    this.hemiLight.groundColor.set('#3d4248').lerp(new THREE.Color('#080b12'), this.nightFactor)

    // Propagate to all custom shaders (respecting current underwater blend)
    this.activeFogColor.copy(this.fogColor).lerp(this.underwaterFogColor, this.underwaterBlend)
    this.activeFogDensity = THREE.MathUtils.lerp(
      this.fogDensity,
      this.underwaterFogDensity,
      this.underwaterBlend,
    )

    this.terrainRig.setSunDir(this.sunDir)
    this.terrainRig.setNightFactor(this.nightFactor)
    this.terrainRig.setFog(this.activeFogColor, this.activeFogDensity)

    this.buildingsRig.setSunDir(this.sunDir)
    this.buildingsRig.setNightFactor(this.nightFactor)
    this.buildingsRig.setFog(this.activeFogColor, this.activeFogDensity)

    this.roadsRig.setSunDir(this.sunDir)
    this.roadsRig.setNightFactor(this.nightFactor)

    this.waterRig.setSunDir(this.sunDir)
    this.waterRig.setNightFactor(this.nightFactor)
  }

  public setRenderMode(mode: RealWorldRenderMode): void {
    this.renderMode = mode
    const isPhoto = mode === 'photorealistic' && !this.hasMarine

    if (isPhoto) {
      if (!this.tilesRig) {
        this.tilesRig = createPhotorealisticTilesLayer(
          this.sceneData.origin,
          this.camera,
          this.webglRenderer,
          this.quality,
          this.onGoogleAttribution,
        )
        this.root.add(this.tilesRig.group)
      }
      this.tilesRig.group.visible = true
      this.reconstructedGroup.visible = false
    } else {
      if (this.tilesRig) this.tilesRig.group.visible = false
      this.reconstructedGroup.visible = true
    }

    this.setCollisionOverlay(this.collisionOverlay)
  }

  public setCollisionOverlay(enabled: boolean): void {
    this.collisionOverlay = enabled
    const show = enabled && Boolean(this.tilesRig?.group.visible)
    this.terrainRig.wireframeOverlay.visible = show
    // If reconstructedGroup is hidden in photorealistic mode, reparent wireframe overlay to root
    if (show && this.terrainRig.wireframeOverlay.parent !== this.root) {
      this.root.add(this.terrainRig.wireframeOverlay)
    } else if (!show && this.terrainRig.wireframeOverlay.parent === this.root) {
      this.terrainRig.group.add(this.terrainRig.wireframeOverlay)
    }
    if (this.buildingsRig.collisionOverlay) {
      this.buildingsRig.collisionOverlay.visible = show
    }
  }

  public setShowLabels(show: boolean): void {
    this.roadsRig.setLabelsVisible(show)
  }

  public applyShaderMode(mode: ShaderMode): void {
    this.terrainRig.applyShaderMode(mode)
    this.buildingsRig.applyShaderMode(mode)
  }

  public setQuality(quality: RealWorldQuality): void {
    this.quality = quality
    this.tilesRig?.setQuality(quality)
  }

  public handleResize(width: number, height: number): void {
    this.tilesRig?.setResolution(width, height)
  }

  public update(dt: number, elapsed: number, camPos: THREE.Vector3, focusPos: THREE.Vector3, physics: PhysicsParams): void {
    // Keep directional shadow frustum centered near the camera/focus for crisp shadows across 5 km scenes
    const sunDist = 420
    const sunPosDir = this.sunDir.y > 0.08 ? this.sunDir : new THREE.Vector3(this.sunDir.x, 0.35, this.sunDir.z).normalize()
    this.sunLight.target.position.set(focusPos.x, focusPos.y, focusPos.z)
    this.sunLight.position.copy(focusPos).addScaledVector(sunPosDir, sunDist)
    this.sunLight.target.updateMatrixWorld()

    this.terrainRig.setCameraPos(camPos)
    this.terrainRig.setTime(elapsed)
    this.buildingsRig.setCameraPos(camPos)
    const [east,north,up] = physics.water_current_mps
    this.currentVelThree.set(east,up,-north)
    this.waterRig.update(elapsed, camPos, physics)
    this.vegRig.update(dt, elapsed, this.nightFactor)

    // Smooth underwater transition (deep teal-navy fog + lightweight marine snow particles)
    const [width, height] = this.sceneData.size_m
    const defaultVisibility = (this.sceneData.bathymetry?.mean_depth_m ?? 0) > 200 ? 26 : 9
    const clarity = physics.water_visibility_m ?? defaultVisibility
    const cameraDepth = Math.max(0, this.seaLevelZ - camPos.y)
    const visibilityM = Math.max(2, clarity * (.35 + .65 * Math.exp(-cameraDepth / 100)))
    const underwaterTarget = this.hasMarine && !this.surveyView &&
      Math.abs(camPos.x) <= width * 0.5 && Math.abs(camPos.z) <= height * 0.5 &&
      camPos.y < this.seaLevelZ && this.sampleTerrainZ(camPos.x, -camPos.z) < this.seaLevelZ - 0.05 ? 1.0 : 0.0
    const blendStep = 1.0 - Math.exp(-Math.max(0.001, dt) * 7.5)
    this.underwaterBlend = THREE.MathUtils.lerp(this.underwaterBlend, underwaterTarget, blendStep)
    this.activeFogColor.copy(this.fogColor).lerp(this.underwaterFogColor, this.underwaterBlend)
    this.activeFogDensity = THREE.MathUtils.lerp(
      this.fogDensity,
      Math.max(this.underwaterFogDensity, 0.35 / visibilityM),
      this.underwaterBlend,
    )
    this.terrainRig.setFog(this.activeFogColor, this.activeFogDensity)
    this.terrainRig.setMarineView(this.surveyView, this.camera.getWorldDirection(this.cameraForward), visibilityM)
    this.buildingsRig.setFog(this.activeFogColor, this.activeFogDensity)

    if (this.marineSnow && this.marineSnowPositions) {
      const showSnow = underwaterTarget > 0.5
      this.marineSnow.visible = showSnow
      const snow = physics.marine_snow ?? (defaultVisibility === 26 ? 0.18 : 0.40)
      this.marineSnow.material.opacity = 0.62 * snow
      if (showSnow) {
        this.marineSnow.position.set(
          camPos.x,
          Math.min(camPos.y, this.seaLevelZ - 1.5),
          camPos.z,
        )
        const posArr = this.marineSnowPositions
        const half = this.marineSnowHalfSpan
        const halfY = half * 0.65
        const vx = this.currentVelThree.x * 1.4
        const vy = -0.14 + this.currentVelThree.y
        const vz = this.currentVelThree.z * 1.4
        for (let i = 0; i < posArr.length; i += 3) {
          let x = posArr[i] + (vx + Math.sin(elapsed * 0.7 + i) * 0.08) * dt
          let y = posArr[i + 1] + vy * dt
          let z = posArr[i + 2] + (vz + Math.cos(elapsed * 0.6 + i) * 0.08) * dt
          if (x > half) x -= half * 2
          else if (x < -half) x += half * 2
          if (y > halfY) y -= halfY * 2
          else if (y < -halfY) y += halfY * 2
          if (z > half) z -= half * 2
          else if (z < -half) z += half * 2
          posArr[i] = x
          posArr[i + 1] = y
          posArr[i + 2] = z
        }
        const attr = this.marineSnow.geometry.getAttribute('position') as THREE.BufferAttribute
        attr.needsUpdate = true
      }
    }

    if (this.tilesRig?.group.visible) {
      this.tilesRig.update()
    }
  }

  public dispose(): void {
    this.terrainRig.dispose()
    this.buildingsRig.dispose()
    this.roadsRig.dispose()
    this.waterRig.dispose()
    this.vegRig.dispose()
    this.tilesRig?.dispose()
    if (this.marineSnow) {
      this.marineSnow.geometry.dispose()
      ;(this.marineSnow.material as THREE.Material).dispose()
      this.marineSnow = null
      this.marineSnowPositions = null
    }
  }
}
