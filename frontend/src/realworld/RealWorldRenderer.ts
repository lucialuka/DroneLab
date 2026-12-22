/**
 * Master Real-World 3D Scene Orchestrator.
 * Combines:
 * - Physical atmospheric Sky (three/examples/jsm/objects/Sky.js) + NOAA solar lighting
 * - Camera-following shadow frustum DirectionalLight + HemisphereLight
 * - Reconstructed mode: satellite-draped terrain, footprint buildings with real roofs & façade shader,
 *   terrain-draped roads & bridges, Fresnel water, instanced trees & street furniture
 * - Photorealistic mode: Google 3D Tiles via 3d-tiles-renderer (hides reconstructed meshes,
 *   keeps physics collision wireframe overlay available)
 * - Raycastable surfaces for click-to-place navigation waypoints
 */

import * as THREE from 'three'
import { Sky } from 'three/examples/jsm/objects/Sky.js'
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
  private sky: Sky
  private sunLight: THREE.DirectionalLight
  private hemiLight: THREE.HemisphereLight
  private terrainRig: RealWorldTerrainRig
  private buildingsRig: RealWorldBuildingsRig
  private roadsRig: RealWorldRoadsRig
  private waterRig: RealWorldWaterRig
  private vegRig: RealWorldVegetationRig
  private tilesRig: PhotorealisticTilesRig | null = null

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

    // 1. Physical Atmospheric Sky
    this.sky = new Sky()
    const span = Math.max(opts.sceneData.size_m[0], opts.sceneData.size_m[1], 1000)
    this.sky.scale.setScalar(Math.max(12000, span * 6))
    this.root.add(this.sky)

    // 2. Solar & Hemisphere Lighting with camera-following shadow frustum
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

    const maxAniso = opts.renderer.capabilities.getMaxAnisotropy()
    this.terrainRig = buildRealWorldTerrain(opts.sceneData, opts.heights, opts.quality, maxAniso)
    this.reconstructedGroup.add(this.terrainRig.group)

    this.buildingsRig = buildRealWorldBuildings(opts.sceneData.buildings, opts.quality)
    this.reconstructedGroup.add(this.buildingsRig.group)
    if (this.buildingsRig.collisionOverlay) {
      this.root.add(this.buildingsRig.collisionOverlay)
    }

    this.roadsRig = buildRealWorldRoads(opts.sceneData.roads, this.terrainRig.sampleZ)
    this.roadsRig.setLabelsVisible(opts.showLabels)
    this.reconstructedGroup.add(this.roadsRig.group)

    this.waterRig = buildRealWorldWater(opts.sceneData.water)
    this.reconstructedGroup.add(this.waterRig.group)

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
    if (this.renderMode === 'photorealistic' && this.tilesRig) {
      return [this.tilesRig.group, this.terrainRig.mesh]
    }
    return [this.terrainRig.mesh, ...this.buildingsRig.raycastMeshes]
  }

  public getFogState(): { color: THREE.Color; density: number } {
    return { color: this.fogColor, density: this.fogDensity }
  }

  public applySolarLighting(localHour: number): void {
    this.timeOfDayHours = localHour
    const { lat, lon } = this.sceneData.origin
    const utcDate = dateFromLocalHour(localHour, lon)
    const solar = computeSolarPosition(lat, lon, utcDate)

    this.sunDir.set(solar.sunDirThree[0], solar.sunDirThree[1], solar.sunDirThree[2]).normalize()
    this.nightFactor = solar.nightFactor

    // Update physical Sky uniforms
    const skyUniforms = this.sky.material.uniforms
    skyUniforms['turbidity'].value = 3.5 + solar.twilightFactor * 5.0
    skyUniforms['rayleigh'].value = 1.4 + solar.twilightFactor * 1.6
    skyUniforms['mieCoefficient'].value = 0.004 + solar.twilightFactor * 0.006
    skyUniforms['mieDirectionalG'].value = 0.82
    // Clamp sun slightly above/below horizon for pleasing dusk
    const clampedSun = this.sunDir.clone()
    if (clampedSun.y < -0.15) clampedSun.y = -0.15
    skyUniforms['sunPosition'].value.copy(clampedSun)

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

    // Propagate to all custom shaders
    this.terrainRig.setSunDir(this.sunDir)
    this.terrainRig.setNightFactor(this.nightFactor)
    this.terrainRig.setFog(this.fogColor, this.fogDensity)

    this.buildingsRig.setSunDir(this.sunDir)
    this.buildingsRig.setNightFactor(this.nightFactor)
    this.buildingsRig.setFog(this.fogColor, this.fogDensity)

    this.roadsRig.setSunDir(this.sunDir)
    this.roadsRig.setNightFactor(this.nightFactor)

    this.waterRig.setSunDir(this.sunDir)
    this.waterRig.setNightFactor(this.nightFactor)
  }

  public setRenderMode(mode: RealWorldRenderMode): void {
    this.renderMode = mode
    const isPhoto = mode === 'photorealistic'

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
    const show = enabled && this.renderMode === 'photorealistic'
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

  public update(dt: number, elapsed: number, camPos: THREE.Vector3, focusPos: THREE.Vector3): void {
    // Keep directional shadow frustum centered near the camera/focus for crisp shadows across 5 km scenes
    const sunDist = 420
    const sunPosDir = this.sunDir.y > 0.08 ? this.sunDir : new THREE.Vector3(this.sunDir.x, 0.35, this.sunDir.z).normalize()
    this.sunLight.target.position.set(focusPos.x, focusPos.y, focusPos.z)
    this.sunLight.position.copy(focusPos).addScaledVector(sunPosDir, sunDist)
    this.sunLight.target.updateMatrixWorld()

    this.terrainRig.setCameraPos(camPos)
    this.buildingsRig.setCameraPos(camPos)
    this.waterRig.update(elapsed, camPos)
    this.vegRig.update(dt, elapsed, this.nightFactor)

    if (this.renderMode === 'photorealistic' && this.tilesRig) {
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
    this.sky.geometry.dispose()
    ;(this.sky.material as THREE.Material).dispose()
  }
}
