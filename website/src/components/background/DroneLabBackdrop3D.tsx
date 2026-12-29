import { useEffect, useRef } from 'react'
import * as THREE from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import type { ThemeName } from '@/lib/theme'
import {
  CHAPTER_MIDPOINTS,
  GLOBE_MISSION_ARCS,
  GLOBE_SITES,
  clamp01,
  computeChapterWeights,
  getActiveChapter,
  latLonToTuple,
  lerp,
  sampleCameraPose,
  sampleMontereyElevation,
  smoothstep,
  type ActiveSceneChapterId,
  type SceneChapterId,
  type SceneControlsState,
} from './sceneChapters'
import {
  createArchGridMaterial,
  createArcFlowMaterial,
  createAtmosphereMaterial,
  createBathymetryMaterial,
  createEarthMaterial,
  createRayMaterial,
  createRotorDiscMaterial,
} from './shaders'

export type { SceneChapterId, SceneControlsState }

export interface DroneLabBackdrop3DProps {
  theme: ThemeName
  controls: SceneControlsState
  onScrollChapterChange?: (
    chapter: Exclude<SceneChapterId, 'auto'>,
    progress: number,
  ) => void
}

const DARK_BG = '#000000'
const LIGHT_BG = '#f3eee3'
const DARK_ACCENT = '#d97757'
const LIGHT_ACCENT = '#b85532'

function assetUrl(relativePath: string): string {
  const base = import.meta.env.BASE_URL || '/'
  const normalizedBase = base.endsWith('/') ? base : `${base}/`
  return `${normalizedBase}${relativePath.replace(/^\/+/, '')}`
}

function getScrollProgress(): number {
  const doc = document.documentElement
  const maxScroll = Math.max(doc.scrollHeight - window.innerHeight, 1)
  return clamp01(window.scrollY / maxScroll)
}

interface ManagedEdgeOverlay {
  line: THREE.LineSegments
  material: THREE.LineBasicMaterial
}

function normalizeModel(
  root: THREE.Object3D,
  targetMaxDim: number,
  edgeList: ManagedEdgeOverlay[],
  options?: { isLightModel?: boolean },
): THREE.Group {
  const wrapper = new THREE.Group()
  const box = new THREE.Box3().setFromObject(root)
  const size = new THREE.Vector3()
  const center = new THREE.Vector3()
  box.getSize(size)
  box.getCenter(center)

  const maxDim = Math.max(size.x, size.y, size.z, 0.001)
  const scale = targetMaxDim / maxDim

  root.position.sub(center)
  root.scale.setScalar(scale)

  root.traverse((child) => {
    if (child instanceof THREE.Mesh && child.geometry) {
      const mats = Array.isArray(child.material)
        ? child.material
        : [child.material]
      const clonedMats = mats.map((m) => {
        if (m instanceof THREE.MeshStandardMaterial) {
          const clone = m.clone()
          clone.transparent = true
          clone.userData.baseOpacity = m.opacity
          clone.userData.isLightAlbedo = Boolean(options?.isLightModel)
          clone.roughness = Math.min(Math.max(clone.roughness, 0.28), 0.72)
          clone.metalness = Math.max(clone.metalness, 0.25)
          return clone
        }
        const clone = m.clone()
        clone.transparent = true
        clone.userData.baseOpacity = clone.opacity
        return clone
      })
      child.material = Array.isArray(child.material)
        ? clonedMats
        : clonedMats[0]

      // Subtle architectural CAD edge overlay (shown prominently in wireframe mode,
      // and subtly on bright white airframes in light mode so silhouettes stay crisp).
      const edgesGeom = new THREE.EdgesGeometry(child.geometry, 26)
      const edgesMat = new THREE.LineBasicMaterial({
        color: '#d97757',
        transparent: true,
        opacity: 0,
        depthWrite: false,
      })
      edgesMat.userData.isLightModel = Boolean(options?.isLightModel)
      const edges = new THREE.LineSegments(edgesGeom, edgesMat)
      child.add(edges)
      edgeList.push({ line: edges, material: edgesMat })
    }
  })

  wrapper.add(root)
  return wrapper
}

/**
 * Clones a normalized model with independent material instances and edge overlays
 * so overlapping chapters can fade opacities independently without fighting.
 */
function cloneModelWithOwnMaterials(
  source: THREE.Group,
  edgeList: ManagedEdgeOverlay[],
  isLight: boolean,
): THREE.Group {
  const clone = source.clone(true)
  clone.traverse((child) => {
    if (child instanceof THREE.Mesh) {
      const mats = Array.isArray(child.material)
        ? child.material
        : [child.material]
      const nextMats = mats.map((m) => {
        const c = m.clone()
        c.transparent = true
        c.userData.baseOpacity = m.userData.baseOpacity ?? m.opacity
        c.userData.isLightAlbedo = m.userData.isLightAlbedo
        return c
      })
      child.material = Array.isArray(child.material) ? nextMats : nextMats[0]
    } else if (child instanceof THREE.LineSegments) {
      const srcMat = child.material as THREE.LineBasicMaterial
      const matClone = srcMat.clone()
      matClone.userData.isLightModel = srcMat.userData.isLightModel
      matClone.color.set(isLight ? '#3a2d24' : '#d97757')
      child.material = matClone
      edgeList.push({ line: child, material: matClone })
    }
  })
  return clone
}

/**
 * Sleek procedural X-frame quadcopter fallback rendered immediately on frame 0
 * until holybro_x500_v2.glb finishes streaming in (or if loading fails).
 */
function createFallbackQuad(edgeList: ManagedEdgeOverlay[]): THREE.Group {
  const group = new THREE.Group()
  const bodyMat = new THREE.MeshStandardMaterial({
    color: '#252b36',
    roughness: 0.42,
    metalness: 0.48,
    transparent: true,
  })
  bodyMat.userData.baseOpacity = 1

  const accentMat = new THREE.MeshStandardMaterial({
    color: '#d97757',
    roughness: 0.36,
    metalness: 0.35,
    transparent: true,
  })
  accentMat.userData.baseOpacity = 1

  const core = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.16, 0.88), bodyMat)
  core.position.y = 0.04
  group.add(core)

  const canopy = new THREE.Mesh(
    new THREE.BoxGeometry(0.42, 0.09, 0.56),
    accentMat,
  )
  canopy.position.set(0, 0.16, 0.06)
  group.add(canopy)

  const armGeom = new THREE.BoxGeometry(2.3, 0.065, 0.09)
  const armA = new THREE.Mesh(armGeom, bodyMat)
  armA.rotation.y = Math.PI / 4
  armA.position.y = 0.08
  group.add(armA)

  const armB = new THREE.Mesh(armGeom, bodyMat)
  armB.rotation.y = -Math.PI / 4
  armB.position.y = 0.08
  group.add(armB)

  const legGeom = new THREE.BoxGeometry(0.05, 0.52, 0.05)
  const skidGeom = new THREE.BoxGeometry(0.06, 0.05, 1.05)
  for (const sx of [-1, 1]) {
    const legF = new THREE.Mesh(legGeom, bodyMat)
    legF.position.set(sx * 0.44, -0.24, 0.28)
    group.add(legF)
    const legB = new THREE.Mesh(legGeom, bodyMat)
    legB.position.set(sx * 0.44, -0.24, -0.28)
    group.add(legB)
    const skid = new THREE.Mesh(skidGeom, bodyMat)
    skid.position.set(sx * 0.44, -0.5, 0)
    group.add(skid)
  }

  const motorGeom = new THREE.CylinderGeometry(0.11, 0.12, 0.14, 18)
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const m = new THREE.Mesh(motorGeom, accentMat)
      m.position.set(sx * 0.82, 0.16, sz * 0.82)
      group.add(m)
    }
  }

  group.traverse((child) => {
    if (child instanceof THREE.Mesh && child.geometry) {
      const edgesGeom = new THREE.EdgesGeometry(child.geometry, 25)
      const edgesMat = new THREE.LineBasicMaterial({
        color: '#d97757',
        transparent: true,
        opacity: 0,
        depthWrite: false,
      })
      const edges = new THREE.LineSegments(edgesGeom, edgesMat)
      child.add(edges)
      edgeList.push({ line: edges, material: edgesMat })
    }
  })

  return group
}

function setGroupOpacity(
  group: THREE.Object3D,
  weight: number,
  wireframe: boolean,
  isLight: boolean,
  edgeOverlaySet: Set<THREE.LineSegments>,
): void {
  group.traverse((child) => {
    if (child instanceof THREE.Mesh) {
      const mats = Array.isArray(child.material)
        ? child.material
        : [child.material]
      for (const mat of mats) {
        if (mat instanceof THREE.ShaderMaterial) {
          if (mat.uniforms.uOpacity) {
            mat.uniforms.uOpacity.value = weight
          }
          if (mat.uniforms.uLightMode) {
            mat.uniforms.uLightMode.value = isLight ? 1 : 0
          }
          if (mat.uniforms.uWireframe) {
            mat.uniforms.uWireframe.value = wireframe ? 1 : 0
          }
        } else {
          const base =
            typeof mat.userData.baseOpacity === 'number'
              ? mat.userData.baseOpacity
              : 1
          mat.opacity = base * weight
        }
      }
    } else if (child instanceof THREE.Line || child instanceof THREE.Points) {
      const mat = child.material
      if (mat instanceof THREE.Material && !Array.isArray(mat)) {
        if (edgeOverlaySet.has(child as THREE.LineSegments)) {
          const isLightModel = Boolean(mat.userData.isLightModel)
          const edgeBase = wireframe
            ? 0.78
            : isLight && isLightModel
              ? 0.28
              : isLight
                ? 0.08
                : 0.05
          mat.opacity = edgeBase * weight
        } else if (mat instanceof THREE.ShaderMaterial) {
          if (mat.uniforms.uOpacity) mat.uniforms.uOpacity.value = weight
          if (mat.uniforms.uLightMode)
            mat.uniforms.uLightMode.value = isLight ? 1 : 0
        } else {
          const base =
            typeof mat.userData.baseOpacity === 'number'
              ? mat.userData.baseOpacity
              : 1
          mat.opacity = base * weight
        }
      }
    }
  })
}

function buildStarfield(count: number, radius: number): THREE.Points {
  const positions = new Float32Array(count * 3)
  const seeds = new Float32Array(count)
  let s = 1337
  const rand = () => {
    s = (s * 16807) % 2147483647
    return (s - 1) / 2147483646
  }

  for (let i = 0; i < count; i++) {
    const u = rand()
    const v = rand()
    const theta = 2 * Math.PI * u
    const phi = Math.acos(2 * v - 1)
    const r = radius * (0.85 + rand() * 0.45)
    positions[i * 3] = r * Math.sin(phi) * Math.cos(theta)
    positions[i * 3 + 1] = r * Math.cos(phi)
    positions[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta)
    seeds[i] = rand()
  }

  const geom = new THREE.BufferGeometry()
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3))
  geom.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1))

  const mat = new THREE.PointsMaterial({
    color: '#d8e4f2',
    size: 0.085,
    transparent: true,
    opacity: 0.65,
    depthWrite: false,
    sizeAttenuation: true,
  })
  mat.userData.baseOpacity = 0.65
  return new THREE.Points(geom, mat)
}

function buildMontereyTerrain(): {
  mesh: THREE.Mesh
  material: THREE.ShaderMaterial
  skirts: THREE.Mesh
  waterBoxLines: THREE.LineSegments
  waterSurface: THREE.Mesh
  depthTicks: THREE.LineSegments
  currentGroup: THREE.Group
  currentMaterials: THREE.ShaderMaterial[]
} {
  const width = 11.2
  const depth = 8.0
  const segX = 144
  const segZ = 104

  const geom = new THREE.PlaneGeometry(width, depth, segX, segZ)
  geom.rotateX(-Math.PI / 2)
  const pos = geom.attributes.position as THREE.BufferAttribute
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i)
    const z = pos.getZ(i)
    pos.setY(i, sampleMontereyElevation(x, z))
  }
  geom.computeVertexNormals()

  const material = createBathymetryMaterial()
  const mesh = new THREE.Mesh(geom, material)

  // Architectural cutaway vertical skirts from perimeter down to base floor
  const baseY = -2.25
  const skirtVerts: number[] = []
  const pushQuad = (
    x0: number,
    y0: number,
    z0: number,
    x1: number,
    y1: number,
    z1: number,
  ) => {
    skirtVerts.push(
      x0,
      y0,
      z0,
      x1,
      y1,
      z1,
      x1,
      baseY,
      z1,
      x0,
      y0,
      z0,
      x1,
      baseY,
      z1,
      x0,
      baseY,
      z0,
    )
  }

  const samples = 72
  const hx = width / 2
  const hz = depth / 2
  for (let i = 0; i < samples; i++) {
    const t0 = i / samples
    const t1 = (i + 1) / samples
    const x0 = lerp(-hx, hx, t0)
    const x1 = lerp(-hx, hx, t1)
    const z0 = lerp(-hz, hz, t0)
    const z1 = lerp(-hz, hz, t1)

    // Front (+z) & back (-z)
    pushQuad(
      x0,
      sampleMontereyElevation(x0, hz),
      hz,
      x1,
      sampleMontereyElevation(x1, hz),
      hz,
    )
    pushQuad(
      x1,
      sampleMontereyElevation(x1, -hz),
      -hz,
      x0,
      sampleMontereyElevation(x0, -hz),
      -hz,
    )
    // Right (+x) & left (-x)
    pushQuad(
      hx,
      sampleMontereyElevation(hx, z1),
      z1,
      hx,
      sampleMontereyElevation(hx, z0),
      z0,
    )
    pushQuad(
      -hx,
      sampleMontereyElevation(-hx, z0),
      z0,
      -hx,
      sampleMontereyElevation(-hx, z1),
      z1,
    )
  }

  const skirtGeom = new THREE.BufferGeometry()
  skirtGeom.setAttribute(
    'position',
    new THREE.Float32BufferAttribute(skirtVerts, 3),
  )
  skirtGeom.computeVertexNormals()
  const skirtMat = new THREE.MeshStandardMaterial({
    color: '#0e1722',
    roughness: 0.85,
    metalness: 0.08,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.92,
  })
  skirtMat.userData.baseOpacity = 0.92
  const skirts = new THREE.Mesh(skirtGeom, skirtMat)

  // Transparent sea-level water bounding box
  const seaY = 0.72
  const boxVerts = [
    // top rectangle
    -hx,
    seaY,
    -hz,
    hx,
    seaY,
    -hz,
    hx,
    seaY,
    -hz,
    hx,
    seaY,
    hz,
    hx,
    seaY,
    hz,
    -hx,
    seaY,
    hz,
    -hx,
    seaY,
    hz,
    -hx,
    seaY,
    -hz,
    // bottom base rectangle
    -hx,
    baseY,
    -hz,
    hx,
    baseY,
    -hz,
    hx,
    baseY,
    -hz,
    hx,
    baseY,
    hz,
    hx,
    baseY,
    hz,
    -hx,
    baseY,
    hz,
    -hx,
    baseY,
    hz,
    -hx,
    baseY,
    -hz,
    // vertical pillars
    -hx,
    seaY,
    -hz,
    -hx,
    baseY,
    -hz,
    hx,
    seaY,
    -hz,
    hx,
    baseY,
    -hz,
    hx,
    seaY,
    hz,
    hx,
    baseY,
    hz,
    -hx,
    seaY,
    hz,
    -hx,
    baseY,
    hz,
  ]
  const boxGeom = new THREE.BufferGeometry()
  boxGeom.setAttribute(
    'position',
    new THREE.Float32BufferAttribute(boxVerts, 3),
  )
  const boxMat = new THREE.LineBasicMaterial({
    color: '#6ec1db',
    transparent: true,
    opacity: 0.34,
    depthWrite: false,
  })
  boxMat.userData.baseOpacity = 0.34
  const waterBoxLines = new THREE.LineSegments(boxGeom, boxMat)

  const waterSurfaceGeom = new THREE.PlaneGeometry(width, depth)
  waterSurfaceGeom.rotateX(-Math.PI / 2)
  const waterSurfaceMat = new THREE.MeshBasicMaterial({
    color: '#1e6e8c',
    transparent: true,
    opacity: 0.08,
    depthWrite: false,
    side: THREE.DoubleSide,
  })
  waterSurfaceMat.userData.baseOpacity = 0.08
  const waterSurface = new THREE.Mesh(waterSurfaceGeom, waterSurfaceMat)
  waterSurface.position.y = seaY

  // Depth marker ticks along front-right vertical edge
  const tickVerts: number[] = []
  for (let i = 0; i <= 5; i++) {
    const ty = lerp(baseY + 0.15, seaY, i / 5)
    tickVerts.push(hx, ty, hz, hx + 0.24, ty, hz)
    tickVerts.push(hx, ty, -hz, hx + 0.24, ty, -hz)
  }
  const tickGeom = new THREE.BufferGeometry()
  tickGeom.setAttribute(
    'position',
    new THREE.Float32BufferAttribute(tickVerts, 3),
  )
  const tickMat = new THREE.LineBasicMaterial({
    color: '#d97757',
    transparent: true,
    opacity: 0.45,
    depthWrite: false,
  })
  tickMat.userData.baseOpacity = 0.45
  const depthTicks = new THREE.LineSegments(tickGeom, tickMat)

  // Ocean current streamlines curving along the canyon thalweg
  const currentGroup = new THREE.Group()
  const currentMaterials: THREE.ShaderMaterial[] = []
  const offsets = [-1.6, -0.95, -0.35, 0.15, 0.68, 1.25]
  offsets.forEach((zBias, idx) => {
    const pts: THREE.Vector3[] = []
    for (let s = 0; s <= 40; s++) {
      const u = s / 40
      const x = lerp(4.9, -4.9, u)
      const nx = x / 5.4
      const zCurve =
        3.9 * (0.26 * Math.sin(nx * 2.15 + 0.45) - 0.18 * Math.cos(nx * 1.4 - 0.5))
      const z = zCurve + zBias * (0.58 + 0.42 * u)
      const y = sampleMontereyElevation(x, z) + 0.34 + (idx % 3) * 0.16
      pts.push(new THREE.Vector3(x, Math.min(y, seaY - 0.08), z))
    }
    const curve = new THREE.CatmullRomCurve3(pts)
    const tubeGeom = new THREE.TubeGeometry(curve, 64, 0.022, 6, false)
    const mat = createArcFlowMaterial(idx % 2 === 0 ? '#5ec4de' : '#d97757', {
      baseAlpha: 0.22,
      pulseWidth: 0.12,
      speed: 0.18 + idx * 0.025,
      phase: idx * 0.17,
    })
    currentMaterials.push(mat)
    currentGroup.add(new THREE.Mesh(tubeGeom, mat))
  })

  return {
    mesh,
    material,
    skirts,
    waterBoxLines,
    waterSurface,
    depthTicks,
    currentGroup,
    currentMaterials,
  }
}

export function DroneLabBackdrop3D({
  theme,
  controls,
  onScrollChapterChange,
}: DroneLabBackdrop3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const themeRef = useRef<ThemeName>(theme)
  const controlsRef = useRef<SceneControlsState>(controls)
  const onChangeRef = useRef(onScrollChapterChange)
  const wakeRenderRef = useRef<(() => void) | null>(null)

  themeRef.current = theme
  controlsRef.current = controls
  onChangeRef.current = onScrollChapterChange

  useEffect(() => {
    wakeRenderRef.current?.()
  }, [theme, controls.chapter, controls.wireframe, controls.rays, controls.rotorSpeed])

  useEffect(() => {
    const canvas = canvasRef.current
    const container = containerRef.current
    if (!canvas || !container) return

    let renderer: THREE.WebGLRenderer
    try {
      renderer = new THREE.WebGLRenderer({
        canvas,
        antialias: true,
        alpha: false,
        powerPreference: 'high-performance',
        preserveDrawingBuffer: true,
      })
    } catch {
      return
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setSize(window.innerWidth, window.innerHeight, false)
    renderer.outputColorSpace = THREE.SRGBColorSpace
    // NoToneMapping ensures #000000 stays exact rgb(0,0,0) and #f3eee3 stays exact rgb(243,238,227)
    renderer.toneMapping = THREE.NoToneMapping

    const scene = new THREE.Scene()
    const darkBgColor = new THREE.Color(DARK_BG)
    const lightBgColor = new THREE.Color(LIGHT_BG)
    const darkAccentColor = new THREE.Color(DARK_ACCENT)
    const lightAccentColor = new THREE.Color(LIGHT_ACCENT)
    scene.background =
      themeRef.current === 'light' ? lightBgColor.clone() : darkBgColor.clone()

    const camera = new THREE.PerspectiveCamera(
      40,
      Math.max(window.innerWidth, 1) / Math.max(window.innerHeight, 1),
      0.1,
      140,
    )

    // Lighting rig tuned for carbon airframes against both pure black and warm beige paper
    const hemiLight = new THREE.HemisphereLight('#d8e6f8', '#332920', 0.95)
    scene.add(hemiLight)

    const keyLight = new THREE.DirectionalLight('#fff8ed', 2.0)
    keyLight.position.set(5.5, 8.0, 6.5)
    scene.add(keyLight)

    const rimLight = new THREE.DirectionalLight('#6cb4ff', 1.45)
    rimLight.position.set(-6.0, 3.8, -5.0)
    scene.add(rimLight)

    const accentPoint = new THREE.PointLight('#d97757', 4.8, 16, 1.5)
    accentPoint.position.set(1.5, -1.1, 2.2)
    scene.add(accentPoint)

    // Tracking arrays for clean disposal
    const managedEdges: ManagedEdgeOverlay[] = []
    const edgeOverlaySet = new Set<THREE.LineSegments>()
    const shaderMaterials: THREE.ShaderMaterial[] = []
    const rotorDiscMaterials: THREE.ShaderMaterial[] = []
    const flowMaterials: THREE.ShaderMaterial[] = []
    const rayMaterials: THREE.ShaderMaterial[] = []
    const texturesToDispose: THREE.Texture[] = []
    let disposed = false

    // =========================================================================
    // Chapter 1: Hero Airframe (holybro_x500_v2.glb + thrust discs + arch grid)
    // =========================================================================
    const airframeGroup = new THREE.Group()
    airframeGroup.position.set(1.55, 0.25, 0)
    scene.add(airframeGroup)

    const heroTiltGroup = new THREE.Group()
    airframeGroup.add(heroTiltGroup)

    const heroCraftHolder = new THREE.Group()
    heroTiltGroup.add(heroCraftHolder)

    const fallbackQuad = createFallbackQuad(managedEdges)
    heroCraftHolder.add(fallbackQuad)

    const rotorDiscGroup = new THREE.Group()
    heroTiltGroup.add(rotorDiscGroup)

    // Matches actual holybro_x500_v2.glb propeller plane (y ≈ 0.31 scaled to 2.65 maxDim)
    const rotorOffsets: ReadonlyArray<[number, number, number]> = [
      [0.84, 0.33, 0.84],
      [-0.84, 0.33, 0.84],
      [0.84, 0.33, -0.84],
      [-0.84, 0.33, -0.84],
    ]
    const rotorGeom = new THREE.CircleGeometry(0.56, 48)
    rotorGeom.rotateX(-Math.PI / 2)
    rotorOffsets.forEach(([x, y, z], i) => {
      const mat = createRotorDiscMaterial(i % 2 === 0 ? '#d97757' : '#6cb4ee')
      rotorDiscMaterials.push(mat)
      shaderMaterials.push(mat)
      const disc = new THREE.Mesh(rotorGeom, mat)
      disc.position.set(x, y, z)
      rotorDiscGroup.add(disc)
    })

    // Subtle downwash / telemetry ring beneath airframe
    const altRingGeom = new THREE.TorusGeometry(1.72, 0.012, 8, 96)
    altRingGeom.rotateX(Math.PI / 2)
    const altRingMat = new THREE.MeshBasicMaterial({
      color: '#d97757',
      transparent: true,
      opacity: 0.36,
      depthWrite: false,
    })
    altRingMat.userData.baseOpacity = 0.36
    const altRing = new THREE.Mesh(altRingGeom, altRingMat)
    altRing.position.set(0, -1.08, 0)
    airframeGroup.add(altRing)

    const altRingOuterGeom = new THREE.TorusGeometry(2.38, 0.008, 8, 128)
    altRingOuterGeom.rotateX(Math.PI / 2)
    const altRingOuterMat = new THREE.MeshBasicMaterial({
      color: '#88a0b8',
      transparent: true,
      opacity: 0.22,
      depthWrite: false,
    })
    altRingOuterMat.userData.baseOpacity = 0.22
    const altRingOuter = new THREE.Mesh(altRingOuterGeom, altRingOuterMat)
    altRingOuter.position.set(0, -1.1, 0)
    airframeGroup.add(altRingOuter)

    const archGridMat = createArchGridMaterial()
    shaderMaterials.push(archGridMat)
    const archGrid = new THREE.Mesh(new THREE.PlaneGeometry(24, 24), archGridMat)
    archGrid.rotation.x = -Math.PI / 2
    archGrid.position.set(0, -1.35, 0)
    scene.add(archGrid)

    // Hero radial LiDAR rays (toggled by controls.rays)
    const heroRaysGroup = new THREE.Group()
    heroTiltGroup.add(heroRaysGroup)
    for (let i = 0; i < 10; i++) {
      const a = (i / 10) * Math.PI * 2
      const start = new THREE.Vector3(0, -0.18, 0)
      const end = new THREE.Vector3(
        Math.cos(a) * 3.1,
        -1.28,
        Math.sin(a) * 3.1,
      )
      const rayCurve = new THREE.LineCurve3(start, end)
      const rayGeom = new THREE.TubeGeometry(rayCurve, 4, 0.009, 4, false)
      const rayMat = createRayMaterial(i % 2 === 0 ? '#5ec4de' : '#d97757')
      rayMaterials.push(rayMat)
      shaderMaterials.push(rayMat)
      heroRaysGroup.add(new THREE.Mesh(rayGeom, rayMat))
    }

    // =========================================================================
    // Chapter 2: Multi-domain Fleet formation + LiDAR rays + swept arcs
    // =========================================================================
    const fleetGroup = new THREE.Group()
    fleetGroup.position.set(0.65, 0.12, -0.35)
    scene.add(fleetGroup)

    const fleetHolders: Array<{
      id: string
      group: THREE.Group
      angle: number
      radius: number
      yOffset: number
      orbitSpeed: number
    }> = [
      { id: 'evtol', group: new THREE.Group(), angle: 0.4, radius: 3.15, yOffset: 0.95, orbitSpeed: 0.22 },
      { id: 'mavic', group: new THREE.Group(), angle: 2.05, radius: 2.6, yOffset: 0.25, orbitSpeed: 0.28 },
      { id: 'bluerov', group: new THREE.Group(), angle: 3.65, radius: 2.85, yOffset: -0.95, orbitSpeed: 0.18 },
      { id: 'robofly', group: new THREE.Group(), angle: 5.05, radius: 2.25, yOffset: 1.25, orbitSpeed: 0.34 },
    ]
    fleetHolders.forEach((slot) => fleetGroup.add(slot.group))

    const fleetArcsGroup = new THREE.Group()
    fleetGroup.add(fleetArcsGroup)
    fleetHolders.forEach((slot, idx) => {
      const arcPts: THREE.Vector3[] = []
      for (let i = 0; i <= 48; i++) {
        const t = i / 48
        const a = slot.angle + t * Math.PI * 1.45
        arcPts.push(
          new THREE.Vector3(
            Math.cos(a) * slot.radius,
            slot.yOffset + Math.sin(a * 2) * 0.24,
            Math.sin(a) * slot.radius * 0.78,
          ),
        )
      }
      const tubeGeom = new THREE.TubeGeometry(
        new THREE.CatmullRomCurve3(arcPts),
        64,
        0.015,
        6,
        false,
      )
      const flowMat = createArcFlowMaterial(
        idx % 2 === 0 ? '#d97757' : '#58b4e3',
        { baseAlpha: 0.18, pulseWidth: 0.14, speed: 0.2 + idx * 0.04, phase: idx * 0.25 },
      )
      flowMaterials.push(flowMat)
      shaderMaterials.push(flowMat)
      fleetArcsGroup.add(new THREE.Mesh(tubeGeom, flowMat))
    })

    const fleetRaysGroup = new THREE.Group()
    fleetGroup.add(fleetRaysGroup)
    for (let i = 0; i < 16; i++) {
      const a = (i / 16) * Math.PI * 2
      const elev = Math.sin(i * 1.7) * 0.9
      const end = new THREE.Vector3(
        Math.cos(a) * 3.8,
        elev,
        Math.sin(a) * 3.2,
      )
      const rGeom = new THREE.TubeGeometry(
        new THREE.LineCurve3(new THREE.Vector3(0, 0, 0), end),
        4,
        0.008,
        4,
        false,
      )
      const rMat = createRayMaterial(i % 3 === 0 ? '#d97757' : '#65c0e8')
      rayMaterials.push(rMat)
      shaderMaterials.push(rMat)
      fleetRaysGroup.add(new THREE.Mesh(rGeom, rMat))
    }

    // Center formation primary craft anchor + subtle wireframe gimbal ring
    const fleetCenterHolder = new THREE.Group()
    fleetGroup.add(fleetCenterHolder)

    const fleetRingGeom = new THREE.TorusGeometry(2.9, 0.01, 6, 112)
    fleetRingGeom.rotateX(Math.PI / 2)
    const fleetRingMat = new THREE.MeshBasicMaterial({
      color: '#7da1b8',
      transparent: true,
      opacity: 0.24,
      depthWrite: false,
    })
    fleetRingMat.userData.baseOpacity = 0.24
    fleetGroup.add(new THREE.Mesh(fleetRingGeom, fleetRingMat))

    // =========================================================================
    // Chapter 3: 3D Earth Globe (blue-marble + topology + Fresnel + arcs + stars)
    // =========================================================================
    const globeGroup = new THREE.Group()
    globeGroup.position.set(1.25, -0.05, 0)
    scene.add(globeGroup)

    const globeSpinGroup = new THREE.Group()
    // Orient Monterey/Pacific facing camera right out of the gate
    globeSpinGroup.rotation.y = 0.56
    globeSpinGroup.rotation.x = 0.14
    globeGroup.add(globeSpinGroup)

    const globeRadius = 2.48
    const textureLoader = new THREE.TextureLoader()
    const earthColorTex = textureLoader.load(
      assetUrl('textures/earth-blue-marble.jpg'),
      () => wakeRenderRef.current?.(),
    )
    earthColorTex.colorSpace = THREE.SRGBColorSpace
    earthColorTex.anisotropy = Math.min(renderer.capabilities.getMaxAnisotropy(), 8)
    texturesToDispose.push(earthColorTex)

    const earthBumpTex = textureLoader.load(
      assetUrl('textures/earth-topology.png'),
      () => wakeRenderRef.current?.(),
    )
    texturesToDispose.push(earthBumpTex)

    const earthMat = createEarthMaterial(earthColorTex, earthBumpTex)
    shaderMaterials.push(earthMat)
    const earthMesh = new THREE.Mesh(
      new THREE.SphereGeometry(globeRadius, 64, 48),
      earthMat,
    )
    globeSpinGroup.add(earthMesh)

    const atmoMat = createAtmosphereMaterial()
    shaderMaterials.push(atmoMat)
    const atmoMesh = new THREE.Mesh(
      new THREE.SphereGeometry(globeRadius * 1.13, 48, 36),
      atmoMat,
    )
    globeGroup.add(atmoMesh)

    // Equirectangular night-sky dome (soft in dark mode, hidden/subtle in light mode)
    const nightSkyTex = textureLoader.load(
      assetUrl('textures/night-sky.png'),
      () => wakeRenderRef.current?.(),
    )
    nightSkyTex.colorSpace = THREE.SRGBColorSpace
    texturesToDispose.push(nightSkyTex)
    const nightSkyMat = new THREE.MeshBasicMaterial({
      map: nightSkyTex,
      side: THREE.BackSide,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    })
    nightSkyMat.userData.baseOpacity = 0.42
    const nightSkySphere = new THREE.Mesh(
      new THREE.SphereGeometry(34, 32, 24),
      nightSkyMat,
    )
    nightSkySphere.renderOrder = -10
    globeGroup.add(nightSkySphere)

    const starPoints = buildStarfield(420, 14)
    globeGroup.add(starPoints)

    // Great-circle mission arcs + site beacon markers
    const siteGeom = new THREE.SphereGeometry(0.055, 16, 12)
    const siteMat = new THREE.MeshBasicMaterial({
      color: '#d97757',
      transparent: true,
      opacity: 0.95,
    })
    siteMat.userData.baseOpacity = 0.95

    Object.values(GLOBE_SITES).forEach((site) => {
      const [sx, sy, sz] = latLonToTuple(site.lat, site.lon, globeRadius + 0.025)
      const marker = new THREE.Mesh(siteGeom, siteMat)
      marker.position.set(sx, sy, sz)
      globeSpinGroup.add(marker)

      const haloGeom = new THREE.RingGeometry(0.075, 0.115, 24)
      const haloMat = new THREE.MeshBasicMaterial({
        color: '#f2b093',
        transparent: true,
        opacity: 0.55,
        side: THREE.DoubleSide,
        depthWrite: false,
      })
      haloMat.userData.baseOpacity = 0.55
      const halo = new THREE.Mesh(haloGeom, haloMat)
      halo.position.set(sx, sy, sz)
      halo.lookAt(sx * 2, sy * 2, sz * 2)
      globeSpinGroup.add(halo)
    })

    const globeArcsGroup = new THREE.Group()
    globeSpinGroup.add(globeArcsGroup)
    GLOBE_MISSION_ARCS.forEach(([fromKey, toKey, lift], idx) => {
      const aSite = GLOBE_SITES[fromKey]
      const bSite = GLOBE_SITES[toKey]
      const a = new THREE.Vector3(
        ...latLonToTuple(aSite.lat, aSite.lon, globeRadius + 0.015),
      ).normalize()
      const b = new THREE.Vector3(
        ...latLonToTuple(bSite.lat, bSite.lon, globeRadius + 0.015),
      ).normalize()

      const pts: THREE.Vector3[] = []
      const segments = 56
      for (let i = 0; i <= segments; i++) {
        const t = i / segments
        const v = new THREE.Vector3().copy(a).lerp(b, t).normalize()
        const h = Math.sin(t * Math.PI) * lift
        v.multiplyScalar(globeRadius + 0.025 + h)
        pts.push(v)
      }
      const arcGeom = new THREE.TubeGeometry(
        new THREE.CatmullRomCurve3(pts),
        64,
        0.02,
        6,
        false,
      )
      const arcMat = createArcFlowMaterial(
        idx % 2 === 0 ? '#d97757' : '#65c4e8',
        { baseAlpha: 0.28, pulseWidth: 0.14, speed: 0.2 + idx * 0.04, phase: idx * 0.22 },
      )
      flowMaterials.push(arcMat)
      shaderMaterials.push(arcMat)
      globeArcsGroup.add(new THREE.Mesh(arcGeom, arcMat))
    })

    // =========================================================================
    // Chapter 4: Monterey Submarine Canyon Bathymetry Cutaway
    // =========================================================================
    const seafloorGroup = new THREE.Group()
    seafloorGroup.position.set(-0.35, -0.35, 0)
    seafloorGroup.rotation.y = -0.25
    scene.add(seafloorGroup)

    const bathymetry = buildMontereyTerrain()
    shaderMaterials.push(bathymetry.material)
    bathymetry.currentMaterials.forEach((m) => {
      flowMaterials.push(m)
      shaderMaterials.push(m)
    })
    seafloorGroup.add(
      bathymetry.mesh,
      bathymetry.skirts,
      bathymetry.waterBoxLines,
      bathymetry.waterSurface,
      bathymetry.depthTicks,
      bathymetry.currentGroup,
    )

    const canyonRovHolder = new THREE.Group()
    canyonRovHolder.position.set(0.2, 0.05, 0.2)
    seafloorGroup.add(canyonRovHolder)

    // =========================================================================
    // Chapter 5: Converged RL Policy Waypoint Ring & Spline Orbit
    // =========================================================================
    const orbitGroup = new THREE.Group()
    orbitGroup.position.set(1.15, 0.82, -0.45)
    scene.add(orbitGroup)

    const orbitPts: THREE.Vector3[] = []
    for (let i = 0; i < 64; i++) {
      const a = (i / 64) * Math.PI * 2
      orbitPts.push(
        new THREE.Vector3(
          Math.cos(a) * 2.85,
          Math.sin(a * 2) * 0.44,
          Math.sin(a) * 2.05,
        ),
      )
    }
    const orbitCurve = new THREE.CatmullRomCurve3(orbitPts, true)

    const orbitRibbonGeom = new THREE.TubeGeometry(orbitCurve, 128, 0.026, 8, true)
    const orbitRibbonMat = createArcFlowMaterial('#d97757', {
      baseAlpha: 0.34,
      pulseWidth: 0.16,
      speed: 0.22,
      phase: 0,
      closed: true,
    })
    flowMaterials.push(orbitRibbonMat)
    shaderMaterials.push(orbitRibbonMat)
    orbitGroup.add(new THREE.Mesh(orbitRibbonGeom, orbitRibbonMat))

    // Subtle secondary dashed/reference ring
    const refRingGeom = new THREE.TorusGeometry(2.85, 0.008, 6, 128)
    refRingGeom.rotateX(Math.PI / 2)
    const refRingMat = new THREE.MeshBasicMaterial({
      color: '#7da1b8',
      transparent: true,
      opacity: 0.24,
      depthWrite: false,
    })
    refRingMat.userData.baseOpacity = 0.24
    orbitGroup.add(new THREE.Mesh(refRingGeom, refRingMat))

    // Waypoint diamond beacons along the spline (subtle scale so footer stays serene)
    const wpGeom = new THREE.OctahedronGeometry(0.068, 0)
    const wpMat = new THREE.MeshBasicMaterial({
      color: '#d97757',
      transparent: true,
      opacity: 0.48,
      depthWrite: false,
    })
    wpMat.userData.baseOpacity = 0.48
    for (let i = 0; i < 8; i++) {
      const wpPos = orbitCurve.getPointAt(i / 8)
      const wp = new THREE.Mesh(wpGeom, wpMat)
      wp.position.copy(wpPos)
      orbitGroup.add(wp)
    }

    const orbitCraftHolder = new THREE.Group()
    orbitGroup.add(orbitCraftHolder)

    // Small fallback while GLB loads
    const orbitFallback = createFallbackQuad(managedEdges)
    orbitFallback.scale.setScalar(0.55)
    orbitCraftHolder.add(orbitFallback)

    // Populate edge overlay set helper
    const syncEdgeSet = () => {
      edgeOverlaySet.clear()
      for (const e of managedEdges) edgeOverlaySet.add(e.line)
    }
    syncEdgeSet()

    // =========================================================================
    // Load real GLB models asynchronously
    // =========================================================================
    const gltfLoader = new GLTFLoader()
    const loadGlb = (
      filename: string,
      targetMaxDim: number,
      onLoad: (normalized: THREE.Group) => void,
      options?: { isLightModel?: boolean },
    ) => {
      gltfLoader.load(
        assetUrl(`models/drones/${filename}`),
        (gltf) => {
          if (disposed) return
          const normalized = normalizeModel(
            gltf.scene,
            targetMaxDim,
            managedEdges,
            options,
          )
          syncEdgeSet()
          onLoad(normalized)
          wakeRenderRef.current?.()
        },
        undefined,
        () => {
          // Keep procedural fallback cleanly if asset fails to fetch
        },
      )
    }

    loadGlb('holybro_x500_v2.glb', 2.65, (model) => {
      const isLightNow = themeRef.current === 'light'
      heroCraftHolder.remove(fallbackQuad)
      heroCraftHolder.add(model)
      for (const e of managedEdges) {
        e.material.color.set(isLightNow ? '#3a2d24' : '#d97757')
      }
      const fleetAnchor = cloneModelWithOwnMaterials(
        model,
        managedEdges,
        isLightNow,
      )
      fleetAnchor.scale.setScalar(0.62)
      fleetCenterHolder.add(fleetAnchor)
      syncEdgeSet()
    })

    loadGlb(
      'amvlab_evtol.glb',
      1.95,
      (model) => {
        const isLightNow = themeRef.current === 'light'
        for (const e of managedEdges) {
          e.material.color.set(isLightNow ? '#3a2d24' : '#d97757')
        }
        const slot = fleetHolders.find((s) => s.id === 'evtol')
        slot?.group.add(model)
      },
      { isLightModel: true },
    )

    loadGlb('dji_mavic_2_pro.glb', 1.32, (model) => {
      const isLightNow = themeRef.current === 'light'
      const slot = fleetHolders.find((s) => s.id === 'mavic')
      slot?.group.add(model)
      const orbitClone = cloneModelWithOwnMaterials(
        model,
        managedEdges,
        isLightNow,
      )
      for (const e of managedEdges) {
        e.material.color.set(isLightNow ? '#3a2d24' : '#d97757')
      }
      syncEdgeSet()
      orbitClone.scale.setScalar(1.08)
      orbitCraftHolder.remove(orbitFallback)
      orbitCraftHolder.add(orbitClone)
    })

    loadGlb('px4_bluerov2_heavy.glb', 1.48, (model) => {
      const isLightNow = themeRef.current === 'light'
      const slot = fleetHolders.find((s) => s.id === 'bluerov')
      slot?.group.add(model)
      const rovClone = cloneModelWithOwnMaterials(
        model,
        managedEdges,
        isLightNow,
      )
      for (const e of managedEdges) {
        e.material.color.set(isLightNow ? '#3a2d24' : '#d97757')
      }
      syncEdgeSet()
      rovClone.scale.setScalar(0.85)
      canyonRovHolder.add(rovClone)
    })

    loadGlb('ctu_mrs_robofly.glb', 0.96, (model) => {
      const isLightNow = themeRef.current === 'light'
      for (const e of managedEdges) {
        e.material.color.set(isLightNow ? '#3a2d24' : '#d97757')
      }
      const slot = fleetHolders.find((s) => s.id === 'robofly')
      slot?.group.add(model)
    })

    // =========================================================================
    // Interaction, scroll tracking, theme sync, reduced-motion, RAF loop
    // =========================================================================
    const motionQuery = window.matchMedia('(prefers-reduced-motion: reduce)')
    let prefersReducedMotion = motionQuery.matches

    let currentProgress =
      controlsRef.current.chapter === 'auto'
        ? getScrollProgress()
        : CHAPTER_MIDPOINTS[controlsRef.current.chapter]
    let targetProgress = currentProgress

    let pointerX = 0
    let pointerY = 0
    let smoothPointerX = 0
    let smoothPointerY = 0

    let lastReportedChapter: ActiveSceneChapterId | null = null
    let lastReportedProgress = -1
    let lastThemeApplied: ThemeName | null = null

    let rafId: number | null = null
    let simTime = 0
    let lastNow = performance.now()
    let isHidden = document.hidden

    const applyThemePalette = (t: ThemeName) => {
      const isLight = t === 'light'
      scene.background = isLight ? lightBgColor : darkBgColor
      const accent = isLight ? lightAccentColor : darkAccentColor

      hemiLight.color.set(isLight ? '#fffaf0' : '#dce8fa')
      hemiLight.groundColor.set(isLight ? '#d8ccb8' : '#261e18')
      hemiLight.intensity = isLight ? 1.38 : 0.92

      keyLight.color.set(isLight ? '#fff5e4' : '#fff8ed')
      keyLight.intensity = isLight ? 2.15 : 2.05

      rimLight.color.set(isLight ? '#5a7085' : '#70b8ff')
      rimLight.intensity = isLight ? 0.95 : 1.65

      accentPoint.color.set(isLight ? '#b85532' : '#d97757')
      accentPoint.intensity = isLight ? 2.2 : 5.2

      altRingMat.color.copy(accent)
      siteMat.color.copy(accent)
      wpMat.color.copy(accent)
      wpMat.userData.baseOpacity = isLight ? 0.36 : 0.48
      ;(bathymetry.skirts.material as THREE.MeshStandardMaterial).color.set(
        isLight ? '#4b5c69' : '#0b141f',
      )
      ;(bathymetry.waterBoxLines.material as THREE.LineBasicMaterial).color.set(
        isLight ? '#2a586b' : '#6ec1db',
      )
      ;(bathymetry.waterSurface.material as THREE.MeshBasicMaterial).color.set(
        isLight ? '#386f85' : '#1e6e8c',
      )
      ;(bathymetry.depthTicks.material as THREE.LineBasicMaterial).color.copy(
        accent,
      )
      nightSkyMat.userData.baseOpacity = isLight ? 0 : 0.42
      ;(starPoints.material as THREE.PointsMaterial).color.set(
        isLight ? '#827868' : '#dce6f5',
      )
      ;(starPoints.material as THREE.PointsMaterial).userData.baseOpacity = isLight
        ? 0.22
        : 0.65

      for (const e of managedEdges) {
        e.material.color.set(isLight ? '#3a2d24' : '#d97757')
      }

      const blendMode = isLight ? THREE.NormalBlending : THREE.AdditiveBlending
      for (const mat of shaderMaterials) {
        if (mat.uniforms.uAccent) mat.uniforms.uAccent.value.copy(accent)
        if (mat.uniforms.uLightMode) mat.uniforms.uLightMode.value = isLight ? 1 : 0
      }
      for (const mat of [...rotorDiscMaterials, ...flowMaterials, ...rayMaterials]) {
        if (mat.blending !== blendMode) {
          mat.blending = blendMode
          mat.needsUpdate = true
        }
      }
      if (atmoMat.blending !== blendMode) {
        atmoMat.blending = blendMode
        atmoMat.needsUpdate = true
      }

      lastThemeApplied = t
    }

    const renderFrame = (now: number) => {
      const dt = Math.min(Math.max((now - lastNow) / 1000, 0), 0.05)
      lastNow = now

      const ctrl = controlsRef.current
      const isLight = themeRef.current === 'light'
      if (lastThemeApplied !== themeRef.current) {
        applyThemePalette(themeRef.current)
      }

      targetProgress =
        ctrl.chapter === 'auto'
          ? getScrollProgress()
          : CHAPTER_MIDPOINTS[ctrl.chapter]

      if (prefersReducedMotion) {
        currentProgress = targetProgress
        smoothPointerX = 0
        smoothPointerY = 0
      } else {
        const lerpAlpha = 1 - Math.exp(-dt * 5.2)
        currentProgress = lerp(currentProgress, targetProgress, lerpAlpha)
        smoothPointerX = lerp(smoothPointerX, pointerX, 1 - Math.exp(-dt * 4.2))
        smoothPointerY = lerp(smoothPointerY, pointerY, 1 - Math.exp(-dt * 4.2))
        simTime += dt
      }

      const activeChapter = getActiveChapter(currentProgress)
      if (
        activeChapter !== lastReportedChapter ||
        Math.abs(currentProgress - lastReportedProgress) >= 0.01
      ) {
        lastReportedChapter = activeChapter
        lastReportedProgress = currentProgress
        onChangeRef.current?.(activeChapter, currentProgress)
      }

      // Camera interpolation
      const aspect = Math.max(window.innerWidth, 1) / Math.max(window.innerHeight, 1)
      const pose = sampleCameraPose(currentProgress, aspect)
      camera.fov = pose.fov
      camera.updateProjectionMatrix()
      camera.position.set(
        pose.position[0] + smoothPointerX * 0.28,
        pose.position[1] - smoothPointerY * 0.22,
        pose.position[2],
      )
      camera.lookAt(pose.lookAt[0], pose.lookAt[1], pose.lookAt[2])

      const weights = computeChapterWeights(currentProgress)
      const motionSpeed = Math.max(ctrl.rotorSpeed, 0)
      const effectiveT = prefersReducedMotion ? 0 : simTime

      // Update global shader time / speed uniforms
      for (const mat of shaderMaterials) {
        if (mat.uniforms.uTime) {
          mat.uniforms.uTime.value = effectiveT * (mat === bathymetry.material ? 1 : Math.max(motionSpeed, 0.25))
        }
        if (mat.uniforms.uSpeed) {
          mat.uniforms.uSpeed.value = motionSpeed
        }
      }

      // 1) Airframe chapter motion (drifts lower/right as user scrolls into Demo)
      airframeGroup.visible = weights.airframe > 0.01
      archGrid.visible = weights.airframe > 0.01 || weights.fleet > 0.05
      if (airframeGroup.visible) {
        const demoDrift = smoothstep(0.06, 0.21, currentProgress)
        airframeGroup.position.set(
          lerp(1.55, 3.35, demoDrift),
          lerp(0.25, -1.05, demoDrift),
          lerp(0.0, -0.8, demoDrift),
        )
        const airframeOpacity = weights.airframe * (1 - 0.55 * demoDrift)
        heroTiltGroup.position.y = Math.sin(effectiveT * 1.15) * 0.1
        heroTiltGroup.rotation.y =
          -0.42 + effectiveT * 0.24 * Math.min(motionSpeed, 2.2) + smoothPointerX * 0.22
        heroTiltGroup.rotation.x = 0.08 + smoothPointerY * 0.12
        heroTiltGroup.rotation.z = Math.sin(effectiveT * 0.85) * 0.035
        altRing.rotation.z = effectiveT * 0.22
        altRingOuter.rotation.z = -effectiveT * 0.14
        rotorDiscGroup.visible = motionSpeed > 0.02 || prefersReducedMotion
        heroRaysGroup.visible = ctrl.rays
        setGroupOpacity(airframeGroup, airframeOpacity, ctrl.wireframe, isLight, edgeOverlaySet)
      }
      if (archGrid.visible) {
        const gridWeight = Math.max(weights.airframe, weights.fleet * 0.45)
        archGridMat.uniforms.uOpacity.value = gridWeight
        archGridMat.uniforms.uLightMode.value = isLight ? 1 : 0
      }

      // 2) Fleet formation motion
      fleetGroup.visible = weights.fleet > 0.01
      if (fleetGroup.visible) {
        fleetCenterHolder.rotation.y = effectiveT * 0.22
        fleetCenterHolder.position.y = Math.sin(effectiveT * 0.95) * 0.09
        fleetHolders.forEach((slot, idx) => {
          const a =
            slot.angle + effectiveT * slot.orbitSpeed * Math.max(motionSpeed * 0.65, 0.25)
          slot.group.position.set(
            Math.cos(a) * slot.radius,
            slot.yOffset + Math.sin(effectiveT * 1.1 + idx * 1.4) * 0.14,
            Math.sin(a) * slot.radius * 0.78,
          )
          slot.group.rotation.y = -a + Math.PI * 0.5
          slot.group.rotation.z = Math.sin(effectiveT * 0.9 + idx) * 0.06
        })
        fleetArcsGroup.visible = ctrl.rays
        fleetRaysGroup.visible = ctrl.rays
        setGroupOpacity(fleetGroup, weights.fleet, ctrl.wireframe, isLight, edgeOverlaySet)
      }

      // 3) Globe chapter motion
      globeGroup.visible = weights.globe > 0.01
      if (globeGroup.visible) {
        globeSpinGroup.rotation.y = 0.56 + effectiveT * 0.085
        starPoints.rotation.y = -effectiveT * 0.015
        globeArcsGroup.visible = ctrl.rays
        setGroupOpacity(globeGroup, weights.globe, ctrl.wireframe, isLight, edgeOverlaySet)
        nightSkySphere.visible = !isLight
      }

      // 4) Seafloor Monterey Canyon motion
      seafloorGroup.visible = weights.seafloor > 0.01
      if (seafloorGroup.visible) {
        seafloorGroup.rotation.y = -0.25 + Math.sin(effectiveT * 0.18) * 0.08 + smoothPointerX * 0.1
        bathymetry.currentGroup.visible = ctrl.rays
        const rovX = Math.sin(effectiveT * 0.35) * 1.8
        const rovZ = Math.cos(effectiveT * 0.28) * 0.55
        canyonRovHolder.position.set(
          rovX,
          sampleMontereyElevation(rovX, rovZ) + 0.85,
          rovZ,
        )
        canyonRovHolder.rotation.y = effectiveT * 0.25 + Math.PI * 0.5
        setGroupOpacity(seafloorGroup, weights.seafloor, ctrl.wireframe, isLight, edgeOverlaySet)
      }

      // 5) RL Orbit chapter motion
      orbitGroup.visible = weights.orbit > 0.01
      if (orbitGroup.visible) {
        const u = prefersReducedMotion
          ? 0.12
          : (effectiveT * 0.08 * Math.max(motionSpeed * 0.75, 0.35)) % 1
        const nextU = (u + 0.02) % 1
        const p = orbitCurve.getPointAt(u)
        const pNext = orbitCurve.getPointAt(nextU)
        orbitCraftHolder.position.copy(p)
        orbitCraftHolder.lookAt(
          orbitGroup.position.x + pNext.x,
          orbitGroup.position.y + pNext.y,
          orbitGroup.position.z + pNext.z,
        )
        orbitGroup.rotation.y = Math.sin(effectiveT * 0.16) * 0.12 + smoothPointerX * 0.1
        setGroupOpacity(orbitGroup, weights.orbit, ctrl.wireframe, isLight, edgeOverlaySet)
      }

      renderer.render(scene, camera)
    }

    const scheduleLoop = () => {
      if (disposed || isHidden || prefersReducedMotion) return
      if (rafId !== null) return
      lastNow = performance.now()
      const tick = (now: number) => {
        if (disposed || isHidden || prefersReducedMotion) {
          rafId = null
          return
        }
        renderFrame(now)
        rafId = window.requestAnimationFrame(tick)
      }
      rafId = window.requestAnimationFrame(tick)
    }

    const wakeRender = () => {
      if (disposed || isHidden) return
      renderFrame(performance.now())
      if (!prefersReducedMotion) scheduleLoop()
    }
    wakeRenderRef.current = wakeRender

    const handleResize = () => {
      const w = Math.max(window.innerWidth, 1)
      const h = Math.max(window.innerHeight, 1)
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
      renderer.setSize(w, h, false)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderFrame(performance.now())
    }

    const handlePointerMove = (event: PointerEvent) => {
      if (prefersReducedMotion) return
      pointerX = (event.clientX / Math.max(window.innerWidth, 1)) * 2 - 1
      pointerY = (event.clientY / Math.max(window.innerHeight, 1)) * 2 - 1
    }

    const handleScroll = () => {
      if (prefersReducedMotion) {
        renderFrame(performance.now())
      }
    }

    const handleVisibility = () => {
      isHidden = document.hidden
      if (isHidden) {
        if (rafId !== null) {
          window.cancelAnimationFrame(rafId)
          rafId = null
        }
      } else {
        wakeRender()
      }
    }

    const handleMotionChange = (e: MediaQueryListEvent) => {
      prefersReducedMotion = e.matches
      if (prefersReducedMotion && rafId !== null) {
        window.cancelAnimationFrame(rafId)
        rafId = null
      }
      wakeRender()
    }

    applyThemePalette(themeRef.current)
    renderFrame(performance.now())
    scheduleLoop()

    window.addEventListener('resize', handleResize, { passive: true })
    window.addEventListener('pointermove', handlePointerMove, { passive: true })
    window.addEventListener('scroll', handleScroll, { passive: true })
    document.addEventListener('visibilitychange', handleVisibility)
    motionQuery.addEventListener('change', handleMotionChange)

    return () => {
      disposed = true
      wakeRenderRef.current = null
      if (rafId !== null) window.cancelAnimationFrame(rafId)

      window.removeEventListener('resize', handleResize)
      window.removeEventListener('pointermove', handlePointerMove)
      window.removeEventListener('scroll', handleScroll)
      document.removeEventListener('visibilitychange', handleVisibility)
      motionQuery.removeEventListener('change', handleMotionChange)

      // Dispose all geometries, materials, and loaded textures
      const geometries = new Set<THREE.BufferGeometry>()
      const materials = new Set<THREE.Material>()
      scene.traverse((obj) => {
        if (
          obj instanceof THREE.Mesh ||
          obj instanceof THREE.Line ||
          obj instanceof THREE.Points
        ) {
          if (obj.geometry) geometries.add(obj.geometry)
          if (Array.isArray(obj.material)) {
            obj.material.forEach((m) => materials.add(m))
          } else if (obj.material) {
            materials.add(obj.material)
          }
        }
      })
      geometries.forEach((g) => g.dispose())
      materials.forEach((m) => m.dispose())
      texturesToDispose.forEach((tex) => tex.dispose())
      renderer.dispose()
    }
  }, [])

  return (
    <div
      ref={containerRef}
      aria-hidden="true"
      className="fixed inset-0 z-0 pointer-events-none overflow-hidden"
      style={{ backgroundColor: theme === 'light' ? LIGHT_BG : DARK_BG }}
    >
      <canvas ref={canvasRef} className="block h-full w-full" />
    </div>
  )
}
