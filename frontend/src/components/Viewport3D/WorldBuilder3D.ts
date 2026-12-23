import * as THREE from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'
import { resolveAssetUrl } from '@/lib/runtimeConfig'
import type {
  ActiveIncidentRuntime,
  ControlSource,
  EnvironmentSpec,
  ShaderMode,
} from '@/types/dronelab'
import {
  createCadShaderMaterial,
  createSkyDomeMaterial,
  createTerrainContourMaterial,
  createWaterMaterial,
  createWindField,
  disposeObject3D,
  enuToThree,
  getWeatherPalette,
  type WindFieldSystem,
} from './Shaders'

interface IncidentVisual {
  id: string
  type: string
  group: THREE.Group
  leftWing?: THREE.Object3D
  rightWing?: THREE.Object3D
  trailLine?: THREE.Line
  vortexRing?: THREE.Object3D
  lastSeenFrame: number
}

export interface WorldRig {
  root: THREE.Group
  skyDome: THREE.Mesh
  skyMat: THREE.ShaderMaterial
  terrainMesh: THREE.Mesh | null
  terrainMat: THREE.ShaderMaterial | null
  waterMeshes: THREE.Mesh[]
  waterMats: THREE.ShaderMaterial[]
  lidarLines: THREE.LineSegments
  windField: WindFieldSystem
  waypointGroup: THREE.Group
  collisionOverlayGroup: THREE.Group
  setCollisionOverlay: (show: boolean) => void
  update: (
    dt: number,
    elapsed: number,
    camPos: THREE.Vector3,
    opts: {
      goalIndex?: number
      activeIncidents?: ActiveIncidentRuntime[]
      dronePosEnu?: [number, number, number]
      lidarRaysWorld?: number[][]
      lidarRanges?: number[]
      lidarMaxRange?: number
      showLidar?: boolean
      trajectory?: number[][]
      showTrail?: boolean
      controlSource?: ControlSource
      windOverrideEnu?: [number, number, number]
    },
  ) => void
  applyShaderMode: (mode: ShaderMode) => void
  dispose: () => void
}

function makeWaypointLabel(index: number): THREE.Sprite {
  const canvas = document.createElement('canvas')
  canvas.width = 128
  canvas.height = 128
  const ctx = canvas.getContext('2d')!
  ctx.clearRect(0, 0, 128, 128)
  ctx.fillStyle = 'rgba(6, 12, 22, 0.82)'
  ctx.beginPath()
  ctx.arc(64, 64, 46, 0, Math.PI * 2)
  ctx.fill()
  ctx.strokeStyle = '#3291ff'
  ctx.lineWidth = 6
  ctx.stroke()
  ctx.fillStyle = '#f0f9ff'
  ctx.font = '700 44px -apple-system, BlinkMacSystemFont, monospace'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(`W${index + 1}`, 64, 66)
  const tex = new THREE.CanvasTexture(canvas)
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false })
  const sprite = new THREE.Sprite(mat)
  sprite.scale.set(1.9, 1.9, 1)
  return sprite
}

/**
 * Build metric 3D terrain mesh aligned 1:1 with backend PhysicsEngine.terrain_height().
 * Backend convention: row-major grid_size x grid_size, col -> x, row -> y,
 * ENU [x, y, z] -> Three.js [x, z, -y].
 */
function buildTerrainGeometry(env: EnvironmentSpec): THREE.BufferGeometry {
  const t = env.terrain
  const g = Math.max(2, t?.grid_size ?? 2)
  const size = Math.max(10, t?.size_m ?? 200)
  const half = size * 0.5
  const heights = t?.heights?.length === g * g ? t.heights : new Array(g * g).fill(0)

  const positions = new Float32Array(g * g * 3)
  const uvs = new Float32Array(g * g * 2)
  for (let row = 0; row < g; row++) {
    const v = row / (g - 1)
    const yEnu = -half + v * size
    for (let col = 0; col < g; col++) {
      const u = col / (g - 1)
      const xEnu = -half + u * size
      const idx = row * g + col
      const h = Number.isFinite(heights[idx]) ? heights[idx] : 0
      positions[idx * 3 + 0] = xEnu
      positions[idx * 3 + 1] = h
      positions[idx * 3 + 2] = -yEnu
      uvs[idx * 2 + 0] = u
      uvs[idx * 2 + 1] = v
    }
  }

  const indices = new Uint32Array((g - 1) * (g - 1) * 6)
  let ptr = 0
  for (let row = 0; row < g - 1; row++) {
    for (let col = 0; col < g - 1; col++) {
      const i00 = row * g + col
      const i10 = i00 + 1
      const i01 = i00 + g
      const i11 = i01 + 1
      // CCW winding viewed from +Y up
      indices[ptr++] = i00
      indices[ptr++] = i10
      indices[ptr++] = i11
      indices[ptr++] = i00
      indices[ptr++] = i11
      indices[ptr++] = i01
    }
  }

  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3))
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2))
  geo.setIndex(new THREE.BufferAttribute(indices, 1))
  geo.computeVertexNormals()
  return geo
}

function createIncidentVisual(inc: ActiveIncidentRuntime, frameIdx: number): IncidentVisual {
  const type = String(inc.type || 'dropped_object')
  const radius = Math.max(0.22, Number(inc.radius_m ?? 0.4))
  const group = new THREE.Group()
  group.name = `Incident_${type}_${inc.id}`

  let leftWing: THREE.Object3D | undefined
  let rightWing: THREE.Object3D | undefined
  let trailLine: THREE.Line | undefined
  let vortexRing: THREE.Object3D | undefined

  if (type === 'dropped_object') {
    const bottle = new THREE.Group()
    const body = new THREE.Mesh(
      new THREE.CylinderGeometry(radius * 0.42, radius * 0.46, radius * 1.65, 14),
      new THREE.MeshStandardMaterial({
        color: 0xf43f5e,
        emissive: 0x9f1239,
        emissiveIntensity: 0.75,
        roughness: 0.28,
        metalness: 0.35,
      }),
    )
    bottle.add(body)
    const neck = new THREE.Mesh(
      new THREE.CylinderGeometry(radius * 0.2, radius * 0.38, radius * 0.45, 12),
      new THREE.MeshStandardMaterial({ color: 0xfda4af, roughness: 0.2 }),
    )
    neck.position.y = radius * 1.0
    bottle.add(neck)
    group.add(bottle)

    const warnRing = new THREE.Mesh(
      new THREE.TorusGeometry(radius * 1.8, radius * 0.12, 8, 28),
      new THREE.MeshBasicMaterial({ color: 0xff2a55, transparent: true, opacity: 0.85 }),
    )
    warnRing.rotation.x = Math.PI / 2
    group.add(warnRing)
    vortexRing = warnRing
  } else if (type === 'bird_strike') {
    const birdMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.5, metalness: 0.1 })
    const body = new THREE.Mesh(new THREE.ConeGeometry(radius * 0.34, radius * 1.35, 10), birdMat)
    body.rotation.z = -Math.PI / 2
    group.add(body)

    leftWing = new THREE.Group()
    const lwMesh = new THREE.Mesh(
      new THREE.BoxGeometry(radius * 0.65, radius * 0.08, radius * 1.5),
      birdMat,
    )
    lwMesh.position.z = -radius * 0.75
    leftWing.add(lwMesh)
    group.add(leftWing)

    rightWing = new THREE.Group()
    const rwMesh = new THREE.Mesh(
      new THREE.BoxGeometry(radius * 0.65, radius * 0.08, radius * 1.5),
      birdMat,
    )
    rwMesh.position.z = radius * 0.75
    rightWing.add(rwMesh)
    group.add(rightWing)

    const halo = new THREE.Mesh(
      new THREE.TorusGeometry(radius * 1.45, 0.04, 8, 24),
      new THREE.MeshBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.65 }),
    )
    group.add(halo)
    vortexRing = halo
  } else if (type === 'projectile_bullet') {
    const bolt = new THREE.Mesh(
      new THREE.CapsuleGeometry(Math.max(0.08, radius * 0.32), Math.max(0.35, radius * 1.6), 6, 12),
      new THREE.MeshBasicMaterial({ color: 0xffd166 }),
    )
    bolt.rotation.z = Math.PI / 2
    group.add(bolt)
    const glow = new THREE.Mesh(
      new THREE.SphereGeometry(Math.max(0.22, radius * 0.9), 12, 12),
      new THREE.MeshBasicMaterial({
        color: 0xff6b2b,
        transparent: true,
        opacity: 0.38,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    )
    group.add(glow)

    const tGeo = new THREE.BufferGeometry()
    tGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(16 * 3), 3))
    trailLine = new THREE.Line(
      tGeo,
      new THREE.LineBasicMaterial({
        color: 0xff9f1c,
        transparent: true,
        opacity: 0.9,
        blending: THREE.AdditiveBlending,
      }),
    )
    trailLine.frustumCulled = false
  } else if (type === 'wind_gust') {
    const vortex = new THREE.Group()
    for (let i = 0; i < 4; i++) {
      const r = radius * (0.7 + i * 0.25)
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(r, 0.08, 8, 32),
        new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          transparent: true,
          opacity: 0.45 - i * 0.08,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        }),
      )
      ring.rotation.x = Math.PI / 2
      ring.position.y = (i - 1.5) * 1.25
      vortex.add(ring)
    }
    const shell = new THREE.Mesh(
      new THREE.CylinderGeometry(radius * 1.6, radius * 0.8, 5.5, 20, 1, true),
      new THREE.MeshBasicMaterial({
        color: 0x0ea5e9,
        transparent: true,
        opacity: 0.14,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    )
    vortex.add(shell)
    group.add(vortex)
    vortexRing = vortex
  } else if (type === 'gps_jamming') {
    const sphere = new THREE.Mesh(
      new THREE.SphereGeometry(Math.max(2.0, radius * 2.5), 24, 18),
      new THREE.MeshBasicMaterial({
        color: 0xd946ef,
        wireframe: true,
        transparent: true,
        opacity: 0.35,
      }),
    )
    group.add(sphere)
    vortexRing = sphere
  } else if (type === 'motor_failure') {
    const core = new THREE.Mesh(
      new THREE.SphereGeometry(0.28, 12, 12),
      new THREE.MeshBasicMaterial({ color: 0xff2a55, transparent: true, opacity: 0.85 }),
    )
    group.add(core)
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(0.65, 0.05, 8, 24),
      new THREE.MeshBasicMaterial({ color: 0xf97316, transparent: true, opacity: 0.9 }),
    )
    ring.rotation.x = Math.PI / 2
    group.add(ring)
    vortexRing = ring
  } else {
    // moving_obstacle or fallback hazard
    const hazard = new THREE.Mesh(
      new THREE.OctahedronGeometry(Math.max(0.45, radius), 0),
      new THREE.MeshStandardMaterial({
        color: 0xf97316,
        emissive: 0xc2410c,
        emissiveIntensity: 0.8,
        metalness: 0.5,
        roughness: 0.25,
      }),
    )
    group.add(hazard)
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(Math.max(0.8, radius * 1.6), 0.05, 8, 24),
      new THREE.MeshBasicMaterial({ color: 0xfb923c, transparent: true, opacity: 0.75 }),
    )
    ring.rotation.x = Math.PI / 2
    group.add(ring)
    vortexRing = ring
  }

  return {
    id: String(inc.id ?? `${type}_${frameIdx}`),
    type,
    group,
    leftWing,
    rightWing,
    trailLine,
    vortexRing,
    lastSeenFrame: frameIdx,
  }
}

export function buildWorldRig(
  env: EnvironmentSpec,
  initialShaderMode: ShaderMode,
  initialCollisionOverlay = false,
): WorldRig {
  const root = new THREE.Group()
  root.name = `WorldRig_${env.id}`

  const palette = getWeatherPalette(env.weather ?? 'clear')

  // 1. Atmospheric Sky Dome
  const skyMat = createSkyDomeMaterial(env.weather ?? 'clear')
  const skyDome = new THREE.Mesh(new THREE.SphereGeometry(620, 32, 20), skyMat)
  skyDome.name = 'SkyDome'
  root.add(skyDome)

  // 2. Metric Terrain Heightfield with Hypsometric Contour Shader
  let terrainMesh: THREE.Mesh | null = null
  let terrainMat: THREE.ShaderMaterial | null = null
  if (env.terrain) {
    const tGeo = buildTerrainGeometry(env)
    terrainMat = createTerrainContourMaterial(
      env.terrain.min_height_m ?? 0,
      env.terrain.max_height_m ?? 10,
      env.physics?.water_level_m ?? 0,
      Boolean(env.physics?.water_enabled),
      palette.sunDir,
      initialShaderMode,
    )
    terrainMat.uniforms.uFogColor.value.copy(palette.fogColor)
    terrainMat.uniforms.uFogDensity.value = palette.fogDensity
    terrainMesh = new THREE.Mesh(tGeo, terrainMat)
    terrainMesh.receiveShadow = true
    terrainMesh.name = 'TerrainMesh'
    root.add(terrainMesh)
  }

  // 3. Buildings with architectural glowing edge highlights
  const buildingGroup = new THREE.Group()
  buildingGroup.name = 'Buildings'
  const edgeMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.42 })
  const buildingMatCache = new Map<string, THREE.MeshStandardMaterial>()
  const bContourMat = createCadShaderMaterial('contour')
  const bThermalMat = createCadShaderMaterial('thermal')
  const buildingMeshes: { mesh: THREE.Mesh; origMat: THREE.MeshStandardMaterial }[] = []

  const getBuildingMat = (hex: string) => {
    const key = hex || '#1e293b'
    if (!buildingMatCache.has(key)) {
      const base = new THREE.Color(key)
      // Blend toward sleek dark architectural tone matching pure-black studio
      base.lerp(new THREE.Color('#131b26'), 0.45)
      buildingMatCache.set(
        key,
        new THREE.MeshStandardMaterial({
          color: base,
          metalness: 0.48,
          roughness: 0.36,
        }),
      )
    }
    return buildingMatCache.get(key)!
  }

  for (const b of env.buildings ?? []) {
    const sx = Math.max(0.5, b.size[0] ?? 6)
    const sy = Math.max(0.5, b.size[1] ?? 6)
    const sz = Math.max(0.5, b.size[2] ?? 10)
    const boxGeo = new THREE.BoxGeometry(sx, sz, sy)
    const mat = getBuildingMat(b.color)
    const mesh = new THREE.Mesh(boxGeo, mat)
    mesh.position.set(b.position[0] ?? 0, (b.position[2] ?? 0) + sz * 0.5, -(b.position[1] ?? 0))
    mesh.rotation.y = b.rotation_y ?? 0
    mesh.castShadow = true
    mesh.receiveShadow = true
    buildingGroup.add(mesh)
    buildingMeshes.push({ mesh, origMat: mat })

    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(boxGeo), edgeMat)
    edges.position.copy(mesh.position)
    edges.rotation.copy(mesh.rotation)
    buildingGroup.add(edges)

    // Aviation warning beacon on taller towers
    if (sz >= 18) {
      const beacon = new THREE.Mesh(
        new THREE.SphereGeometry(0.32, 8, 8),
        new THREE.MeshBasicMaterial({ color: 0xff3b30 }),
      )
      beacon.position.set(mesh.position.x, (b.position[2] ?? 0) + sz + 0.45, mesh.position.z)
      buildingGroup.add(beacon)
    }
  }
  root.add(buildingGroup)

  // 4. Instanced 3D Trees (Pine cones & Deciduous canopies)
  const trees = env.trees ?? []
  const treeMeshes: { mesh: THREE.InstancedMesh; origMat: THREE.Material }[] = []
  if (trees.length > 0) {
    const pineTrees = trees.filter((t) => t.kind !== 'deciduous' && t.kind !== 'oak' && t.kind !== 'broadleaf')
    const decTrees = trees.filter((t) => t.kind === 'deciduous' || t.kind === 'oak' || t.kind === 'broadleaf')
    const dummy = new THREE.Object3D()

    const addTreeBatch = (batch: typeof trees, isPine: boolean) => {
      if (batch.length === 0) return
      const trunkGeo = new THREE.CylinderGeometry(0.7, 1.0, 1.0, 7)
      const trunkMat = new THREE.MeshStandardMaterial({ color: 0x3b2c20, roughness: 0.92 })
      const trunks = new THREE.InstancedMesh(trunkGeo, trunkMat, batch.length)
      trunks.castShadow = true
      trunks.receiveShadow = true

      const crownGeo = isPine
        ? new THREE.ConeGeometry(1.0, 1.0, 7)
        : new THREE.IcosahedronGeometry(1.0, 1)
      const crownMat = new THREE.MeshStandardMaterial({
        color: isPine ? 0x163c2e : 0x224c32,
        roughness: 0.85,
        metalness: 0.05,
      })
      const crowns = new THREE.InstancedMesh(crownGeo, crownMat, batch.length)
      crowns.castShadow = true
      crowns.receiveShadow = true

      batch.forEach((tr, i) => {
        const bx = tr.position[0] ?? 0
        const bz = -(tr.position[1] ?? 0)
        const baseY = tr.position[2] ?? 0
        const h = Math.max(2, tr.height_m ?? 8)
        const r = Math.max(0.8, tr.radius_m ?? 2.2)
        const trunkR = Math.max(0.14, tr.trunk_radius_m ?? 0.3)
        const trunkH = h * (isPine ? 0.35 : 0.48)

        dummy.position.set(bx, baseY + trunkH * 0.5, bz)
        dummy.rotation.set(0, (i * 1.3) % Math.PI, 0)
        dummy.scale.set(trunkR, trunkH, trunkR)
        dummy.updateMatrix()
        trunks.setMatrixAt(i, dummy.matrix)

        if (isPine) {
          const ch = h * 0.78
          dummy.position.set(bx, baseY + trunkH * 0.7 + ch * 0.48, bz)
          dummy.scale.set(r, ch, r)
        } else {
          dummy.position.set(bx, baseY + trunkH + r * 0.58, bz)
          dummy.scale.set(r, r * 0.92, r)
        }
        dummy.updateMatrix()
        crowns.setMatrixAt(i, dummy.matrix)
      })
      trunks.instanceMatrix.needsUpdate = true
      crowns.instanceMatrix.needsUpdate = true
      root.add(trunks, crowns)
      treeMeshes.push({ mesh: trunks, origMat: trunkMat }, { mesh: crowns, origMat: crownMat })
    }

    addTreeBatch(pineTrees, true)
    addTreeBatch(decTrees, false)
  }

  // 4b. Physics Collision Wireframe Overlay (exact Building OBBs + Tree trunk/crown hulls)
  const collisionOverlayGroup = new THREE.Group()
  collisionOverlayGroup.name = 'SyntheticCollisionOverlay'
  collisionOverlayGroup.visible = initialCollisionOverlay

  const obbEdgeMat = new THREE.LineBasicMaterial({
    color: 0xf59e0b,
    transparent: true,
    opacity: 0.95,
    depthTest: true,
  })
  const obbWireMat = new THREE.LineBasicMaterial({
    color: 0xfbbf24,
    transparent: true,
    opacity: 0.25,
    depthTest: true,
  })
  const trunkWireMat = new THREE.LineBasicMaterial({
    color: 0xfb923c,
    transparent: true,
    opacity: 0.85,
  })
  const crownWireMat = new THREE.LineBasicMaterial({
    color: 0x34d399,
    transparent: true,
    opacity: 0.65,
  })

  for (const b of env.buildings ?? []) {
    const sx = Math.max(0.5, b.size[0] ?? 6)
    const sy = Math.max(0.5, b.size[1] ?? 6)
    const sz = Math.max(0.5, b.size[2] ?? 10)
    const posX = b.position[0] ?? 0
    const posY = (b.position[2] ?? 0) + sz * 0.5
    const posZ = -(b.position[1] ?? 0)
    const rotY = b.rotation_y ?? 0

    const boxGeo = new THREE.BoxGeometry(sx, sz, sy)
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(boxGeo), obbEdgeMat)
    edges.position.set(posX, posY, posZ)
    edges.rotation.y = rotY
    collisionOverlayGroup.add(edges)

    const wire = new THREE.LineSegments(new THREE.WireframeGeometry(boxGeo), obbWireMat)
    wire.position.set(posX, posY, posZ)
    wire.rotation.y = rotY
    collisionOverlayGroup.add(wire)
    boxGeo.dispose()
  }

  for (const tr of trees) {
    const bx = tr.position[0] ?? 0
    const bz = -(tr.position[1] ?? 0)
    const baseY = tr.position[2] ?? 0
    const h = Math.max(2.0, tr.height_m ?? 8)
    const r = Math.max(0.8, tr.radius_m ?? 2.2)
    const trunkR = Math.max(0.14, tr.trunk_radius_m ?? 0.3)
    const isPine = tr.kind !== 'deciduous' && tr.kind !== 'oak' && tr.kind !== 'broadleaf'
    const trunkH = h * (isPine ? 0.35 : 0.48)

    const trunkGeo = new THREE.CylinderGeometry(trunkR, trunkR, trunkH, 10)
    const trunkWire = new THREE.LineSegments(new THREE.WireframeGeometry(trunkGeo), trunkWireMat)
    trunkWire.position.set(bx, baseY + trunkH * 0.5, bz)
    collisionOverlayGroup.add(trunkWire)
    trunkGeo.dispose()

    if (isPine) {
      const ch = h * 0.78
      const coneGeo = new THREE.ConeGeometry(r, ch, 12)
      const coneWire = new THREE.LineSegments(new THREE.WireframeGeometry(coneGeo), crownWireMat)
      coneWire.position.set(bx, baseY + trunkH * 0.7 + ch * 0.48, bz)
      collisionOverlayGroup.add(coneWire)
      coneGeo.dispose()
    } else {
      const sphereGeo = new THREE.SphereGeometry(1.0, 12, 8)
      const sphereWire = new THREE.LineSegments(new THREE.WireframeGeometry(sphereGeo), crownWireMat)
      sphereWire.position.set(bx, baseY + trunkH + r * 0.58, bz)
      sphereWire.scale.set(r, r * 0.92, r)
      collisionOverlayGroup.add(sphereWire)
      sphereGeo.dispose()
    }
  }
  root.add(collisionOverlayGroup)

  // 5. Animated Fresnel Water Zones / Basin
  const waterMeshes: THREE.Mesh[] = []
  const waterMats: THREE.ShaderMaterial[] = []
  const zones = env.water_zones ?? []
  if (zones.length > 0) {
    for (const wz of zones) {
      const mat = createWaterMaterial(palette.sunDir)
      const flowX = wz.flow_mps?.[0] ?? 0.8
      const flowZ = -(wz.flow_mps?.[1] ?? 0.2)
      mat.uniforms.uFlowDir.value.set(flowX || 1, flowZ)
      const sx = Math.max(8, wz.size[0] ?? 60)
      const sy = Math.max(8, wz.size[1] ?? 20)
      const wMesh = new THREE.Mesh(new THREE.PlaneGeometry(sx, sy, 28, 28), mat)
      wMesh.rotation.x = -Math.PI / 2
      wMesh.position.set(wz.center[0] ?? 0, wz.level_m ?? env.physics.water_level_m ?? 0, -(wz.center[1] ?? 0))
      root.add(wMesh)
      waterMeshes.push(wMesh)
      waterMats.push(mat)
    }
  } else if (env.physics?.water_enabled) {
    const size = Math.max(60, env.terrain?.size_m ?? 200)
    const mat = createWaterMaterial(palette.sunDir)
    const wMesh = new THREE.Mesh(new THREE.PlaneGeometry(size, size, 32, 32), mat)
    wMesh.rotation.x = -Math.PI / 2
    wMesh.position.set(0, env.physics.water_level_m ?? 0, 0)
    root.add(wMesh)
    waterMeshes.push(wMesh)
    waterMats.push(mat)
  }

  // 6. Glowing Numbered Waypoint Gates + connecting route path
  const waypointGroup = new THREE.Group()
  waypointGroup.name = 'Waypoints'
  const wpRings: THREE.Mesh[] = []
  const wpPoints: THREE.Vector3[] = []
  ;(env.waypoints ?? []).forEach((wp, idx) => {
    const pos = enuToThree(wp)
    wpPoints.push(pos.clone())
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(1.45, 0.11, 10, 36),
      new THREE.MeshBasicMaterial({
        color: idx === 0 ? 0x10b981 : 0x3291ff,
        transparent: true,
        opacity: 0.85,
      }),
    )
    ring.position.copy(pos)
    waypointGroup.add(ring)
    wpRings.push(ring)

    const label = makeWaypointLabel(idx)
    label.position.set(pos.x, pos.y + 2.35, pos.z)
    waypointGroup.add(label)

    // Subtle ground beacon drop line
    const dropGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(pos.x, Math.max(env.terrain?.min_height_m ?? 0, pos.y - 12), pos.z),
      pos,
    ])
    waypointGroup.add(
      new THREE.Line(
        dropGeo,
        new THREE.LineBasicMaterial({ color: 0x3291ff, transparent: true, opacity: 0.22 }),
      ),
    )
  })
  if (wpPoints.length >= 2) {
    const routeLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(wpPoints),
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.35 }),
    )
    waypointGroup.add(routeLine)
  }
  root.add(waypointGroup)

  // 7. Wind Streamline Particles
  const windField = createWindField(env.terrain?.size_m ?? 200, env.weather === 'rain' ? 320 : 210)
  root.add(windField.group)

  // 8. Optional custom imported 3D world mesh
  let customWorldObj: THREE.Object3D | null = null
  let disposed = false
  if (env.world_asset_url) {
    const url = resolveAssetUrl(env.world_asset_url)
    const ext = (url.split('.').pop() || '').toLowerCase()
    const attach = (obj: THREE.Object3D) => {
      if (disposed) {
        disposeObject3D(obj)
        return
      }
      customWorldObj = obj
      root.add(obj)
    }
    if (ext === 'glb' || ext === 'gltf') {
      new GLTFLoader().load(url, (gltf) => attach(gltf.scene), undefined, () => {})
    } else if (ext === 'obj') {
      new OBJLoader().load(url, (obj) => attach(obj), undefined, () => {})
    } else if (ext === 'stl') {
      new STLLoader().load(
        url,
        (geo) => {
          geo.computeVertexNormals()
          attach(new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.7 })))
        },
        undefined,
        () => {},
      )
    }
  }

  // 9. Live Dynamic Incidents container (pooled by id)
  const incidentGroup = new THREE.Group()
  incidentGroup.name = 'DynamicIncidents'
  root.add(incidentGroup)
  const incidentVisuals = new Map<string, IncidentVisual>()

  // 10. Live LiDAR 3D laser rays & hit spheres
  const MAX_RAYS = 128
  const lidarPositions = new Float32Array(MAX_RAYS * 6)
  const lidarColors = new Float32Array(MAX_RAYS * 6)
  const lidarGeo = new THREE.BufferGeometry()
  lidarGeo.setAttribute('position', new THREE.BufferAttribute(lidarPositions, 3))
  lidarGeo.setAttribute('color', new THREE.BufferAttribute(lidarColors, 3))
  lidarGeo.setDrawRange(0, 0)
  const lidarLines = new THREE.LineSegments(
    lidarGeo,
    new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.68,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    }),
  )
  lidarLines.frustumCulled = false
  root.add(lidarLines)

  const hitSphereGeo = new THREE.SphereGeometry(0.18, 8, 8)
  const hitSphereMat = new THREE.MeshBasicMaterial({ color: 0xff2a55 })
  const hitSpheres = new THREE.InstancedMesh(hitSphereGeo, hitSphereMat, MAX_RAYS)
  hitSpheres.count = 0
  hitSpheres.frustumCulled = false
  root.add(hitSpheres)

  // 11. Glowing 3D Flight Trajectory ribbon line
  const MAX_TRAIL = 240
  const trajPos = new Float32Array(MAX_TRAIL * 3)
  const trajCol = new Float32Array(MAX_TRAIL * 3)
  const trajGeo = new THREE.BufferGeometry()
  trajGeo.setAttribute('position', new THREE.BufferAttribute(trajPos, 3))
  trajGeo.setAttribute('color', new THREE.BufferAttribute(trajCol, 3))
  trajGeo.setDrawRange(0, 0)
  const trajLine = new THREE.Line(
    trajGeo,
    new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.9,
      blending: THREE.AdditiveBlending,
    }),
  )
  trajLine.frustumCulled = false
  root.add(trajLine)

  let frameCounter = 0
  const tmpStart = new THREE.Vector3()
  const tmpEnd = new THREE.Vector3()
  const tmpDummy = new THREE.Object3D()

  const applyShaderMode = (mode: ShaderMode) => {
    const modeIdx = mode === 'wireframe' ? 1 : mode === 'contour' ? 2 : mode === 'thermal' ? 3 : 0
    if (terrainMat) {
      terrainMat.uniforms.uMode.value = modeIdx
      terrainMat.wireframe = mode === 'wireframe'
    }
    waterMats.forEach((m) => {
      m.uniforms.uMode.value = modeIdx
    })
    buildingMeshes.forEach(({ mesh, origMat }) => {
      if (mode === 'contour') mesh.material = bContourMat
      else if (mode === 'thermal') mesh.material = bThermalMat
      else {
        origMat.wireframe = mode === 'wireframe'
        mesh.material = origMat
      }
    })
    treeMeshes.forEach(({ mesh, origMat }) => {
      if (mode === 'contour') mesh.material = bContourMat
      else if (mode === 'thermal') mesh.material = bThermalMat
      else {
        ;(origMat as THREE.MeshStandardMaterial).wireframe = mode === 'wireframe'
        mesh.material = origMat
      }
    })
  }
  applyShaderMode(initialShaderMode)

  const update: WorldRig['update'] = (dt, elapsed, camPos, opts) => {
    frameCounter++
    skyMat.uniforms.uTime.value = elapsed
    bContourMat.uniforms.uTime.value = elapsed
    bThermalMat.uniforms.uTime.value = elapsed
    if (terrainMat) {
      terrainMat.uniforms.uTime.value = elapsed
      terrainMat.uniforms.uCamPos.value.copy(camPos)
    }
    waterMats.forEach((m) => {
      m.uniforms.uTime.value = elapsed
      m.uniforms.uCamPos.value.copy(camPos)
    })

    // Wind streamlines
    const windEnu = opts.windOverrideEnu ?? env.physics?.wind_mps ?? [0, 0, 0]
    windField.update(dt, windEnu, env.physics?.turbulence_intensity ?? 0.1, elapsed)

    // Pulse active waypoint ring
    const gIdx = opts.goalIndex ?? 0
    wpRings.forEach((ring, idx) => {
      const mat = ring.material as THREE.MeshBasicMaterial
      const active = idx === gIdx
      mat.color.setHex(active ? 0x10b981 : 0x3291ff)
      mat.opacity = active ? 0.7 + 0.3 * Math.sin(elapsed * 5.0) : 0.45
      ring.rotation.y = elapsed * (active ? 1.2 : 0.35) + idx
      const sc = active ? 1.0 + 0.08 * Math.sin(elapsed * 4.5) : 0.92
      ring.scale.setScalar(sc)
    })

    // Sync & animate Dynamic Incidents
    const activeIncs = opts.activeIncidents ?? []
    for (const inc of activeIncs) {
      const id = String(inc.id ?? inc.type)
      let vis = incidentVisuals.get(id)
      if (!vis) {
        vis = createIncidentVisual(inc, frameCounter)
        incidentVisuals.set(id, vis)
        incidentGroup.add(vis.group)
        if (vis.trailLine) incidentGroup.add(vis.trailLine)
      }
      vis.lastSeenFrame = frameCounter

      const p = inc.position ?? opts.dronePosEnu ?? [0, 0, 5]
      enuToThree(p, vis.group.position)

      if (vis.type === 'dropped_object') {
        vis.group.rotation.x += dt * 4.2
        vis.group.rotation.z += dt * 2.7
        if (vis.vortexRing) {
          vis.vortexRing.rotation.z = elapsed * 2.5
          vis.vortexRing.scale.setScalar(1 + 0.18 * Math.sin(elapsed * 10))
        }
      } else if (vis.type === 'bird_strike') {
        const vel = (inc.velocity as number[] | undefined) ?? [-1, 0, 0]
        const dir = enuToThree(vel)
        if (dir.lengthSq() > 0.01) {
          vis.group.lookAt(vis.group.position.clone().add(dir))
          vis.group.rotateY(Math.PI / 2)
        }
        const phase = Number((inc as Record<string, unknown>).flap_phase ?? elapsed * 14)
        const flap = Math.sin(phase) * 0.72
        if (vis.leftWing) vis.leftWing.rotation.x = flap
        if (vis.rightWing) vis.rightWing.rotation.x = -flap
      } else if (vis.type === 'projectile_bullet') {
        const vel = (inc.velocity as number[] | undefined) ?? [-1, 0, 0]
        const dir = enuToThree(vel)
        if (dir.lengthSq() > 0.01) {
          vis.group.quaternion.setFromUnitVectors(new THREE.Vector3(1, 0, 0), dir.normalize())
        }
        const trail = (inc as Record<string, unknown>).trail as number[][] | undefined
        if (vis.trailLine && trail && trail.length >= 2) {
          const attr = vis.trailLine.geometry.getAttribute('position') as THREE.BufferAttribute
          const count = Math.min(16, trail.length)
          for (let i = 0; i < count; i++) {
            const pt = trail[trail.length - count + i]
            enuToThree(pt, tmpEnd)
            attr.setXYZ(i, tmpEnd.x, tmpEnd.y, tmpEnd.z)
          }
          vis.trailLine.geometry.setDrawRange(0, count)
          attr.needsUpdate = true
        }
      } else if (vis.type === 'wind_gust' && vis.vortexRing) {
        vis.vortexRing.rotation.y += dt * 4.5
      } else if (vis.type === 'gps_jamming' && vis.vortexRing) {
        vis.vortexRing.rotation.y += dt * 1.1
        vis.vortexRing.scale.setScalar(0.92 + 0.14 * Math.sin(elapsed * 5.0))
      } else if (vis.vortexRing) {
        vis.vortexRing.rotation.z += dt * 2.0
      }
    }

    // Prune expired incident meshes & dispose cleanly
    for (const [id, vis] of incidentVisuals.entries()) {
      if (vis.lastSeenFrame !== frameCounter) {
        incidentGroup.remove(vis.group)
        disposeObject3D(vis.group)
        if (vis.trailLine) {
          incidentGroup.remove(vis.trailLine)
          disposeObject3D(vis.trailLine)
        }
        incidentVisuals.delete(id)
      }
    }

    // Update LiDAR 3D rays & hit spheres
    const rays = opts.lidarRaysWorld
    const ranges = opts.lidarRanges
    const maxR = opts.lidarMaxRange ?? 25
    if (opts.showLidar && opts.dronePosEnu && rays && rays.length > 0) {
      enuToThree(opts.dronePosEnu, tmpStart)
      const count = Math.min(MAX_RAYS, rays.length)
      let hitCount = 0
      const pAttr = lidarGeo.getAttribute('position') as THREE.BufferAttribute
      const cAttr = lidarGeo.getAttribute('color') as THREE.BufferAttribute

      for (let i = 0; i < count; i++) {
        const ep = rays[i]
        if (!ep || ep.length < 3) continue
        enuToThree(ep, tmpEnd)
        const dist = ranges?.[i] ?? tmpStart.distanceTo(tmpEnd)
        const isHit = dist < maxR * 0.975

        const base = i * 6
        lidarPositions[base + 0] = tmpStart.x
        lidarPositions[base + 1] = tmpStart.y
        lidarPositions[base + 2] = tmpStart.z
        lidarPositions[base + 3] = tmpEnd.x
        lidarPositions[base + 4] = tmpEnd.y
        lidarPositions[base + 5] = tmpEnd.z

        // Emerald clear -> Crimson obstacle hit
        const r = isHit ? 1.0 : 0.08
        const g = isHit ? 0.22 : 0.88
        const b = isHit ? 0.34 : 0.56
        lidarColors[base + 0] = r * 0.45
        lidarColors[base + 1] = g * 0.45
        lidarColors[base + 2] = b * 0.45
        lidarColors[base + 3] = r
        lidarColors[base + 4] = g
        lidarColors[base + 5] = b

        if (isHit && hitCount < MAX_RAYS) {
          tmpDummy.position.copy(tmpEnd)
          tmpDummy.scale.setScalar(1)
          tmpDummy.updateMatrix()
          hitSpheres.setMatrixAt(hitCount++, tmpDummy.matrix)
        }
      }
      lidarGeo.setDrawRange(0, count * 2)
      pAttr.needsUpdate = true
      cAttr.needsUpdate = true
      hitSpheres.count = hitCount
      hitSpheres.instanceMatrix.needsUpdate = true
      lidarLines.visible = true
      hitSpheres.visible = hitCount > 0
    } else {
      lidarLines.visible = false
      hitSpheres.visible = false
    }

    // Update glowing 3D trajectory ribbon
    const traj = opts.trajectory
    if (opts.showTrail && traj && traj.length >= 2) {
      const count = Math.min(MAX_TRAIL, traj.length)
      const isHuman = opts.controlSource === 'human_override'
      const pAttr = trajGeo.getAttribute('position') as THREE.BufferAttribute
      const cAttr = trajGeo.getAttribute('color') as THREE.BufferAttribute
      for (let i = 0; i < count; i++) {
        const pt = traj[traj.length - count + i]
        enuToThree(pt, tmpEnd)
        trajPos[i * 3 + 0] = tmpEnd.x
        trajPos[i * 3 + 1] = tmpEnd.y
        trajPos[i * 3 + 2] = tmpEnd.z

        const f = i / Math.max(1, count - 1)
        if (isHuman) {
          trajCol[i * 3 + 0] = 0.96 * (0.25 + 0.75 * f)
          trajCol[i * 3 + 1] = 0.62 * (0.2 + 0.8 * f)
          trajCol[i * 3 + 2] = 0.08 * f
        } else {
          trajCol[i * 3 + 0] = 0.06 + 0.14 * f
          trajCol[i * 3 + 1] = 0.35 + 0.62 * f
          trajCol[i * 3 + 2] = 0.68 + 0.32 * f
        }
      }
      trajGeo.setDrawRange(0, count)
      pAttr.needsUpdate = true
      cAttr.needsUpdate = true
      trajLine.visible = true
    } else {
      trajLine.visible = false
    }
  }

  const dispose = () => {
    disposed = true
    bContourMat.dispose()
    bThermalMat.dispose()
    windField.dispose()
    if (customWorldObj) disposeObject3D(customWorldObj)
    disposeObject3D(root)
    buildingMatCache.clear()
    incidentVisuals.clear()
  }

  const setCollisionOverlay = (show: boolean) => {
    collisionOverlayGroup.visible = show
  }

  return {
    root,
    skyDome,
    skyMat,
    terrainMesh,
    terrainMat,
    waterMeshes,
    waterMats,
    lidarLines,
    windField,
    waypointGroup,
    collisionOverlayGroup,
    setCollisionOverlay,
    update,
    applyShaderMode,
    dispose,
  }
}
