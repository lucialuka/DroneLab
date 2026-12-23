/**
 * Real-world road ribbon meshes draped on terrain z:
 * - Bridges with concrete decks and support piers
 * - Tunnels hidden underground with subtle portal markers
 * - Asphalt shader with lane markings (dashed center, solid edges), sidewalks for urban classes
 * - Rail with sleepers, dirt paths/tracks
 * - Polygon offset to prevent z-fighting with satellite terrain
 * - Optional road name sprite labels controlled by `Show labels` toggle
 */

import * as THREE from 'three'
import type { RealWorldRoad } from '@/types/realworld'

interface RibbonAcc {
  positions: number[]
  normals: number[]
  uvs: number[] // u = across road (0..1), v = along road (metres)
  widths: number[]
}

function createRibbonAcc(): RibbonAcc {
  return { positions: [], normals: [], uvs: [], widths: [] }
}

function appendRibbon(
  acc: RibbonAcc,
  points: [number, number, number][],
  widthM: number,
  zOffset: number,
  sampleTerrainZ: (x: number, y: number) => number,
  usePointZ: boolean,
) {
  if (points.length < 2) return
  const halfW = widthM * 0.5
  let dist = 0

  const leftPts: [number, number, number][] = []
  const rightPts: [number, number, number][] = []
  const vCoords: number[] = []

  for (let i = 0; i < points.length; i++) {
    const [x, y, pz] = points[i]
    const prev = points[Math.max(0, i - 1)]
    const next = points[Math.min(points.length - 1, i + 1)]
    let tx = next[0] - prev[0]
    let ty = next[1] - prev[1]
    const tl = Math.hypot(tx, ty) || 1
    tx /= tl
    ty /= tl
    // Left perpendicular in ENU
    const nx = -ty
    const ny = tx

    if (i > 0) {
      dist += Math.hypot(x - points[i - 1][0], y - points[i - 1][1])
    }

    const baseZ = usePointZ ? pz : sampleTerrainZ(x, y)
    const z = baseZ + zOffset
    // ENU -> Three.js [x, z, -y]
    leftPts.push([x + nx * halfW, z, -(y + ny * halfW)])
    rightPts.push([x - nx * halfW, z, -(y - ny * halfW)])
    vCoords.push(dist)
  }

  for (let i = 0; i < points.length - 1; i++) {
    const l0 = leftPts[i]
    const r0 = rightPts[i]
    const l1 = leftPts[i + 1]
    const r1 = rightPts[i + 1]
    const v0 = vCoords[i]
    const v1 = vCoords[i + 1]

    // Two triangles facing +Y
    acc.positions.push(...l0, ...r0, ...r1, ...l0, ...r1, ...l1)
    acc.normals.push(0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0)
    acc.uvs.push(0, v0, 1, v0, 1, v1, 0, v0, 1, v1, 0, v1)
    acc.widths.push(widthM, widthM, widthM, widthM, widthM, widthM)
  }
}

function finalizeRibbonGeo(acc: RibbonAcc): THREE.BufferGeometry | null {
  if (acc.positions.length === 0) return null
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.Float32BufferAttribute(acc.positions, 3))
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(acc.normals, 3))
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(acc.uvs, 2))
  geo.setAttribute('aWidth', new THREE.Float32BufferAttribute(acc.widths, 1))
  geo.computeBoundingSphere()
  return geo
}

function makeRoadLabelSprite(text: string): THREE.Sprite {
  const canvas = document.createElement('canvas')
  canvas.width = 256
  canvas.height = 56
  const ctx = canvas.getContext('2d')!
  ctx.fillStyle = 'rgba(8, 12, 20, 0.82)'
  ctx.beginPath()
  ctx.roundRect(6, 6, 244, 44, 12)
  ctx.fill()
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)'
  ctx.lineWidth = 2
  ctx.stroke()
  ctx.fillStyle = '#F5F4F0'
  ctx.font = '600 22px "Anthropic Sans", "Styrene B", "Styrene A", -apple-system, BlinkMacSystemFont, sans-serif'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(text.slice(0, 22), 128, 29)

  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false })
  const sprite = new THREE.Sprite(mat)
  sprite.scale.set(22, 4.8, 1)
  return sprite
}

export interface RealWorldRoadsRig {
  group: THREE.Group
  labelsGroup: THREE.Group
  setSunDir: (dir: THREE.Vector3) => void
  setNightFactor: (night: number) => void
  setLabelsVisible: (visible: boolean) => void
  dispose: () => void
}

export function buildRealWorldRoads(
  roads: RealWorldRoad[],
  sampleTerrainZ: (x: number, y: number) => number,
): RealWorldRoadsRig {
  const group = new THREE.Group()
  group.name = 'RealWorldRoads'

  const labelsGroup = new THREE.Group()
  labelsGroup.name = 'RealWorldRoadLabels'
  labelsGroup.visible = false
  group.add(labelsGroup)

  const asphaltAcc = createRibbonAcc()
  const urbanSidewalkAcc = createRibbonAcc()
  const pathAcc = createRibbonAcc()
  const railAcc = createRibbonAcc()

  const bridgePierGeo = new THREE.CylinderGeometry(0.65, 0.85, 1.0, 10)
  const bridgeMat = new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.85, metalness: 0.1 })
  const pierMatrices: THREE.Matrix4[] = []
  const seenLabels = new Set<string>()

  const URBAN_CLASSES = new Set(['primary', 'secondary', 'tertiary', 'residential', 'trunk'])
  const PATH_CLASSES = new Set(['footway', 'path', 'track', 'pedestrian', 'cycleway'])

  for (const r of roads) {
    if (r.tunnel) continue
    if (!r.points || r.points.length < 2) continue

    const width = Math.max(1.8, r.width_m || 6.0)
    const isBridge = Boolean(r.bridge)
    const layerOffset = (r.layer ?? 0) * 0.08

    if (r.class === 'rail' || r.class === 'tram') {
      appendRibbon(railAcc, r.points, width, 0.22 + layerOffset, sampleTerrainZ, isBridge)
    } else if (PATH_CLASSES.has(r.class)) {
      appendRibbon(pathAcc, r.points, width, 0.14 + layerOffset, sampleTerrainZ, isBridge)
    } else {
      const zOff = (isBridge ? 0.05 : 0.18) + layerOffset
      appendRibbon(asphaltAcc, r.points, width, zOff, sampleTerrainZ, isBridge)
      if (URBAN_CLASSES.has(r.class) && !isBridge) {
        appendRibbon(urbanSidewalkAcc, r.points, width + 2.8, 0.11 + layerOffset, sampleTerrainZ, false)
      }
    }

    // Bridge piers down to terrain
    if (isBridge) {
      const dummy = new THREE.Object3D()
      for (let i = 1; i < r.points.length - 1; i++) {
        const [x, y, z] = r.points[i]
        const gz = sampleTerrainZ(x, y)
        const h = z - gz
        if (h > 1.2) {
          dummy.position.set(x, gz + h * 0.5, -y)
          dummy.scale.set(1, h, 1)
          dummy.updateMatrix()
          pierMatrices.push(dummy.matrix.clone())
        }
      }
    }

    // Road label sprite at midpoint (deduplicated by name, capped at 40)
    if (r.name && !seenLabels.has(r.name) && seenLabels.size < 40) {
      seenLabels.add(r.name)
      const mid = r.points[Math.floor(r.points.length / 2)]
      const mz = (isBridge ? mid[2] : sampleTerrainZ(mid[0], mid[1])) + 4.5
      const sprite = makeRoadLabelSprite(r.name)
      sprite.position.set(mid[0], mz, -mid[1])
      labelsGroup.add(sprite)
    }
  }

  const sharedSun = { value: new THREE.Vector3(0.5, 0.75, 0.4).normalize() }
  const sharedNight = { value: 0.0 }

  const asphaltMat = new THREE.ShaderMaterial({
    name: 'RealWorldAsphalt',
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
    uniforms: {
      uSunDir: sharedSun,
      uNightFactor: sharedNight,
    },
    vertexShader: /* glsl */ `
      attribute float aWidth;
      varying vec2 vUv;
      varying float vWidth;
      void main() {
        vUv = uv;
        vWidth = aWidth;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uSunDir;
      uniform float uNightFactor;
      varying vec2 vUv;
      varying float vWidth;
      void main() {
        float light = mix(0.45 + 0.55 * max(uSunDir.y, 0.0), 0.22, uNightFactor);
        vec3 asphalt = vec3(0.14, 0.15, 0.17);
        // Solid white edge markings
        float edge = step(abs(vUv.x - 0.06), 0.022) + step(abs(vUv.x - 0.94), 0.022);
        // Center dashed line for multi-lane roads (>= 6m wide)
        float dash = step(0.45, fract(vUv.y * 0.12));
        float center = vWidth >= 6.0 ? step(abs(vUv.x - 0.5), 0.018) * dash : 0.0;
        vec3 col = asphalt;
        col = mix(col, vec3(0.86, 0.87, 0.88), clamp(edge * 0.75, 0.0, 1.0));
        col = mix(col, vec3(0.95, 0.78, 0.22), clamp(center * 0.85, 0.0, 1.0));
        col *= light;
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  })

  const sidewalkMat = new THREE.MeshStandardMaterial({
    color: 0x737880,
    roughness: 0.92,
    metalness: 0.02,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  })

  const pathMat = new THREE.MeshStandardMaterial({
    color: 0x8a7961,
    roughness: 0.95,
    metalness: 0.0,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  })

  const railMat = new THREE.ShaderMaterial({
    name: 'RealWorldRail',
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
    uniforms: {
      uSunDir: sharedSun,
      uNightFactor: sharedNight,
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uSunDir;
      uniform float uNightFactor;
      varying vec2 vUv;
      void main() {
        float light = mix(0.45 + 0.55 * max(uSunDir.y, 0.0), 0.2, uNightFactor);
        vec3 ballast = vec3(0.28, 0.26, 0.24);
        float sleeper = step(0.62, fract(vUv.y * 1.4)) * step(0.15, vUv.x) * step(vUv.x, 0.85);
        float rails = step(abs(vUv.x - 0.32), 0.03) + step(abs(vUv.x - 0.68), 0.03);
        vec3 col = mix(ballast, vec3(0.18, 0.14, 0.11), sleeper * 0.7);
        col = mix(col, vec3(0.68, 0.72, 0.78), clamp(rails, 0.0, 1.0));
        gl_FragColor = vec4(col * light, 1.0);
      }
    `,
  })

  const disposables: (THREE.BufferGeometry | THREE.Material)[] = [
    asphaltMat,
    sidewalkMat,
    pathMat,
    railMat,
    bridgePierGeo,
    bridgeMat,
  ]

  const addRibbonMesh = (acc: RibbonAcc, mat: THREE.Material, name: string) => {
    const geo = finalizeRibbonGeo(acc)
    if (!geo) return
    const mesh = new THREE.Mesh(geo, mat)
    mesh.receiveShadow = true
    mesh.name = name
    group.add(mesh)
    disposables.push(geo)
  }

  addRibbonMesh(urbanSidewalkAcc, sidewalkMat, 'RealWorldSidewalks')
  addRibbonMesh(asphaltAcc, asphaltMat, 'RealWorldAsphaltRoads')
  addRibbonMesh(pathAcc, pathMat, 'RealWorldPaths')
  addRibbonMesh(railAcc, railMat, 'RealWorldRails')

  if (pierMatrices.length > 0) {
    const piers = new THREE.InstancedMesh(bridgePierGeo, bridgeMat, pierMatrices.length)
    pierMatrices.forEach((m, i) => piers.setMatrixAt(i, m))
    piers.instanceMatrix.needsUpdate = true
    piers.castShadow = true
    piers.receiveShadow = true
    group.add(piers)
  }

  return {
    group,
    labelsGroup,
    setSunDir: (dir: THREE.Vector3) => {
      sharedSun.value.copy(dir).normalize()
    },
    setNightFactor: (night: number) => {
      sharedNight.value = night
    },
    setLabelsVisible: (visible: boolean) => {
      labelsGroup.visible = visible
    },
    dispose: () => {
      for (const d of disposables) d.dispose()
      labelsGroup.traverse((obj) => {
        if (obj instanceof THREE.Sprite) {
          obj.material.map?.dispose()
          obj.material.dispose()
        }
      })
    },
  }
}
