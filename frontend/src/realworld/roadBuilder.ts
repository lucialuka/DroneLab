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

interface SolidAcc {
  positions: number[]
  normals: number[]
}

function createSolidAcc(): SolidAcc {
  return { positions: [], normals: [] }
}

function pushSolidQuad(
  acc: SolidAcc,
  p0: [number, number, number],
  p1: [number, number, number],
  p2: [number, number, number],
  p3: [number, number, number],
  n: [number, number, number],
) {
  acc.positions.push(...p0, ...p1, ...p2, ...p0, ...p2, ...p3)
  acc.normals.push(...n, ...n, ...n, ...n, ...n, ...n)
}

function appendSolidStrip(
  acc: SolidAcc,
  points: [number, number, number][],
  leftOffsetM: number,
  rightOffsetM: number,
  zBottomOffset: number,
  zTopOffset: number,
  sampleTerrainZ: (x: number, y: number) => number,
  usePointZ: boolean,
  includeTop = true,
  includeBottom = true,
) {
  if (points.length < 2) return
  const ltPts: [number, number, number][] = []
  const rtPts: [number, number, number][] = []
  const lbPts: [number, number, number][] = []
  const rbPts: [number, number, number][] = []
  const leftNormals: [number, number, number][] = []
  const tanVectors: [number, number, number][] = []

  for (let i = 0; i < points.length; i++) {
    const [x, y, pz] = points[i]
    const prev = points[Math.max(0, i - 1)]
    const next = points[Math.min(points.length - 1, i + 1)]
    let tx = next[0] - prev[0]
    let ty = next[1] - prev[1]
    const tl = Math.hypot(tx, ty) || 1
    tx /= tl
    ty /= tl
    const nx = -ty
    const ny = tx

    const baseZ = usePointZ ? pz : sampleTerrainZ(x, y)
    const zTop = baseZ + zTopOffset
    const zBot = baseZ + zBottomOffset
    ltPts.push([x + nx * leftOffsetM, zTop, -(y + ny * leftOffsetM)])
    rtPts.push([x + nx * rightOffsetM, zTop, -(y + ny * rightOffsetM)])
    lbPts.push([x + nx * leftOffsetM, zBot, -(y + ny * leftOffsetM)])
    rbPts.push([x + nx * rightOffsetM, zBot, -(y + ny * rightOffsetM)])
    leftNormals.push([nx, 0, -ny])
    tanVectors.push([tx, 0, -ty])
  }

  for (let i = 0; i < points.length - 1; i++) {
    const nL = leftNormals[i]
    const nR: [number, number, number] = [-nL[0], 0, -nL[2]]
    if (includeTop) {
      pushSolidQuad(acc, ltPts[i], rtPts[i], rtPts[i + 1], ltPts[i + 1], [0, 1, 0])
    }
    if (includeBottom) {
      pushSolidQuad(acc, lbPts[i], lbPts[i + 1], rbPts[i + 1], rbPts[i], [0, -1, 0])
    }
    // Left fascia face (outward left)
    pushSolidQuad(acc, lbPts[i], ltPts[i], ltPts[i + 1], lbPts[i + 1], nL)
    // Right fascia face (outward right)
    pushSolidQuad(acc, rbPts[i], rbPts[i + 1], rtPts[i + 1], rtPts[i], nR)
  }

  // Start cap (faces -tangent) and end cap (faces +tangent)
  const t0 = tanVectors[0]
  pushSolidQuad(acc, rbPts[0], lbPts[0], ltPts[0], rtPts[0], [-t0[0], 0, -t0[2]])
  const last = points.length - 1
  const tN = tanVectors[last]
  pushSolidQuad(acc, lbPts[last], rbPts[last], rtPts[last], ltPts[last], tN)
}

function finalizeSolidGeo(acc: SolidAcc): THREE.BufferGeometry | null {
  if (acc.positions.length === 0) return null
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.Float32BufferAttribute(acc.positions, 3))
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(acc.normals, 3))
  geo.computeBoundingSphere()
  return geo
}

function appendCrosswalkQuad(
  acc: RibbonAcc,
  cx: number,
  cy: number,
  tx: number,
  ty: number,
  widthM: number,
  lengthM: number,
  z: number,
) {
  const halfW = widthM * 0.46
  const halfL = lengthM * 0.5
  const nx = -ty
  const ny = tx
  const l0: [number, number, number] = [cx - tx * halfL + nx * halfW, z, -(cy - ty * halfL + ny * halfW)]
  const r0: [number, number, number] = [cx - tx * halfL - nx * halfW, z, -(cy - ty * halfL - ny * halfW)]
  const r1: [number, number, number] = [cx + tx * halfL - nx * halfW, z, -(cy + ty * halfL - ny * halfW)]
  const l1: [number, number, number] = [cx + tx * halfL + nx * halfW, z, -(cy + ty * halfL + ny * halfW)]
  acc.positions.push(...l0, ...r0, ...r1, ...l0, ...r1, ...l1)
  acc.normals.push(0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0)
  acc.uvs.push(0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1)
  acc.widths.push(widthM, widthM, widthM, widthM, widthM, widthM)
}

function buildCrosswalks(
  roads: RealWorldRoad[],
  crosswalkAcc: RibbonAcc,
  sampleTerrainZ: (x: number, y: number) => number,
) {
  const PATH_CLASSES = new Set(['footway', 'path', 'track', 'pedestrian', 'cycleway', 'steps'])
  const NON_DRIVABLE = new Set(['rail', 'tram', ...PATH_CLASSES])

  interface DrivableSeg {
    roadId: string
    x0: number
    y0: number
    x1: number
    y1: number
    len: number
    tx: number
    ty: number
    widthM: number
    layerOffset: number
  }

  const segs: DrivableSeg[] = []
  const CELL = 20
  const grid = new Map<string, DrivableSeg[]>()
  const insertSeg = (s: DrivableSeg) => {
    const minCx = Math.floor(Math.min(s.x0, s.x1) / CELL)
    const maxCx = Math.floor(Math.max(s.x0, s.x1) / CELL)
    const minCy = Math.floor(Math.min(s.y0, s.y1) / CELL)
    const maxCy = Math.floor(Math.max(s.y0, s.y1) / CELL)
    for (let cx = minCx; cx <= maxCx; cx++) {
      for (let cy = minCy; cy <= maxCy; cy++) {
        const k = `${cx},${cy}`
        let arr = grid.get(k)
        if (!arr) {
          arr = []
          grid.set(k, arr)
        }
        arr.push(s)
      }
    }
  }

  for (const r of roads) {
    if (r.tunnel || r.bridge || NON_DRIVABLE.has(r.class) || r.drivable === false) continue
    if (!r.points || r.points.length < 2) continue
    const widthM = Math.max(4.0, r.width_m || 6.0)
    const layerOffset = (r.layer ?? 0) * 0.08
    for (let i = 0; i < r.points.length - 1; i++) {
      const a = r.points[i]
      const b = r.points[i + 1]
      const dx = b[0] - a[0]
      const dy = b[1] - a[1]
      const len = Math.hypot(dx, dy)
      if (len < 1.5) continue
      const s: DrivableSeg = {
        roadId: r.id,
        x0: a[0],
        y0: a[1],
        x1: b[0],
        y1: b[1],
        len,
        tx: dx / len,
        ty: dy / len,
        widthM,
        layerOffset,
      }
      segs.push(s)
      insertSeg(s)
    }
  }

  if (segs.length === 0) return

  const placedKeys = new Set<string>()
  let count = 0
  const MAX_CROSSWALKS = 360
  const tryPlace = (cx: number, cy: number, tx: number, ty: number, widthM: number, layerOffset: number) => {
    if (count >= MAX_CROSSWALKS) return
    const key = `${Math.round(cx / 7)},${Math.round(cy / 7)}`
    if (placedKeys.has(key)) return
    placedKeys.add(key)
    const z = sampleTerrainZ(cx, cy) + 0.215 + layerOffset
    appendCrosswalkQuad(crosswalkAcc, cx, cy, tx, ty, widthM, 2.8, z)
    count++
  }

  // 1. Pedestrian / footway / cycleway crossings onto drivable roads
  for (const r of roads) {
    if (r.tunnel || r.bridge || !PATH_CLASSES.has(r.class) || !r.points || r.points.length < 2) continue
    for (let i = 0; i < r.points.length; i++) {
      if (count >= MAX_CROSSWALKS) break
      const pt = r.points[i]
      const k = `${Math.floor(pt[0] / CELL)},${Math.floor(pt[1] / CELL)}`
      const near = grid.get(k)
      if (!near) continue
      for (const s of near) {
        const vx = pt[0] - s.x0
        const vy = pt[1] - s.y0
        const proj = vx * s.tx + vy * s.ty
        if (proj < 1.2 || proj > s.len - 1.2) continue
        const px = s.x0 + s.tx * proj
        const py = s.y0 + s.ty * proj
        const dist = Math.hypot(pt[0] - px, pt[1] - py)
        if (dist <= s.widthM * 0.55 + 1.8) {
          tryPlace(px, py, s.tx, s.ty, s.widthM, s.layerOffset)
          break
        }
      }
    }
  }

  // 2. Road-to-road intersections (placed ~halfWidth + 2m back along approach segments)
  const nodeRoads = new Map<string, Set<string>>()
  for (const s of segs) {
    for (const [nx, ny] of [
      [s.x0, s.y0],
      [s.x1, s.y1],
    ]) {
      const nk = `${Math.round(nx / 2.5)},${Math.round(ny / 2.5)}`
      let set = nodeRoads.get(nk)
      if (!set) {
        set = new Set<string>()
        nodeRoads.set(nk, set)
      }
      set.add(s.roadId)
    }
  }

  for (const s of segs) {
    if (count >= MAX_CROSSWALKS) break
    if (s.len < 9.5) continue
    const k0 = `${Math.round(s.x0 / 2.5)},${Math.round(s.y0 / 2.5)}`
    const k1 = `${Math.round(s.x1 / 2.5)},${Math.round(s.y1 / 2.5)}`
    const inset = Math.min(s.len * 0.35, s.widthM * 0.5 + 2.2)
    if ((nodeRoads.get(k0)?.size ?? 0) >= 2) {
      tryPlace(s.x0 + s.tx * inset, s.y0 + s.ty * inset, s.tx, s.ty, s.widthM, s.layerOffset)
    }
    if ((nodeRoads.get(k1)?.size ?? 0) >= 2) {
      tryPlace(s.x1 - s.tx * inset, s.y1 - s.ty * inset, s.tx, s.ty, s.widthM, s.layerOffset)
    }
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
  const crosswalkAcc = createRibbonAcc()
  const pathAcc = createRibbonAcc()
  const railAcc = createRibbonAcc()
  const bridgeDeckAcc = createSolidAcc()
  const bridgeRailingAcc = createSolidAcc()

  const bridgePierGeo = new THREE.CylinderGeometry(0.65, 0.85, 1.0, 10)
  const bridgeMat = new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.85, metalness: 0.1 })
  const bridgeDeckMat = new THREE.MeshStandardMaterial({ color: 0x5c6673, roughness: 0.88, metalness: 0.08 })
  const bridgeRailMat = new THREE.MeshStandardMaterial({ color: 0x8e98a6, roughness: 0.68, metalness: 0.24 })
  const pierMatrices: THREE.Matrix4[] = []
  const seenLabels = new Set<string>()

  const URBAN_CLASSES = new Set(['primary', 'secondary', 'tertiary', 'residential', 'trunk'])
  const PATH_CLASSES = new Set(['footway', 'path', 'track', 'pedestrian', 'cycleway', 'steps'])

  for (const r of roads) {
    if (r.tunnel) continue
    if (!r.points || r.points.length < 2) continue

    const width = Math.max(1.8, r.width_m || 6.0)
    const isBridge = Boolean(r.bridge)
    const layerOffset = (r.layer ?? 0) * 0.08
    const deckThickness = isBridge ? Math.max(0.8, Math.min(3.0, r.deck_thickness_m ?? 1.2)) : 0

    if (r.class === 'rail' || r.class === 'tram') {
      appendRibbon(railAcc, r.points, width, 0.22 + layerOffset, sampleTerrainZ, isBridge)
    } else if (PATH_CLASSES.has(r.class)) {
      appendRibbon(pathAcc, r.points, width, 0.14 + layerOffset, sampleTerrainZ, isBridge)
    } else {
      const zOff = (isBridge ? 0.05 : 0.18) + layerOffset
      appendRibbon(asphaltAcc, r.points, width, zOff, sampleTerrainZ, isBridge)
      if (URBAN_CLASSES.has(r.class) && !isBridge) {
        appendRibbon(urbanSidewalkAcc, r.points, width + 3.0, 0.11 + layerOffset, sampleTerrainZ, false)
      }
    }

    // Bridge 3D deck underside slab, side girders, parapet railings, and support piers
    if (isBridge) {
      const zTopOff = 0.04 + layerOffset
      const zBotOff = zTopOff - deckThickness
      const halfW = width * 0.5
      // Underside slab + side fascia girders slightly wider than asphalt ribbon
      appendSolidStrip(
        bridgeDeckAcc,
        r.points,
        halfW + 0.35,
        -(halfW + 0.35),
        zBotOff,
        zTopOff,
        sampleTerrainZ,
        true,
        false,
        true,
      )
      // Left & right solid parapet railings
      const railW = 0.28
      const railH = 1.05
      appendSolidStrip(
        bridgeRailingAcc,
        r.points,
        halfW + 0.35,
        halfW + 0.35 - railW,
        zTopOff - 0.05,
        zTopOff + railH,
        sampleTerrainZ,
        true,
        true,
        false,
      )
      appendSolidStrip(
        bridgeRailingAcc,
        r.points,
        -(halfW + 0.35 - railW),
        -(halfW + 0.35),
        zTopOff - 0.05,
        zTopOff + railH,
        sampleTerrainZ,
        true,
        true,
        false,
      )

      const dummy = new THREE.Object3D()
      for (let i = 1; i < r.points.length - 1; i++) {
        const [x, y, z] = r.points[i]
        const gz = sampleTerrainZ(x, y)
        const slabBottom = z + zBotOff
        const h = slabBottom - gz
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

  // Build zebra crosswalks near intersections and pedestrian links
  buildCrosswalks(roads, crosswalkAcc, sampleTerrainZ)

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

  const sidewalkMat = new THREE.ShaderMaterial({
    name: 'RealWorldSidewalk',
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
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
        float light = mix(0.48 + 0.52 * max(uSunDir.y, 0.0), 0.24, uNightFactor);
        vec3 concrete = vec3(0.47, 0.49, 0.53);
        // Subtle paving slab expansion joints along sidewalk
        float joint = 1.0 - smoothstep(0.02, 0.055, abs(fract(vUv.y * 0.45) - 0.5));
        concrete *= (1.0 - joint * 0.08);
        // Crisp curb contrast near the asphalt edge and outer sidewalk border
        float edgeDist = min(vUv.x, 1.0 - vUv.x) * vWidth;
        float curbBevel = 1.0 - smoothstep(0.08, 0.26, abs(edgeDist - 1.48));
        float outerLip = 1.0 - smoothstep(0.02, 0.14, edgeDist);
        vec3 col = mix(concrete, vec3(0.66, 0.68, 0.71), clamp(curbBevel * 0.68, 0.0, 1.0));
        col = mix(col, vec3(0.28, 0.30, 0.34), clamp(outerLip * 0.55, 0.0, 1.0));
        gl_FragColor = vec4(col * light, 1.0);
      }
    `,
  })

  const crosswalkMat = new THREE.ShaderMaterial({
    name: 'RealWorldCrosswalk',
    transparent: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -3,
    polygonOffsetUnits: -3,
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
        float stripeCount = max(4.0, floor(vWidth * 0.9));
        float f = fract(vUv.x * stripeCount);
        float stripe = smoothstep(0.18, 0.24, f) * (1.0 - smoothstep(0.76, 0.82, f));
        float endFade = smoothstep(0.04, 0.10, vUv.y) * (1.0 - smoothstep(0.90, 0.96, vUv.y));
        float alpha = stripe * endFade * 0.86;
        if (alpha < 0.02) discard;
        float light = mix(0.55 + 0.45 * max(uSunDir.y, 0.0), 0.30, uNightFactor);
        vec3 col = vec3(0.92, 0.93, 0.94) * light;
        gl_FragColor = vec4(col, alpha);
      }
    `,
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
    crosswalkMat,
    pathMat,
    railMat,
    bridgePierGeo,
    bridgeMat,
    bridgeDeckMat,
    bridgeRailMat,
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
  addRibbonMesh(crosswalkAcc, crosswalkMat, 'RealWorldCrosswalks')
  addRibbonMesh(pathAcc, pathMat, 'RealWorldPaths')
  addRibbonMesh(railAcc, railMat, 'RealWorldRails')

  const deckGeo = finalizeSolidGeo(bridgeDeckAcc)
  if (deckGeo) {
    const deckMesh = new THREE.Mesh(deckGeo, bridgeDeckMat)
    deckMesh.castShadow = true
    deckMesh.receiveShadow = true
    deckMesh.name = 'RealWorldBridgeDecks'
    group.add(deckMesh)
    disposables.push(deckGeo)
  }

  const railGeo = finalizeSolidGeo(bridgeRailingAcc)
  if (railGeo) {
    const railMesh = new THREE.Mesh(railGeo, bridgeRailMat)
    railMesh.castShadow = true
    railMesh.receiveShadow = true
    railMesh.name = 'RealWorldBridgeRailings'
    group.add(railMesh)
    disposables.push(railGeo)
  }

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
