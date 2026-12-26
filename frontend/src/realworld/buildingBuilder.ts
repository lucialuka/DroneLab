/**
 * Real-world building geometry & procedural façade renderer:
 * - Earcut triangulation via THREE.ShapeUtils.triangulateShape honoring holes
 * - Extruded walls from base_z + min_height to eaves height
 * - Real roof shapes: flat (with parapet), gabled, hipped, pyramidal, skillion, dome, round, gambrel, mansard
 * - Oriented Minimum Bounding Rectangle (OMBR) ridge heuristics for roof orientation
 * - building:part children supported
 * - Merged spatial chunks by material class for 60 FPS with thousands of buildings
 * - Procedural window grid shader (keyed by levels + edge length, lit at night, glass reflection, ground AO)
 */

import * as THREE from 'three'
import type { ShaderMode } from '@/types/dronelab'
import type {
  RealWorldBuilding,
  RealWorldBuildingPart,
  RealWorldQuality,
} from '@/types/realworld'
import { createCadShaderMaterial } from '@/components/Viewport3D/Shaders'

export interface TriangulatedFootprint {
  vertices: [number, number][]
  triangles: [number, number, number][]
}

/**
 * Pure footprint triangulation honoring holes using THREE.ShapeUtils.triangulateShape (earcut).
 * Exported so unit self-checks can verify hole triangulation directly.
 */
export function triangulateFootprintWithHoles(
  outer: [number, number][],
  holes: [number, number][][] = [],
): TriangulatedFootprint {
  const cleanRing = (ring: [number, number][]): THREE.Vector2[] => {
    const pts: THREE.Vector2[] = []
    for (const [x, y] of ring) {
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue
      if (pts.length > 0 && Math.hypot(pts[pts.length - 1].x - x, pts[pts.length - 1].y - y) < 1e-4) {
        continue
      }
      pts.push(new THREE.Vector2(x, y))
    }
    if (pts.length > 2 && pts[0].distanceTo(pts[pts.length - 1]) < 1e-4) {
      pts.pop()
    }
    return pts
  }

  const contour = cleanRing(outer)
  if (contour.length < 3) return { vertices: [], triangles: [] }

  // Ensure outer contour is CCW in 2D (x, y)
  if (THREE.ShapeUtils.isClockWise(contour)) {
    contour.reverse()
  }

  const cleanHoles: THREE.Vector2[][] = []
  for (const h of holes ?? []) {
    const ch = cleanRing(h)
    if (ch.length < 3) continue
    // Holes should be CW
    if (!THREE.ShapeUtils.isClockWise(ch)) {
      ch.reverse()
    }
    cleanHoles.push(ch)
  }

  const faces = THREE.ShapeUtils.triangulateShape(contour, cleanHoles)
  const allPts: [number, number][] = contour.map((p) => [p.x, p.y])
  for (const h of cleanHoles) {
    for (const p of h) allPts.push([p.x, p.y])
  }
  const triangles: [number, number, number][] = faces.map((f) => [f[0], f[1], f[2]])
  return { vertices: allPts, triangles }
}

/**
 * Compute an Oriented Minimum Bounding Rectangle (OMBR) for a 2D polygon using edge directions.
 * Returns center, major axis unit vector (along longest side), minor axis, half-extents.
 */
export function computeOMBR(ring: [number, number][]): {
  cx: number
  cy: number
  major: [number, number]
  minor: [number, number]
  halfMajor: number
  halfMinor: number
} {
  let bestArea = Infinity
  let best = {
    cx: 0,
    cy: 0,
    major: [1, 0] as [number, number],
    minor: [0, 1] as [number, number],
    halfMajor: 1,
    halfMinor: 1,
  }
  const n = ring.length
  if (n < 3) return best

  for (let i = 0; i < n; i++) {
    const a = ring[i]
    const b = ring[(i + 1) % n]
    const dx = b[0] - a[0]
    const dy = b[1] - a[1]
    const len = Math.hypot(dx, dy)
    if (len < 1e-4) continue
    const ux = dx / len
    const uy = dy / len
    const vx = -uy
    const vy = ux

    let minU = Infinity
    let maxU = -Infinity
    let minV = Infinity
    let maxV = -Infinity
    for (const [x, y] of ring) {
      const pu = x * ux + y * uy
      const pv = x * vx + y * vy
      if (pu < minU) minU = pu
      if (pu > maxU) maxU = pu
      if (pv < minV) minV = pv
      if (pv > maxV) maxV = pv
    }
    const spanU = maxU - minU
    const spanV = maxV - minV
    const area = spanU * spanV
    if (area < bestArea) {
      bestArea = area
      const midU = (minU + maxU) * 0.5
      const midV = (minV + maxV) * 0.5
      const cx = midU * ux + midV * vx
      const cy = midU * uy + midV * vy
      if (spanU >= spanV) {
        best = {
          cx,
          cy,
          major: [ux, uy],
          minor: [vx, vy],
          halfMajor: Math.max(0.25, spanU * 0.5),
          halfMinor: Math.max(0.25, spanV * 0.5),
        }
      } else {
        best = {
          cx,
          cy,
          major: [vx, vy],
          minor: [-ux, -uy],
          halfMajor: Math.max(0.25, spanV * 0.5),
          halfMinor: Math.max(0.25, spanU * 0.5),
        }
      }
    }
  }
  return best
}

interface GeometryAccumulator {
  positions: number[]
  normals: number[]
  uvs: number[]
  colors: number[]
  extras: number[] // [levels, buildingSeed, isRoof, aoFactor]
}

function createAcc(): GeometryAccumulator {
  return { positions: [], normals: [], uvs: [], colors: [], extras: [] }
}

function pushTri(
  acc: GeometryAccumulator,
  a: [number, number, number],
  b: [number, number, number],
  c: [number, number, number],
  uva: [number, number],
  uvb: [number, number],
  uvc: [number, number],
  col: THREE.Color,
  extraA: [number, number, number, number],
  extraB: [number, number, number, number],
  extraC: [number, number, number, number],
) {
  const abx = b[0] - a[0]
  const aby = b[1] - a[1]
  const abz = b[2] - a[2]
  const acx = c[0] - a[0]
  const acy = c[1] - a[1]
  const acz = c[2] - a[2]
  let nx = aby * acz - abz * acy
  let ny = abz * acx - abx * acz
  let nz = abx * acy - aby * acx
  const nl = Math.hypot(nx, ny, nz) || 1
  nx /= nl
  ny /= nl
  nz /= nl

  acc.positions.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2])
  acc.normals.push(nx, ny, nz, nx, ny, nz, nx, ny, nz)
  acc.uvs.push(uva[0], uva[1], uvb[0], uvb[1], uvc[0], uvc[1])
  acc.colors.push(col.r, col.g, col.b, col.r, col.g, col.b, col.r, col.g, col.b)
  acc.extras.push(...extraA, ...extraB, ...extraC)
}

function pushQuad(
  acc: GeometryAccumulator,
  p0: [number, number, number],
  p1: [number, number, number],
  p2: [number, number, number],
  p3: [number, number, number],
  uv0: [number, number],
  uv1: [number, number],
  uv2: [number, number],
  uv3: [number, number],
  col: THREE.Color,
  e0: [number, number, number, number],
  e1: [number, number, number, number],
  e2: [number, number, number, number],
  e3: [number, number, number, number],
) {
  pushTri(acc, p0, p1, p2, uv0, uv1, uv2, col, e0, e1, e2)
  pushTri(acc, p0, p2, p3, uv0, uv2, uv3, col, e0, e2, e3)
}

function hashStr(s: string): number {
  let h = 2166136261
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i)
    h = Math.imul(h, 16777619)
  }
  return ((h >>> 0) % 1000) / 1000
}

function classifyMaterial(mat?: string | null): 'glass' | 'brick' | 'concrete' | 'plaster' {
  const m = (mat ?? '').toLowerCase()
  if (m.includes('glass') || m.includes('mirror')) return 'glass'
  if (m.includes('brick') || m.includes('terracotta') || m.includes('clinker')) return 'brick'
  if (m.includes('concrete') || m.includes('metal') || m.includes('steel') || m.includes('stone'))
    return 'concrete'
  return 'plaster'
}

function defaultWallColor(kind: string, matClass: string): string {
  if (matClass === 'glass') return '#7fa3bf'
  if (matClass === 'brick') return '#a65e4c'
  if (kind === 'industrial' || kind === 'warehouse') return '#9ba3ac'
  if (kind === 'commercial' || kind === 'office') return '#b8c2cc'
  if (kind === 'apartments' || kind === 'residential' || kind === 'house') return '#d4c9b8'
  return '#c5c0b7'
}

function defaultRoofColor(shape: string, roofMat?: string | null): string {
  const m = (roofMat ?? '').toLowerCase()
  if (m.includes('tile') || m.includes('terracotta')) return '#8c4938'
  if (m.includes('slate')) return '#424b57'
  if (m.includes('metal') || m.includes('copper')) return '#5f6f7a'
  if (shape === 'gabled' || shape === 'hipped') return '#78463a'
  return '#565d66'
}

/**
 * Append a single building or building:part into wall & roof accumulators.
 * ENU [x, y, z] -> Three.js [x, z, -y].
 */
function appendBuildingPart(
  part: RealWorldBuildingPart,
  seed: number,
  wallAcc: GeometryAccumulator,
  roofAcc: GeometryAccumulator,
  collisionEdges: number[],
) {
  const outer = part.footprint
  if (!outer || outer.length < 3) return
  const holes = part.holes ?? []

  const minH = Math.max(0, part.min_height ?? 0)
  const totalH = Math.max(minH + 2.5, part.height ?? 10)
  const roofShape = (part.roof?.shape ?? 'flat').toLowerCase()
  const rawRoofH = part.roof?.height ?? (roofShape === 'flat' ? 0.8 : Math.min(5.0, (totalH - minH) * 0.28))
  const roofH =
    roofShape === 'flat'
      ? Math.min(1.4, Math.max(0.3, rawRoofH))
      : Math.min(Math.max(1.2, rawRoofH), (totalH - minH) * 0.55)

  const zBottom = part.base_z + minH
  const zTop = part.base_z + totalH
  const zEaves = roofShape === 'flat' ? zTop : Math.max(zBottom + 2.0, zTop - roofH)
  const levels = Math.max(1, part.levels ?? Math.round((zEaves - zBottom) / 3.2))

  const matClass = classifyMaterial(part.material)
  const wallCol = new THREE.Color(part.colour || defaultWallColor(part.kind, matClass))
  const roofCol = new THREE.Color(part.roof?.colour || defaultRoofColor(roofShape, part.roof?.material))

  // Helper: ENU (x, y, z) -> Three.js [x, z, -y]
  const to3 = (x: number, y: number, z: number): [number, number, number] => [x, z, -y]

  // 1. Extrude outer ring & hole rings walls
  const extrudeRing = (ring: [number, number][], isHole: boolean) => {
    const clean = ring.slice()
    const vec2s = clean.map(([x, y]) => new THREE.Vector2(x, y))
    const cw = THREE.ShapeUtils.isClockWise(vec2s)
    // Outer ring should be CCW so outward normal points out; hole should be CW so normal points into courtyard
    if (!isHole && cw) clean.reverse()
    if (isHole && !cw) clean.reverse()

    let edgeAccum = 0
    const wallH = Math.max(0.5, zEaves - zBottom)
    for (let i = 0; i < clean.length; i++) {
      const a = clean[i]
      const b = clean[(i + 1) % clean.length]
      const edgeLen = Math.hypot(b[0] - a[0], b[1] - a[1])
      if (edgeLen < 0.05) continue

      // In Three.js [x, z, -y], CCW in (x,y) becomes CW viewed from +Y, so swap a/b for outward-facing front winding
      const p0 = to3(a[0], a[1], zBottom)
      const p1 = to3(b[0], b[1], zBottom)
      const p2 = to3(b[0], b[1], zEaves)
      const p3 = to3(a[0], a[1], zEaves)

      const u0 = edgeAccum
      const u1 = edgeAccum + edgeLen
      edgeAccum = u1

      pushQuad(
        wallAcc,
        p0,
        p1,
        p2,
        p3,
        [u0, 0],
        [u1, 0],
        [u1, wallH],
        [u0, wallH],
        wallCol,
        [levels, seed, 0, 0.55],
        [levels, seed, 0, 0.55],
        [levels, seed, 0, 1.0],
        [levels, seed, 0, 1.0],
      )

      // Collision prism wireframe edges (only outer ring)
      if (!isHole) {
        collisionEdges.push(...p0, ...p1, ...p3, ...p2, ...p0, ...p3)
      }
    }
  }

  extrudeRing(outer, false)
  for (const h of holes) extrudeRing(h, true)

  // 2. Build Roof Geometry
  const tri = triangulateFootprintWithHoles(outer, holes)
  const hasHoles = holes.length > 0

  const addFlatCap = (zCap: number, targetAcc: GeometryAccumulator, col: THREE.Color) => {
    for (const [i0, i1, i2] of tri.triangles) {
      const a = tri.vertices[i0]
      const b = tri.vertices[i1]
      const c = tri.vertices[i2]
      // Note: [x, z, -y] mirrors Y->-Z, so reverse triangle winding to point normal +Y
      pushTri(
        targetAcc,
        to3(a[0], a[1], zCap),
        to3(c[0], c[1], zCap),
        to3(b[0], b[1], zCap),
        [a[0] * 0.1, a[1] * 0.1],
        [c[0] * 0.1, c[1] * 0.1],
        [b[0] * 0.1, b[1] * 0.1],
        col,
        [1, seed, 1, 1.0],
        [1, seed, 1, 1.0],
        [1, seed, 1, 1.0],
      )
    }
  }

  if (roofShape === 'flat' || (hasHoles && roofShape !== 'hipped')) {
    // Flat roof with subtle perimeter parapet lip
    addFlatCap(zEaves - 0.15, roofAcc, roofCol)
    const parapetH = Math.min(0.95, roofH)
    const parapetCol = wallCol.clone().multiplyScalar(0.88)
    for (let i = 0; i < outer.length; i++) {
      const a = outer[i]
      const b = outer[(i + 1) % outer.length]
      const len = Math.hypot(b[0] - a[0], b[1] - a[1])
      if (len < 0.05) continue
      pushQuad(
        roofAcc,
        to3(a[0], a[1], zEaves - 0.15),
        to3(b[0], b[1], zEaves - 0.15),
        to3(b[0], b[1], zEaves + parapetH),
        to3(a[0], a[1], zEaves + parapetH),
        [0, 0],
        [len * 0.2, 0],
        [len * 0.2, 0.2],
        [0, 0.2],
        parapetCol,
        [1, seed, 1, 0.92],
        [1, seed, 1, 0.92],
        [1, seed, 1, 1.0],
        [1, seed, 1, 1.0],
      )
    }
    return
  }

  const ombr = computeOMBR(outer)
  const { cx, cy, major, minor, halfMajor, halfMinor } = ombr
  const zPeak = zEaves + roofH

  if (roofShape === 'pyramidal') {
    const apex = to3(cx, cy, zPeak)
    for (let i = 0; i < outer.length; i++) {
      const a = outer[i]
      const b = outer[(i + 1) % outer.length]
      pushTri(
        roofAcc,
        to3(a[0], a[1], zEaves),
        to3(b[0], b[1], zEaves),
        apex,
        [0, 0],
        [1, 0],
        [0.5, 1],
        roofCol,
        [1, seed, 1, 0.9],
        [1, seed, 1, 0.9],
        [1, seed, 1, 1.0],
      )
    }
    return
  }

  if (roofShape === 'dome') {
    const rings = 5
    const n = outer.length
    let prevRing: [number, number, number][] = outer.map(([x, y]) => to3(x, y, zEaves))
    for (let r = 1; r <= rings; r++) {
      const frac = r / rings
      const scale = Math.cos(frac * Math.PI * 0.5)
      const z = zEaves + Math.sin(frac * Math.PI * 0.5) * roofH
      const nextRing: [number, number, number][] = outer.map(([x, y]) =>
        to3(cx + (x - cx) * scale, cy + (y - cy) * scale, z),
      )
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n
        if (r === rings) {
          pushTri(
            roofAcc,
            prevRing[i],
            prevRing[j],
            to3(cx, cy, zPeak),
            [0, 0],
            [1, 0],
            [0.5, 1],
            roofCol,
            [1, seed, 1, 0.95],
            [1, seed, 1, 0.95],
            [1, seed, 1, 1.0],
          )
        } else {
          pushQuad(
            roofAcc,
            prevRing[i],
            prevRing[j],
            nextRing[j],
            nextRing[i],
            [0, 0],
            [1, 0],
            [1, 1],
            [0, 1],
            roofCol,
            [1, seed, 1, 0.92],
            [1, seed, 1, 0.92],
            [1, seed, 1, 1.0],
            [1, seed, 1, 1.0],
          )
        }
      }
      prevRing = nextRing
    }
    return
  }

  if (roofShape === 'skillion') {
    // Sloped shed roof along minor axis
    const zAtPt = (x: number, y: number) => {
      const dv = (x - cx) * minor[0] + (y - cy) * minor[1]
      const t = Math.max(0, Math.min(1, (dv + halfMinor) / (2 * halfMinor)))
      return zEaves + t * roofH
    }
    // Roof cap
    for (const [i0, i1, i2] of tri.triangles) {
      const a = tri.vertices[i0]
      const b = tri.vertices[i1]
      const c = tri.vertices[i2]
      pushTri(
        roofAcc,
        to3(a[0], a[1], zAtPt(a[0], a[1])),
        to3(c[0], c[1], zAtPt(c[0], c[1])),
        to3(b[0], b[1], zAtPt(b[0], b[1])),
        [0, 0],
        [1, 0],
        [0.5, 1],
        roofCol,
        [1, seed, 1, 1.0],
        [1, seed, 1, 1.0],
        [1, seed, 1, 1.0],
      )
    }
    // Fill side gable wedges between zEaves and sloped top
    for (let i = 0; i < outer.length; i++) {
      const a = outer[i]
      const b = outer[(i + 1) % outer.length]
      const za = zAtPt(a[0], a[1])
      const zb = zAtPt(b[0], b[1])
      pushQuad(
        wallAcc,
        to3(a[0], a[1], zEaves),
        to3(b[0], b[1], zEaves),
        to3(b[0], b[1], zb),
        to3(a[0], a[1], za),
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
        wallCol,
        [1, seed, 0, 1.0],
        [1, seed, 0, 1.0],
        [1, seed, 0, 1.0],
        [1, seed, 0, 1.0],
      )
    }
    return
  }

  if (roofShape === 'mansard') {
    // Steep outer skirt stepping inward to a flat top deck
    const shrink = 0.72
    const innerRing: [number, number][] = outer.map(([x, y]) => [
      cx + (x - cx) * shrink,
      cy + (y - cy) * shrink,
    ])
    for (let i = 0; i < outer.length; i++) {
      const j = (i + 1) % outer.length
      pushQuad(
        roofAcc,
        to3(outer[i][0], outer[i][1], zEaves),
        to3(outer[j][0], outer[j][1], zEaves),
        to3(innerRing[j][0], innerRing[j][1], zPeak),
        to3(innerRing[i][0], innerRing[i][1], zPeak),
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
        roofCol,
        [1, seed, 1, 0.9],
        [1, seed, 1, 0.9],
        [1, seed, 1, 1.0],
        [1, seed, 1, 1.0],
      )
    }
    const innerTri = triangulateFootprintWithHoles(innerRing)
    const deckCol = roofCol.clone().multiplyScalar(0.82)
    for (const [i0, i1, i2] of innerTri.triangles) {
      const a = innerTri.vertices[i0]
      const b = innerTri.vertices[i1]
      const c = innerTri.vertices[i2]
      pushTri(
        roofAcc,
        to3(a[0], a[1], zPeak),
        to3(c[0], c[1], zPeak),
        to3(b[0], b[1], zPeak),
        [0, 0],
        [1, 0],
        [0.5, 1],
        deckCol,
        [1, seed, 1, 1.0],
        [1, seed, 1, 1.0],
        [1, seed, 1, 1.0],
      )
    }
    return
  }

  // Gabled, Hipped, Gambrel, Round — ridge-based profile along OMBR major axis
  const isHipped = roofShape === 'hipped'
  const ridgeInset = isHipped ? Math.min(halfMajor * 0.7, halfMinor * 0.85) : 0
  const ridgeHalfLen = Math.max(0.2, halfMajor - ridgeInset)

  // Profile cross-section across minor axis (-1..1 -> [offsetRatio, heightRatio])
  let profile: [number, number][]
  if (roofShape === 'round') {
    profile = [
      [-1.0, 0.0],
      [-0.78, 0.62],
      [-0.42, 0.91],
      [0.0, 1.0],
      [0.42, 0.91],
      [0.78, 0.62],
      [1.0, 0.0],
    ]
  } else if (roofShape === 'gambrel') {
    profile = [
      [-1.0, 0.0],
      [-0.58, 0.68],
      [0.0, 1.0],
      [0.58, 0.68],
      [1.0, 0.0],
    ]
  } else {
    profile = [
      [-1.0, 0.0],
      [0.0, 1.0],
      [1.0, 0.0],
    ]
  }

  // For courtyard buildings with hipped roofs, use a gentle inset hipped ring
  if (hasHoles && isHipped) {
    addFlatCap(zEaves + roofH * 0.35, roofAcc, roofCol)
    return
  }

  const ptOnOmbr = (u: number, v: number, z: number): [number, number, number] =>
    to3(cx + major[0] * u + minor[0] * v, cy + major[1] * u + minor[1] * v, z)

  // Extrude roof profile along major axis
  for (let p = 0; p < profile.length - 1; p++) {
    const [v0, h0] = profile[p]
    const [v1, h1] = profile[p + 1]
    const uEnd0 = isHipped && h0 > 0.5 ? ridgeHalfLen : halfMajor
    const uEnd1 = isHipped && h1 > 0.5 ? ridgeHalfLen : halfMajor

    const a = ptOnOmbr(-uEnd0, v0 * halfMinor, zEaves + h0 * roofH)
    const b = ptOnOmbr(uEnd0, v0 * halfMinor, zEaves + h0 * roofH)
    const c = ptOnOmbr(uEnd1, v1 * halfMinor, zEaves + h1 * roofH)
    const d = ptOnOmbr(-uEnd1, v1 * halfMinor, zEaves + h1 * roofH)
    pushQuad(
      roofAcc,
      a,
      b,
      c,
      d,
      [0, 0],
      [halfMajor * 0.25, 0],
      [halfMajor * 0.25, 1],
      [0, 1],
      roofCol,
      [1, seed, 1, 0.92],
      [1, seed, 1, 0.92],
      [1, seed, 1, 1.0],
      [1, seed, 1, 1.0],
    )
  }

  // Close the two gable/hipped end caps
  for (const sign of [-1, 1]) {
    const ridgeEnd = ptOnOmbr(sign * ridgeHalfLen, 0, zPeak)
    const leftEave = ptOnOmbr(sign * halfMajor, -halfMinor, zEaves)
    const rightEave = ptOnOmbr(sign * halfMajor, halfMinor, zEaves)
    const targetAcc = isHipped ? roofAcc : wallAcc
    const capCol = isHipped ? roofCol : wallCol
    if (sign > 0) {
      pushTri(
        targetAcc,
        rightEave,
        leftEave,
        ridgeEnd,
        [0, 0],
        [1, 0],
        [0.5, 1],
        capCol,
        [1, seed, isHipped ? 1 : 0, 0.95],
        [1, seed, isHipped ? 1 : 0, 0.95],
        [1, seed, isHipped ? 1 : 0, 1.0],
      )
    } else {
      pushTri(
        targetAcc,
        leftEave,
        rightEave,
        ridgeEnd,
        [0, 0],
        [1, 0],
        [0.5, 1],
        capCol,
        [1, seed, isHipped ? 1 : 0, 0.95],
        [1, seed, isHipped ? 1 : 0, 0.95],
        [1, seed, isHipped ? 1 : 0, 1.0],
      )
    }
  }
}

function finalizeGeometry(acc: GeometryAccumulator): THREE.BufferGeometry | null {
  if (acc.positions.length === 0) return null
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.Float32BufferAttribute(acc.positions, 3))
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(acc.normals, 3))
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(acc.uvs, 2))
  geo.setAttribute('color', new THREE.Float32BufferAttribute(acc.colors, 3))
  geo.setAttribute('aExtra', new THREE.Float32BufferAttribute(acc.extras, 4))
  geo.computeBoundingSphere()
  return geo
}

function createFacadeMaterial(
  matClass: 'glass' | 'brick' | 'concrete' | 'plaster' | 'roof',
  sharedUniforms: {
    uSunDir: { value: THREE.Vector3 }
    uNightFactor: { value: number }
    uCamPos: { value: THREE.Vector3 }
    uFogColor: { value: THREE.Color }
    uFogDensity: { value: number }
  },
): THREE.ShaderMaterial {
  const matTypeIdx =
    matClass === 'glass'
      ? 1
      : matClass === 'brick'
        ? 2
        : matClass === 'concrete'
          ? 3
          : matClass === 'roof'
            ? 4
            : 0

  return new THREE.ShaderMaterial({
    name: `RealWorldBuilding_${matClass}`,
    vertexColors: true,
    uniforms: {
      uSunDir: sharedUniforms.uSunDir,
      uNightFactor: sharedUniforms.uNightFactor,
      uCamPos: sharedUniforms.uCamPos,
      uFogColor: sharedUniforms.uFogColor,
      uFogDensity: sharedUniforms.uFogDensity,
      uMatType: { value: matTypeIdx },
    },
    vertexShader: /* glsl */ `
      attribute vec4 aExtra;
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      varying vec2 vUv;
      varying vec3 vColor;
      varying vec4 vExtra;
      void main() {
        vUv = uv;
        vColor = color;
        vExtra = aExtra;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uSunDir;
      uniform float uNightFactor;
      uniform vec3 uCamPos;
      uniform vec3 uFogColor;
      uniform float uFogDensity;
      uniform int uMatType;

      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      varying vec2 vUv;
      varying vec3 vColor;
      varying vec4 vExtra;

      float hash21(vec2 p) {
        p = fract(p * vec2(234.34, 435.345));
        p += dot(p, p + 34.23);
        return fract(p.x * p.y);
      }

      void main() {
        vec3 N = normalize(vNormalW);
        vec3 V = normalize(uCamPos - vWorldPos);
        vec3 L = normalize(uSunDir);

        float ndotl = max(dot(N, L), 0.0);
        float skyBounce = 0.5 + 0.5 * N.y;
        float ao = vExtra.w;
        float seed = vExtra.y;
        float isRoof = vExtra.z;

        vec3 baseCol = vColor;
        vec3 emissive = vec3(0.0);
        float specStrength = 0.12;
        float shininess = 24.0;

        if (uMatType == 4 || isRoof > 0.5) {
          // Roof shading with subtle tile/seam variation
          float seam = sin(vUv.x * 16.0) * 0.03 + sin(vUv.y * 12.0) * 0.03;
          baseCol *= (0.95 + seam);
          specStrength = 0.16;
          shininess = 32.0;
        } else {
          // Procedural façade window grid keyed by floor height (~3.2m) and horizontal bay (~2.8m)
          float bayW = uMatType == 1 ? 2.2 : 2.9;
          float floorH = 3.2;
          vec2 cell = vec2(vUv.x / bayW, vUv.y / floorH);
          vec2 id = floor(cell);
          vec2 f = fract(cell);

          float winMarginX = uMatType == 1 ? 0.08 : 0.22;
          float winMarginYBot = uMatType == 1 ? 0.10 : 0.28;
          float winMarginYTop = uMatType == 1 ? 0.08 : 0.16;
          bool inWindow =
            f.x > winMarginX && f.x < (1.0 - winMarginX) &&
            f.y > winMarginYBot && f.y < (1.0 - winMarginYTop) &&
            vUv.y > 2.2; // solid ground-floor plinth

          // Subtle material texture on solid wall
          if (uMatType == 2) {
            // Brick courses
            float brick = step(0.12, fract(vUv.y * 5.0)) * step(0.06, fract(vUv.x * 2.2 + floor(vUv.y * 5.0) * 0.5));
            baseCol *= mix(0.86, 1.04, brick);
          } else if (uMatType == 3) {
            // Concrete panel joints
            float joint = smoothstep(0.02, 0.06, abs(fract(vUv.y / floorH) - 0.5));
            baseCol *= mix(0.88, 1.02, joint);
          }

          if (inWindow) {
            float cellRand = hash21(id + vec2(seed * 71.0, seed * 37.0));
            // Daytime sky reflection inside glass
            vec3 R = reflect(-V, N);
            float skyGrad = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
            vec3 skyRefl = mix(vec3(0.28, 0.36, 0.48), vec3(0.55, 0.72, 0.92), skyGrad);
            vec3 glassTint = mix(vec3(0.12, 0.18, 0.25), skyRefl, uMatType == 1 ? 0.72 : 0.45);
            baseCol = mix(glassTint, baseCol * 0.45, 0.15);
            specStrength = uMatType == 1 ? 0.85 : 0.55;
            shininess = uMatType == 1 ? 96.0 : 64.0;

            // Warm/cool interior lit windows at dusk & night
            float litProb = step(0.42, cellRand);
            float glowMask = smoothstep(0.15, 0.85, uNightFactor) * litProb;
            vec3 warmLight = mix(vec3(1.0, 0.82, 0.52), vec3(0.75, 0.88, 1.0), step(0.78, cellRand));
            emissive = warmLight * glowMask * (0.65 + 0.45 * cellRand);
          }
        }

        // Direct + hemisphere lighting
        vec3 sunCol = mix(vec3(1.0, 0.95, 0.88), vec3(0.32, 0.42, 0.65), uNightFactor);
        vec3 ambCol = mix(vec3(0.42, 0.52, 0.66), vec3(0.09, 0.13, 0.22), uNightFactor);
        vec3 diffuse = baseCol * (ambCol * skyBounce * 0.75 + sunCol * ndotl * mix(0.92, 0.22, uNightFactor));

        vec3 H = normalize(L + V);
        float spec = pow(max(dot(N, H), 0.0), shininess) * specStrength * mix(1.0, 0.25, uNightFactor);

        vec3 col = diffuse * ao + sunCol * spec + emissive;

        // Atmospheric fog
        float dist = length(vWorldPos - uCamPos);
        float fogAmt = 1.0 - exp(-pow(dist * uFogDensity, 2.0));
        col = mix(col, uFogColor, clamp(fogAmt, 0.0, 0.92));

        gl_FragColor = vec4(col, 1.0);
      }
    `,
  })
}

export interface RealWorldBuildingsRig {
  group: THREE.Group
  raycastMeshes: THREE.Mesh[]
  collisionOverlay: THREE.LineSegments | null
  applyShaderMode: (mode: ShaderMode) => void
  setSunDir: (dir: THREE.Vector3) => void
  setNightFactor: (night: number) => void
  setCameraPos: (pos: THREE.Vector3) => void
  setFog: (color: THREE.Color, density: number) => void
  dispose: () => void
}

export function buildRealWorldBuildings(
  buildings: RealWorldBuilding[],
  quality: RealWorldQuality,
): RealWorldBuildingsRig {
  const group = new THREE.Group()
  group.name = 'RealWorldBuildings'

  const sharedUniforms = {
    uSunDir: { value: new THREE.Vector3(0.5, 0.75, 0.4).normalize() },
    uNightFactor: { value: 0.0 },
    uCamPos: { value: new THREE.Vector3() },
    uFogColor: { value: new THREE.Color('#8db4d8') },
    uFogDensity: { value: 0.00035 },
  }

  const materials = {
    glass: createFacadeMaterial('glass', sharedUniforms),
    brick: createFacadeMaterial('brick', sharedUniforms),
    concrete: createFacadeMaterial('concrete', sharedUniforms),
    plaster: createFacadeMaterial('plaster', sharedUniforms),
    roof: createFacadeMaterial('roof', sharedUniforms),
  }

  const contourMat = createCadShaderMaterial('contour')
  const thermalMat = createCadShaderMaterial('thermal')

  // Partition dense cities (>400 buildings) into 250 m x 250 m spatial chunks for frustum culling
  const CHUNK_SIZE = buildings.length > 400 ? 250 : 400
  // For megacities (>1500) or low/medium quality, skip shadow-casting on low structures (<8 m)
  // while preserving full geometry, facades, roofs, parapets, glass reflection, and night windows.
  const skipLowShadows = buildings.length > 1500 || quality === 'low' || quality === 'medium'
  type MatKey = 'glass' | 'brick' | 'concrete' | 'plaster' | 'roof'
  type TierBuckets = Record<MatKey, GeometryAccumulator>
  type ChunkBuckets = { cast: TierBuckets; nocast: TierBuckets }
  const chunks = new Map<string, ChunkBuckets>()
  const collisionEdges: number[] = []

  const createTierBuckets = (): TierBuckets => ({
    glass: createAcc(),
    brick: createAcc(),
    concrete: createAcc(),
    plaster: createAcc(),
    roof: createAcc(),
  })

  const getChunk = (x: number, y: number): ChunkBuckets => {
    const key = `${Math.floor(x / CHUNK_SIZE)},${Math.floor(y / CHUNK_SIZE)}`
    let c = chunks.get(key)
    if (!c) {
      c = {
        cast: createTierBuckets(),
        nocast: createTierBuckets(),
      }
      chunks.set(key, c)
    }
    return c
  }

  for (const b of buildings) {
    if (!b.footprint || b.footprint.length < 3) continue
    const [x0, y0] = b.footprint[0]
    const chunk = getChunk(x0, y0)
    const isLowStructure = skipLowShadows && (b.height ?? 10) < 8.0
    const bucket = isLowStructure ? chunk.nocast : chunk.cast
    const seed = hashStr(b.id)
    const matClass = classifyMaterial(b.material)
    appendBuildingPart(b, seed, bucket[matClass], bucket.roof, collisionEdges)

    if (b.parts && b.parts.length > 0) {
      for (let i = 0; i < b.parts.length; i++) {
        const part = b.parts[i]
        const partLow = skipLowShadows && (part.height ?? 10) < 8.0 && (part.min_height ?? 0) < 8.0
        const partBucket = partLow ? chunk.nocast : chunk.cast
        const pMatClass = classifyMaterial(part.material ?? b.material)
        appendBuildingPart(part, (seed + (i + 1) * 0.17) % 1, partBucket[pMatClass], partBucket.roof, collisionEdges)
      }
    }
  }

  const raycastMeshes: THREE.Mesh[] = []
  const meshEntries: { mesh: THREE.Mesh; origMat: THREE.ShaderMaterial }[] = []

  for (const [chunkKey, chunk] of chunks.entries()) {
    for (const [tierKey, bucket] of [
      ['cast', chunk.cast],
      ['nocast', chunk.nocast],
    ] as const) {
      const castShadow = tierKey === 'cast'
      for (const matKey of ['glass', 'brick', 'concrete', 'plaster', 'roof'] as const) {
        const geo = finalizeGeometry(bucket[matKey])
        if (!geo) continue
        geo.computeBoundingSphere()
        const mesh = new THREE.Mesh(geo, materials[matKey])
        mesh.castShadow = castShadow
        mesh.receiveShadow = true
        mesh.frustumCulled = true
        mesh.name = `RWBuildings_${chunkKey}_${matKey}${castShadow ? '' : '_nocast'}`
        group.add(mesh)
        raycastMeshes.push(mesh)
        meshEntries.push({ mesh, origMat: materials[matKey] })
      }
    }
  }

  let collisionOverlay: THREE.LineSegments | null = null
  if (collisionEdges.length > 0) {
    const cGeo = new THREE.BufferGeometry()
    cGeo.setAttribute('position', new THREE.Float32BufferAttribute(collisionEdges, 3))
    const cMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.55,
    })
    collisionOverlay = new THREE.LineSegments(cGeo, cMat)
    collisionOverlay.visible = false
    collisionOverlay.name = 'RealWorldBuildingCollisionWire'
  }

  return {
    group,
    raycastMeshes,
    collisionOverlay,
    applyShaderMode: (mode: ShaderMode) => {
      for (const { mesh, origMat } of meshEntries) {
        if (mode === 'contour') mesh.material = contourMat
        else if (mode === 'thermal') mesh.material = thermalMat
        else {
          origMat.wireframe = mode === 'wireframe'
          mesh.material = origMat
        }
      }
    },
    setSunDir: (dir: THREE.Vector3) => {
      sharedUniforms.uSunDir.value.copy(dir).normalize()
    },
    setNightFactor: (night: number) => {
      sharedUniforms.uNightFactor.value = night
    },
    setCameraPos: (pos: THREE.Vector3) => {
      sharedUniforms.uCamPos.value.copy(pos)
    },
    setFog: (color: THREE.Color, density: number) => {
      sharedUniforms.uFogColor.value.copy(color)
      sharedUniforms.uFogDensity.value = density
    },
    dispose: () => {
      for (const { mesh } of meshEntries) mesh.geometry.dispose()
      for (const m of Object.values(materials)) m.dispose()
      contourMat.dispose()
      thermalMat.dispose()
      if (collisionOverlay) {
        collisionOverlay.geometry.dispose()
        ;(collisionOverlay.material as THREE.Material).dispose()
      }
    },
  }
}
