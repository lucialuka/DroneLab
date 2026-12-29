/**
 * Real-world building geometry & procedural façade renderer:
 * - Earcut triangulation via THREE.ShapeUtils.triangulateShape honoring holes
 * - Extruded walls from base_z + min_height to eaves height
 * - Capped footprints with sloped, stepped and curved roof profiles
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

function normalizeRing(ring: [number, number][], clockwise: boolean): [number, number][] {
  const points: [number, number][] = []
  const samePoint = (a: [number, number], b: [number, number]) => Math.hypot(a[0] - b[0], a[1] - b[1]) < 1e-4
  for (const point of ring) {
    if (point.every(Number.isFinite) && (!points.length || !samePoint(point, points[points.length - 1]))) {
      points.push(point)
    }
  }
  if (points.length > 2 && samePoint(points[0], points[points.length - 1])) points.pop()
  if (THREE.ShapeUtils.isClockWise(points.map(([x, y]) => new THREE.Vector2(x, y))) !== clockwise) points.reverse()
  return points
}

/**
 * Pure footprint triangulation honoring holes using THREE.ShapeUtils.triangulateShape (earcut).
 * Exported so unit self-checks can verify hole triangulation directly.
 */
export function triangulateFootprintWithHoles(
  outer: [number, number][],
  holes: [number, number][][] = [],
): TriangulatedFootprint {
  const contour = normalizeRing(outer, false).map(([x, y]) => new THREE.Vector2(x, y))
  if (contour.length < 3) return { vertices: [], triangles: [] }
  const cleanHoles = holes.map((ring) => normalizeRing(ring, true).map(([x, y]) => new THREE.Vector2(x, y)))
    .filter((ring) => ring.length >= 3)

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
  const nl = Math.hypot(nx, ny, nz)
  if (nl < 1e-10) return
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

type Point2 = [number, number]
type Point3 = [number, number, number]

const ROOF_PROFILES: Record<string, Point2[]> = {
  gabled: [[-1, 0], [0, 1], [1, 0]],
  skillion: [[-1, 0], [1, 1]],
  gambrel: [[-1, 0], [-0.58, 0.68], [0, 1], [0.58, 0.68], [1, 0]],
  round: [[-1, 0], [-0.78, 0.62], [-0.42, 0.91], [0, 1], [0.42, 0.91], [0.78, 0.62], [1, 0]],
}

function interpolate2(a: Point2, b: Point2, fraction: number): Point2 {
  return [a[0] + fraction * (b[0] - a[0]), a[1] + fraction * (b[1] - a[1])]
}

function clipRoofBand(
  polygon: Point2[], coordinate: (p: Point2) => number, threshold: number, direction: number,
): Point2[] {
  const output: Point2[] = []
  for (let i = 0; i < polygon.length; i++) {
    const a = polygon[i]
    const b = polygon[(i + 1) % polygon.length]
    const aa = (coordinate(a) - threshold) * direction
    const bb = (coordinate(b) - threshold) * direction
    if (aa >= 0) output.push(a)
    if ((aa < 0 && bb > 0) || (aa > 0 && bb < 0)) output.push(interpolate2(a, b, aa / (aa - bb)))
  }
  return output
}

function isConvexRing(ring: Point2[]): boolean {
  return ring.every(([x, y], i) => {
    const [bx, by] = ring[(i + 1) % ring.length]
    const [cx, cy] = ring[(i + 2) % ring.length]
    return (bx - x) * (cy - y) - (by - y) * (cx - x) >= -1e-6
  })
}

/** Close the walls at both ends and use the footprint itself to trim every roof face. */
function appendBuildingPart(
  part: RealWorldBuildingPart,
  seed: number,
  wallAcc: GeometryAccumulator,
  roofAcc: GeometryAccumulator,
  collisionEdges: number[],
) {
  const outer = normalizeRing(part.footprint ?? [], false)
  if (outer.length < 3) return
  const holes = (part.holes ?? []).map((ring) => normalizeRing(ring, true)).filter((ring) => ring.length >= 3)
  const { vertices, triangles } = triangulateFootprintWithHoles(outer, holes)
  if (triangles.length === 0) return

  const roofShape = part.roof?.shape?.toLowerCase() ?? 'flat'
  const profile = Object.hasOwn(ROOF_PROFILES, roofShape) ? ROOF_PROFILES[roofShape] : undefined
  // Inset rings need a convex outer shape. Complex roof outlines keep a capped deck.
  const insetRoof = ['pyramidal', 'hipped', 'dome', 'mansard'].includes(roofShape) &&
    holes.length === 0 && isConvexRing(outer)
  const minH = Math.max(0, part.min_height ?? 0)
  const height = Math.max(minH + 0.25, part.height ?? 10)
  const thickness = height - minH
  const roofH = profile || insetRoof
    ? Math.min(Math.max(0, part.roof?.height ?? Math.min(5, thickness * 0.28)), thickness * 0.75)
    : 0
  const base = part.base_z + minH
  const top = part.base_z + height
  const eaves = top - roofH

  const levels = Math.max(1, part.levels ?? Math.round((eaves - base) / 3.2))
  const wallCol = new THREE.Color(part.colour || defaultWallColor(part.kind, classifyMaterial(part.material)))
  const roofCol = new THREE.Color(part.roof?.colour || defaultRoofColor(roofShape, part.roof?.material))
  const roofExtra: [number, number, number, number] = [1, seed, 1, 1]
  const wallBottom: [number, number, number, number] = [levels, seed, 0, 0.62]
  const wallTop: [number, number, number, number] = [levels, seed, 0, 1]
  const to3 = ([x, y]: Point2, z: number): Point3 => [x, z, -y]
  const uv = ([x, y]: Point2): Point2 => [x * 0.1, y * 0.1]

  const axis = profile ? computeOMBR(outer) : null
  const roofCoordinate = ([x, y]: Point2) => axis
    ? ((x - axis.cx) * axis.minor[0] + (y - axis.cy) * axis.minor[1]) / axis.halfMinor
    : 0
  const roofHeight = (p: Point2): number => {
    if (!profile || roofH === 0) return eaves
    const v = THREE.MathUtils.clamp(roofCoordinate(p), -1, 1)
    for (let i = 1; i < profile.length; i++) {
      const [end, endH] = profile[i]
      if (v > end) continue
      const [start, startH] = profile[i - 1]
      return eaves + roofH * THREE.MathUtils.lerp(startH, endH, (v - start) / (end - start))
    }
    return eaves
  }

  const capTriangle = (a: Point2, b: Point2, c: Point2, heightAt: (p: Point2) => number, up: boolean) => {
    const cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if (Math.abs(cross) < 1e-10) return
    // ENU east/north maps to +X/-Z. Counterclockwise points toward +Y.
    if ((cross > 0) !== up) [b, c] = [c, b]
    pushTri(roofAcc, to3(a, heightAt(a)), to3(b, heightAt(b)), to3(c, heightAt(c)),
      uv(a), uv(b), uv(c), roofCol, roofExtra, roofExtra, roofExtra)
  }

  for (const [i, j, k] of triangles) {
    const [a, b, c] = [vertices[i], vertices[j], vertices[k]]
    capTriangle(a, b, c, () => base, false)
    if (insetRoof && roofH > 0) continue
    if (!profile || roofH === 0) {
      capTriangle(a, b, c, () => top, true)
      continue
    }
    for (let band = 1; band < profile.length; band++) {
      const from = band === 1 ? -Infinity : profile[band - 1][0]
      const to = band === profile.length - 1 ? Infinity : profile[band][0]
      const face = clipRoofBand(clipRoofBand([a, b, c], roofCoordinate, from, 1), roofCoordinate, to, -1)
      for (let n = 2; n < face.length; n++) capTriangle(face[0], face[n - 1], face[n], roofHeight, true)
    }
  }

  // Walls follow the height profile at every change of slope, including gable ends.
  for (const ring of [outer, ...holes]) {
    let u = 0
    for (let i = 0; i < ring.length; i++) {
      const a = ring[i]
      const b = ring[(i + 1) % ring.length]
      const edgeLength = Math.hypot(b[0] - a[0], b[1] - a[1])
      const start = roofCoordinate(a)
      const end = roofCoordinate(b)
      const cuts = profile && roofH > 0 && Math.abs(start - end) > 1e-9
        ? profile.slice(1, -1).map(([v]) => (v - start) / (end - start)).filter((t) => t > 0 && t < 1).sort((a, b) => a - b)
        : []
      const stops = [0, ...cuts, 1]
      for (let j = 1; j < stops.length; j++) {
        const p = interpolate2(a, b, stops[j - 1])
        const q = interpolate2(a, b, stops[j])
        const hp = roofHeight(p)
        const hq = roofHeight(q)
        const u0 = u + edgeLength * stops[j - 1]
        const u1 = u + edgeLength * stops[j]
        pushQuad(wallAcc, to3(p, base), to3(q, base), to3(q, hq), to3(p, hp),
          [u0, 0], [u1, 0], [u1, hq - base], [u0, hp - base],
          wallCol, wallBottom, wallBottom, wallTop, wallTop)
      }
      if (ring === outer) {
        collisionEdges.push(...to3(a, base), ...to3(b, base),
          ...to3(a, top), ...to3(b, top), ...to3(a, base), ...to3(a, top))
      }
      u += edgeLength
    }
  }

  if (!insetRoof || roofH === 0) return
  const center: Point2 = [0, 0]
  for (const [x, y] of outer) {
    center[0] += x / outer.length
    center[1] += y / outer.length
  }
  const rings: Point2[] = roofShape === 'dome'
    ? [[0.95, 0.31], [0.81, 0.59], [0.59, 0.81], [0.31, 0.95], [0, 1]]
    : [[roofShape === 'mansard' ? 0.74 : roofShape === 'hipped' ? 0.25 : 0, 1]]
  let lowerRing = outer
  let lowerZ = eaves
  for (const [scale, fraction] of rings) {
    const upperRing = outer.map((p) => interpolate2(center, p, scale))
    const upperZ = eaves + roofH * fraction
    for (let i = 0; i < outer.length; i++) {
      const j = (i + 1) % outer.length
      const a = lowerRing[i]
      const b = lowerRing[j]
      const c = upperRing[j]
      const d = upperRing[i]
      pushTri(roofAcc, to3(a, lowerZ), to3(b, lowerZ), to3(c, upperZ), uv(a), uv(b), uv(c),
        roofCol, roofExtra, roofExtra, roofExtra)
      if (scale > 0) pushTri(roofAcc, to3(a, lowerZ), to3(c, upperZ), to3(d, upperZ), uv(a), uv(c), uv(d),
        roofCol, roofExtra, roofExtra, roofExtra)
    }
    if (fraction === 1 && scale > 0) {
      for (let i = 2; i < upperRing.length; i++) capTriangle(upperRing[0], upperRing[i - 1], upperRing[i], () => top, true)
    }
    lowerRing = upperRing
    lowerZ = upperZ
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
        #include <colorspace_fragment>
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
