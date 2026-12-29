export type SceneChapterId =
  | 'auto'
  | 'airframe'
  | 'fleet'
  | 'globe'
  | 'seafloor'
  | 'orbit'

export type ActiveSceneChapterId = Exclude<SceneChapterId, 'auto'>

export interface SceneControlsState {
  chapter: SceneChapterId
  wireframe: boolean
  rays: boolean
  rotorSpeed: number
}

export interface ChapterDefinition {
  id: ActiveSceneChapterId
  start: number
  end: number
  mid: number
  cameraPos: [number, number, number]
  cameraLookAt: [number, number, number]
  mobileOffsetX: number
  fov: number
}

export const SCENE_CHAPTERS: readonly ChapterDefinition[] = [
  {
    id: 'airframe',
    start: 0.0,
    end: 0.2,
    mid: 0.08,
    cameraPos: [-0.8, 2.35, 6.9],
    cameraLookAt: [1.55, 0.2, 0.0],
    mobileOffsetX: -1.45,
    fov: 40,
  },
  {
    id: 'fleet',
    start: 0.2,
    end: 0.42,
    mid: 0.31,
    cameraPos: [0.6, 3.0, 9.4],
    cameraLookAt: [0.6, 0.15, -0.4],
    mobileOffsetX: -0.55,
    fov: 42,
  },
  {
    id: 'globe',
    start: 0.42,
    end: 0.65,
    mid: 0.535,
    cameraPos: [-1.1, 1.3, 8.6],
    cameraLookAt: [1.15, -0.05, 0.0],
    mobileOffsetX: -1.1,
    fov: 38,
  },
  {
    id: 'seafloor',
    start: 0.65,
    end: 0.84,
    mid: 0.745,
    cameraPos: [5.4, 4.9, 7.6],
    cameraLookAt: [-0.35, -0.75, 0.0],
    mobileOffsetX: 0.45,
    fov: 41,
  },
  {
    id: 'orbit',
    start: 0.84,
    end: 1.0,
    mid: 0.92,
    cameraPos: [-0.5, 2.8, 8.4],
    cameraLookAt: [0.95, 0.05, 0.0],
    mobileOffsetX: -0.95,
    fov: 40,
  },
] as const

export const CHAPTER_MIDPOINTS: Record<ActiveSceneChapterId, number> = {
  airframe: 0.08,
  fleet: 0.31,
  globe: 0.535,
  seafloor: 0.745,
  orbit: 0.92,
}

export function clamp01(value: number): number {
  return value < 0 ? 0 : value > 1 ? 1 : value
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0 || 1))
  return t * t * (3 - 2 * t)
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t
}

export function getActiveChapter(progress: number): ActiveSceneChapterId {
  const p = clamp01(progress)
  if (p < 0.2) return 'airframe'
  if (p < 0.42) return 'fleet'
  if (p < 0.65) return 'globe'
  if (p < 0.84) return 'seafloor'
  return 'orbit'
}

export function computeChapterWeights(
  progress: number,
): Record<ActiveSceneChapterId, number> {
  const p = clamp01(progress)
  const fade = 0.055

  const airframe = 1 - smoothstep(0.18, 0.26, p)
  const fleetIn = smoothstep(0.16, 0.24, p)
  const fleetOut = 1 - smoothstep(0.39, 0.47, p)
  const globeIn = smoothstep(0.38, 0.46, p)
  const globeOut = 1 - smoothstep(0.62, 0.70, p)
  const seafloorIn = smoothstep(0.61, 0.69, p)
  const seafloorOut = 1 - smoothstep(0.81, 0.89, p)
  const orbitIn = smoothstep(0.80, 0.88, p)

  // Slight extra smoothing around transitions so adjacent layers dissolve smoothly
  void fade

  return {
    airframe: clamp01(airframe),
    fleet: clamp01(fleetIn * fleetOut),
    globe: clamp01(globeIn * globeOut),
    seafloor: clamp01(seafloorIn * seafloorOut),
    orbit: clamp01(orbitIn),
  }
}

export interface InterpolatedCameraPose {
  position: [number, number, number]
  lookAt: [number, number, number]
  fov: number
}

export function sampleCameraPose(
  progress: number,
  aspect: number,
): InterpolatedCameraPose {
  const p = clamp01(progress)
  const mobileFactor = aspect < 0.95 ? clamp01((0.95 - aspect) / 0.42) : 0

  const anchors = SCENE_CHAPTERS
  if (p <= anchors[0].mid) {
    const a = anchors[0]
    const lx = a.cameraLookAt[0] + a.mobileOffsetX * mobileFactor
    const px = a.cameraPos[0] + a.mobileOffsetX * mobileFactor * 0.45
    return {
      position: [px, a.cameraPos[1], a.cameraPos[2]],
      lookAt: [lx, a.cameraLookAt[1], a.cameraLookAt[2]],
      fov: a.fov + mobileFactor * 8,
    }
  }

  for (let i = 0; i < anchors.length - 1; i++) {
    const a = anchors[i]
    const b = anchors[i + 1]
    if (p <= b.mid) {
      const t = smoothstep(a.mid, b.mid, p)
      const mobileShift = lerp(a.mobileOffsetX, b.mobileOffsetX, t) * mobileFactor
      return {
        position: [
          lerp(a.cameraPos[0], b.cameraPos[0], t) + mobileShift * 0.45,
          lerp(a.cameraPos[1], b.cameraPos[1], t),
          lerp(a.cameraPos[2], b.cameraPos[2], t),
        ],
        lookAt: [
          lerp(a.cameraLookAt[0], b.cameraLookAt[0], t) + mobileShift,
          lerp(a.cameraLookAt[1], b.cameraLookAt[1], t),
          lerp(a.cameraLookAt[2], b.cameraLookAt[2], t),
        ],
        fov: lerp(a.fov, b.fov, t) + mobileFactor * 8,
      }
    }
  }

  const last = anchors[anchors.length - 1]
  return {
    position: [
      last.cameraPos[0] + last.mobileOffsetX * mobileFactor * 0.45,
      last.cameraPos[1],
      last.cameraPos[2],
    ],
    lookAt: [
      last.cameraLookAt[0] + last.mobileOffsetX * mobileFactor,
      last.cameraLookAt[1],
      last.cameraLookAt[2],
    ],
    fov: last.fov + mobileFactor * 8,
  }
}

export interface GeoSite {
  name: string
  lat: number
  lon: number
}

export const GLOBE_SITES: Record<string, GeoSite> = {
  monterey: { name: 'Monterey', lat: 36.8, lon: -122.0 },
  mojave: { name: 'Mojave', lat: 35.0, lon: -117.9 },
  tokyo: { name: 'Tokyo', lat: 35.7, lon: 139.7 },
  alps: { name: 'Alps', lat: 46.5, lon: 8.6 },
}

export const GLOBE_MISSION_ARCS: ReadonlyArray<[string, string, number]> = [
  ['monterey', 'tokyo', 0.46],
  ['monterey', 'alps', 0.56],
  ['tokyo', 'alps', 0.52],
  ['monterey', 'mojave', 0.14],
]

/**
 * Matches Three.js SphereGeometry default equirectangular UV mapping
 * (earth-blue-marble.jpg centered at lon 0, +Z toward lat 0 / lon 90W).
 */
export function latLonToTuple(
  latDeg: number,
  lonDeg: number,
  radius: number,
): [number, number, number] {
  const phi = ((90 - latDeg) * Math.PI) / 180
  const theta = ((lonDeg + 180) * Math.PI) / 180
  return [
    -radius * Math.sin(phi) * Math.cos(theta),
    radius * Math.cos(phi),
    radius * Math.sin(phi) * Math.sin(theta),
  ]
}

/**
 * Smooth procedural Monterey Submarine Canyon elevation field.
 * Returns signed height roughly in [-2.05, +0.92].
 */
export function sampleMontereyElevation(x: number, z: number): number {
  const nx = x / 5.4
  const nz = z / 3.9

  // Gently curving main canyon thalweg running from northeast shelf down to southwest abyssal plain
  const curve =
    0.26 * Math.sin(nx * 2.15 + 0.45) - 0.18 * Math.cos(nx * 1.4 - 0.5)
  const dMain = nz - (curve - 0.08 * nx)

  // Canyon widens slightly toward deeper water (negative nx)
  const width = 0.19 + 0.14 * smoothstep(0.9, -0.9, nx)
  const mainTrench = -1.65 * Math.exp(-(dMain * dMain) / (2 * width * width))

  // Secondary tributary gully (Soquel / Carmel inspired) joining from southeast & north
  const dTribA = nx - 0.28 + 0.42 * (nz - 0.15)
  const tribA =
    -0.68 *
    Math.exp(-(dTribA * dTribA) / (2 * 0.13 * 0.13)) *
    smoothstep(0.95, 0.05, nz)

  const dTribB = nx + 0.18 - 0.35 * (nz + 0.12)
  const tribB =
    -0.55 *
    Math.exp(-(dTribB * dTribB) / (2 * 0.11 * 0.11)) *
    smoothstep(-0.92, -0.02, nz)

  // Regional continental shelf slope dipping gently toward abyssal fan (left / -x)
  const slope = 0.55 * smoothstep(-1.05, 0.95, nx) - 0.18

  // Layered micro-topography ridges
  const ridges =
    0.13 * Math.sin(nx * 5.2 + nz * 3.1) * Math.cos(nz * 4.4 - nx * 1.9) +
    0.07 * Math.sin(nx * 10.1 - nz * 7.3) +
    0.035 * Math.cos(nx * 17.5 + nz * 14.2)

  // Rim shoulders flanking the main canyon channel
  const rim =
    0.22 * Math.exp(-Math.pow(Math.abs(dMain) - width * 1.55, 2) / 0.032)

  return slope + mainTrench + tribA + tribB + rim + ridges
}
