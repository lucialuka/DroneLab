import * as THREE from 'three'
import { waveVector, waveShader } from '@/realworld/oceanWave'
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
  terrainMesh: THREE.Mesh | null
  terrainMat: THREE.ShaderMaterial | null
  waterMeshes: THREE.Mesh[]
  waterMats: THREE.ShaderMaterial[]
  lidarLines: THREE.LineSegments
  windField: WindFieldSystem
  waypointGroup: THREE.Group
  collisionOverlayGroup: THREE.Group
  setCollisionOverlay: (show: boolean) => void
  setMissionWaypoints: (route?: number[][]) => void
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
  } else if (type === 'fish_school') {
    const silver = new THREE.MeshStandardMaterial({ color: 0x94c9da, metalness: .25, roughness: .3 })
    const fin = new THREE.MeshStandardMaterial({ color: 0x24697c, side: THREE.DoubleSide })
    const bodyGeo = new THREE.SphereGeometry(1, 14, 9)
    const tailGeo = new THREE.BufferGeometry()
    tailGeo.setAttribute('position', new THREE.Float32BufferAttribute([
      0,0,0, -.65,.42,0, -.46,0,0, 0,0,0, -.46,0,0, -.65,-.42,0,
    ], 3))
    for (let i = 0; i < 18; i++) {
      const fish = new THREE.Group()
      const body = new THREE.Mesh(bodyGeo, silver)
      body.scale.set(1,.29,.17)
      const tail = new THREE.Mesh(tailGeo, fin)
      tail.position.x = -.82
      const dorsal = new THREE.Mesh(new THREE.ConeGeometry(.19,.29,4),fin)
      dorsal.position.y = .32
      dorsal.rotation.z = .58
      fish.add(body, tail, dorsal)
      fish.scale.setScalar(Math.min(.21, radius * .13) * (.8 + i%4*.11))
      const a = i * 2.4, r = Math.sqrt((i+.5) / 18) * radius * .78
      fish.position.set(Math.cos(a)*r, Math.sin(a*3.41)*radius*.31, Math.sin(a)*r)
      fish.userData.initialY = fish.position.y
      group.add(fish)
    }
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
  } else if (type === 'wind_gust' || type === 'current_surge') {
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

function createSubseaSeafloorMaterial(
  minHeight: number,
  maxHeight: number,
  waterLevel: number,
  sunDir: THREE.Vector3,
  mode: ShaderMode = 'pbr',
): THREE.ShaderMaterial {
  const modeIdx = mode === 'wireframe' ? 1 : mode === 'contour' ? 2 : mode === 'thermal' ? 3 : 0
  return new THREE.ShaderMaterial({
    name: 'DroneLabSubseaSeafloor',
    uniforms: {
      uMinH: { value: minHeight },
      uMaxH: { value: Math.max(maxHeight, minHeight + 0.5) },
      uWaterLevel: { value: waterLevel },
      uSunDir: { value: sunDir.clone().normalize() },
      uTime: { value: 0 },
      uMode: { value: modeIdx },
      uDay: { value: 0 },
      uFogColor: { value: new THREE.Color('#062538') },
      uFogDensity: { value: 0.0085 },
      uCamPos: { value: new THREE.Vector3() },
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorldPos;
      varying vec3 vNormalW;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uMinH;
      uniform float uMaxH;
      uniform float uWaterLevel;
      uniform vec3 uSunDir;
      uniform float uTime;
      uniform int uMode;
      uniform vec3 uFogColor;
      uniform float uFogDensity;
      uniform vec3 uCamPos;

      varying vec3 vWorldPos;
      varying vec3 vNormalW;

      float hash21(vec2 p) {
        p = fract(p * vec2(123.34, 456.21));
        p += dot(p, p + 45.32);
        return fract(p.x * p.y);
      }

      vec2 hash22(vec2 p) {
        p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
        return fract(sin(p) * 43758.5453);
      }

      float valueNoise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
          mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
          f.y
        );
      }

      float voronoiCaustic(vec2 p, float t) {
        vec2 n = floor(p);
        vec2 f = fract(p);
        float md1 = 8.0;
        float md2 = 8.0;
        for (int j = -1; j <= 1; j++) {
          for (int i = -1; i <= 1; i++) {
            vec2 g = vec2(float(i), float(j));
            vec2 o = hash22(n + g);
            o = 0.5 + 0.42 * sin(t * 0.9 + 6.28318 * o);
            vec2 r = g + o - f;
            float d = dot(r, r);
            if (d < md1) {
              md2 = md1;
              md1 = d;
            } else if (d < md2) {
              md2 = d;
            }
          }
        }
        return exp(-max(sqrt(md2) - sqrt(md1), 0.0) * 6.0);
      }

      void main() {
        vec3 N = normalize(vNormalW);
        float h = vWorldPos.y;
        float depth = max(0.0, uWaterLevel - h);
        float t = clamp((h - uMinH) / max(uMaxH - uMinH, 0.5), 0.0, 1.0);
        float slope = 1.0 - clamp(N.y, 0.0, 1.0);
        float ndotl = max(dot(N, normalize(vec3(uSunDir.x, max(uSunDir.y, 0.55), uSunDir.z))), 0.0);

        float nPatch = valueNoise(vWorldPos.xz * 0.06);
        float nFine = valueNoise(vWorldPos.xz * 0.28 + vec2(5.1, 8.7));

        // Shallow reef shelf -> mid canyon rock strata -> deep abyssal trench basalt
        vec3 shelfSand = mix(vec3(0.66, 0.62, 0.46), vec3(0.24, 0.54, 0.52), smoothstep(0.32, 0.72, nPatch * 0.7 + nFine * 0.3));
        float strata = 0.5 + 0.5 * sin(h * 0.8 + nPatch * 3.0);
        vec3 midRock = mix(vec3(0.06, 0.16, 0.25), vec3(0.11, 0.32, 0.40), 0.35 + 0.45 * strata + 0.2 * nFine);
        vec3 abyssBasalt = mix(vec3(0.032, 0.052, 0.125), vec3(0.09, 0.145, 0.26), smoothstep(0.16, 0.62, slope));

        vec3 albedo = mix(shelfSand, midRock, smoothstep(10.0, 22.0, depth));
        albedo = mix(albedo, abyssBasalt, smoothstep(28.0, 44.0, depth));

        vec3 col = albedo * (0.36 + 0.92 * ndotl);

        // Animated underwater Voronoi + sine caustics on reef shelf & upper walls
        float cFade = 1.0 - smoothstep(12.0, 38.0, depth);
        if (cFade > 0.01) {
          float vC = voronoiCaustic(vWorldPos.xz * 0.16 + vec2(uTime * 0.14, -uTime * 0.10), uTime * 1.15);
          float sVal = max(0.0, sin(vWorldPos.x * 0.38 + uTime * 1.3) * cos(vWorldPos.z * 0.32 - uTime * 1.1));
          float sC = sVal * sVal;
          float caustic = clamp(vC * 0.82 + sC * 0.42, 0.0, 1.35) * cFade;
          col += vec3(0.34, 0.88, 0.96) * caustic * 0.55;
        }

        // Crisp bathymetric contour lines (2m minor, 10m major)
        float minorLine = 1.0 - smoothstep(0.018, 0.055, abs(fract(depth * 0.5 + 0.5) - 0.5));
        float majorLine = 1.0 - smoothstep(0.012, 0.038, abs(fract(depth * 0.1 + 0.5) - 0.5));
        col += vec3(0.16, 0.68, 0.88) * (minorLine * 0.14 + majorLine * 0.32);

        if (uMode == 2) {
          col = mix(vec3(0.02, 0.05, 0.11), vec3(0.05, 0.22, 0.36), t);
          col += vec3(0.18, 0.82, 1.0) * (minorLine * 0.26 + majorLine * 0.82);
        } else if (uMode == 3) {
          col = mix(vec3(0.05, 0.04, 0.22), vec3(0.12, 0.65, 0.86), t * 0.7 + slope * 0.3);
        } else if (uMode == 1) {
          col *= 0.45;
        }

        // Subsea spectral absorption fog
        float dist = length(vWorldPos - uCamPos);
        if (uCamPos.y < uWaterLevel) {
          vec3 uwFog = vec3(0.024, 0.145, 0.220);
          vec3 transmittance = exp(-dist * vec3(0.036, 0.013, 0.008));
          col = mix(uwFog, col * clamp(transmittance, 0.15, 1.0), clamp(exp(-dist * uFogDensity), 0.05, 1.0));
        } else {
          float fogAmt = 1.0 - exp(-pow(dist * 0.0028, 2.0));
          col = mix(col, uFogColor, clamp(fogAmt, 0.0, 0.85));
        }

        gl_FragColor = vec4(col, 1.0);
      }
    `,
    wireframe: mode === 'wireframe',
  })
}

function createSnellWaterMaterial(sunDir: THREE.Vector3, waterLevel: number, wave: THREE.Vector4): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    name: 'DroneLabSnellWater',
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uSunDir: { value: sunDir.clone().normalize() },
      uCamPos: { value: new THREE.Vector3() },
      uFlowDir: { value: new THREE.Vector2(1.0, 0.25) },
      uWaterLevel: { value: waterLevel },
      uWave: { value: wave },
      uMode: { value: 0 },
    },
    vertexShader: /* glsl */ `
      uniform float uTime;
      ${waveShader}
      varying vec3 vWorldPos;
      varying vec2 vUv;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        wp.y += elevation(wp.xz);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uSunDir;
      uniform vec3 uCamPos;
      ${waveShader}
      uniform float uWaterLevel;
      uniform int uMode;
      varying vec3 vWorldPos;
      varying vec2 vUv;

      void main() {
        vec2 p = vWorldPos.xz;
        float nx = cos(p.x * 0.42 + uTime * 1.6) * 0.11 + cos(p.y * 0.72 - uTime * 2.0) * 0.06;
        float nz = sin(p.y * 0.48 - uTime * 1.5) * 0.11 + sin(p.x * 0.78 + uTime * 2.2) * 0.06;
        vec2 slope = waveNormal(p);
        vec3 N = normalize(vec3(nx + slope.x, 1.0, nz + slope.y));
        vec3 L = normalize(uSunDir);

        bool isUnderWater = uCamPos.y < vWorldPos.y;
        if (isUnderWater) {
          vec3 rayUp = normalize(vWorldPos - uCamPos);
          vec3 nUnder = normalize(vec3(-nx * 0.65, 1.0, -nz * 0.65));
          float cosTheta = dot(rayUp, nUnder);
          float snellMask = smoothstep(0.60, 0.70, cosTheta);
          float coreMask = smoothstep(0.68, 0.90, cosTheta);
          float camDepth = max(0.0, max(uWaterLevel, vWorldPos.y) - uCamPos.y);
          float depthAtten = exp(-camDepth * 0.015);

          vec3 aperture = mix(vec3(0.16, 0.58, 0.78), vec3(0.45, 0.84, 1.0), coreMask) * (0.45 + 0.55 * depthAtten);
          float sunRefract = pow(max(dot(rayUp, normalize(vec3(L.x * 0.7, max(L.y, 0.3), L.z * 0.7))), 0.0), 36.0);
          aperture += vec3(1.0, 0.97, 0.88) * sunRefract * snellMask * depthAtten;

          vec3 tirCol = mix(vec3(0.024, 0.16, 0.24), vec3(0.010, 0.068, 0.125), 1.0 - max(rayUp.y, 0.0));
          float rimD = (cosTheta - 0.65) / 0.055;
          float rimGlow = exp(-(rimD * rimD)) * 0.32 * depthAtten;
          vec3 col = mix(tirCol, aperture, snellMask) + vec3(0.32, 0.86, 0.98) * rimGlow;
          gl_FragColor = vec4(col, mix(0.92, 0.80, snellMask));
          return;
        }

        vec3 V = normalize(uCamPos - vWorldPos);
        vec3 H = normalize(L + V);
        float fresnel = 0.02 + 0.98 * pow(max(1.0 - max(dot(N, V), 0.0), 0.0001), 4.0);
        float spec = pow(max(dot(N, H), 0.0001), 120.0);
        vec3 col = mix(vec3(0.024, 0.14, 0.25), vec3(0.07, 0.38, 0.48), 0.4 + 0.3 * sin(p.x * 0.04 + p.y * 0.04));
        col = mix(col, vec3(0.48, 0.72, 0.95), clamp(fresnel * 0.8, 0.0, 0.9));
        col += vec3(0.96, 0.98, 1.0) * spec * 1.3;
        if (uMode == 2) col = vec3(0.04, 0.16, 0.30) + vec3(0.22, 0.80, 1.0) * fresnel;
        else if (uMode == 3) col = vec3(0.06, 0.10, 0.28) + vec3(0.10, 0.32, 0.68) * fresnel;
        gl_FragColor = vec4(col, mix(0.56, 0.92, fresnel));
      }
    `,
    wireframe: false,
  })
}

function buildUrbanDistrictOverlay(env: EnvironmentSpec): THREE.Group {
  const overlay = new THREE.Group()
  overlay.name = 'MetropolisDistrictOverlay'
  const size = Math.max(80, env.terrain?.size_m ?? 220)
  const half = size * 0.5
  const roadW = 14.0
  const curbW = 19.0

  // Check if a point falls inside any building footprint (expanded margin) so markings stay cleanly on open avenues
  const isBlocked = (x: number, y: number, pad = 1.5): boolean => {
    for (const b of env.buildings ?? []) {
      const bx = b.position[0] ?? 0
      const by = b.position[1] ?? 0
      const hx = (b.size[0] ?? 6) * 0.5 + pad
      const hy = (b.size[1] ?? 6) * 0.5 + pad
      if (Math.abs(x - bx) < hx && Math.abs(y - by) < hy) return true
    }
    return false
  }

  const asphaltMat = new THREE.MeshStandardMaterial({
    color: 0x1b1f26,
    roughness: 0.9,
    metalness: 0.04,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  })
  const sidewalkMat = new THREE.MeshStandardMaterial({
    color: 0x525a66,
    roughness: 0.92,
    metalness: 0.02,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  })
  const plazaMat = new THREE.MeshStandardMaterial({
    color: 0x3b4452,
    roughness: 0.85,
    metalness: 0.08,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  })
  const whitePaintMat = new THREE.MeshBasicMaterial({
    color: 0xdbe4ee,
    transparent: true,
    opacity: 0.82,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
  })
  const yellowPaintMat = new THREE.MeshBasicMaterial({
    color: 0xf4c430,
    transparent: true,
    opacity: 0.88,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
  })

  const addFlat = (
    x: number,
    yEnu: number,
    w: number,
    h: number,
    yLevel: number,
    mat: THREE.Material,
  ) => {
    const geo = new THREE.PlaneGeometry(w, h)
    const mesh = new THREE.Mesh(geo, mat)
    mesh.rotation.x = -Math.PI / 2
    mesh.position.set(x, yLevel, -yEnu)
    mesh.receiveShadow = true
    overlay.add(mesh)
  }

  // Central urban plaza apron (only where clear of buildings)
  if (!isBlocked(0, 0, 12)) {
    addFlat(0, 0, 28, 28, 0.045, plazaMat)
    const ringGeo = new THREE.RingGeometry(8.5, 9.2, 48)
    const ring = new THREE.Mesh(ringGeo, whitePaintMat)
    ring.rotation.x = -Math.PI / 2
    ring.position.set(0, 0.072, 0)
    overlay.add(ring)
  }

  // Main orthogonal avenues + dashed centerlines + edge lines + zebra crosswalks
  const segCount = Math.floor(size / 16)
  const step = size / segCount
  const addAvenueSeg = (horizontal: boolean, cx: number, cy: number) => {
    if (isBlocked(cx, cy, 4.5)) return
    const len = step + 0.05
    const sw = horizontal ? len : curbW
    const sh = horizontal ? curbW : len
    const aw = horizontal ? len : roadW
    const ah = horizontal ? roadW : len
    addFlat(cx, cy, sw, sh, 0.04, sidewalkMat)
    addFlat(cx, cy, aw, ah, 0.055, asphaltMat)
    // Solid white shoulder markings
    const edgeOff = roadW * 0.44
    if (horizontal) {
      addFlat(cx, cy + edgeOff, len, 0.22, 0.07, whitePaintMat)
      addFlat(cx, cy - edgeOff, len, 0.22, 0.07, whitePaintMat)
      if (Math.abs(cx) > 12) addFlat(cx, cy, len * 0.52, 0.24, 0.072, yellowPaintMat)
    } else {
      addFlat(cx + edgeOff, cy, 0.22, len, 0.07, whitePaintMat)
      addFlat(cx - edgeOff, cy, 0.22, len, 0.07, whitePaintMat)
      if (Math.abs(cy) > 12) addFlat(cx, cy, 0.24, len * 0.52, 0.072, yellowPaintMat)
    }
  }

  for (let i = 0; i < segCount; i++) {
    const pos = -half + (i + 0.5) * step
    addAvenueSeg(true, pos, 0)
    addAvenueSeg(false, 0, pos)
  }

  // Crisp zebra crosswalks around central intersection (placed at ±10.5 m)
  const addCrosswalk = (horizontalRoad: boolean, cx: number, cy: number) => {
    if (isBlocked(cx, cy, 2.0)) return
    const stripes = 6
    const spacing = roadW / (stripes + 0.8)
    for (let s = 0; s < stripes; s++) {
      const off = -roadW * 0.5 + spacing * (s + 0.9)
      if (horizontalRoad) {
        addFlat(cx, cy + off, 3.0, 0.72, 0.076, whitePaintMat)
      } else {
        addFlat(cx + off, cy, 0.72, 3.0, 0.076, whitePaintMat)
      }
    }
  }
  addCrosswalk(true, 10.5, 0)
  addCrosswalk(true, -10.5, 0)
  addCrosswalk(false, 0, 10.5)
  addCrosswalk(false, 0, -10.5)

  return overlay
}

export function buildWorldRig(
  env: EnvironmentSpec,
  initialShaderMode: ShaderMode,
  initialCollisionOverlay = false,
): WorldRig {
  const root = new THREE.Group()
  root.name = `WorldRig_${env.id}`

  const palette = getWeatherPalette(env.weather ?? 'clear')
  const meta = env.source_metadata as Record<string, unknown> | undefined
  const bathyMeta = meta?.bathymetry as Record<string, unknown> | undefined
  const urbanMeta = meta?.urban_profile as Record<string, unknown> | undefined
  const isDeepSeaTrench =
    env.source !== 'real_world_map' && (env.id === 'deep_sea_trench' || bathyMeta?.domain === 'marine')
  const isMetropolisDistrict =
    env.id === 'metropolis_av_district' ||
    (String(urbanMeta?.complexity_tier ?? '') === 'dense_urban' && env.source === 'preset')

  // 2. Metric Terrain Heightfield (subsea caustics shader for deep_sea_trench)
  let terrainMesh: THREE.Mesh | null = null
  let terrainMat: THREE.ShaderMaterial | null = null
  if (env.terrain) {
    const tGeo = buildTerrainGeometry(env)
    terrainMat = isDeepSeaTrench
      ? createSubseaSeafloorMaterial(
          env.terrain.min_height_m ?? -48,
          env.terrain.max_height_m ?? 0,
          env.physics?.water_level_m ?? 0,
          palette.sunDir,
          initialShaderMode,
        )
      : createTerrainContourMaterial(
          env.terrain.min_height_m ?? 0,
          env.terrain.max_height_m ?? 10,
          env.physics?.water_level_m ?? 0,
          Boolean(env.physics?.water_enabled),
          palette.sunDir,
          initialShaderMode,
        )
    if (isDeepSeaTrench) {
      terrainMat.uniforms.uFogColor.value.set('#062538')
      terrainMat.uniforms.uFogDensity.value = 0.0085
    } else {
      terrainMat.uniforms.uFogColor.value.copy(palette.fogColor)
      terrainMat.uniforms.uFogDensity.value = palette.fogDensity
    }
    terrainMesh = new THREE.Mesh(tGeo, terrainMat)
    terrainMesh.receiveShadow = true
    terrainMesh.name = 'TerrainMesh'
    root.add(terrainMesh)
  }

  // 2b. Clean urban road markings & plaza overlay for metropolis_av_district
  if (isMetropolisDistrict) {
    root.add(buildUrbanDistrictOverlay(env))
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

  // 5. Animated Fresnel Water Zones / Basin (Snell's window shader for deep_sea_trench)
  const waterMeshes: THREE.Mesh[] = []
  const waterMats: THREE.ShaderMaterial[] = []
  const zones = env.water_zones ?? []
  const makeWaterMat = (levelM: number) =>
    isDeepSeaTrench || env.id === 'coastal_harbor'
      ? createSnellWaterMaterial(palette.sunDir, levelM, waveVector(env.physics))
      : createWaterMaterial(palette.sunDir)

  if (zones.length > 0) {
    for (const wz of zones) {
      const levelM = wz.level_m ?? env.physics.water_level_m ?? 0
      const mat = makeWaterMat(levelM)
      const flowX = wz.flow_mps?.[0] ?? 0.8
      const flowZ = -(wz.flow_mps?.[1] ?? 0.2)
      mat.uniforms.uFlowDir.value.set(flowX || 1, flowZ)
      const sx = Math.max(8, wz.size[0] ?? 60)
      const sy = Math.max(8, wz.size[1] ?? 20)
      const wMesh = new THREE.Mesh(new THREE.PlaneGeometry(sx, sy, mat.uniforms.uWave ? 120 : 28, mat.uniforms.uWave ? 120 : 28), mat)
      wMesh.rotation.x = -Math.PI / 2
      wMesh.position.set(wz.center[0] ?? 0, levelM, -(wz.center[1] ?? 0))
      root.add(wMesh)
      waterMeshes.push(wMesh)
      waterMats.push(mat)
    }
  } else if (env.physics?.water_enabled) {
    const size = Math.max(60, env.terrain?.size_m ?? 200)
    const levelM = env.physics.water_level_m ?? 0
    const mat = makeWaterMat(levelM)
    const wMesh = new THREE.Mesh(new THREE.PlaneGeometry(size, size, isDeepSeaTrench ? 120 : 32, isDeepSeaTrench ? 120 : 32), mat)
    wMesh.rotation.x = -Math.PI / 2
    wMesh.position.set(0, levelM, 0)
    root.add(wMesh)
    waterMeshes.push(wMesh)
    waterMats.push(mat)
  }

  // 5b. Lightweight subsea marine snow particles for deep_sea_trench
  let marineSnow: THREE.Points | null = null
  let marineSnowArr: Float32Array | null = null
  const snowHalf = 34
  if (isDeepSeaTrench) {
    const snowCount = 320
    marineSnowArr = new Float32Array(snowCount * 3)
    for (let i = 0; i < snowCount; i++) {
      marineSnowArr[i * 3 + 0] = (Math.random() * 2 - 1) * snowHalf
      marineSnowArr[i * 3 + 1] = (Math.random() * 2 - 1) * snowHalf * 0.6
      marineSnowArr[i * 3 + 2] = (Math.random() * 2 - 1) * snowHalf
    }
    const sGeo = new THREE.BufferGeometry()
    sGeo.setAttribute('position', new THREE.BufferAttribute(marineSnowArr, 3))
    const sMat = new THREE.PointsMaterial({
      color: 0x99e2f5,
      size: 0.22,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    })
    marineSnow = new THREE.Points(sGeo, sMat)
    marineSnow.name = 'SubseaMarineSnow'
    marineSnow.frustumCulled = false
    root.add(marineSnow)
  }

  // 6. Glowing Numbered Waypoint Gates + connecting route path
  const waypointGroup = new THREE.Group()
  waypointGroup.name = 'Waypoints'
  const wpRings: THREE.Mesh[] = []
  let routeKey: string | undefined
  const setMissionWaypoints = (route: number[][] = env.waypoints ?? []) => {
    const key = JSON.stringify(route)
    if (key === routeKey) return
    routeKey = key
    for (const child of [...waypointGroup.children]) {
      disposeObject3D(child)
      child.removeFromParent()
    }
    wpRings.length = 0
    const wpPoints: THREE.Vector3[] = []
    route.forEach((wp, idx) => {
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
  }
  setMissionWaypoints()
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

    // Subsea marine snow particles drift when camera is submerged in deep_sea_trench
    if (marineSnow && marineSnowArr) {
      const waterLevel = env.physics?.water_level_m ?? 0
      const submerged = camPos.y < waterLevel
      marineSnow.visible = submerged
      if (submerged) {
        marineSnow.position.set(camPos.x, Math.min(camPos.y, waterLevel - 1.2), camPos.z)
        const cur = env.physics?.water_current_mps ?? [0.2, 0.05, 0]
        const vx = (cur[0] ?? 0.2) * 1.2
        const vy = -0.12 + (cur[2] ?? 0)
        const vz = -(cur[1] ?? 0) * 1.2
        const halfY = snowHalf * 0.6
        for (let i = 0; i < marineSnowArr.length; i += 3) {
          let x = marineSnowArr[i] + (vx + Math.sin(elapsed * 0.8 + i) * 0.06) * dt
          let y = marineSnowArr[i + 1] + vy * dt
          let z = marineSnowArr[i + 2] + (vz + Math.cos(elapsed * 0.7 + i) * 0.06) * dt
          if (x > snowHalf) x -= snowHalf * 2
          else if (x < -snowHalf) x += snowHalf * 2
          if (y > halfY) y -= halfY * 2
          else if (y < -halfY) y += halfY * 2
          if (z > snowHalf) z -= snowHalf * 2
          else if (z < -snowHalf) z += snowHalf * 2
          marineSnowArr[i] = x
          marineSnowArr[i + 1] = y
          marineSnowArr[i + 2] = z
        }
        ;(marineSnow.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true
      }
    }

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
      } else if (vis.type === 'fish_school') {
        const dir = enuToThree(inc.velocity ?? [1,0,0])
        if (dir.lengthSq() > .001) vis.group.quaternion.setFromUnitVectors(new THREE.Vector3(1,0,0), dir.normalize())
        vis.group.children.forEach((fish, i) => {
          fish.position.y = fish.userData.initialY + .06 * Math.sin(elapsed*2 + i)
          fish.rotation.y = .16 * Math.sin(elapsed*5 + i)
          fish.children[1].rotation.y = .61 * Math.sin(elapsed*13 + i*2.5)
        })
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
      } else if ((vis.type === 'wind_gust' || vis.type === 'current_surge') && vis.vortexRing) {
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
    terrainMesh,
    terrainMat,
    waterMeshes,
    waterMats,
    lidarLines,
    windField,
    waypointGroup,
    collisionOverlayGroup,
    setCollisionOverlay,
    setMissionWaypoints,
    update,
    applyShaderMode,
    dispose,
  }
}
