/**
 * Real-world water polygons & river ribbons with animated Fresnel normal-mapped shader.
 * Landcover is NOT drawn as flat green slabs over imagery — only subtle transparent tint where useful.
 */

import * as THREE from 'three'
import { waveVector, waveShader } from './oceanWave'
import type { PhysicsParams } from '@/types/dronelab'
import type { RealWorldWater } from '@/types/realworld'
import { triangulateFootprintWithHoles } from './buildingBuilder'

export interface RealWorldWaterRig {
  group: THREE.Group
  update: (elapsed: number, camPos: THREE.Vector3, physics: PhysicsParams) => void
  setSunDir: (dir: THREE.Vector3) => void
  setNightFactor: (night: number) => void
  dispose: () => void
}

export function buildRealWorldWater(
  waterList: RealWorldWater[],
  seaLevelZ?: number,
  hasMarine?: boolean,
  seabed?: { heights: Float32Array; cols: number; rows: number; size: [number, number] },
): RealWorldWaterRig {
  const group = new THREE.Group()
  group.name = 'RealWorldWater'

  const positions: number[] = []
  const uvs: number[] = []
  const oceanMask: number[] = []
  const depthGrid = seabed
    ? new THREE.DataTexture(seabed.heights, seabed.cols, seabed.rows, THREE.RedFormat, THREE.FloatType)
    : null
  if (depthGrid) depthGrid.needsUpdate = true

  for (const w of waterList) {
    if (seabed && (w.id === 'global_ocean_surface' || w.kind === 'sea')) continue
    const z = w.level_z ?? 0

    // 1. Polygon water bodies (lakes, ponds, sea)
    if (w.rings && w.rings.length > 0) {
      for (const ring of w.rings) {
        if (ring.length < 3) continue
        const tri = triangulateFootprintWithHoles(ring, w.holes ?? [])
        for (const [i0, i1, i2] of tri.triangles) {
          const a = tri.vertices[i0]
          const b = tri.vertices[i1]
          const c = tri.vertices[i2]
          // Reverse winding for +Y normal in Three.js [x, z, -y]
          positions.push(a[0], z, -a[1], c[0], z, -c[1], b[0], z, -b[1])
          uvs.push(a[0] * 0.05, a[1] * 0.05, c[0] * 0.05, c[1] * 0.05, b[0] * 0.05, b[1] * 0.05)
          oceanMask.push(0, 0, 0)
        }
      }
    }

    // 2. River / canal / stream ribbons
    if (w.line && w.line.length >= 2) {
      const halfW = Math.max(2.0, (w.width_m ?? 12) * 0.5)
      const leftPts: [number, number, number][] = []
      const rightPts: [number, number, number][] = []
      const vDist: number[] = []
      let dist = 0

      for (let i = 0; i < w.line.length; i++) {
        const [x, y, pz] = w.line[i]
        const prev = w.line[Math.max(0, i - 1)]
        const next = w.line[Math.min(w.line.length - 1, i + 1)]
        let tx = next[0] - prev[0]
        let ty = next[1] - prev[1]
        const tl = Math.hypot(tx, ty) || 1
        tx /= tl
        ty /= tl
        const nx = -ty
        const ny = tx
        if (i > 0) dist += Math.hypot(x - w.line[i - 1][0], y - w.line[i - 1][1])
        const wz = Number.isFinite(pz) ? pz : z
        leftPts.push([x + nx * halfW, wz, -(y + ny * halfW)])
        rightPts.push([x - nx * halfW, wz, -(y - ny * halfW)])
        vDist.push(dist * 0.05)
      }

      for (let i = 0; i < w.line.length - 1; i++) {
        const l0 = leftPts[i]
        const r0 = rightPts[i]
        const l1 = leftPts[i + 1]
        const r1 = rightPts[i + 1]
        positions.push(...l0, ...r0, ...r1, ...l0, ...r1, ...l1)
        uvs.push(0, vDist[i], 1, vDist[i], 1, vDist[i + 1], 0, vDist[i], 1, vDist[i + 1], 0, vDist[i + 1])
        oceanMask.push(0, 0, 0, 0, 0, 0)
      }
    }
  }

  const uniforms = {
    uTime: { value: 0 },
    uWave: { value: new THREE.Vector4() },
    uSunDir: { value: new THREE.Vector3(0.5, 0.75, 0.4).normalize() },
    uCamPos: { value: new THREE.Vector3() },
    uNightFactor: { value: 0.0 },
    uSeaLevelZ: { value: seaLevelZ ?? 0.0 },
    uHasMarine: { value: hasMarine ? 1.0 : 0.0 },
    uDepthGrid: { value: depthGrid },
    uGridSize: { value: new THREE.Vector2(seabed?.cols ?? 1, seabed?.rows ?? 1) },
    uSceneSize: { value: new THREE.Vector2(...(seabed?.size ?? [1, 1])) },
  }

  const waterMat = new THREE.ShaderMaterial({
    name: 'RealWorldWaterShader',
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
    uniforms,
    vertexShader: /* glsl */ `
      uniform float uTime;
      ${waveShader}
      attribute float oceanMask;
      varying vec3 vWorldPos;
      varying vec2 vUv;
      varying float vOceanMask;
      void main() {
        vUv = uv;
        vOceanMask = oceanMask;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        wp.y += oceanMask * elevation(wp.xz);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      ${waveShader}
      uniform vec3 uSunDir;
      uniform vec3 uCamPos;
      uniform float uNightFactor;
      uniform float uSeaLevelZ;
      uniform float uHasMarine;
      uniform sampler2D uDepthGrid;
      uniform vec2 uGridSize;
      uniform vec2 uSceneSize;
      varying vec3 vWorldPos;
      varying vec2 vUv;
      varying float vOceanMask;

      float heightAt(vec2 enu) {
        vec2 grid = clamp(enu / uSceneSize + 0.5, 0.0, 1.0) * (uGridSize - 1.0);
        vec2 base = (floor(grid) + 0.5) / uGridSize;
        vec2 pixel = 1.0 / uGridSize;
        vec2 subcell = fract(grid);
        float south = mix(texture2D(uDepthGrid, base).r, texture2D(uDepthGrid, base + pixel * vec2(1, 0)).r, subcell.x);
        float north = mix(texture2D(uDepthGrid, base + pixel * vec2(0, 1)).r, texture2D(uDepthGrid, base + pixel).r, subcell.x);
        return mix(south, north, subcell.y);
      }

      void main() {
        float column = vOceanMask > 0.5 ? uSeaLevelZ - heightAt(vec2(vWorldPos.x, -vWorldPos.z)) : 0.0;
        if (vOceanMask > 0.5 && column <= 0.05) discard;
        vec2 p = vWorldPos.xz;
        float nx = cos(p.x * 0.25 + uTime * 1.4) * 0.09 + cos(p.y * 0.48 - uTime * 1.9) * 0.05 + cos((p.x + p.y) * 0.85 + uTime * 2.6) * 0.025;
        float nz = sin(p.y * 0.31 - uTime * 1.3) * 0.09 + sin(p.x * 0.55 + uTime * 2.1) * 0.05 + sin((p.x - p.y) * 0.78 - uTime * 2.4) * 0.025;
        vec2 slope = waveNormal(p) * vOceanMask;
        float detail = (1. - smoothstep(8., 85., length(vWorldPos-uCamPos))) * vOceanMask;
        slope += detail * vec2(.09*sin(p.x*8.7+p.y*14.+uTime*2.8) + .035*sin(p.y*42.+uTime*4.),
                               .07*cos(p.y*11.-p.x*6.+uTime*3.3) + .028*sin(p.x*31.-uTime*4.));
        vec3 N = normalize(vec3(nx + slope.x, 1.0, nz + slope.y));
        vec3 L = normalize(uSunDir);

        bool isUnderWater = uCamPos.y < vWorldPos.y;
        if (isUnderWater) {
          // Snell's window looking up through the ocean surface (critical angle ~48.6 deg, cos ≈ 0.661)
          vec3 rayUp = normalize(vWorldPos - uCamPos);
          vec3 nUnder = normalize(vec3(-nx * 0.65, 1.0, -nz * 0.65));
          float cosTheta = dot(rayUp, nUnder);
          float snellMask = smoothstep(0.60, 0.70, cosTheta);
          float coreMask = smoothstep(0.68, 0.90, cosTheta);

          float camDepth = max(0.0, max(uSeaLevelZ, vWorldPos.y) - uCamPos.y);
          float depthAtten = exp(-camDepth * 0.012);

          vec3 skyZenith = mix(vec3(0.42, 0.79, 0.98), vec3(0.09, 0.19, 0.36), uNightFactor);
          vec3 skyEdge = mix(vec3(0.16, 0.58, 0.76), vec3(0.04, 0.11, 0.22), uNightFactor);
          vec3 aperture = mix(skyEdge, skyZenith, coreMask) * (0.42 + 0.58 * depthAtten);

          // Refracted solar glare inside Snell's window
          float sunRefract = pow(max(dot(rayUp, normalize(vec3(L.x * 0.75, max(L.y, 0.28), L.z * 0.75))), 0.0), 42.0);
          aperture += mix(vec3(1.0, 0.97, 0.88), vec3(0.55, 0.72, 0.96), uNightFactor) * sunRefract * snellMask * depthAtten * 1.15;

          // Total internal reflection outside Snell's window fades to deep ocean teal-navy
          vec3 tirColor = mix(vec3(0.025, 0.165, 0.245), vec3(0.010, 0.068, 0.125), 1.0 - max(rayUp.y, 0.0));
          tirColor = mix(tirColor, vec3(0.008, 0.050, 0.100), clamp(uNightFactor * 0.75 + camDepth / 220.0, 0.0, 1.0));

          // Shimmering wave caustic ring right along the Snell boundary
          float rimD = (cosTheta - 0.65) / 0.055;
          float rimBand = exp(-(rimD * rimD));
          vec3 rimGlow = vec3(0.28, 0.82, 0.95) * rimBand * 0.28 * depthAtten * mix(1.0, 0.25, uNightFactor);

          vec3 uwCol = mix(tirColor, aperture, snellMask) + rimGlow;
          float uwAlpha = mix(0.94, 0.82, snellMask);
          gl_FragColor = vec4(uwCol, uwAlpha);
          return;
        }

        // Above-water: Schlick Fresnel sky reflection + sun specular + depth tint
        vec3 V = normalize(uCamPos - vWorldPos);
        vec3 H = normalize(L + V);

        float ndotv = max(dot(N, V), 0.0);
        float fresnel = 0.02 + 0.98 * pow(max(1.0 - ndotv, 0.0001), 4.2);
        float spec = pow(max(dot(N, H), 0.0001), 140.0);
        float scatter = pow(max(dot(-L, V), 0.0001), 4.0) * (1.0 - ndotv) * 0.35;

        vec3 deepDay = uHasMarine > 0.5 ? vec3(0.025, 0.135, 0.245) : vec3(0.045, 0.185, 0.285);
        vec3 shallowDay = uHasMarine > 0.5 ? vec3(0.06, 0.36, 0.44) : vec3(0.11, 0.34, 0.44);
        vec3 skyDay = vec3(0.54, 0.74, 0.96);

        vec3 deepNight = vec3(0.015, 0.045, 0.095);
        vec3 shallowNight = vec3(0.035, 0.095, 0.175);
        vec3 skyNight = vec3(0.11, 0.19, 0.35);

        vec3 deep = mix(deepDay, deepNight, uNightFactor);
        vec3 shallow = mix(shallowDay, shallowNight, uNightFactor);
        vec3 sky = mix(skyDay, skyNight, uNightFactor);

        float depthMix = vOceanMask > .5 ? .30 + .7*exp(-column*.12) : .35 + .3*sin(p.x*.03+p.y*.04);
        vec3 col = mix(deep, shallow, depthMix);
        col += vec3(0.06, 0.32, 0.38) * scatter * (1.0 - uNightFactor);
        col = mix(col, sky, clamp(fresnel * 0.82, 0.0, 0.92));
        col += mix(vec3(1.0, 0.96, 0.88), vec3(0.55, 0.7, 0.95), uNightFactor) * spec * mix(1.45, 0.4, uNightFactor);

        float alpha = mix(0.72, 0.94, fresnel);
        if (vOceanMask > .5) alpha = mix(alpha, .995, smoothstep(2., 34., column));
        gl_FragColor = vec4(col, alpha);
      }
    `,
  })

  let surface: THREE.PlaneGeometry | undefined
  if (seabed) {
    const [sx, sy] = seabed.size
    surface = new THREE.PlaneGeometry(sx, sy, Math.min(320, Math.ceil(sx / 2)), Math.min(320, Math.ceil(sy / 2)))
    surface.rotateX(-Math.PI / 2)
    surface.translate(0, seaLevelZ ?? 0, 0)
    const mask = new Float32Array(surface.attributes.position.count).fill(1)
    surface.setAttribute('oceanMask', new THREE.BufferAttribute(mask, 1))
    const sea = new THREE.Mesh(surface, waterMat)
    sea.name = 'OceanSurface'
    group.add(sea)
  }

  let geo: THREE.BufferGeometry | null = null
  if (positions.length > 0) {
    geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2))
    geo.setAttribute('oceanMask', new THREE.Float32BufferAttribute(oceanMask, 1))
    geo.computeVertexNormals()
    const mesh = new THREE.Mesh(geo, waterMat)
    mesh.name = 'RealWorldWaterMesh'
    group.add(mesh)
  }

  return {
    group,
    update: (elapsed: number, camPos: THREE.Vector3, physics: PhysicsParams) => {
      waveVector(physics, uniforms.uWave.value)
      uniforms.uTime.value = elapsed
      uniforms.uCamPos.value.copy(camPos)
    },
    setSunDir: (dir: THREE.Vector3) => {
      uniforms.uSunDir.value.copy(dir).normalize()
    },
    setNightFactor: (night: number) => {
      uniforms.uNightFactor.value = night
    },
    dispose: () => {
      surface?.dispose()
      geo?.dispose()
      depthGrid?.dispose()
      waterMat.dispose()
    },
  }
}
