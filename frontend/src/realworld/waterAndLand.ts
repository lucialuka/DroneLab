/**
 * Real-world water polygons & river ribbons with animated Fresnel normal-mapped shader.
 * Landcover is NOT drawn as flat green slabs over imagery — only subtle transparent tint where useful.
 */

import * as THREE from 'three'
import type { RealWorldWater } from '@/types/realworld'
import { triangulateFootprintWithHoles } from './buildingBuilder'

export interface RealWorldWaterRig {
  group: THREE.Group
  update: (elapsed: number, camPos: THREE.Vector3) => void
  setSunDir: (dir: THREE.Vector3) => void
  setNightFactor: (night: number) => void
  dispose: () => void
}

export function buildRealWorldWater(waterList: RealWorldWater[]): RealWorldWaterRig {
  const group = new THREE.Group()
  group.name = 'RealWorldWater'

  const positions: number[] = []
  const uvs: number[] = []

  for (const w of waterList) {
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
      }
    }
  }

  const uniforms = {
    uTime: { value: 0 },
    uSunDir: { value: new THREE.Vector3(0.5, 0.75, 0.4).normalize() },
    uCamPos: { value: new THREE.Vector3() },
    uNightFactor: { value: 0.0 },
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
      varying vec3 vWorldPos;
      varying vec2 vUv;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uSunDir;
      uniform vec3 uCamPos;
      uniform float uNightFactor;
      varying vec3 vWorldPos;
      varying vec2 vUv;

      void main() {
        vec2 p = vWorldPos.xz;
        float nx = cos(p.x * 0.25 + uTime * 1.4) * 0.09 + cos(p.y * 0.48 - uTime * 1.9) * 0.05;
        float nz = sin(p.y * 0.31 - uTime * 1.3) * 0.09 + sin(p.x * 0.55 + uTime * 2.1) * 0.05;
        vec3 N = normalize(vec3(nx, 1.0, nz));
        vec3 V = normalize(uCamPos - vWorldPos);
        vec3 L = normalize(uSunDir);
        vec3 H = normalize(L + V);

        float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.4);
        float spec = pow(max(dot(N, H), 0.0), 120.0);

        vec3 deepDay = vec3(0.05, 0.19, 0.29);
        vec3 shallowDay = vec3(0.11, 0.34, 0.44);
        vec3 skyDay = vec3(0.52, 0.72, 0.94);

        vec3 deepNight = vec3(0.02, 0.05, 0.10);
        vec3 shallowNight = vec3(0.04, 0.10, 0.18);
        vec3 skyNight = vec3(0.12, 0.20, 0.36);

        vec3 deep = mix(deepDay, deepNight, uNightFactor);
        vec3 shallow = mix(shallowDay, shallowNight, uNightFactor);
        vec3 sky = mix(skyDay, skyNight, uNightFactor);

        vec3 col = mix(deep, shallow, 0.35 + 0.3 * sin(p.x * 0.03 + p.y * 0.04));
        col = mix(col, sky, fresnel * 0.76);
        col += mix(vec3(1.0, 0.96, 0.88), vec3(0.55, 0.7, 0.95), uNightFactor) * spec * mix(1.3, 0.4, uNightFactor);

        float alpha = mix(0.74, 0.94, fresnel);
        gl_FragColor = vec4(col, alpha);
      }
    `,
  })

  let geo: THREE.BufferGeometry | null = null
  if (positions.length > 0) {
    geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2))
    geo.computeVertexNormals()
    const mesh = new THREE.Mesh(geo, waterMat)
    mesh.name = 'RealWorldWaterMesh'
    group.add(mesh)
  }

  return {
    group,
    update: (elapsed: number, camPos: THREE.Vector3) => {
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
      geo?.dispose()
      waterMat.dispose()
    },
  }
}
