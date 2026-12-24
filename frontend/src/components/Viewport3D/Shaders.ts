import * as THREE from 'three'
import type { ShaderMode, WeatherType } from '@/types/dronelab'

/**
 * Canonical coordinate conversion:
 * Backend physics ENU (+X East/Forward, +Y North/Left, +Z Up)
 * -> Three.js right-handed Y-up (+X Forward, +Y Up, -Z Left).
 * Pure rotation of -90 deg around +X (determinant +1).
 */
export function enuToThree(
  v: readonly [number, number, number] | number[],
  target = new THREE.Vector3(),
): THREE.Vector3 {
  return target.set(v[0] ?? 0, v[2] ?? 0, -(v[1] ?? 0))
}

/**
 * Convert scalar-first ENU quaternion [w, x, y, z] -> Three.js Y-up Quaternion.
 */
export function enuQuatToThree(
  q: readonly [number, number, number, number] | number[],
  target = new THREE.Quaternion(),
): THREE.Quaternion {
  const w = q[0] ?? 1
  const x = q[1] ?? 0
  const y = q[2] ?? 0
  const z = q[3] ?? 0
  return target.set(x, z, -y, w).normalize()
}

/**
 * Safely dispose geometries, materials, and textures in a Three.js subtree.
 */
export function disposeObject3D(obj: THREE.Object3D): void {
  const disposedMaterials = new Set<THREE.Material>()
  const disposedGeometries = new Set<THREE.BufferGeometry>()
  const disposedTextures = new Set<THREE.Texture>()

  obj.traverse((child) => {
    const mesh = child as THREE.Mesh & { geometry?: THREE.BufferGeometry; material?: THREE.Material | THREE.Material[] }
    if (mesh.geometry && !disposedGeometries.has(mesh.geometry)) {
      disposedGeometries.add(mesh.geometry)
      mesh.geometry.dispose()
    }
    const mats = Array.isArray(mesh.material)
      ? mesh.material
      : mesh.material
        ? [mesh.material]
        : []
    for (const mat of mats) {
      if (disposedMaterials.has(mat)) continue
      disposedMaterials.add(mat)
      for (const value of Object.values(mat as unknown as Record<string, unknown>)) {
        if (value instanceof THREE.Texture && !disposedTextures.has(value)) {
          disposedTextures.add(value)
          value.dispose()
        }
      }
      mat.dispose()
    }
  })
}

export interface WeatherPalette {
  zenith: THREE.Color
  horizon: THREE.Color
  ground: THREE.Color
  sunColor: THREE.Color
  sunDir: THREE.Vector3
  fogColor: THREE.Color
  fogDensity: number
  ambientIntensity: number
  sunIntensity: number
  stars: number
  clouds: number
  rain: number
}

export function getWeatherPalette(weather: WeatherType): WeatherPalette {
  switch (weather) {
    case 'overcast':
      return {
        zenith: new THREE.Color('#131924'),
        horizon: new THREE.Color('#283241'),
        ground: new THREE.Color('#07090d'),
        sunColor: new THREE.Color('#c7d4e6'),
        sunDir: new THREE.Vector3(0.45, 0.72, 0.52).normalize(),
        fogColor: new THREE.Color('#1c2430'),
        fogDensity: 0.0042,
        ambientIntensity: 0.95,
        sunIntensity: 1.0,
        stars: 0.0,
        clouds: 0.85,
        rain: 0.0,
      }
    case 'fog':
      return {
        zenith: new THREE.Color('#121821'),
        horizon: new THREE.Color('#303a47'),
        ground: new THREE.Color('#090c11'),
        sunColor: new THREE.Color('#d2dbe6'),
        sunDir: new THREE.Vector3(0.3, 0.45, 0.84).normalize(),
        fogColor: new THREE.Color('#252f3b'),
        fogDensity: 0.0095,
        ambientIntensity: 1.05,
        sunIntensity: 0.75,
        stars: 0.0,
        clouds: 0.55,
        rain: 0.0,
      }
    case 'rain':
      return {
        zenith: new THREE.Color('#090e17'),
        horizon: new THREE.Color('#1c2636'),
        ground: new THREE.Color('#05070a'),
        sunColor: new THREE.Color('#9ab6d8'),
        sunDir: new THREE.Vector3(0.35, 0.6, 0.7).normalize(),
        fogColor: new THREE.Color('#141d2a'),
        fogDensity: 0.006,
        ambientIntensity: 0.8,
        sunIntensity: 0.85,
        stars: 0.0,
        clouds: 0.95,
        rain: 1.0,
      }
    case 'night':
      return {
        zenith: new THREE.Color('#010308'),
        horizon: new THREE.Color('#0a1528'),
        ground: new THREE.Color('#010204'),
        sunColor: new THREE.Color('#99b8ff'),
        sunDir: new THREE.Vector3(-0.5, 0.55, -0.66).normalize(),
        fogColor: new THREE.Color('#060c18'),
        fogDensity: 0.0038,
        ambientIntensity: 0.55,
        sunIntensity: 0.9,
        stars: 1.0,
        clouds: 0.15,
        rain: 0.0,
      }
    case 'clear':
    default:
      return {
        zenith: new THREE.Color('#040a16'),
        horizon: new THREE.Color('#172c47'),
        ground: new THREE.Color('#030508'),
        sunColor: new THREE.Color('#fff2dc'),
        sunDir: new THREE.Vector3(0.58, 0.64, 0.5).normalize(),
        fogColor: new THREE.Color('#0e1a2c'),
        fogDensity: 0.0024,
        ambientIntensity: 0.85,
        sunIntensity: 2.0,
        stars: 0.18,
        clouds: 0.25,
        rain: 0.0,
      }
  }
}

export function createSkyDomeMaterial(weather: WeatherType = 'clear'): THREE.ShaderMaterial {
  const p = getWeatherPalette(weather)
  return new THREE.ShaderMaterial({
    name: 'DroneLabSkyDome',
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      uTime: { value: 0 },
      uZenith: { value: p.zenith.clone() },
      uHorizon: { value: p.horizon.clone() },
      uGround: { value: p.ground.clone() },
      uSunColor: { value: p.sunColor.clone() },
      uSunDir: { value: p.sunDir.clone() },
      uStars: { value: p.stars },
      uClouds: { value: p.clouds },
      uDay: { value: 0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorldDir;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldDir = normalize(position);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uZenith;
      uniform vec3 uHorizon;
      uniform vec3 uGround;
      uniform vec3 uSunColor;
      uniform vec3 uSunDir;
      uniform float uStars;
      uniform float uClouds;
      uniform float uDay;
      varying vec3 vWorldDir;

      float hash(vec2 p) {
        return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
      }

      float noise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), u.x),
          mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
          u.y
        );
      }

      float fbm(vec2 p) {
        float v = 0.0;
        float a = 0.5;
        mat2 m = mat2(0.8, 0.6, -0.6, 0.8);
        for (int i = 0; i < 4; i++) {
          v += a * noise(p);
          p = m * p * 2.02;
          a *= 0.5;
        }
        return v;
      }

      void main() {
        vec3 d = normalize(vWorldDir);
        float h = d.y;
        vec3 col = h >= 0.0
          ? mix(uHorizon, uZenith, pow(clamp(h, 0.0, 1.0), 0.52))
          : mix(uHorizon, uGround, pow(clamp(-h, 0.0, 1.0), 0.45));

        // Horizon atmospheric scattering band
        float band = exp(-abs(h) * 8.5);
        col += mix(vec3(0.06, 0.14, 0.25), uSunColor * 0.22, 0.5) * band;

        // Subtle procedural clouds in upper hemisphere
        if (h > 0.03 && uClouds > 0.01) {
          vec2 uv = d.xz / (h + 0.18) * 1.35 + vec2(uTime * 0.008, uTime * 0.004);
          float c = fbm(uv);
          float cloudMask = smoothstep(0.45, 0.82, c) * smoothstep(0.03, 0.22, h) * uClouds;
          vec3 cloudCol = mix(uHorizon * 1.25, uSunColor * 0.55, 0.28);
          col = mix(col, cloudCol, cloudMask * 0.55);
        }

        // Sun / moon glow + crisp disk
        float sunAmt = max(dot(d, normalize(uSunDir)), 0.0);
        col += uSunColor * pow(sunAmt, 14.0) * 0.28;
        col += uSunColor * pow(sunAmt, 180.0) * 0.85;
        col += uSunColor * smoothstep(0.9992, 0.9997, sunAmt) * 1.6;

        // Subtle starfield on clear/night skies
        if (h > 0.06 && uStars > 0.01) {
          vec2 sp = floor(d.xz / (h + 0.25) * 180.0);
          float s = hash(sp);
          float twinkle = 0.65 + 0.35 * sin(uTime * 2.2 + s * 62.8);
          float star = step(0.9968, s) * twinkle * smoothstep(0.06, 0.35, h) * uStars;
          col += vec3(0.82, 0.9, 1.0) * star;
        }

        // Light theme: a warm daylight sky that meets the beige backdrop at the horizon.
        vec3 daySky = mix(vec3(0.905, 0.875, 0.81), vec3(0.72, 0.80, 0.86), pow(clamp(h, 0.0, 1.0), 0.6));
        daySky += vec3(0.08, 0.06, 0.02) * pow(sunAmt, 40.0);
        col = mix(col, daySky, uDay);
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  })
}

export function createTerrainContourMaterial(
  minHeight: number,
  maxHeight: number,
  waterLevel: number,
  waterEnabled: boolean,
  sunDir: THREE.Vector3,
  mode: ShaderMode = 'pbr',
): THREE.ShaderMaterial {
  const modeIdx = mode === 'wireframe' ? 1 : mode === 'contour' ? 2 : mode === 'thermal' ? 3 : 0
  return new THREE.ShaderMaterial({
    name: 'DroneLabTerrain',
    uniforms: {
      uMinH: { value: minHeight },
      uMaxH: { value: Math.max(maxHeight, minHeight + 0.5) },
      uWaterLevel: { value: waterLevel },
      uWaterEnabled: { value: waterEnabled ? 1.0 : 0.0 },
      uSunDir: { value: sunDir.clone().normalize() },
      uTime: { value: 0 },
      uMode: { value: modeIdx },
      uDay: { value: 0 },
      uFogColor: { value: new THREE.Color('#0e1a2c') },
      uFogDensity: { value: 0.0024 },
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
      uniform float uWaterEnabled;
      uniform vec3 uSunDir;
      uniform float uTime;
      uniform int uMode;
      uniform vec3 uFogColor;
      uniform float uFogDensity;
      uniform float uDay;
      uniform vec3 uCamPos;

      varying vec3 vWorldPos;
      varying vec3 vNormalW;

      vec3 thermalPalette(float t) {
        vec3 c0 = vec3(0.05, 0.03, 0.18);
        vec3 c1 = vec3(0.32, 0.05, 0.45);
        vec3 c2 = vec3(0.78, 0.16, 0.32);
        vec3 c3 = vec3(0.98, 0.58, 0.12);
        vec3 c4 = vec3(0.98, 0.96, 0.72);
        if (t < 0.25) return mix(c0, c1, t * 4.0);
        if (t < 0.5) return mix(c1, c2, (t - 0.25) * 4.0);
        if (t < 0.75) return mix(c2, c3, (t - 0.5) * 4.0);
        return mix(c3, c4, (t - 0.75) * 4.0);
      }

      void main() {
        vec3 N = normalize(vNormalW);
        float h = vWorldPos.y;
        float t = clamp((h - uMinH) / max(uMaxH - uMinH, 0.5), 0.0, 1.0);
        float slope = 1.0 - clamp(N.y, 0.0, 1.0);
        float diff = max(dot(N, normalize(uSunDir)), 0.0);
        float light = 0.32 + diff * 0.78;

        // Metric topographic contour lines (2m minor, 10m major)
        float minorDist = abs(fract(h * 0.5 + 0.5) - 0.5);
        float minorLine = 1.0 - smoothstep(0.015, 0.055, minorDist);
        float majorDist = abs(fract(h * 0.1 + 0.5) - 0.5);
        float majorLine = 1.0 - smoothstep(0.008, 0.028, majorDist);

        // Tactical dark meter grid (10m minor, 50m major)
        vec2 g10 = abs(fract(vWorldPos.xz * 0.1 + 0.5) - 0.5) / max(fwidth(vWorldPos.xz * 0.1), 0.0001);
        float grid10 = 1.0 - min(min(g10.x, g10.y), 1.0);
        vec2 g50 = abs(fract(vWorldPos.xz * 0.02 + 0.5) - 0.5) / max(fwidth(vWorldPos.xz * 0.02), 0.0001);
        float grid50 = 1.0 - min(min(g50.x, g50.y), 1.0);

        vec3 col;
        if (uMode == 2) {
          // Engineering CAD contour + scanline
          col = mix(vec3(0.02, 0.04, 0.07), vec3(0.06, 0.16, 0.28), t);
          float scan = exp(-pow(fract((vWorldPos.x + vWorldPos.z) * 0.012 - uTime * 0.08) - 0.5, 2.0) * 180.0);
          col += vec3(0.18, 0.72, 1.0) * (minorLine * 0.22 + majorLine * 0.78);
          col += vec3(0.05, 0.45, 0.85) * grid10 * 0.2;
          col += vec3(0.12, 0.88, 1.0) * scan * 0.35;
        } else if (uMode == 3) {
          // Thermal false color sensor shader
          float dist = length(vWorldPos - uCamPos);
          float thermal = clamp(t * 0.65 + (1.0 - slope) * 0.2 + clamp(1.0 - dist / 180.0, 0.0, 0.35), 0.0, 1.0);
          col = thermalPalette(thermal) * (0.65 + diff * 0.35);
          col += vec3(1.0, 0.9, 0.6) * majorLine * 0.14;
        } else {
          // Pure black DroneLab hypsometric PBR terrain
          vec3 lowCol = vec3(0.045, 0.072, 0.095);
          vec3 midCol = vec3(0.085, 0.125, 0.138);
          vec3 highCol = vec3(0.18, 0.22, 0.26);
          vec3 rockCol = vec3(0.14, 0.145, 0.165);
          vec3 peakCol = vec3(0.32, 0.38, 0.44);

          col = mix(lowCol, midCol, smoothstep(0.0, 0.45, t));
          col = mix(col, highCol, smoothstep(0.42, 0.78, t));
          col = mix(col, peakCol, smoothstep(0.76, 1.0, t));
          col = mix(col, rockCol, smoothstep(0.18, 0.55, slope));
          col *= light;

          // Subtle topographic isolines and dark tactical grid
          col += vec3(0.16, 0.52, 0.82) * minorLine * 0.09;
          col += vec3(0.26, 0.72, 1.0) * majorLine * 0.28;
          col += vec3(0.18, 0.42, 0.68) * grid10 * 0.08;
          col += vec3(0.24, 0.65, 1.0) * grid50 * 0.16;

          if (uWaterEnabled > 0.5) {
            float shore = exp(-abs(h - uWaterLevel) * 1.4);
            col += vec3(0.1, 0.55, 0.85) * shore * 0.3;
          }
          if (uDay > 0.5 && uMode != 1) {
            vec3 sand = mix(vec3(0.63, 0.62, 0.48), vec3(0.79, 0.73, 0.60), smoothstep(0.0, 0.5, t));
            sand = mix(sand, vec3(0.89, 0.86, 0.79), smoothstep(0.6, 1.0, t));
            sand = mix(sand, vec3(0.62, 0.56, 0.48), smoothstep(0.18, 0.55, slope));
            sand *= clamp(0.55 + light * 0.45, 0.6, 1.08);
            sand = mix(sand, vec3(0.34, 0.33, 0.28), clamp(minorLine * 0.12 + majorLine * 0.35 + grid50 * 0.2, 0.0, 0.6));
            if (uWaterEnabled > 0.5) sand = mix(sand, vec3(0.45, 0.66, 0.72), exp(-abs(h - uWaterLevel) * 1.4) * 0.5);
            col = sand;
          }
          if (uMode == 1) {
            col *= 0.35;
          }
        }

        // Exponential distance fog matching sky dome horizon
        float dist = length(vWorldPos - uCamPos);
        float fogAmt = 1.0 - exp(-pow(dist * uFogDensity, 2.0));
        col = mix(col, uFogColor, clamp(fogAmt, 0.0, 0.88));

        gl_FragColor = vec4(col, 1.0);
      }
    `,
    wireframe: mode === 'wireframe',
  })
}

export function createWaterMaterial(sunDir: THREE.Vector3): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    name: 'DroneLabWater',
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uSunDir: { value: sunDir.clone().normalize() },
      uCamPos: { value: new THREE.Vector3() },
      uDeepColor: { value: new THREE.Color('#041628') },
      uShallowColor: { value: new THREE.Color('#0c4a6e') },
      uSkyColor: { value: new THREE.Color('#3291ff') },
      uFlowDir: { value: new THREE.Vector2(1.0, 0.25) },
      uMode: { value: 0 },
    },
    vertexShader: /* glsl */ `
      uniform float uTime;
      uniform vec2 uFlowDir;
      varying vec3 vWorldPos;
      varying float vWave;
      varying vec2 vUv;
      void main() {
        vUv = uv;
        vec3 pos = position;
        vec4 wp0 = modelMatrix * vec4(pos, 1.0);
        float w1 = sin(dot(wp0.xz, vec2(0.28, 0.14)) + uTime * 1.45) * 0.08;
        float w2 = sin(dot(wp0.xz, vec2(-0.19, 0.34)) - uTime * 1.9) * 0.06;
        float w3 = sin(dot(wp0.xz, normalize(uFlowDir) * 0.65) - uTime * 2.5) * 0.035;
        vWave = w1 + w2 + w3;
        pos.z += vWave; // plane is rotated -90 around X so local Z is world Y
        vec4 wp = modelMatrix * vec4(pos, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uSunDir;
      uniform vec3 uCamPos;
      uniform vec3 uDeepColor;
      uniform vec3 uShallowColor;
      uniform vec3 uSkyColor;
      uniform int uMode;
      varying vec3 vWorldPos;
      varying float vWave;
      varying vec2 vUv;

      void main() {
        vec2 p = vWorldPos.xz;
        float nx = cos(p.x * 0.55 + uTime * 1.8) * 0.12 + cos(p.y * 0.85 - uTime * 2.2) * 0.07;
        float nz = sin(p.y * 0.62 - uTime * 1.6) * 0.12 + sin(p.x * 0.92 + uTime * 2.4) * 0.06;
        vec3 N = normalize(vec3(nx, 1.0, nz));
        vec3 V = normalize(uCamPos - vWorldPos);
        vec3 L = normalize(uSunDir);
        vec3 H = normalize(L + V);

        float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.6);
        float spec = pow(max(dot(N, H), 0.0), 96.0);

        // Shoreline / border foam ripple
        float edgeDist = min(min(vUv.x, 1.0 - vUv.x), min(vUv.y, 1.0 - vUv.y));
        float foam = smoothstep(0.08, 0.0, edgeDist) * (0.45 + 0.55 * sin(uTime * 3.0 + p.x * 0.5 + p.y * 0.5));
        float crestFoam = smoothstep(0.11, 0.17, vWave) * 0.35;

        vec3 col = mix(uDeepColor, uShallowColor, 0.35 + 0.35 * sin(p.x * 0.05 + p.y * 0.04));
        col = mix(col, uSkyColor * 0.72, fresnel * 0.72);
        col += vec3(0.95, 0.98, 1.0) * spec * 1.2;
        col = mix(col, vec3(0.75, 0.92, 1.0), clamp(foam * 0.65 + crestFoam, 0.0, 0.8));

        if (uMode == 3) {
          col = vec3(0.06, 0.08, 0.28) + vec3(0.1, 0.3, 0.65) * fresnel;
        } else if (uMode == 2) {
          col = vec3(0.03, 0.14, 0.28) + vec3(0.18, 0.75, 1.0) * (fresnel * 0.6 + foam * 0.5);
        }

        float alpha = mix(0.68, 0.92, fresnel);
        gl_FragColor = vec4(col, alpha);
      }
    `,
    wireframe: false,
  })
}

export function createStudioFloorMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    name: 'DroneLabStudioFloor',
    transparent: true,
    depthWrite: false,
    uniforms: {
      uTime: { value: 0 },
      uMode: { value: 0 },
      uLight: { value: 0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vPos;
      void main() {
        vPos = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform int uMode;
      uniform float uLight;
      varying vec3 vPos;
      void main() {
        float r = length(vPos.xy);
        float fade = 1.0 - smoothstep(1.2, 4.4, r);
        vec2 gFine = abs(fract(vPos.xy * 5.0 + 0.5) - 0.5) / max(fwidth(vPos.xy * 5.0), 0.001);
        float fine = (1.0 - min(min(gFine.x, gFine.y), 1.0)) * 0.22;
        vec2 gMain = abs(fract(vPos.xy * 1.0 + 0.5) - 0.5) / max(fwidth(vPos.xy * 1.0), 0.001);
        float mainG = (1.0 - min(min(gMain.x, gMain.y), 1.0)) * 0.42;

        // Concentric turntable calibration rings
        float ring1 = 1.0 - smoothstep(0.008, 0.022, abs(r - 0.75));
        float ring2 = 1.0 - smoothstep(0.008, 0.022, abs(r - 1.5));
        float ring3 = 1.0 - smoothstep(0.01, 0.026, abs(r - 2.6));
        float sweep = exp(-pow(abs(fract(atan(vPos.y, vPos.x) / 6.283185 + 0.5 - uTime * 0.06) - 0.5), 2.0) * 120.0) * 0.14;

        vec3 lineCol = uMode == 3 ? vec3(1.0, 0.55, 0.15) : vec3(0.2, 0.58, 1.0);
        vec3 baseCol = vec3(0.02, 0.028, 0.042);
        float ink = fine * 0.5 + mainG * 0.75 + ring1 * 0.55 + ring2 * 0.42 + ring3 * 0.3 + sweep;
        vec3 col = baseCol + lineCol * ink;
        if (uLight > 0.5) col = mix(vec3(0.82, 0.78, 0.70), lineCol * 0.55, clamp(ink, 0.0, 1.0));
        float alpha = fade * (0.28 + mainG * 0.35 + (ring1 + ring2 + ring3) * 0.35 + fine * 0.15);
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.85));
      }
    `,
  })
}

export function createCadShaderMaterial(mode: 'contour' | 'thermal'): THREE.ShaderMaterial {
  const isThermal = mode === 'thermal'
  return new THREE.ShaderMaterial({
    name: isThermal ? 'DroneLabRobotThermal' : 'DroneLabRobotContour',
    uniforms: {
      uTime: { value: 0 },
      uIsThermal: { value: isThermal ? 1.0 : 0.0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uIsThermal;
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      void main() {
        vec3 N = normalize(vNormalW);
        vec3 V = normalize(cameraPosition - vWorldPos);
        float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.4);
        if (uIsThermal > 0.5) {
          float heat = clamp(0.45 + 0.35 * (1.0 - fresnel) + 0.2 * N.y, 0.0, 1.0);
          vec3 col = mix(vec3(0.6, 0.08, 0.42), vec3(1.0, 0.82, 0.16), heat);
          col = mix(col, vec3(1.0, 0.98, 0.86), smoothstep(0.75, 1.0, heat));
          gl_FragColor = vec4(col, 1.0);
        } else {
          float lines = 1.0 - smoothstep(0.03, 0.09, abs(fract(vWorldPos.y * 12.0 - uTime * 0.4) - 0.5));
          vec3 base = vec3(0.04, 0.12, 0.22);
          vec3 rim = vec3(0.22, 0.84, 1.0) * (fresnel * 1.15 + lines * 0.48);
          gl_FragColor = vec4(base + rim, 1.0);
        }
      }
    `,
  })
}

export function createDownwashMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    name: 'DroneLabDownwash',
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uPower: { value: 0.5 },
      uColor: { value: new THREE.Color('#3291ff') },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uPower;
      uniform vec3 uColor;
      varying vec2 vUv;
      void main() {
        float y = vUv.y;
        float ring = pow(max(sin((y * 16.0) + uTime * (6.0 + uPower * 12.0)), 0.0), 4.0);
        float env = smoothstep(0.0, 0.2, y) * smoothstep(1.0, 0.15, y);
        float alpha = ring * env * clamp(uPower, 0.0, 1.0) * 0.28;
        gl_FragColor = vec4(uColor, alpha);
      }
    `,
  })
}

export interface WindFieldSystem {
  group: THREE.Group
  update: (dt: number, windEnu: readonly [number, number, number], turbulence: number, elapsed: number) => void
  setVisible: (visible: boolean) => void
  dispose: () => void
}

/**
 * GPU-friendly wind streamline particles drifting across the 3D environment.
 */
export function createWindField(areaSize: number, count = 240): WindFieldSystem {
  const group = new THREE.Group()
  group.name = 'WindStreamlines'

  const positions = new Float32Array(count * 6) // 2 vertices per streamline segment
  const seeds = new Float32Array(count * 3)
  const half = Math.max(40, areaSize * 0.5)

  for (let i = 0; i < count; i++) {
    seeds[i * 3 + 0] = (Math.random() * 2 - 1) * half
    seeds[i * 3 + 1] = 2 + Math.random() * 38
    seeds[i * 3 + 2] = (Math.random() * 2 - 1) * half
  }

  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3))
  const mat = new THREE.LineBasicMaterial({
    color: 0x67c3ff,
    transparent: true,
    opacity: 0.24,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  })
  const lines = new THREE.LineSegments(geo, mat)
  lines.frustumCulled = false
  group.add(lines)

  const windThree = new THREE.Vector3()
  const update = (dt: number, windEnu: readonly [number, number, number], turbulence: number, elapsed: number) => {
    enuToThree(windEnu, windThree)
    const speed = windThree.length()
    const visible = speed > 0.25 || turbulence > 0.1
    lines.visible = visible
    if (!visible) return

    const dir = speed > 0.05 ? windThree.clone().normalize() : new THREE.Vector3(1, 0, 0)
    const len = THREE.MathUtils.clamp(speed * 0.75 + 1.5, 1.5, 9.0)
    const stepSpeed = Math.max(speed * 2.2, 2.0)

    const attr = geo.getAttribute('position') as THREE.BufferAttribute
    for (let i = 0; i < count; i++) {
      let x = seeds[i * 3 + 0] + dir.x * stepSpeed * dt
      let y = seeds[i * 3 + 1] + (dir.y * stepSpeed + Math.sin(elapsed * 2.1 + i * 0.7) * turbulence * 2.2) * dt
      let z = seeds[i * 3 + 2] + dir.z * stepSpeed * dt

      if (x > half) x = -half
      if (x < -half) x = half
      if (z > half) z = -half
      if (z < -half) z = half
      if (y > 42) y = 2
      if (y < 1.5) y = 38

      seeds[i * 3 + 0] = x
      seeds[i * 3 + 1] = y
      seeds[i * 3 + 2] = z

      const base = i * 6
      positions[base + 0] = x
      positions[base + 1] = y
      positions[base + 2] = z
      positions[base + 3] = x - dir.x * len
      positions[base + 4] = y - dir.y * len
      positions[base + 5] = z - dir.z * len
    }
    attr.needsUpdate = true
    mat.opacity = THREE.MathUtils.clamp(0.12 + speed * 0.03 + turbulence * 0.12, 0.08, 0.42)
  }

  return {
    group,
    update,
    setVisible: (v: boolean) => {
      group.visible = v
    },
    dispose: () => {
      disposeObject3D(group)
    },
  }
}
