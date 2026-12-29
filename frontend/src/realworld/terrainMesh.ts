import * as THREE from 'three'
import { sectionWalls } from './sectionWalls'
import { resolveAssetUrl } from '@/lib/runtimeConfig'
import type { ShaderMode } from '@/types/dronelab'
import type { RealWorldBathymetry, RealWorldQuality, RealWorldScene } from '@/types/realworld'
import { generateFixtureImageryDataUrl } from './fixtures/demoScene'
import { MAX_MAP_LATITUDE } from './geo'

export interface RealWorldTerrainRig {
  group: THREE.Group
  mesh: THREE.Mesh
  wireframeOverlay: THREE.Mesh
  sampleZ: (xEnu: number, yEnu: number) => number
  applyShaderMode: (mode: ShaderMode) => void
  setSunDir: (dir: THREE.Vector3) => void
  setNightFactor: (night: number) => void
  setCameraPos: (pos: THREE.Vector3) => void
  setFog: (color: THREE.Color, density: number) => void
  setTime: (elapsed: number) => void
  setMarineView: (survey: boolean, cameraForward: THREE.Vector3) => void
  dispose: () => void
}

function qualityStride(cols: number, rows: number, quality: RealWorldQuality): number {
  const maxDim = Math.max(cols, rows)
  const target =
    quality === 'low' ? 129 : quality === 'medium' ? 257 : quality === 'high' ? 513 : 1025
  if (maxDim <= target) return 1
  return Math.max(1, Math.ceil((maxDim - 1) / (target - 1)))
}

function mercatorNorthing(lat: number): number {
  const clamped = Math.max(-MAX_MAP_LATITUDE, Math.min(MAX_MAP_LATITUDE, lat))
  return Math.asinh(Math.tan(THREE.MathUtils.degToRad(clamped)))
}

/**
 * Bilinear height sampling from row-major Float32Array (row 0 = SOUTH edge, col 0 = WEST edge).
 */
export function makeTerrainSampler(
  heights: Float32Array,
  cols: number,
  rows: number,
  sizeX: number,
  sizeY: number,
): (xEnu: number, yEnu: number) => number {
  const halfX = sizeX * 0.5
  const halfY = sizeY * 0.5
  return (xEnu: number, yEnu: number): number => {
    if (cols < 2 || rows < 2 || heights.length < cols * rows) return 0
    const u = Math.max(0, Math.min(1, (xEnu + halfX) / sizeX))
    const v = Math.max(0, Math.min(1, (yEnu + halfY) / sizeY))
    const fc = u * (cols - 1)
    const fr = v * (rows - 1)
    const c0 = Math.min(cols - 2, Math.floor(fc))
    const r0 = Math.min(rows - 2, Math.floor(fr))
    const tc = fc - c0
    const tr = fr - r0
    const h00 = heights[r0 * cols + c0] || 0
    const h10 = heights[r0 * cols + c0 + 1] || 0
    const h01 = heights[(r0 + 1) * cols + c0] || 0
    const h11 = heights[(r0 + 1) * cols + c0 + 1] || 0
    const h0 = h00 + (h10 - h00) * tc
    const h1 = h01 + (h11 - h01) * tc
    return h0 + (h1 - h0) * tr
  }
}

export function buildRealWorldTerrain(
  sceneData: RealWorldScene,
  heights: Float32Array,
  quality: RealWorldQuality,
  maxAnisotropy: number,
  bathymetry?: RealWorldBathymetry | null,
): RealWorldTerrainRig {
  const effectiveBathy = bathymetry !== undefined ? bathymetry : (sceneData.bathymetry ?? null)
  const group = new THREE.Group()
  group.name = 'RealWorldTerrain'

  const { cols, rows, min_z, max_z } = sceneData.terrain
  const [sizeX, sizeY] = sceneData.size_m
  const halfX = sizeX * 0.5
  const halfY = sizeY * 0.5

  const sampleZ = makeTerrainSampler(heights, cols, rows, sizeX, sizeY)

  const stride = qualityStride(cols, rows, quality)
  const outCols = Math.max(2, Math.ceil((cols - 1) / stride) + 1)
  const outRows = Math.max(2, Math.ceil((rows - 1) / stride) + 1)

  const vertCount = outCols * outRows
  const positions = new Float32Array(vertCount * 3)
  const uvs = new Float32Array(vertCount * 2)
  const { south, north } = sceneData.bbox
  const southMercator = mercatorNorthing(south)
  const imagerySpan = mercatorNorthing(north) - southMercator
  const projectImageryRows = sceneData.terrain.sample_grid === 'linear_latitude' && imagerySpan > 0

  for (let r = 0; r < outRows; r++) {
    const srcR = r === outRows - 1 ? rows - 1 : r * stride
    const v = srcR / (rows - 1) // 0 = south, 1 = north
    const yEnu = -halfY + v * sizeY
    const imageV = projectImageryRows
      ? (mercatorNorthing(south + v * (north - south)) - southMercator) / imagerySpan
      : v
    for (let c = 0; c < outCols; c++) {
      const srcC = c === outCols - 1 ? cols - 1 : c * stride
      const u = srcC / (cols - 1) // 0 = west, 1 = east
      const xEnu = -halfX + u * sizeX
      const z = heights[srcR * cols + srcC] ?? 0
      const idx = r * outCols + c
      // ENU -> Three.js: [x, z_up, -y]
      positions[idx * 3 + 0] = xEnu
      positions[idx * 3 + 1] = Number.isFinite(z) ? z : 0
      positions[idx * 3 + 2] = -yEnu
      // Satellite imagery is north-up (standard Texture flipY=true maps v=1 to top/north, v=0 to bottom/south)
      uvs[idx * 2 + 0] = u
      uvs[idx * 2 + 1] = imageV
    }
  }

  const quadCount = (outCols - 1) * (outRows - 1)
  const indices = vertCount > 65535 ? new Uint32Array(quadCount * 6) : new Uint16Array(quadCount * 6)
  let ptr = 0
  for (let r = 0; r < outRows - 1; r++) {
    for (let c = 0; c < outCols - 1; c++) {
      const i00 = r * outCols + c
      const i10 = i00 + 1
      const i01 = i00 + outCols
      const i11 = i01 + 1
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

  // Load satellite imagery texture (supports real URL or __fixture__ data URL)
  const loader = new THREE.TextureLoader()
  const imgUrl = sceneData.imagery.url.startsWith('__fixture__')
    ? generateFixtureImageryDataUrl()
    : resolveAssetUrl(sceneData.imagery.url)

  let imageryTex: THREE.Texture | null = null
  const uniforms = {
    uImagery: { value: null as THREE.Texture | null },
    uHasImagery: { value: 0.0 },
    uSunDir: { value: new THREE.Vector3(0.5, 0.75, 0.4).normalize() },
    uNightFactor: { value: 0.0 },
    uMode: { value: 0 }, // 0=pbr, 1=wire, 2=contour, 3=thermal
    uMinZ: { value: min_z },
    uMaxZ: { value: Math.max(max_z, min_z + 1) },
    uCamPos: { value: new THREE.Vector3() },
    uFogColor: { value: new THREE.Color('#8db4d8') },
    uFogDensity: { value: 0.00035 },
    uSeaLevelZ: { value: effectiveBathy?.sea_level_z ?? 0.0 },
    uHasMarine: { value: effectiveBathy?.has_marine ? 1.0 : 0.0 },
    uSurvey: { value: 0.0 },
    uCameraForward: { value: new THREE.Vector3(1, 0, 0) },
    uTurbidity: { value: effectiveBathy?.domain === 'coastal' ? 1.45 : 1.0 },
    uTime: { value: 0.0 },
  }

  if (imgUrl) {
    imageryTex = loader.load(
      imgUrl,
      (tex) => {
        tex.colorSpace = THREE.SRGBColorSpace
        tex.wrapS = THREE.ClampToEdgeWrapping
        tex.wrapT = THREE.ClampToEdgeWrapping
        tex.generateMipmaps = true
        tex.minFilter = THREE.LinearMipmapLinearFilter
        tex.magFilter = THREE.LinearFilter
        tex.anisotropy = Math.min(16, Math.max(1, maxAnisotropy))
        tex.needsUpdate = true
        uniforms.uImagery.value = tex
        uniforms.uHasImagery.value = 1.0
      },
      undefined,
      () => {
        uniforms.uHasImagery.value = 0.0
      },
    )
  }

  const material = new THREE.ShaderMaterial({
    name: 'RealWorldSatelliteTerrain',
    uniforms,
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vNormalW;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform sampler2D uImagery;
      uniform float uHasImagery;
      uniform vec3 uSunDir;
      uniform float uNightFactor;
      uniform int uMode;
      uniform float uMinZ;
      uniform float uMaxZ;
      uniform vec3 uCamPos;
      uniform vec3 uFogColor;
      uniform float uFogDensity;
      uniform float uSeaLevelZ;
      uniform float uHasMarine;
      uniform float uSurvey;
      uniform vec3 uCameraForward;
      uniform float uTurbidity;
      uniform float uTime;

      varying vec2 vUv;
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
        float a = hash21(i);
        float b = hash21(i + vec2(1.0, 0.0));
        float c = hash21(i + vec2(0.0, 1.0));
        float d = hash21(i + vec2(1.0, 1.0));
        return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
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
            o = 0.5 + 0.42 * sin(t * 0.85 + 6.28318 * o);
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
        return exp(-max(sqrt(md2) - sqrt(md1), 0.0) * 6.5);
      }

      vec3 thermalPalette(float t) {
        vec3 c0 = vec3(0.05, 0.03, 0.18);
        vec3 c1 = vec3(0.35, 0.06, 0.45);
        vec3 c2 = vec3(0.82, 0.18, 0.28);
        vec3 c3 = vec3(0.98, 0.62, 0.12);
        vec3 c4 = vec3(0.99, 0.96, 0.74);
        if (t < 0.25) return mix(c0, c1, t * 4.0);
        if (t < 0.5) return mix(c1, c2, (t - 0.25) * 4.0);
        if (t < 0.75) return mix(c2, c3, (t - 0.5) * 4.0);
        return mix(c3, c4, (t - 0.75) * 4.0);
      }

      void main() {
        vec3 N = normalize(vNormalW);
        float dist = length(vWorldPos - uCamPos);
        float h = vWorldPos.y;
        float t = clamp((h - uMinZ) / max(uMaxZ - uMinZ, 1.0), 0.0, 1.0);
        float slope = 1.0 - clamp(N.y, 0.0, 1.0);

        // Close-range micro-detail perturbation (fades out beyond 180m)
        float detailWeight = 1.0 - smoothstep(35.0, 180.0, dist);
        if (detailWeight > 0.01) {
          float n1 = valueNoise(vWorldPos.xz * 0.45);
          float n2 = valueNoise(vWorldPos.xz * 1.9 + vec2(13.7, 7.3));
          float micro = (n1 * 0.65 + n2 * 0.35 - 0.5) * 0.22 * detailWeight;
          N = normalize(N + vec3(micro, 0.0, -micro));
        }

        vec3 L = normalize(uSunDir);
        float ndotl = max(dot(N, L), 0.0);
        float dayLight = mix(0.38, 1.12, ndotl);
        float nightLight = mix(0.14, 0.26, ndotl);
        float light = mix(dayLight, nightLight, uNightFactor);

        // Subtle sky-ground hemisphere tint
        vec3 hemiTint = mix(vec3(0.96, 0.98, 1.0), vec3(0.42, 0.54, 0.78), uNightFactor);

        vec3 albedo;
        if (uHasImagery > 0.5) {
          albedo = texture2D(uImagery, vUv).rgb;
          // Subtle close-range surface grain so ortho stays crisp near ground
          if (detailWeight > 0.01) {
            float g = (valueNoise(vWorldPos.xz * 1.35) - 0.5) * 0.06 * detailWeight;
            albedo = clamp(albedo + vec3(g), 0.0, 1.0);
          }
        } else {
          // Honest neutral earth fallback while imagery loads
          vec3 low = vec3(0.18, 0.22, 0.19);
          vec3 high = vec3(0.34, 0.33, 0.31);
          albedo = mix(low, high, t);
        }

        vec3 col = albedo * light * hemiTint;

        // Bathymetric seafloor shading below uSeaLevelZ (1.5 m smooth shoreline band)
        if (uHasMarine > 0.5 && h < uSeaLevelZ + 0.75) {
          float depth = uSeaLevelZ - h;
          float shoreBlend = smoothstep(-0.75, 0.75, depth);
          float d = max(depth, 0.0);

          float nPatch = valueNoise(vWorldPos.xz * 0.045);
          float nFine = valueNoise(vWorldPos.xz * 0.22 + vec2(4.2, 9.1));

          // 1) Shallow shelf (0-25 m): sunlit warm sand & reef limestone + animated caustics
          vec3 warmSand = vec3(0.76, 0.69, 0.52);
          vec3 reefLimestone = vec3(0.34, 0.58, 0.55);
          vec3 shelfAlbedo = mix(warmSand, reefLimestone, smoothstep(0.32, 0.72, nPatch * 0.7 + nFine * 0.3));
          shelfAlbedo = mix(shelfAlbedo, vec3(0.46, 0.44, 0.38), smoothstep(0.28, 0.68, slope));
          float shelfLight = mix(mix(0.42, 1.18, ndotl), 0.20, uNightFactor);
          vec3 shelfCol = shelfAlbedo * shelfLight * vec3(0.84, 0.99, 1.02);

          if (d < 50.0) {
            float cFade = (1.0 - smoothstep(14.0, 48.0, d)) * mix(1.0, 0.2, uNightFactor);
            float vCaustic = voronoiCaustic(vWorldPos.xz * 0.14 + vec2(uTime * 0.12, -uTime * 0.09), uTime * 1.1);
            float sVal = max(0.0, sin(vWorldPos.x * 0.35 + uTime * 1.25) * cos(vWorldPos.z * 0.29 - uTime * 1.05));
            float sCaustic = sVal * sVal;
            float caustic = clamp(vCaustic * 0.75 + sCaustic * 0.45, 0.0, 1.35) * cFade * (0.38 + 0.62 * max(L.y, 0.25));
            shelfCol += vec3(0.36, 0.88, 0.95) * caustic * 0.52;
          }

          // 2) Mid continental slope (25-300 m): teal-slate rock strata & subtle bathymetric contours
          float strataBand = 0.5 + 0.5 * sin(h * 0.42 + nPatch * 3.2);
          vec3 midTeal = vec3(0.09, 0.28, 0.36);
          vec3 midSlate = vec3(0.06, 0.15, 0.24);
          vec3 midAlbedo = mix(midSlate, midTeal, 0.35 + 0.45 * strataBand + 0.2 * nFine);
          float midLight = mix(0.36, 1.08, pow(max(ndotl, 0.0001), 0.9)) * mix(1.0, 0.35, uNightFactor);
          vec3 midCol = midAlbedo * midLight + vec3(0.04, 0.14, 0.20) * (1.0 - slope) * 0.35;

          float minor25 = 1.0 - smoothstep(0.018, 0.055, abs(fract(d / 25.0 + 0.5) - 0.5));
          float major100 = 1.0 - smoothstep(0.012, 0.04, abs(fract(d / 100.0 + 0.5) - 0.5));
          float midContourFade = smoothstep(8.0, 28.0, d) * (1.0 - smoothstep(260.0, 380.0, d));
          midCol += vec3(0.18, 0.68, 0.82) * (minor25 * 0.18 + major100 * 0.34) * midContourFade;

          // 3) Deep ocean / abyssal trench (>300 m): deep indigo-slate basaltic ridges with crisp slope shading
          float ridgeSignal = smoothstep(0.12, 0.62, slope);
          vec3 abyssBase = vec3(0.032, 0.052, 0.125);
          vec3 abyssRidge = vec3(0.088, 0.135, 0.245);
          vec3 deepAlbedo = mix(abyssBase, abyssRidge, ridgeSignal * 0.78 + nPatch * 0.22);
          float deepRelief = 0.28 + 0.95 * pow(max(dot(N, normalize(vec3(L.x, max(L.y, 0.45), L.z))), 0.0001), 0.85);
          vec3 deepCol = deepAlbedo * deepRelief;
          // Subtle rim/crease highlight so submarine canyons & trenches stay vivid
          deepCol += vec3(0.07, 0.20, 0.38) * smoothstep(0.28, 0.78, slope) * (0.4 + 0.6 * ndotl);
          float minor100 = 1.0 - smoothstep(0.016, 0.05, abs(fract(d / 100.0 + 0.5) - 0.5));
          float major500 = 1.0 - smoothstep(0.012, 0.038, abs(fract(d / 500.0 + 0.5) - 0.5));
          deepCol += vec3(0.22, 0.54, 0.90) * (minor100 * 0.14 + major500 * 0.32) * smoothstep(220.0, 360.0, d);

          // Blend depth bands cleanly
          vec3 bathyCol = mix(shelfCol, midCol, smoothstep(18.0, 34.0, d));
          bathyCol = mix(bathyCol, deepCol, smoothstep(240.0, 380.0, d));

          // Retain subtle hint of ocean_base imagery when present so real reefs/shoals add variation
          if (uHasImagery > 0.5) {
            float imgInfluence = mix(0.20, 0.08, smoothstep(20.0, 260.0, d));
            bathyCol = mix(bathyCol, bathyCol * (0.78 + 0.48 * albedo), imgInfluence);
          }

          // Subtle wet shoreline darkening at 0m transition
          float wetD = depth / 0.85;
          float wetBand = exp(-(wetD * wetD)) * 0.22;
          col = mix(col * (1.0 - wetBand), bathyCol, shoreBlend);
        }

        if (uMode == 2) {
          // Contour mode (ONLY when explicitly toggled)
          float minorDist = abs(fract(h * 0.5 + 0.5) - 0.5);
          float minorLine = 1.0 - smoothstep(0.015, 0.05, minorDist);
          float majorDist = abs(fract(h * 0.1 + 0.5) - 0.5);
          float majorLine = 1.0 - smoothstep(0.008, 0.025, majorDist);
          col = mix(col * 0.35, vec3(0.04, 0.12, 0.22), 0.65);
          col += vec3(0.2, 0.78, 1.0) * (minorLine * 0.25 + majorLine * 0.8);
        } else if (uMode == 3) {
          float thermal = clamp(t * 0.6 + (1.0 - N.y) * 0.2 + 0.15 * ndotl, 0.0, 1.0);
          col = thermalPalette(thermal);
        }

        // Underwater spectral blue-teal absorption when camera is submerged, else atmospheric sky fog
        if (uHasMarine > 0.5 && uSurvey < 0.5 && uCamPos.y < uSeaLevelZ && h < uSeaLevelZ) {
          float camDepth = max(0.0, uSeaLevelZ - uCamPos.y);
          float depthTint = clamp(camDepth / 180.0, 0.0, 1.0);
          vec3 uwFog = mix(vec3(0.036, 0.22, 0.29), vec3(0.015, 0.076, 0.12), depthTint);
          float beam = smoothstep(0.70, 0.96, dot(normalize(vWorldPos - uCamPos), uCameraForward));
          float headlamp = beam * max(0.0, dot(N, normalize(uCamPos - vWorldPos))) * exp(-dist / 25.0);
          // A work light illuminates the local substrate independently of sunlight.
          float grain = valueNoise(vWorldPos.xz * 4.5) * .58 + valueNoise(vWorldPos.xz * 21.) * .42;
          vec3 sediment = mix(vec3(.16,.24,.26), vec3(.60,.57,.43), grain);
          sediment *= .74 + .45 * valueNoise(vWorldPos.xz * .61);
          col = col * mix(.92,.68,depthTint) + headlamp * mix(col,sediment,depthTint) * vec3(1.5,1.65,1.8);
          vec3 transmittance = exp(-dist * uTurbidity * vec3(0.071, 0.028, 0.019));
          col = col * transmittance + uwFog * (1.0 - exp(-dist * uTurbidity * 0.022));
        } else if (uSurvey > 0.5 && uHasMarine > 0.5) {
          float relief = 0.35 + 0.65 * max(0.0, dot(N, normalize(vec3(-0.56, 0.74, 0.38))));
          float top = min(uSeaLevelZ, uMaxZ);
          float depthBand = clamp((top - h) / max(top - uMinZ, 1.0), 0.0, 1.0);
          vec3 ramp = mix(vec3(.81,.92,.70), vec3(.10,.70,.76), smoothstep(0.,.44,depthBand));
          ramp = mix(ramp, vec3(.09,.22,.47),smoothstep(.34,1.,depthBand));
          float interval = pow(10., floor(log2(max(top-uMinZ,1.) / 8.) / log2(10.)));
          float contour = (uSeaLevelZ - h) / interval;
          float line = abs(fract(contour + .5) - .5) / max(fwidth(contour), .0001);
          float ink = (1. - smoothstep(.1,1.1,line)) * (1.-smoothstep(.15,.46,fwidth(contour)));
          if (h < uSeaLevelZ && uMode < 2) col = mix(col, ramp * relief, .92) * (1. - ink*.23);
        } else {
          float fogAmt = 1.0 - exp(-pow(dist * uFogDensity, 2.0));
          col = mix(col, uFogColor, clamp(fogAmt, 0.0, 0.92));
        }

        gl_FragColor = vec4(col, 1.0);
      }
    `,
  })

  const mesh = new THREE.Mesh(geo, material)
  mesh.receiveShadow = true
  mesh.name = 'RealWorldTerrainMesh'
  group.add(mesh)
  const walls = effectiveBathy?.has_marine
    ? sectionWalls(positions, outCols, outRows, effectiveBathy.sea_level_z, min_z, max_z, sizeX, sizeY)
    : undefined
  if (walls) group.add(walls.group)

  // Optional physics collision wireframe overlay (used when Photorealistic 3D Tiles mode is active)
  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x22d3ee,
    wireframe: true,
    transparent: true,
    opacity: 0.26,
    depthWrite: false,
  })
  const wireframeOverlay = new THREE.Mesh(geo, wireMat)
  wireframeOverlay.position.y = 0.12
  wireframeOverlay.visible = false
  wireframeOverlay.name = 'RealWorldTerrainCollisionWire'
  group.add(wireframeOverlay)

  return {
    group,
    mesh,
    wireframeOverlay,
    sampleZ,
    applyShaderMode: (mode: ShaderMode) => {
      uniforms.uMode.value =
        mode === 'wireframe' ? 1 : mode === 'contour' ? 2 : mode === 'thermal' ? 3 : 0
      material.wireframe = mode === 'wireframe'
    },
    setSunDir: (dir: THREE.Vector3) => {
      uniforms.uSunDir.value.copy(dir).normalize()
    },
    setNightFactor: (night: number) => {
      uniforms.uNightFactor.value = night
    },
    setCameraPos: (pos: THREE.Vector3) => {
      uniforms.uCamPos.value.copy(pos)
    },
    setFog: (color: THREE.Color, density: number) => {
      uniforms.uFogColor.value.copy(color)
      uniforms.uFogDensity.value = density
    },
    setTime: (elapsed: number) => {
      uniforms.uTime.value = elapsed
    },
    setMarineView: (survey, cameraForward) => {
      if (walls) walls.group.visible = survey
      uniforms.uSurvey.value = survey ? 1 : 0
      uniforms.uCameraForward.value.copy(cameraForward)
    },
    dispose: () => {
      geo.dispose()
      material.dispose()
      walls?.dispose()
      wireMat.dispose()
      imageryTex?.dispose()
    },
  }
}
