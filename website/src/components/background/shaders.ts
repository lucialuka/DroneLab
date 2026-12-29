import * as THREE from 'three'

/**
 * Rotor downwash & glowing thrust disc shader.
 * Renders crisp radial blade motion blur streaks + feathered thrust ring.
 */
export function createRotorDiscMaterial(
  colorHex: string,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uSpeed: { value: 1 },
      uOpacity: { value: 1 },
      uLightMode: { value: 0 },
      uColor: { value: new THREE.Color(colorHex) },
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
      uniform float uSpeed;
      uniform float uOpacity;
      uniform float uLightMode;
      uniform vec3 uColor;
      varying vec2 vUv;

      void main() {
        vec2 p = (vUv - 0.5) * 2.0;
        float r = length(p);
        if (r > 1.0) discard;

        float angle = atan(p.y, p.x);
        float spin = uTime * (10.0 + uSpeed * 18.0);
        float blades = 0.5 + 0.5 * cos(angle * 2.0 - spin);
        float streaks = pow(blades, 4.0);

        float discFill = smoothstep(0.14, 0.25, r) * (1.0 - smoothstep(0.76, 1.0, r));
        float outerRing = exp(-pow((r - 0.88) / 0.045, 2.0));
        float innerHub = exp(-pow((r - 0.16) / 0.035, 2.0));
        float pulse = 0.85 + 0.15 * sin(uTime * 4.5 + r * 6.0);

        float alpha = (discFill * (0.14 + 0.34 * streaks) + outerRing * 0.58 + innerHub * 0.35) * pulse * uOpacity;
        alpha *= mix(0.85, 0.58, uLightMode);

        vec3 col = mix(uColor, mix(vec3(1.0), uColor, 0.55), outerRing * 0.45 * (1.0 - uLightMode));
        col = mix(col, uColor * 0.72, uLightMode * 0.35);
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.9));
      }
    `,
  })
}

/**
 * Architectural studio floor grid with crisp fwidth anti-aliasing and radial fade.
 */
export function createArchGridMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    uniforms: {
      uOpacity: { value: 1 },
      uLightMode: { value: 0 },
      uAccent: { value: new THREE.Color('#d97757') },
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorldPos;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uOpacity;
      uniform float uLightMode;
      uniform vec3 uAccent;
      varying vec3 vWorldPos;

      float gridLine(vec2 coord, float scale, float width) {
        vec2 c = coord / scale;
        vec2 grid = abs(fract(c - 0.5) - 0.5) / max(fwidth(c), vec2(0.0001));
        return 1.0 - min(min(grid.x, grid.y) / width, 1.0);
      }

      void main() {
        vec2 p = vWorldPos.xz - vec2(1.55, 0.0);
        float dist = length(p);
        float fade = 1.0 - smoothstep(2.6, 10.2, dist);
        if (fade <= 0.001) discard;

        float minor = gridLine(p, 0.65, 1.15);
        float major = gridLine(p, 2.6, 1.35);

        float ring1 = exp(-pow((dist - 1.95) / 0.025, 2.0));
        float ring2 = exp(-pow((dist - 3.9) / 0.022, 2.0));
        float axisX = 1.0 - smoothstep(0.008, 0.028, abs(p.y));
        float axisZ = 1.0 - smoothstep(0.008, 0.028, abs(p.x));

        vec3 baseLine = mix(vec3(0.76, 0.78, 0.84), vec3(0.18, 0.16, 0.13), uLightMode);
        float strength = minor * 0.14 + major * 0.28 + ring1 * 0.42 + ring2 * 0.22 + (axisX + axisZ) * 0.16;
        vec3 col = mix(baseLine, uAccent, clamp(ring1 * 0.75 + (axisX + axisZ) * 0.2, 0.0, 1.0));

        float alpha = clamp(strength * fade * uOpacity * mix(0.62, 0.36, uLightMode), 0.0, 0.85);
        gl_FragColor = vec4(col, alpha);
      }
    `,
  })
}

/**
 * Custom Earth surface shader combining blue-marble imagery, bump lighting from
 * earth-topology.png, ocean glint, atmospheric rim, light-mode archival palette
 * harmony, and an optional lat/lon wireframe graticule.
 */
export function createEarthMaterial(
  colorMap: THREE.Texture,
  bumpMap: THREE.Texture,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    uniforms: {
      uColorMap: { value: colorMap },
      uBumpMap: { value: bumpMap },
      uSunDir: { value: new THREE.Vector3(0.78, 0.42, 0.62).normalize() },
      uOpacity: { value: 1 },
      uLightMode: { value: 0 },
      uWireframe: { value: 0 },
      uAccent: { value: new THREE.Color('#d97757') },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vNormalWorld;
      varying vec3 vViewDir;

      void main() {
        vUv = uv;
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vNormalWorld = normalize(mat3(modelMatrix) * normal);
        vViewDir = normalize(cameraPosition - worldPos.xyz);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform sampler2D uColorMap;
      uniform sampler2D uBumpMap;
      uniform vec3 uSunDir;
      uniform float uOpacity;
      uniform float uLightMode;
      uniform float uWireframe;
      uniform vec3 uAccent;

      varying vec2 vUv;
      varying vec3 vNormalWorld;
      varying vec3 vViewDir;

      void main() {
        vec3 tex = texture2D(uColorMap, vUv).rgb;
        float h = texture2D(uBumpMap, vUv).r;
        float hx = texture2D(uBumpMap, vUv + vec2(0.0012, 0.0)).r - h;
        float hy = texture2D(uBumpMap, vUv + vec2(0.0, 0.0024)).r - h;

        vec3 n = normalize(vNormalWorld + vec3(-hx, -hy, 0.0) * 1.9);
        vec3 v = normalize(vViewDir);
        vec3 l = normalize(uSunDir);

        float ndl = dot(n, l);
        float diffuse = smoothstep(-0.22, 0.92, ndl);
        float ndv = clamp(dot(n, v), 0.0, 1.0);
        float fresnel = pow(1.0 - ndv, 3.2);

        // Identify oceans softly from blue dominance for subtle specular highlight
        float oceanMask = smoothstep(0.02, 0.14, tex.b - max(tex.r, tex.g * 0.85));
        vec3 halfVec = normalize(l + v);
        float spec = pow(max(dot(n, halfVec), 0.0), 36.0) * oceanMask * diffuse;

        // Dark mode: rich orbital Earth with subtle cool terminator and terracotta limb accent
        vec3 darkSurface = tex * (0.28 + 0.92 * diffuse);
        darkSurface += vec3(0.18, 0.36, 0.56) * spec * 0.55;
        vec3 darkRim = mix(vec3(0.28, 0.62, 0.95), uAccent, 0.22);
        vec3 darkCol = darkSurface + darkRim * fresnel * (0.45 + 0.4 * diffuse);

        // Light mode: curated cartographic globe harmonizing with warm beige #f3eee3
        float luma = dot(tex, vec3(0.299, 0.587, 0.114));
        vec3 mutedTex = mix(vec3(luma), tex, 0.68);
        vec3 paperTint = mix(vec3(0.17, 0.31, 0.44), vec3(0.84, 0.78, 0.68), smoothstep(0.04, 0.26, h + 0.05));
        vec3 lightBase = mix(mutedTex, paperTint, 0.24) * (0.56 + 0.50 * diffuse);
        lightBase += vec3(0.95, 0.91, 0.84) * spec * 0.24;
        vec3 lightCol = mix(lightBase, vec3(0.32, 0.44, 0.54), fresnel * 0.32);

        vec3 color = mix(darkCol, lightCol, uLightMode);

        // Crisp lat/lon graticule overlay when wireframe mode is active
        float lon = abs(fract(vUv.x * 24.0 - 0.5) - 0.5) / max(fwidth(vUv.x * 24.0), 0.0001);
        float lat = abs(fract(vUv.y * 12.0 - 0.5) - 0.5) / max(fwidth(vUv.y * 12.0), 0.0001);
        float grat = 1.0 - min(min(lon, lat) / 1.15, 1.0);
        vec3 gratCol = mix(vec3(0.45, 0.75, 1.0), vec3(0.72, 0.34, 0.20), uLightMode);
        color = mix(color, gratCol, grat * (0.14 + 0.65 * uWireframe));

        gl_FragColor = vec4(color, uOpacity);
      }
    `,
  })
}

/**
 * BackSide Fresnel atmospheric halo tailored for both pure black and warm beige paper.
 */
export function createAtmosphereMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.BackSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uOpacity: { value: 1 },
      uLightMode: { value: 0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vNormalWorld;
      varying vec3 vViewDir;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vNormalWorld = normalize(mat3(modelMatrix) * normal);
        vViewDir = normalize(cameraPosition - wp.xyz);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uOpacity;
      uniform float uLightMode;
      varying vec3 vNormalWorld;
      varying vec3 vViewDir;

      void main() {
        float rim = pow(clamp(0.62 - dot(vNormalWorld, vViewDir), 0.0, 1.0), 3.4);
        vec3 darkGlow = mix(vec3(0.20, 0.52, 0.92), vec3(0.85, 0.47, 0.34), rim * 0.24);
        vec3 lightGlow = vec3(0.32, 0.48, 0.62);
        vec3 col = mix(darkGlow, lightGlow, uLightMode);
        float alpha = rim * mix(0.78, 0.26, uLightMode) * uOpacity;
        gl_FragColor = vec4(col, alpha);
      }
    `,
  })
}

/**
 * Monterey Submarine Canyon bathymetry cutaway shader with depth-based palette
 * and crisp anti-aliased topographic contour lines via GLSL fwidth/fract.
 */
export function createBathymetryMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uOpacity: { value: 1 },
      uLightMode: { value: 0 },
      uWireframe: { value: 0 },
      uLightDir: { value: new THREE.Vector3(0.55, 0.85, 0.42).normalize() },
    },
    vertexShader: /* glsl */ `
      varying float vElev;
      varying vec3 vNormalWorld;
      varying vec2 vUv;
      varying vec3 vLocalPos;

      void main() {
        vUv = uv;
        vLocalPos = position;
        vElev = position.y;
        vNormalWorld = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uOpacity;
      uniform float uLightMode;
      uniform float uWireframe;
      uniform vec3 uLightDir;

      varying float vElev;
      varying vec3 vNormalWorld;
      varying vec2 vUv;
      varying vec3 vLocalPos;

      void main() {
        // Normalize elevation roughly [-1.95, +0.9] -> [0, 1]
        float t = clamp((vElev + 1.95) / 2.85, 0.0, 1.0);

        float ndl = 0.45 + 0.65 * clamp(dot(normalize(vNormalWorld), normalize(uLightDir)), 0.0, 1.0);

        // Dark mode bathymetric ramp: abyssal cobalt -> deep teal -> slate -> warm sandstone ridge
        vec3 d0 = vec3(0.03, 0.11, 0.21);
        vec3 d1 = vec3(0.07, 0.30, 0.40);
        vec3 d2 = vec3(0.22, 0.44, 0.50);
        vec3 d3 = vec3(0.76, 0.47, 0.34);

        vec3 darkRamp = mix(d0, d1, smoothstep(0.0, 0.36, t));
        darkRamp = mix(darkRamp, d2, smoothstep(0.36, 0.68, t));
        darkRamp = mix(darkRamp, d3, smoothstep(0.68, 1.0, t));
        darkRamp *= ndl;

        // Light mode cartographic relief ramp on #f3eee3 beige paper
        vec3 l0 = vec3(0.11, 0.21, 0.31);
        vec3 l1 = vec3(0.18, 0.39, 0.48);
        vec3 l2 = vec3(0.49, 0.64, 0.65);
        vec3 l3 = vec3(0.83, 0.72, 0.58);

        vec3 lightRamp = mix(l0, l1, smoothstep(0.0, 0.36, t));
        lightRamp = mix(lightRamp, l2, smoothstep(0.36, 0.68, t));
        lightRamp = mix(lightRamp, l3, smoothstep(0.68, 1.0, t));
        lightRamp *= (0.64 + 0.44 * ndl);

        vec3 col = mix(darkRamp, lightRamp, uLightMode);

        // Minor and major anti-aliased elevation contours
        float contourMinorCoord = vElev * 6.5;
        float minorDist = abs(fract(contourMinorCoord - 0.5) - 0.5) / max(fwidth(contourMinorCoord), 0.0001);
        float minorLine = 1.0 - min(minorDist / 1.05, 1.0);

        float contourMajorCoord = vElev * 1.625;
        float majorDist = abs(fract(contourMajorCoord - 0.5) - 0.5) / max(fwidth(contourMajorCoord), 0.0001);
        float majorLine = 1.0 - min(majorDist / 1.35, 1.0);

        // Subtle animated sonar scan wave sweeping across canyon
        float sweep = exp(-pow((vLocalPos.x + 5.5 - mod(uTime * 1.15, 12.0)) / 0.45, 2.0));

        vec3 contourCol = mix(vec3(0.88, 0.94, 0.97), vec3(0.16, 0.14, 0.12), uLightMode);
        col = mix(col, contourCol, minorLine * mix(0.24, 0.18, uLightMode) + majorLine * mix(0.56, 0.42, uLightMode));
        col += mix(vec3(0.32, 0.72, 0.88), vec3(0.72, 0.34, 0.20), uLightMode) * sweep * (0.14 + majorLine * 0.26);

        // Optional wireframe coordinate lattice
        vec2 gUv = vUv * vec2(32.0, 24.0);
        vec2 g = abs(fract(gUv - 0.5) - 0.5) / max(fwidth(gUv), vec2(0.0001));
        float grid = 1.0 - min(min(g.x, g.y) / 1.1, 1.0);
        col = mix(col, mix(vec3(0.85, 0.52, 0.38), vec3(0.66, 0.30, 0.18), uLightMode), grid * uWireframe * 0.6);

        float edgeFadeX = smoothstep(0.0, 0.04, vUv.x) * smoothstep(1.0, 0.96, vUv.x);
        float edgeFadeY = smoothstep(0.0, 0.04, vUv.y) * smoothstep(1.0, 0.96, vUv.y);
        float alpha = uOpacity * (0.86 + 0.14 * edgeFadeX * edgeFadeY);

        gl_FragColor = vec4(col, alpha);
      }
    `,
  })
}

/**
 * Animated traveling pulse shader along TubeGeometry splines (great-circle arcs,
 * fleet trajectories, ocean current streamlines, RL policy orbit ribbon).
 */
export function createArcFlowMaterial(
  colorHex: string,
  opts?: {
    baseAlpha?: number
    pulseWidth?: number
    speed?: number
    phase?: number
    closed?: boolean
  },
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uOpacity: { value: 1 },
      uLightMode: { value: 0 },
      uColor: { value: new THREE.Color(colorHex) },
      uBaseAlpha: { value: opts?.baseAlpha ?? 0.24 },
      uPulseWidth: { value: opts?.pulseWidth ?? 0.14 },
      uSpeed: { value: opts?.speed ?? 0.28 },
      uPhase: { value: opts?.phase ?? 0.0 },
      uEndFade: { value: opts?.closed ? 0.0 : 1.0 },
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
      uniform float uOpacity;
      uniform float uLightMode;
      uniform vec3 uColor;
      uniform float uBaseAlpha;
      uniform float uPulseWidth;
      uniform float uSpeed;
      uniform float uPhase;
      uniform float uEndFade;
      varying vec2 vUv;

      void main() {
        float head = fract(uTime * uSpeed + uPhase);
        float dist = fract(head - vUv.x + 1.0);
        float pulse = exp(-pow(dist / uPulseWidth, 2.0));
        float tail = smoothstep(0.45, 0.0, dist) * 0.55;

        float endFade = mix(1.0, smoothstep(0.0, 0.05, vUv.x) * smoothstep(1.0, 0.95, vUv.x), uEndFade);
        float alpha = (uBaseAlpha + pulse * 0.85 + tail * 0.35) * endFade * uOpacity;
        alpha *= mix(1.0, 0.82, uLightMode);

        vec3 col = mix(uColor, vec3(1.0), pulse * 0.45 * (1.0 - uLightMode));
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.98));
      }
    `,
  })
}

/**
 * Radial LiDAR / depth sensor cone ray shader.
 */
export function createRayMaterial(colorHex: string): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uOpacity: { value: 1 },
      uLightMode: { value: 0 },
      uColor: { value: new THREE.Color(colorHex) },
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
      uniform float uOpacity;
      uniform float uLightMode;
      uniform vec3 uColor;
      varying vec2 vUv;

      void main() {
        float scan = 0.72 + 0.28 * sin(uTime * 3.8 + vUv.x * 16.0);
        float fade = smoothstep(0.0, 0.08, vUv.x) * (1.0 - smoothstep(0.25, 1.0, vUv.x));
        float alpha = fade * scan * mix(0.62, 0.48, uLightMode) * uOpacity;
        gl_FragColor = vec4(uColor, clamp(alpha, 0.0, 0.85));
      }
    `,
  })
}
