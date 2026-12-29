import * as THREE from 'three'
import { surveyHull } from './MarineHull'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'
import { ColladaLoader } from 'three/examples/jsm/loaders/ColladaLoader.js'
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader.js'
import { resolveAssetUrl } from '@/lib/runtimeConfig'
import type { ActuatorSpec, ComponentOverrideMap, DebugGizmos, RobotSpec, ShaderMode } from '@/types/dronelab'
import {
  createCadShaderMaterial,
  createDownwashMaterial,
  disposeObject3D,
  enuToThree,
} from './Shaders'

interface PropSpinner {
  actuatorIndex: number
  group: THREE.Group
  blurDisc: THREE.Mesh
  spinDir: number
  maxRpm: number
  axisLocal: THREE.Vector3
  downwash?: THREE.Mesh
  downwashMat?: THREE.ShaderMaterial
}

interface ThrustArrowRef {
  arrow: THREE.ArrowHelper
  origin: THREE.Vector3
  dir: THREE.Vector3
  maxForce: number
}

interface WheelRef {
  mesh: THREE.Object3D
  spinAxis: THREE.Vector3
}

export interface RobotRigOptions {
  selectedComponentId?: string | null
  forceParametric?: boolean
  baseDims?: [number, number, number]
}

export interface RobotRig {
  root: THREE.Group
  modelRoot: THREE.Group
  update: (
    dt: number,
    elapsed: number,
    opts: {
      motorRpms?: number[]
      actuatorOutputs?: number[]
      failedMotors?: number[]
      velocityEnu?: [number, number, number]
      previewSpin?: boolean
    },
  ) => void
  setGizmos: (gizmos: DebugGizmos) => void
  applyShaderMode: (mode: ShaderMode) => void
  setSelectedComponent: (componentId: string | null) => void
  setForceParametric: (force: boolean) => void
  dispose: () => void
}

function getMergedOverrides(robot: RobotSpec): ComponentOverrideMap {
  const out: ComponentOverrideMap = {}
  const sp = robot.structure_profile
  const spOv = sp && typeof sp === 'object' ? (sp.component_overrides as ComponentOverrideMap | undefined) : undefined
  if (spOv && typeof spOv === 'object') {
    for (const [k, v] of Object.entries(spOv)) {
      if (v && typeof v === 'object') out[k] = { ...v }
    }
  }
  if (robot.component_overrides && typeof robot.component_overrides === 'object') {
    for (const [k, v] of Object.entries(robot.component_overrides)) {
      if (v && typeof v === 'object') out[k] = { ...(out[k] ?? {}), ...v }
    }
  }
  return out
}

function readOvNum(
  ov: ComponentOverrideMap,
  compId: string,
  key: string,
  fallback: number,
  actId?: string,
): number {
  const comp = ov[compId]
  if (!comp || typeof comp !== 'object') return fallback
  if (actId && comp.per_actuator && typeof comp.per_actuator === 'object') {
    const perMap = comp.per_actuator as Record<string, Record<string, unknown>>
    const actOv = perMap[actId]
    if (actOv && typeof actOv[key] === 'number' && Number.isFinite(actOv[key] as number)) {
      return actOv[key] as number
    }
  }
  const val = comp[key]
  return typeof val === 'number' && Number.isFinite(val) ? val : fallback
}

function readOvBool(ov: ComponentOverrideMap, compId: string, key: string, fallback: boolean): boolean {
  const comp = ov[compId]
  if (!comp || typeof comp !== 'object') return fallback
  return typeof comp[key] === 'boolean' ? (comp[key] as boolean) : fallback
}

export function getBodyComponentId(category: RobotSpec['category']): string {
  if (category === 'fixed_wing' || category === 'vtol_tiltrotor') return 'fuselage'
  if ((category === 'auv_underwater' || category === 'usv_surface')) return 'hull'
  if (category === 'ugv_rover') return 'chassis'
  if (category === 'quadruped' || category === 'humanoid') return 'torso'
  return 'frame'
}

function inferAssetComponentId(name: string, category: RobotSpec['category'], fallback: string): string {
  const n = name.toLowerCase()
  if (!n) return fallback
  const isWing = category === 'fixed_wing' || category === 'vtol_tiltrotor'
  const isAuv = (category === 'auv_underwater' || category === 'usv_surface')
  const isRover = category === 'ugv_rover'
  const isLegged = category === 'quadruped' || category === 'humanoid'

  if (/battery|lipo|pack|cell/.test(n)) return 'battery'
  if (/gimbal|camera|lens|payload/.test(n)) return 'payload_gimbal'
  if (/lidar|gps|sensor|antenna|sonar|radar/.test(n)) return 'sensors'
  if (isRover && /wheel|tire|tyre|rim|hub/.test(n)) return 'wheels'
  if (isLegged && /leg|foot|feet|ankle|knee|thigh|shin|calf/.test(n)) return 'legs'
  if (!isRover && !isLegged && /prop|blade/.test(n)) return 'propellers'
  if (isAuv && /thruster|motor|duct|shroud/.test(n)) return 'thrusters'
  if (/motor|bell|stator|esc/.test(n)) return 'motors'
  if (isWing && /wing|aileron|flap|elev|rudder|stabilizer|boom|guard|duct|shroud/.test(n)) return 'wings'
  if (!isWing && !isAuv && !isRover && !isLegged && /arm|boom|guard|duct|shroud/.test(n)) return 'arms'
  if (!isWing && !isAuv && !isRover && !isLegged && /skid|landing|gear|strut/.test(n)) return 'landing_gear'
  return fallback
}

function tagLoadedAssetTree(obj: THREE.Object3D, category: RobotSpec['category']): THREE.Object3D {
  const bodyId = getBodyComponentId(category)
  obj.userData.componentId = bodyId
  obj.traverse((child) => {
    if (child === obj) return
    const ownMatch = inferAssetComponentId(child.name || '', category, '')
    if (ownMatch) {
      child.userData.componentId = ownMatch
      return
    }
    const parentId =
      child.parent && typeof child.parent.userData.componentId === 'string'
        ? (child.parent.userData.componentId as string)
        : bodyId
    child.userData.componentId = parentId || bodyId
  })
  return obj
}

function tagTree(obj: THREE.Object3D, componentId: string): THREE.Object3D {
  obj.userData.componentId = componentId
  obj.traverse((child) => {
    if (!child.userData.componentId) {
      child.userData.componentId = componentId
    }
  })
  return obj
}

/**
 * Symmetric 3x3 Jacobi eigendecomposition to extract principal moments of inertia
 * and principal axes for accurate 3D Inertia Ellipsoid rendering.
 */
function eigenSymmetric3x3(m: number[][]): { eigenvalues: [number, number, number]; eigenvectors: THREE.Matrix3 } {
  const a: number[][] = [
    [m[0]?.[0] ?? 0.02, m[0]?.[1] ?? 0, m[0]?.[2] ?? 0],
    [m[1]?.[0] ?? 0, m[1]?.[1] ?? 0.02, m[1]?.[2] ?? 0],
    [m[2]?.[0] ?? 0, m[2]?.[1] ?? 0, m[2]?.[2] ?? 0.04],
  ]
  // Enforce symmetry
  a[0][1] = a[1][0] = 0.5 * (a[0][1] + a[1][0])
  a[0][2] = a[2][0] = 0.5 * (a[0][2] + a[2][0])
  a[1][2] = a[2][1] = 0.5 * (a[1][2] + a[2][1])

  const v: number[][] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ]

  for (let iter = 0; iter < 18; iter++) {
    let p = 0
    let q = 1
    let maxOff = Math.abs(a[0][1])
    if (Math.abs(a[0][2]) > maxOff) {
      maxOff = Math.abs(a[0][2])
      p = 0
      q = 2
    }
    if (Math.abs(a[1][2]) > maxOff) {
      maxOff = Math.abs(a[1][2])
      p = 1
      q = 2
    }
    if (maxOff < 1e-10) break

    const app = a[p][p]
    const aqq = a[q][q]
    const apq = a[p][q]
    const phi = 0.5 * Math.atan2(2 * apq, aqq - app)
    const c = Math.cos(phi)
    const s = Math.sin(phi)

    for (let i = 0; i < 3; i++) {
      if (i !== p && i !== q) {
        const aip = a[i][p]
        const aiq = a[i][q]
        a[i][p] = a[p][i] = c * aip - s * aiq
        a[i][q] = a[q][i] = s * aip + c * aiq
      }
    }
    a[p][p] = c * c * app - 2 * c * s * apq + s * s * aqq
    a[q][q] = s * s * app + 2 * c * s * apq + c * c * aqq
    a[p][q] = a[q][p] = 0

    for (let i = 0; i < 3; i++) {
      const vip = v[i][p]
      const viq = v[i][q]
      v[i][p] = c * vip - s * viq
      v[i][q] = s * vip + c * viq
    }
  }

  const evals: [number, number, number] = [
    Math.max(1e-5, a[0][0]),
    Math.max(1e-5, a[1][1]),
    Math.max(1e-5, a[2][2]),
  ]

  // Map eigenvector columns from ENU (x, y, z) -> Three.js (x, z, -y)
  const col = (idx: number) => enuToThree([v[0][idx], v[1][idx], v[2][idx]]).normalize()
  const c0 = col(0)
  const c1 = col(1)
  const c2 = new THREE.Vector3().crossVectors(c0, c1).normalize()

  const mat = new THREE.Matrix3().set(
    c0.x, c1.x, c2.x,
    c0.y, c1.y, c2.y,
    c0.z, c1.z, c2.z,
  )
  return { eigenvalues: evals, eigenvectors: mat }
}

function makeCarbonMaterial(): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({
    color: 0x1a1e26,
    metalness: 0.45,
    roughness: 0.34,
  })
}

function makeMetalMaterial(hex = 0x8b95a5, rough = 0.25): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({
    color: hex,
    metalness: 0.85,
    roughness: rough,
  })
}

function makeAccentMaterial(hex = 0x3291ff, emissiveIntensity = 0.45): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({
    color: hex,
    emissive: hex,
    emissiveIntensity,
    metalness: 0.3,
    roughness: 0.25,
  })
}

function makeDimensionSprite(text: string): THREE.Sprite {
  const canvas = document.createElement('canvas')
  canvas.width = 256
  canvas.height = 64
  const ctx = canvas.getContext('2d')!
  ctx.clearRect(0, 0, 256, 64)
  ctx.fillStyle = 'rgba(8, 12, 20, 0.78)'
  ctx.beginPath()
  ctx.roundRect(12, 10, 232, 44, 12)
  ctx.fill()
  ctx.strokeStyle = 'rgba(50, 145, 255, 0.75)'
  ctx.lineWidth = 2
  ctx.stroke()
  ctx.fillStyle = '#e6f2ff'
  ctx.font = '600 22px -apple-system, BlinkMacSystemFont, "SF Pro Text", monospace'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(text, 128, 33)
  const tex = new THREE.CanvasTexture(canvas)
  tex.needsUpdate = true
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false })
  const sprite = new THREE.Sprite(mat)
  sprite.scale.set(0.36, 0.09, 1)
  return sprite
}

interface RotorAssemblyOptions {
  isCoaxialPair?: boolean
  isCoaxialLower?: boolean
  withPropGuard?: boolean
  ductHeight?: number
  ductOffsetY?: number
  motorComponentId?: string
  bellScale?: number
  propDiameterOverrideM?: number
  propPitchOverrideM?: number
  bladeCountOverride?: number
  rotorPlaneMount?: boolean
  underslung?: boolean
  positionOverride?: THREE.Vector3
}

function addRotorAssembly(
  parent: THREE.Group,
  act: ActuatorSpec,
  idx: number,
  bodyScale: number,
  propSpinners: PropSpinner[],
  thrustArrows: ThrustArrowRef[],
  failedMarkers: THREE.Mesh[],
  withDownwash: boolean,
  opts: RotorAssemblyOptions = {},
): THREE.Vector3 {
  const pos = opts.positionOverride ? opts.positionOverride.clone() : enuToThree(act.position)
  const axis = enuToThree(act.axis).normalize()
  if (axis.lengthSq() < 0.01) axis.set(0, 1, 0)

  const mount = new THREE.Group()
  mount.position.copy(pos)
  const alignQ = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), axis)
  mount.quaternion.copy(alignQ)
  const motorCid = opts.motorComponentId ?? (act.type === 'thruster' ? 'thrusters' : 'motors')
  mount.userData.componentId = motorCid
  parent.add(mount)

  const rawDiam = opts.propDiameterOverrideM ?? act.prop_diameter_m ?? 0.22
  const propR = Math.max(0.012, rawDiam * 0.5)
  const bellScale = THREE.MathUtils.clamp(opts.bellScale ?? 1.0, 0.5, 2.5)
  const motorR = THREE.MathUtils.clamp(propR * 0.22, 0.0038, 0.056 * Math.max(0.4, bodyScale)) * bellScale
  const motorH = motorR * 1.15
  const dirSign = opts.isCoaxialLower || opts.underslung ? -1 : 1

  // SDF and MJCF specify the propeller plane, not the bell centre.
  if (opts.rotorPlaneMount) mount.position.addScaledVector(axis, -dirSign * motorH * 0.78)
  // Motor mount plate
  const plate = new THREE.Mesh(
    new THREE.CylinderGeometry(motorR * 1.28, motorR * 1.35, motorH * 0.3, 16),
    makeCarbonMaterial(),
  )
  plate.position.y = dirSign * -motorH * 0.45
  plate.castShadow = true
  plate.userData.componentId = motorCid
  mount.add(plate)

  // Copper stator hint
  const stator = new THREE.Mesh(
    new THREE.CylinderGeometry(motorR * 0.86, motorR * 0.86, motorH * 0.52, 16),
    new THREE.MeshStandardMaterial({ color: 0xb46232, metalness: 0.78, roughness: 0.35 }),
  )
  stator.position.y = dirSign * -motorH * 0.08
  stator.userData.componentId = motorCid
  mount.add(stator)

  // Brushless motor bell (inverted cleanly on coaxial lower rotor so stacked bells never clip)
  const bellColor = act.spin_direction >= 0 ? 0x2b3648 : 0x232933
  const bell = new THREE.Mesh(
    new THREE.CylinderGeometry(motorR, motorR * 0.96, motorH, 20),
    makeMetalMaterial(bellColor, 0.28),
  )
  bell.position.y = dirSign * motorH * 0.1
  bell.castShadow = true
  bell.userData.componentId = motorCid
  mount.add(bell)

  // Direction indicator collar ring (cyan CCW / amber CW)
  const collar = new THREE.Mesh(
    new THREE.TorusGeometry(motorR * 1.02, Math.max(0.0008, motorR * 0.095), 8, 24),
    makeAccentMaterial(act.spin_direction >= 0 ? 0x22d3ee : 0xf59e0b, 0.65),
  )
  collar.rotation.x = Math.PI / 2
  collar.position.y = dirSign * motorH * 0.45
  collar.userData.componentId = motorCid
  mount.add(collar)

  // Failed-motor alert ring (hidden unless motor_failure triggers)
  const failRing = new THREE.Mesh(
    new THREE.TorusGeometry(propR * 0.75, Math.max(0.002, propR * 0.05), 10, 28),
    new THREE.MeshBasicMaterial({ color: 0xff2a55, transparent: true, opacity: 0.9 }),
  )
  failRing.rotation.x = Math.PI / 2
  failRing.position.y = dirSign * motorH * 0.82
  failRing.visible = false
  failRing.userData.skipHighlight = true
  mount.add(failRing)
  failedMarkers[idx] = failRing

  // Spinner + blades
  const spinner = new THREE.Group()
  spinner.position.y = dirSign * motorH * 0.78
  spinner.userData.componentId = 'propellers'
  mount.add(spinner)

  const hubR = Math.max(0.0025, propR * 0.1)
  const hub = new THREE.Mesh(
    new THREE.ConeGeometry(hubR, motorH * 0.56, 12),
    makeMetalMaterial(0xd1d5db, 0.18),
  )
  hub.position.y = dirSign * motorH * 0.2
  if (dirSign < 0) hub.rotation.x = Math.PI
  hub.userData.componentId = 'propellers'
  spinner.add(hub)

  const blades = Math.max(2, Math.min(4, Math.round(opts.bladeCountOverride ?? act.blade_count ?? 2)))
  const pitchM = opts.propPitchOverrideM ?? act.prop_pitch_m ?? rawDiam * 0.45
  const pitchTwist = THREE.MathUtils.clamp(Math.atan2(pitchM, Math.PI * rawDiam * 0.5), 0.08, 0.58)
  const bladeMat = new THREE.MeshStandardMaterial({
    color: 0x0f131a,
    metalness: 0.2,
    roughness: 0.45,
  })
  for (let b = 0; b < blades; b++) {
    const bladeWrap = new THREE.Group()
    bladeWrap.rotation.y = (b / blades) * Math.PI * 2
    bladeWrap.userData.componentId = 'propellers'
    const blade = new THREE.Mesh(
      new THREE.BoxGeometry(propR * 1.94 * 0.5, Math.max(0.0012, propR * 0.025), Math.max(0.003, propR * 0.16)),
      bladeMat,
    )
    blade.position.x = propR * 0.5
    blade.rotation.x = pitchTwist * (act.spin_direction || 1)
    blade.castShadow = true
    blade.userData.componentId = 'propellers'
    bladeWrap.add(blade)
    spinner.add(bladeWrap)
  }

  // Translucent motion-blur rotor disc
  const blurDisc = new THREE.Mesh(
    new THREE.RingGeometry(Math.min(propR * 0.5, hubR * 1.2), propR, 32),
    new THREE.MeshBasicMaterial({
      color: act.spin_direction >= 0 ? 0x67e8f9 : 0xfde68a,
      transparent: true,
      opacity: 0.14,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  )
  blurDisc.rotation.x = Math.PI / 2
  blurDisc.position.y = dirSign * motorH * 0.8
  blurDisc.userData.componentId = 'propellers'
  blurDisc.userData.skipHighlight = true
  mount.add(blurDisc)

  // Prop-guard duct shroud (for cinewhoops, TinyWhoops, Avata, ducted quads)
  if (opts.withPropGuard) {
    const guardCid = act.type === 'thruster' ? 'thrusters' : 'arms'
    const guardR = propR * 1.09
    const wallT = Math.max(0.0016, propR * 0.048)
    const ductH = opts.ductHeight ?? Math.max(propR * 0.34, motorH * 1.5)
    const ductCenterY = opts.ductOffsetY ?? dirSign * motorH * 0.62
    const ductMat = new THREE.MeshStandardMaterial({
      color: 0x262b36,
      metalness: 0.25,
      roughness: 0.48,
      side: THREE.DoubleSide,
    })
    const duct = new THREE.Mesh(new THREE.CylinderGeometry(guardR, guardR * 0.96, ductH, 32, 1, true), ductMat)
    duct.position.y = ductCenterY
    duct.castShadow = true
    duct.receiveShadow = true
    duct.userData.componentId = guardCid
    mount.add(duct)

    const lipTop = new THREE.Mesh(new THREE.TorusGeometry(guardR, wallT * 0.65, 8, 32), ductMat)
    lipTop.rotation.x = Math.PI / 2
    lipTop.position.y = ductCenterY + ductH * 0.5
    lipTop.userData.componentId = guardCid
    mount.add(lipTop)

    const lipBot = new THREE.Mesh(new THREE.TorusGeometry(guardR * 0.96, wallT * 0.65, 8, 32), ductMat)
    lipBot.rotation.x = Math.PI / 2
    lipBot.position.y = ductCenterY - ductH * 0.5
    lipBot.userData.componentId = guardCid
    mount.add(lipBot)

    // Three radial mounting struts connecting duct back to motor base
    const strutGeo = new THREE.BoxGeometry(guardR, Math.max(0.0014, wallT * 0.62), Math.max(0.0018, wallT * 0.85))
    for (let k = 0; k < 3; k++) {
      const ang = (k / 3) * Math.PI * 2 + Math.PI / 6
      const sMesh = new THREE.Mesh(strutGeo, ductMat)
      sMesh.position.set(
        Math.cos(ang) * guardR * 0.5,
        ductCenterY - ductH * 0.42,
        Math.sin(ang) * guardR * 0.5,
      )
      sMesh.rotation.y = -ang
      sMesh.userData.componentId = guardCid
      mount.add(sMesh)
    }
  }

  // Rotor downwash vortex cylinder (subtle additive shader)
  let downwash: THREE.Mesh | undefined
  let downwashMat: THREE.ShaderMaterial | undefined
  if (withDownwash && !opts.isCoaxialLower) {
    downwashMat = createDownwashMaterial()
    downwash = new THREE.Mesh(
      new THREE.CylinderGeometry(propR * 0.86, propR * 1.25, propR * 2.8, 20, 1, true),
      downwashMat,
    )
    downwash.position.y = -propR * 1.45
    downwash.userData.skipHighlight = true
    mount.add(downwash)
  }

  propSpinners.push({
    actuatorIndex: idx,
    group: spinner,
    blurDisc,
    spinDir: act.spin_direction || 1,
    maxRpm: act.max_rpm || 10000,
    axisLocal: axis.clone(),
    downwash,
    downwashMat,
  })

  // Dynamic thrust vector arrow
  const arrowLen = Math.max(0.06, propR * 1.9)
  const arrowStartOffset = opts.isCoaxialLower ? -motorH * 0.95 : motorH * 0.85
  const thrustArrow = new THREE.ArrowHelper(
    axis.clone(),
    pos.clone().addScaledVector(axis, arrowStartOffset),
    arrowLen,
    0x10b981,
    arrowLen * 0.28,
    arrowLen * 0.16,
  )
  thrustArrow.userData.skipHighlight = true
  parent.add(thrustArrow)
  thrustArrows.push({
    arrow: thrustArrow,
    origin: pos.clone().addScaledVector(axis, arrowStartOffset),
    dir: axis.clone(),
    maxForce: Math.max(0.08, propR * 2.6),
  })

  return pos
}

function buildProceduralRobot(
  robot: RobotSpec,
  propulsionRoot: THREE.Group,
  propSpinners: PropSpinner[],
  thrustArrows: ThrustArrowRef[],
  wheelRefs: WheelRef[],
  failedMarkers: THREE.Mesh[],
  navLeds: { mesh: THREE.Mesh; baseColor: number; blink?: boolean }[],
): THREE.Group {
  const g = new THREE.Group()
  g.name = `Procedural_${robot.category}`

  const ov = getMergedOverrides(robot)
  const cat = robot.category
  const bodyCid = getBodyComponentId(cat)

  const ovLen = readOvNum(ov, bodyCid, 'length_m', robot.dimensions_m?.[0] ?? 0.5)
  const ovWid = readOvNum(ov, bodyCid, 'width_m', robot.dimensions_m?.[1] ?? 0.5)
  const ovHei = readOvNum(ov, bodyCid, 'height_m', robot.dimensions_m?.[2] ?? 0.2)
  const dims = enuToThree([ovLen, ovWid, ovHei])
  const length = Math.max(0.055, Math.abs(dims.x))
  const height = Math.max(0.032, Math.abs(dims.y))
  const width = Math.max(0.055, Math.abs(dims.z))
  const wb = Math.max(0.06, robot.wheelbase_m || Math.max(length, width))
  const s = wb / 0.5 // scale relative to Holybro X500

  const battPackScale = THREE.MathUtils.clamp(readOvNum(ov, 'battery', 'pack_scale', 1.0), 0.5, 2.5)
  const battMountZ = readOvNum(ov, 'battery', 'mount_z_offset_m', 0.0)
  const gimbalScale = THREE.MathUtils.clamp(readOvNum(ov, 'payload_gimbal', 'gimbal_scale', 1.0), 0.4, 2.5)
  const gimbalMountX = readOvNum(ov, 'payload_gimbal', 'mount_x_offset_m', 0.0)
  const gimbalMountZ = readOvNum(ov, 'payload_gimbal', 'mount_z_offset_m', 0.0)
  const sensorMastAdd = Math.max(0, readOvNum(ov, 'sensors', 'mast_height_m', 0.0))
  const lidarOn = readOvBool(ov, 'sensors', 'lidar_enabled', Boolean(robot.sensors?.lidar_enabled))
  const camOn = readOvBool(ov, 'sensors', 'camera_enabled', Boolean(robot.sensors?.camera_enabled))

  const hasPropGuard =
    cat === 'fixed_wing' || cat === 'vtol_tiltrotor'
      ? readOvBool(ov, 'wings', 'prop_guard', Boolean(robot.structure_profile?.prop_guard))
      : readOvBool(ov, 'arms', 'prop_guard', Boolean(robot.structure_profile?.prop_guard))
  const isTiny = wb < 0.14

  const carbon = makeCarbonMaterial()
  const alloy = makeMetalMaterial(0x94a3b8, 0.26)
  const darkTrim = new THREE.MeshStandardMaterial({ color: 0x0b0e14, metalness: 0.35, roughness: 0.55 })
  const battMat = new THREE.MeshStandardMaterial({ color: 0x1d4ed8, metalness: 0.2, roughness: 0.48 })
  const glassMat = new THREE.MeshPhysicalMaterial({
    color: 0x0b1628,
    metalness: 0.1,
    roughness: 0.08,
    transmission: 0.45,
    thickness: 0.05,
    clearcoat: 1,
  })

  const addTagged = <T extends THREE.Object3D>(obj: T, componentId: string): T => {
    tagTree(obj, componentId)
    g.add(obj)
    return obj
  }

  const addNavLed = (p: THREE.Vector3, color: number, blink = false, r = THREE.MathUtils.clamp(0.011 * s, 0.0022, 0.032)) => {
    const led = new THREE.Mesh(
      new THREE.SphereGeometry(r, 10, 10),
      new THREE.MeshStandardMaterial({
        color,
        emissive: color,
        emissiveIntensity: 1.9,
        roughness: 0.2,
      }),
    )
    led.position.copy(p)
    led.userData.skipHighlight = true
    g.add(led)
    navLeds.push({ mesh: led, baseColor: color, blink })
  }

  // Helper to resolve per-actuator prop/motor overrides cleanly
  const rotorOptsFor = (act: ActuatorSpec, extra: Partial<RotorAssemblyOptions> = {}): RotorAssemblyOptions => {
    const mCid = (cat === 'auv_underwater' || cat === 'usv_surface') || act.type === 'thruster' ? 'thrusters' : 'motors'
    const bellScale = readOvNum(ov, mCid, 'bell_scale', 1.0, act.id)
    const propDiamOvM = readOvNum(
      ov,
      'propellers',
      'prop_diameter_m',
      readOvNum(ov, 'propellers', 'prop_diameter_in', -1, act.id) > 0
        ? readOvNum(ov, 'propellers', 'prop_diameter_in', -1, act.id) * 0.0254
        : act.prop_diameter_m || 0.22,
      act.id,
    )
    const propPitchOvM = readOvNum(ov, 'propellers', 'prop_pitch_m', act.prop_pitch_m || propDiamOvM * 0.45, act.id)
    const bladeCountOv = readOvNum(ov, 'propellers', 'blade_count', act.blade_count || 2, act.id)
    return {
      rotorPlaneMount: Boolean(robot.structure_profile?.rotor_plane_mounts),
      motorComponentId: mCid,
      bellScale,
      propDiameterOverrideM: propDiamOvM,
      propPitchOverrideM: propPitchOvM,
      bladeCountOverride: bladeCountOv,
      ...extra,
    }
  }

  // ---- MULTIROTOR FAMILY ----
  if (
    cat === 'quadrotor_x' ||
    cat === 'quadrotor_plus' ||
    cat === 'hexarotor' ||
    cat === 'octorotor' ||
    cat === 'coaxial' ||
    cat === 'custom'
  ) {
    const bodyLen = Math.max(0.022, Math.min(wb * 0.44, length * 0.56))
    const bodyWid = Math.max(0.018, Math.min(wb * 0.28, width * 0.34))
    const bodyH = Math.max(0.012, height * 0.28)

    // Lower & upper carbon deck plates + canopy + nose stripe -> 'frame'
    const frameGroup = new THREE.Group()
    frameGroup.name = 'Frame'
    const lowerPlate = new THREE.Mesh(new THREE.BoxGeometry(bodyLen, bodyH * 0.25, bodyWid), carbon)
    lowerPlate.position.y = -bodyH * 0.35
    lowerPlate.castShadow = true
    frameGroup.add(lowerPlate)

    const upperPlate = new THREE.Mesh(new THREE.BoxGeometry(bodyLen * 0.94, bodyH * 0.22, bodyWid * 0.92), carbon)
    upperPlate.position.y = bodyH * 0.35
    upperPlate.castShadow = true
    frameGroup.add(upperPlate)

    const canopy = new THREE.Mesh(new THREE.BoxGeometry(bodyLen * 0.72, bodyH * 0.72, bodyWid * 0.72), darkTrim)
    canopy.position.set(bodyLen * 0.04, bodyH * 0.72, 0)
    canopy.castShadow = true
    frameGroup.add(canopy)

    const noseBar = new THREE.Mesh(
      new THREE.BoxGeometry(bodyLen * 0.1, bodyH * 0.22, bodyWid * 0.62),
      makeAccentMaterial(0x3291ff, 1.35),
    )
    noseBar.position.set(bodyLen * 0.48, 0.0, 0)
    frameGroup.add(noseBar)
    addTagged(frameGroup, 'frame')

    // LiPo battery pack strapped underneath -> 'battery'
    const batt = new THREE.Mesh(
      new THREE.BoxGeometry(bodyLen * 0.58 * battPackScale, bodyH * 0.68 * battPackScale, bodyWid * 0.58 * battPackScale),
      battMat,
    )
    batt.position.set(-bodyLen * 0.04, -bodyH * 0.85 + battMountZ, 0)
    batt.castShadow = true
    addTagged(batt, 'battery')

    // GPS / LiDAR mast + ceramic puck -> 'sensors'
    if (!isTiny || sensorMastAdd > 0.005 || lidarOn) {
      const sensorGroup = new THREE.Group()
      sensorGroup.name = 'Sensors'
      const baseMastH = isTiny ? 0.004 : Math.max(0.014, bodyH * 1.35)
      const mastH = Math.max(0.006, baseMastH + sensorMastAdd)
      const mastR = THREE.MathUtils.clamp(0.004 * s, 0.0014, 0.012)
      const mast = new THREE.Mesh(new THREE.CylinderGeometry(mastR, mastR * 1.2, mastH, 8), alloy)
      mast.position.set(-bodyLen * 0.18, bodyH * 1.05 + mastH * 0.5, 0)
      sensorGroup.add(mast)
      const gpsPuck = new THREE.Mesh(
        new THREE.CylinderGeometry(bodyWid * 0.17, bodyWid * 0.17, bodyH * 0.2, 16),
        lidarOn ? makeAccentMaterial(0x22d3ee, 0.55) : carbon,
      )
      gpsPuck.position.set(-bodyLen * 0.18, bodyH * 1.05 + mastH, 0)
      sensorGroup.add(gpsPuck)
      if (lidarOn) {
        const lidarCap = new THREE.Mesh(
          new THREE.CylinderGeometry(bodyWid * 0.11, bodyWid * 0.13, bodyH * 0.24, 16),
          darkTrim,
        )
        lidarCap.position.set(-bodyLen * 0.18, bodyH * 1.05 + mastH + bodyH * 0.2, 0)
        sensorGroup.add(lidarCap)
      }
      addTagged(sensorGroup, 'sensors')
    }

    // Gimbal camera pod in front -> 'payload_gimbal'
    const gimbalGroup = new THREE.Group()
    gimbalGroup.name = 'PayloadGimbal'
    gimbalGroup.position.set(bodyLen * 0.38 + gimbalMountX, -bodyH * 0.72 + gimbalMountZ, 0)
    const gRad = bodyWid * 0.22 * gimbalScale
    const gimbal = new THREE.Mesh(new THREE.SphereGeometry(gRad, 16, 12), alloy)
    gimbalGroup.add(gimbal)
    if (camOn) {
      const lens = new THREE.Mesh(new THREE.CylinderGeometry(gRad * 0.45, gRad * 0.5, gRad * 0.65, 14), glassMat)
      lens.rotation.z = Math.PI / 2
      lens.position.set(gRad * 0.64, 0, 0)
      gimbalGroup.add(lens)
    }
    addTagged(gimbalGroup, 'payload_gimbal')

    // Landing skids -> 'landing_gear' (respects landing_gear !== 'none')
    if (robot.structure_profile?.landing_gear !== 'none') {
      const defaultSkidH = Math.max(0.04, ovHei * 0.55)
      const defaultSkidW = Math.max(0.08, ovWid * 0.5)
      const defaultSkidL = Math.max(0.1, ovLen * 0.6)
      const skidH = Math.max(0.015, readOvNum(ov, 'landing_gear', 'skid_height_m', defaultSkidH))
      const skidW = Math.max(0.04, readOvNum(ov, 'landing_gear', 'skid_width_m', defaultSkidW))
      const skidL = Math.max(0.04, readOvNum(ov, 'landing_gear', 'skid_length_m', defaultSkidL))
      const skidDrop = Math.max(0.014, skidH)
      const skidZ = skidW * 0.5
      const legR = THREE.MathUtils.clamp(wb * 0.013, 0.0018, 0.022)
      const gearGroup = new THREE.Group()
      gearGroup.name = 'LandingGear'
      for (const side of [-1, 1]) {
        const rail = new THREE.Mesh(new THREE.CylinderGeometry(legR, legR, skidL, 10), carbon)
        rail.rotation.z = Math.PI / 2
        rail.position.set(0, -skidDrop, side * skidZ)
        rail.castShadow = true
        gearGroup.add(rail)

        for (const fx of [-1, 1]) {
          const start = new THREE.Vector3(fx * bodyLen * 0.28, -bodyH * 0.35, side * bodyWid * 0.34)
          const end = new THREE.Vector3(fx * Math.min(skidL * 0.36, bodyLen * 0.34), -skidDrop, side * skidZ)
          const strutLen = Math.max(0.01, start.distanceTo(end))
          const strut = new THREE.Mesh(new THREE.CylinderGeometry(legR * 0.85, legR * 0.85, strutLen, 8), carbon)
          strut.position.copy(start).lerp(end, 0.5)
          strut.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), end.clone().sub(start).normalize())
          strut.castShadow = true
          gearGroup.add(strut)
        }
      }
      addTagged(gearGroup, 'landing_gear')
    }

    // Arms & Rotors matched directly to robot.actuators (with optimistic override adjustments)
    const rotorActs = robot.actuators.filter((a) => a.type === 'rotor' || a.type === 'thruster')
    const actRadii = rotorActs.map((a) => Math.hypot(a.position[0], a.position[1])).filter((r) => r > 1e-4)
    const baseArmLen = actRadii.length ? Math.max(...actRadii) : Math.max(0.03, wb * 0.5)
    const targetArmLen = readOvNum(ov, 'arms', 'arm_length_m', baseArmLen)
    const armScale = targetArmLen / Math.max(1e-4, baseArmLen)
    const baseArmZ = rotorActs.length
      ? rotorActs.reduce((acc, a) => acc + a.position[2], 0) / rotorActs.length
      : 0
    const targetArmZ = readOvNum(ov, 'arms', 'arm_z_offset_m', baseArmZ)
    const armDz = targetArmZ - baseArmZ
    const defaultArmThickMm = Math.max(4, Math.min(60, baseArmLen * 64))
    const armThickMm = readOvNum(ov, 'arms', 'arm_thickness_mm', defaultArmThickMm)
    const armR = THREE.MathUtils.clamp(armThickMm * 0.0005, 0.0016, 0.06)
    const pairTol = Math.max(0.012, wb * 0.08)

    const adjPosEnu = (a: ActuatorSpec): THREE.Vector3 =>
      enuToThree([a.position[0] * armScale, a.position[1] * armScale, a.position[2] + armDz])

    // Group rotors sharing the same horizontal (x, z) column to detect coaxial stacks
    const columnMap = new Map<number, number[]>()
    const colMembers: number[][] = []
    rotorActs.forEach((act, idx) => {
      const mp = adjPosEnu(act)
      let foundCol = -1
      for (let c = 0; c < colMembers.length; c++) {
        const refPos = adjPosEnu(rotorActs[colMembers[c][0]])
        if (Math.hypot(mp.x - refPos.x, mp.z - refPos.z) <= pairTol) {
          foundCol = c
          break
        }
      }
      if (foundCol === -1) {
        foundCol = colMembers.length
        colMembers.push([idx])
      } else {
        colMembers[foundCol].push(idx)
      }
      columnMap.set(idx, colMembers[foundCol])
    })

    const armsGroup = new THREE.Group()
    armsGroup.name = 'Arms'
    const drawnColumns = new Set<string>()
    rotorActs.forEach((act, idx) => {
      const motorPos = adjPosEnu(act)
      const inverted = robot.structure_profile?.underslung_rotors
      const underslung = Array.isArray(inverted) && inverted.includes(act.id)
      const col = columnMap.get(idx) ?? [idx]
      const isCoax = col.length >= 2 || Boolean(robot.structure_profile?.coaxial_stack)
      let isLower = false
      let isUpper = false
      let pairSpanY = 0
      if (col.length >= 2) {
        const ys = col.map((i) => ({ i, y: adjPosEnu(rotorActs[i]).y })).sort((a, b) => a.y - b.y)
        isLower = ys[0].i === idx
        isUpper = ys[ys.length - 1].i === idx
        pairSpanY = ys[ys.length - 1].y - ys[0].y
      }

      const colKey = `${Math.round(motorPos.x / pairTol)}_${Math.round(motorPos.z / pairTol)}`
      if (!drawnColumns.has(colKey)) {
        drawnColumns.add(colKey)
        const avgY = col.reduce((acc, i) => acc + adjPosEnu(rotorActs[i]).y, 0) / col.length
        const armTarget =
          col.length >= 2
            ? new THREE.Vector3(motorPos.x, avgY, motorPos.z)
            : new THREE.Vector3(motorPos.x, motorPos.y + (underslung ? .018 : -.018) * Math.max(0.25, s), motorPos.z)
        const armLen = armTarget.length()
        if (armLen > 0.012) {
          const arm = new THREE.Mesh(new THREE.CylinderGeometry(armR * 0.85, armR * 1.05, armLen, 10), carbon)
          arm.position.copy(armTarget).multiplyScalar(0.5)
          arm.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), armTarget.clone().normalize())
          arm.castShadow = true
          armsGroup.add(arm)
        }
        // Coaxial vertical hub spacer between lower and upper rotor mounts
        if (col.length >= 2 && pairSpanY > 0.008) {
          const podR = THREE.MathUtils.clamp((act.prop_diameter_m || 0.22) * 0.14, 0.006, 0.06)
          const pod = new THREE.Mesh(new THREE.CylinderGeometry(podR, podR, pairSpanY * 0.9, 14), carbon)
          pod.position.set(motorPos.x, avgY, motorPos.z)
          pod.castShadow = true
          armsGroup.add(pod)
        }
      }

      const propR = Math.max(0.012, (readOvNum(ov, 'propellers', 'prop_diameter_m', act.prop_diameter_m || 0.22, act.id)) * 0.5)
      const shouldDrawGuard = hasPropGuard && !(col.length >= 2 && isLower)
      const ductHeight =
        col.length >= 2 && isUpper ? Math.max(pairSpanY + propR * 0.32, propR * 0.55) : undefined
      const ductOffsetY = col.length >= 2 && isUpper ? -pairSpanY * 0.5 : undefined

      addRotorAssembly(
        propulsionRoot,
        act,
        idx,
        s,
        propSpinners,
        thrustArrows,
        failedMarkers,
        true,
        rotorOptsFor(act, {
          underslung,
          isCoaxialPair: isCoax,
          isCoaxialLower: col.length >= 2 && isLower,
          withPropGuard: shouldDrawGuard,
          ductHeight,
          ductOffsetY,
          positionOverride: motorPos,
        }),
      )

      // Nav LEDs at arm tips: green starboard (+Z), red port (-Z)
      if (!isLower && Math.abs(motorPos.z) > 0.01) {
        const ledColor = motorPos.z < 0 ? 0xff3b30 : 0x22c55e
        addNavLed(
          new THREE.Vector3(motorPos.x, motorPos.y - 0.02 * Math.max(0.25, s), motorPos.z),
          ledColor,
          motorPos.x < 0,
        )
      }
    })
    addTagged(armsGroup, 'arms')
    addNavLed(new THREE.Vector3(-bodyLen * 0.52, bodyH * 0.4, 0), 0xf8fafc, true)
  }

  // ---- FIXED WING ----
  else if (cat === 'fixed_wing') {
    const spSpan = typeof robot.structure_profile?.wing_span_m === 'number' ? robot.structure_profile.wing_span_m : width
    const span = Math.max(0.3, readOvNum(ov, 'wings', 'wingspan_m', spSpan))
    const wingThickMm = readOvNum(ov, 'wings', 'arm_thickness_mm', Math.max(8, Math.min(120, span * 16)))
    const wingZOff = readOvNum(ov, 'wings', 'arm_z_offset_m', 0.0)
    const fuseLen = Math.max(0.35, length)
    const fuseR = Math.max(0.035, height * 0.28)
    const wingThickness = Math.max(fuseR * 0.14, wingThickMm * 0.001)

    const fuseGroup = new THREE.Group()
    const fuse = new THREE.Mesh(new THREE.CylinderGeometry(fuseR * 0.55, fuseR, fuseLen * 0.82, 16), carbon)
    fuse.rotation.z = -Math.PI / 2
    fuse.castShadow = true
    fuseGroup.add(fuse)
    const noseCone = new THREE.Mesh(new THREE.ConeGeometry(fuseR * 0.9, fuseLen * 0.25, 16), alloy)
    noseCone.rotation.z = -Math.PI / 2
    noseCone.position.x = fuseLen * 0.5
    fuseGroup.add(noseCone)
    const hTail = new THREE.Mesh(new THREE.BoxGeometry(fuseLen * 0.16, fuseR * 0.15, span * 0.34), alloy)
    hTail.position.set(-fuseLen * 0.38, fuseR * 0.4, 0)
    fuseGroup.add(hTail)
    const vTail = new THREE.Mesh(new THREE.BoxGeometry(fuseLen * 0.18, fuseR * 1.8, fuseR * 0.14), carbon)
    vTail.position.set(-fuseLen * 0.38, fuseR * 1.1, 0)
    fuseGroup.add(vTail)
    const canopy = new THREE.Mesh(new THREE.SphereGeometry(fuseR * 0.72, 16, 10), glassMat)
    canopy.scale.set(1.9, 0.7, 0.9)
    canopy.position.set(fuseLen * 0.2, fuseR * 0.58, 0)
    fuseGroup.add(canopy)
    addTagged(fuseGroup, 'fuselage')

    const wingGroup = new THREE.Group()
    const wing = new THREE.Mesh(new THREE.BoxGeometry(fuseLen * 0.28, wingThickness, span), carbon)
    wing.position.set(fuseLen * 0.05, fuseR * 0.35 + wingZOff, 0)
    wing.castShadow = true
    wingGroup.add(wing)
    for (const side of [-1, 1]) {
      const tip = new THREE.Mesh(new THREE.BoxGeometry(fuseLen * 0.2, fuseR * 1.15, fuseR * 0.14), makeAccentMaterial(0x3291ff, 0.3))
      tip.position.set(-fuseLen * 0.01, fuseR * 0.85 + wingZOff, side * span * 0.5)
      wingGroup.add(tip)
      addNavLed(new THREE.Vector3(fuseLen * 0.04, fuseR * 0.95 + wingZOff, side * span * 0.5), side < 0 ? 0xff3b30 : 0x22c55e, false, 0.018)
    }
    addTagged(wingGroup, 'wings')

    // Battery bay
    const batt = new THREE.Mesh(
      new THREE.BoxGeometry(fuseLen * 0.22 * battPackScale, fuseR * 0.55 * battPackScale, fuseR * 0.75 * battPackScale),
      battMat,
    )
    batt.position.set(-fuseLen * 0.04, -fuseR * 0.55 + battMountZ, 0)
    addTagged(batt, 'battery')

    // Payload gimbal under nose
    const payload = new THREE.Group()
    payload.position.set(fuseLen * 0.28 + gimbalMountX, -fuseR * 0.95 + gimbalMountZ, 0)
    const gBall = new THREE.Mesh(new THREE.SphereGeometry(fuseR * 0.42 * gimbalScale, 14, 10), alloy)
    payload.add(gBall)
    if (camOn) {
      const gLens = new THREE.Mesh(new THREE.CylinderGeometry(fuseR * 0.18 * gimbalScale, fuseR * 0.2 * gimbalScale, fuseR * 0.28 * gimbalScale, 12), glassMat)
      gLens.rotation.z = Math.PI / 2
      gLens.position.x = fuseR * 0.32 * gimbalScale
      payload.add(gLens)
    }
    addTagged(payload, 'payload_gimbal')

    // Sensor mast / pitot + LiDAR pod
    const sensors = new THREE.Group()
    const sMastH = Math.max(fuseR * 0.4, sensorMastAdd + fuseR * 0.45)
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(fuseR * 0.08, fuseR * 0.1, sMastH, 8), alloy)
    mast.position.set(fuseLen * 0.12, fuseR * 0.75 + sMastH * 0.5, 0)
    sensors.add(mast)
    const sPuck = new THREE.Mesh(
      new THREE.CylinderGeometry(fuseR * 0.24, fuseR * 0.24, fuseR * 0.18, 14),
      lidarOn ? makeAccentMaterial(0x22d3ee, 0.55) : carbon,
    )
    sPuck.position.set(fuseLen * 0.12, fuseR * 0.75 + sMastH, 0)
    sensors.add(sPuck)
    addTagged(sensors, 'sensors')

    robot.actuators.forEach((act, idx) => {
      if (act.type === 'rotor' || act.type === 'thruster') {
        addRotorAssembly(propulsionRoot, act, idx, s, propSpinners, thrustArrows, failedMarkers, false, rotorOptsFor(act, { withPropGuard: hasPropGuard }))
      }
    })
  }

  // ---- VTOL TILTROTOR / QUADPLANE ----
  else if (cat === 'vtol_tiltrotor') {
    const spSpan = typeof robot.structure_profile?.wing_span_m === 'number' ? robot.structure_profile.wing_span_m : width
    const span = Math.max(0.35, readOvNum(ov, 'wings', 'wingspan_m', spSpan))
    const wingThickMm = readOvNum(ov, 'wings', 'arm_thickness_mm', Math.max(8, Math.min(120, span * 16)))
    const wingZOff = readOvNum(ov, 'wings', 'arm_z_offset_m', 0.0)
    const fuseLen = Math.max(0.45, length)
    const fuseR = Math.max(0.04, height * 0.25)
    const wingThickness = Math.max(fuseR * 0.14, wingThickMm * 0.001)

    const fuseGroup = new THREE.Group()
    const fuse = new THREE.Mesh(new THREE.BoxGeometry(fuseLen * 0.78, fuseR * 1.5, fuseR * 1.65), carbon)
    fuse.castShadow = true
    fuseGroup.add(fuse)
    const nose = new THREE.Mesh(new THREE.ConeGeometry(fuseR * 0.95, fuseLen * 0.28, 12), glassMat)
    nose.rotation.z = -Math.PI / 2
    nose.position.x = fuseLen * 0.52
    fuseGroup.add(nose)
    const tailBar = new THREE.Mesh(new THREE.BoxGeometry(fuseLen * 0.13, fuseR * 0.15, span * 0.58), carbon)
    tailBar.position.set(-fuseLen * 0.42, fuseR * 0.95, 0)
    fuseGroup.add(tailBar)
    addTagged(fuseGroup, 'fuselage')

    const wingGroup = new THREE.Group()
    const wing = new THREE.Mesh(new THREE.BoxGeometry(fuseLen * 0.26, wingThickness, span), alloy)
    wing.position.set(fuseLen * 0.04, fuseR * 0.55 + wingZOff, 0)
    wing.castShadow = true
    wingGroup.add(wing)
    for (const side of [-1, 1]) {
      const boom = new THREE.Mesh(new THREE.CylinderGeometry(fuseR * 0.16, fuseR * 0.16, fuseLen * 0.85, 10), carbon)
      boom.rotation.z = Math.PI / 2
      boom.position.set(0, fuseR * 0.42 + wingZOff, side * span * 0.28)
      wingGroup.add(boom)
      addNavLed(new THREE.Vector3(fuseLen * 0.08, fuseR * 0.58 + wingZOff, side * span * 0.5), side < 0 ? 0xff3b30 : 0x22c55e, false, 0.016)
    }
    addTagged(wingGroup, 'wings')

    const batt = new THREE.Mesh(
      new THREE.BoxGeometry(fuseLen * 0.24 * battPackScale, fuseR * 0.62 * battPackScale, fuseR * 0.85 * battPackScale),
      battMat,
    )
    batt.position.set(-fuseLen * 0.08, -fuseR * 0.65 + battMountZ, 0)
    addTagged(batt, 'battery')

    const payload = new THREE.Group()
    payload.position.set(fuseLen * 0.28 + gimbalMountX, -fuseR * 0.92 + gimbalMountZ, 0)
    payload.add(new THREE.Mesh(new THREE.SphereGeometry(fuseR * 0.44 * gimbalScale, 14, 10), alloy))
    addTagged(payload, 'payload_gimbal')

    const sensors = new THREE.Group()
    const sMastH = Math.max(fuseR * 0.35, sensorMastAdd + fuseR * 0.4)
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(fuseR * 0.08, fuseR * 0.1, sMastH, 8), alloy)
    mast.position.set(fuseLen * 0.14, fuseR * 0.78 + sMastH * 0.5, 0)
    sensors.add(mast)
    const sPuck = new THREE.Mesh(
      new THREE.CylinderGeometry(fuseR * 0.24, fuseR * 0.24, fuseR * 0.18, 14),
      lidarOn ? makeAccentMaterial(0x22d3ee, 0.55) : carbon,
    )
    sPuck.position.set(fuseLen * 0.14, fuseR * 0.78 + sMastH, 0)
    sensors.add(sPuck)
    addTagged(sensors, 'sensors')

    robot.actuators.forEach((act, idx) => {
      if (act.type === 'rotor' || act.type === 'thruster') {
        addRotorAssembly(propulsionRoot, act, idx, s, propSpinners, thrustArrows, failedMarkers, true, rotorOptsFor(act, { withPropGuard: hasPropGuard }))
      }
    })
  }

  // ---- UGV ROVER ----
  else if (cat === 'ugv_rover') {
    const chL = Math.max(0.2, length * 0.85)
    const chW = Math.max(0.16, width * 0.72)
    const chH = Math.max(0.06, height * 0.42)

    const spWheelR = typeof robot.structure_profile?.wheel_radius_m === 'number' ? robot.structure_profile.wheel_radius_m : height * 0.36
    const wheelR = Math.max(0.03, readOvNum(ov, 'wheels', 'wheel_radius_m', spWheelR))
    const wheelW = Math.max(0.01, readOvNum(ov, 'wheels', 'wheel_width_m', wheelR * 0.65))
    const roverWb = Math.max(0.1, readOvNum(ov, 'wheels', 'wheelbase_m', robot.wheelbase_m || chL * 0.72))
    const spTrack = typeof robot.structure_profile?.track_width_m === 'number' ? robot.structure_profile.track_width_m : chW * 1.2
    const trackW = Math.max(0.1, readOvNum(ov, 'wheels', 'track_width_m', spTrack))

    const chassisGroup = new THREE.Group()
    const deck = new THREE.Mesh(new THREE.BoxGeometry(chL, chH, chW), carbon)
    deck.position.y = wheelR * 0.85 + chH * 0.45
    deck.castShadow = true
    chassisGroup.add(deck)
    const topArmor = new THREE.Mesh(new THREE.BoxGeometry(chL * 0.82, chH * 0.35, chW * 0.82), makeMetalMaterial(0x3b82f6, 0.35))
    topArmor.position.y = deck.position.y + chH * 0.6
    chassisGroup.add(topArmor)
    const headlight = new THREE.Mesh(new THREE.BoxGeometry(0.02, chH * 0.22, chW * 0.65), makeAccentMaterial(0xe0f2fe, 2.0))
    headlight.position.set(chL * 0.5, deck.position.y, 0)
    chassisGroup.add(headlight)
    addTagged(chassisGroup, 'chassis')

    // Battery pack inside/on rear deck
    const batt = new THREE.Mesh(
      new THREE.BoxGeometry(chL * 0.38 * battPackScale, chH * 0.42 * battPackScale, chW * 0.54 * battPackScale),
      battMat,
    )
    batt.position.set(-chL * 0.16, deck.position.y + chH * 0.78 + battMountZ, 0)
    addTagged(batt, 'battery')

    // Sensor mast & LiDAR turret
    const sensorGroup = new THREE.Group()
    const mastH = Math.max(0.01, sensorMastAdd)
    if (mastH > 0.015) {
      const mast = new THREE.Mesh(new THREE.CylinderGeometry(chW * 0.04, chW * 0.05, mastH, 10), alloy)
      mast.position.set(chL * 0.15, deck.position.y + chH * 0.78 + mastH * 0.5, 0)
      sensorGroup.add(mast)
    }
    const lidar = new THREE.Mesh(
      new THREE.CylinderGeometry(chW * 0.18, chW * 0.18, chH * 0.52, 20),
      lidarOn ? makeAccentMaterial(0x22d3ee, 0.5) : alloy,
    )
    lidar.position.set(chL * 0.15, deck.position.y + chH * 0.96 + mastH, 0)
    sensorGroup.add(lidar)
    addTagged(sensorGroup, 'sensors')

    // Front camera/payload gimbal
    const payload = new THREE.Group()
    payload.position.set(chL * 0.42 + gimbalMountX, deck.position.y + chH * 0.65 + gimbalMountZ, 0)
    payload.add(new THREE.Mesh(new THREE.BoxGeometry(chW * 0.22 * gimbalScale, chH * 0.45 * gimbalScale, chW * 0.28 * gimbalScale), alloy))
    addTagged(payload, 'payload_gimbal')

    const wheelMat = new THREE.MeshStandardMaterial({ color: 0x111318, roughness: 0.92, metalness: 0.1 })
    const wheelsGroup = new THREE.Group()
    const wheelActs = robot.actuators.filter((a) => a.type === 'wheel')
    const wheelPositions = wheelActs.length >= 2
      ? wheelActs.map((a) => {
          const sx = a.position[0] >= 0 ? 1 : -1
          const sy = a.position[1] >= 0 ? 1 : -1
          const hasWbOv = ov.wheels && typeof ov.wheels.wheelbase_m === 'number'
          const hasTwOv = ov.wheels && typeof ov.wheels.track_width_m === 'number'
          return new THREE.Vector3(
            hasWbOv ? sx * roverWb * 0.5 : a.position[0],
            wheelR,
            hasTwOv ? -sy * trackW * 0.5 : -a.position[1],
          )
        })
      : [
          new THREE.Vector3(roverWb * 0.5, wheelR, trackW * 0.5),
          new THREE.Vector3(roverWb * 0.5, wheelR, -trackW * 0.5),
          new THREE.Vector3(-roverWb * 0.5, wheelR, trackW * 0.5),
          new THREE.Vector3(-roverWb * 0.5, wheelR, -trackW * 0.5),
        ]
    wheelPositions.forEach((wp) => {
      const wheel = new THREE.Group()
      wheel.position.set(wp.x, wheelR, wp.z)
      const tire = new THREE.Mesh(new THREE.CylinderGeometry(wheelR, wheelR, wheelW, 20), wheelMat)
      tire.rotation.x = Math.PI / 2
      tire.castShadow = true
      wheel.add(tire)
      const rim = new THREE.Mesh(new THREE.CylinderGeometry(wheelR * 0.55, wheelR * 0.55, wheelW + 0.006, 8), alloy)
      rim.rotation.x = Math.PI / 2
      wheel.add(rim)
      wheelsGroup.add(wheel)
      wheelRefs.push({ mesh: wheel, spinAxis: new THREE.Vector3(0, 0, 1) })
    })
    addTagged(wheelsGroup, 'wheels')
  }

  // ---- QUADRUPED (Go2 / Spot / ANYmal) ----
  else if (cat === 'quadruped') {
    const bL = Math.max(0.32, length * 0.72)
    const bW = Math.max(0.14, width * 0.62)
    const bH = Math.max(0.09, height * 0.32)
    const legH = Math.max(0.15, readOvNum(ov, 'legs', 'leg_height_m', Math.max(0.24, height * 0.72)))
    const spStance = typeof robot.structure_profile?.track_width_m === 'number' ? robot.structure_profile.track_width_m : bW * 1.16
    const stanceW = Math.max(0.08, readOvNum(ov, 'legs', 'stance_width_m', spStance))
    const footLen = Math.max(0.03, readOvNum(ov, 'legs', 'foot_length_m', 0.06))
    const bodyY = legH

    const torsoGroup = new THREE.Group()
    const torso = new THREE.Mesh(new THREE.BoxGeometry(bL, bH, bW), alloy)
    torso.position.y = bodyY
    torso.castShadow = true
    torsoGroup.add(torso)
    const shell = new THREE.Mesh(new THREE.BoxGeometry(bL * 0.9, bH * 0.42, bW * 0.88), carbon)
    shell.position.y = bodyY + bH * 0.52
    torsoGroup.add(shell)
    addTagged(torsoGroup, 'torso')

    // Front visor & optional mast -> 'sensors'
    const sensorGroup = new THREE.Group()
    const visor = new THREE.Mesh(new THREE.BoxGeometry(bL * 0.14, bH * 0.56, bW * 0.76), makeAccentMaterial(0x0ea5e9, 0.85))
    visor.position.set(bL * 0.5, bodyY + bH * 0.05, 0)
    sensorGroup.add(visor)
    if (sensorMastAdd > 0.015 || lidarOn) {
      const mH = Math.max(0.03, sensorMastAdd)
      const mast = new THREE.Mesh(new THREE.CylinderGeometry(bW * 0.05, bW * 0.06, mH, 8), alloy)
      mast.position.set(bL * 0.22, bodyY + bH * 0.73 + mH * 0.5, 0)
      sensorGroup.add(mast)
      const puck = new THREE.Mesh(new THREE.CylinderGeometry(bW * 0.16, bW * 0.16, bH * 0.25, 16), lidarOn ? makeAccentMaterial(0x22d3ee, 0.5) : carbon)
      puck.position.set(bL * 0.22, bodyY + bH * 0.73 + mH, 0)
      sensorGroup.add(puck)
    }
    addTagged(sensorGroup, 'sensors')

    // Battery belly pack
    const batt = new THREE.Mesh(
      new THREE.BoxGeometry(bL * 0.48 * battPackScale, bH * 0.35 * battPackScale, bW * 0.62 * battPackScale),
      battMat,
    )
    batt.position.set(-bL * 0.05, bodyY - bH * 0.55 + battMountZ, 0)
    addTagged(batt, 'battery')

    // Back payload/camera pod
    const payload = new THREE.Mesh(
      new THREE.BoxGeometry(bL * 0.2 * gimbalScale, bH * 0.45 * gimbalScale, bW * 0.45 * gimbalScale),
      alloy,
    )
    payload.position.set(-bL * 0.22 + gimbalMountX, bodyY + bH * 0.92 + gimbalMountZ, 0)
    addTagged(payload, 'payload_gimbal')

    const legsGroup = new THREE.Group()
    const upperLen = legH * 0.55
    const lowerLen = legH * 0.52
    for (const fx of [-1, 1]) {
      for (const side of [-1, 1]) {
        const hip = new THREE.Vector3(fx * bL * 0.38, bodyY - bH * 0.1, side * stanceW * 0.5)
        const knee = new THREE.Vector3(hip.x - fx * 0.06, hip.y - upperLen * 0.86, hip.z)
        const paw = new THREE.Vector3(hip.x + fx * 0.02, 0.025, hip.z)

        const hipJoint = new THREE.Mesh(new THREE.CylinderGeometry(bW * 0.16, bW * 0.16, bW * 0.2, 14), carbon)
        hipJoint.rotation.x = Math.PI / 2
        hipJoint.position.copy(hip)
        legsGroup.add(hipJoint)

        const femur = new THREE.Mesh(new THREE.BoxGeometry(bW * 0.14, upperLen, bW * 0.12), alloy)
        femur.position.copy(hip).lerp(knee, 0.5)
        femur.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), knee.clone().sub(hip).normalize())
        femur.castShadow = true
        legsGroup.add(femur)

        const tibia = new THREE.Mesh(new THREE.CylinderGeometry(bW * 0.06, bW * 0.045, lowerLen, 10), carbon)
        tibia.position.copy(knee).lerp(paw, 0.5)
        tibia.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), paw.clone().sub(knee).normalize())
        tibia.castShadow = true
        legsGroup.add(tibia)

        const foot = new THREE.Mesh(new THREE.BoxGeometry(footLen, bW * 0.12, bW * 0.14), darkTrim)
        foot.position.copy(paw)
        legsGroup.add(foot)
      }
    }
    addTagged(legsGroup, 'legs')
    addNavLed(new THREE.Vector3(-bL * 0.48, bodyY + bH * 0.4, 0), 0x10b981, true, 0.014)
  }

  // ---- HUMANOID (Unitree G1) ----
  else if (cat === 'humanoid') {
    const H = Math.max(0.8, height)
    const torsoW = Math.max(0.22, width * 0.62)
    const torsoD = Math.max(0.14, length * 0.65)
    const hipY = Math.max(0.15, readOvNum(ov, 'legs', 'leg_height_m', H * 0.52))
    const spStance = typeof robot.structure_profile?.track_width_m === 'number' ? robot.structure_profile.track_width_m : torsoW * 0.56
    const stanceW = Math.max(0.08, readOvNum(ov, 'legs', 'stance_width_m', spStance))
    const footLen = Math.max(0.05, readOvNum(ov, 'legs', 'foot_length_m', H * 0.14))

    const torsoGroup = new THREE.Group()
    const pelvis = new THREE.Mesh(new THREE.BoxGeometry(torsoD * 0.9, H * 0.08, torsoW * 0.85), carbon)
    pelvis.position.y = hipY
    torsoGroup.add(pelvis)
    const chest = new THREE.Mesh(new THREE.BoxGeometry(torsoD, H * 0.24, torsoW), alloy)
    chest.position.y = hipY + H * 0.18
    chest.castShadow = true
    torsoGroup.add(chest)
    const head = new THREE.Mesh(new THREE.SphereGeometry(torsoW * 0.28, 18, 16), darkTrim)
    head.position.y = hipY + H * 0.39
    head.castShadow = true
    torsoGroup.add(head)
    for (const side of [-1, 1]) {
      const sh = new THREE.Vector3(0, hipY + H * 0.26, side * torsoW * 0.66)
      const arm = new THREE.Mesh(new THREE.CylinderGeometry(H * 0.028, H * 0.022, H * 0.36, 10), carbon)
      arm.position.set(sh.x + 0.02, sh.y - H * 0.18, sh.z)
      arm.rotation.z = 0.08
      torsoGroup.add(arm)
    }
    addTagged(torsoGroup, 'torso')

    // Visor & head LiDAR sensor
    const sensorGroup = new THREE.Group()
    const visor = new THREE.Mesh(new THREE.BoxGeometry(torsoW * 0.12, torsoW * 0.14, torsoW * 0.42), makeAccentMaterial(0x38bdf8, 1.4))
    visor.position.set(torsoW * 0.23, hipY + H * 0.39, 0)
    sensorGroup.add(visor)
    if (sensorMastAdd > 0.015 || lidarOn) {
      const mH = Math.max(0.03, sensorMastAdd)
      const mast = new THREE.Mesh(new THREE.CylinderGeometry(torsoW * 0.04, torsoW * 0.05, mH, 8), alloy)
      mast.position.set(0, hipY + H * 0.48 + mH * 0.5, 0)
      sensorGroup.add(mast)
      const puck = new THREE.Mesh(new THREE.CylinderGeometry(torsoW * 0.12, torsoW * 0.12, torsoW * 0.1, 16), makeAccentMaterial(0x22d3ee, 0.55))
      puck.position.set(0, hipY + H * 0.48 + mH, 0)
      sensorGroup.add(puck)
    }
    addTagged(sensorGroup, 'sensors')

    // Backpack battery pack
    const batt = new THREE.Mesh(
      new THREE.BoxGeometry(torsoD * 0.5 * battPackScale, H * 0.18 * battPackScale, torsoW * 0.6 * battPackScale),
      battMat,
    )
    batt.position.set(-torsoD * 0.68, hipY + H * 0.18 + battMountZ, 0)
    addTagged(batt, 'battery')

    // Chest payload camera pod
    const payload = new THREE.Mesh(
      new THREE.SphereGeometry(torsoW * 0.12 * gimbalScale, 12, 10),
      alloy,
    )
    payload.position.set(torsoD * 0.56 + gimbalMountX, hipY + H * 0.2 + gimbalMountZ, 0)
    addTagged(payload, 'payload_gimbal')

    const legsGroup = new THREE.Group()
    for (const side of [-1, 1]) {
      const leg = new THREE.Mesh(new THREE.CylinderGeometry(H * 0.042, H * 0.032, hipY, 12), alloy)
      leg.position.set(0, hipY * 0.5, side * stanceW * 0.5)
      leg.castShadow = true
      legsGroup.add(leg)

      const foot = new THREE.Mesh(new THREE.BoxGeometry(footLen, H * 0.035, H * 0.065), carbon)
      foot.position.set(footLen * 0.25, H * 0.018, side * stanceW * 0.5)
      legsGroup.add(foot)
    }
    addTagged(legsGroup, 'legs')
  }

  else if (cat === 'usv_surface' || ['glider', 'torpedo'].includes(String(robot.structure_profile?.hull_type))) {
    const parts = surveyHull(robot, length, width, height, sensorMastAdd, battPackScale)
    addTagged(parts.hull, 'hull')
    addTagged(parts.sensors, 'sensors')
    addTagged(parts.battery, 'battery')
    robot.actuators.forEach((act, idx) => {
      if (act.type !== 'thruster') return
      addRotorAssembly(propulsionRoot, act, idx, s, propSpinners, thrustArrows, failedMarkers,
        false, rotorOptsFor(act, { motorComponentId: 'thrusters', rotorPlaneMount: true }))
    })
  }

  // Inspection and work-class ROVs
  else {
    const L = Math.max(0.28, length)
    const W = Math.max(0.22, width)
    const H = Math.max(0.14, height)
    const buoyVol = Math.max(0.0005, readOvNum(ov, 'hull', 'buoyancy_volume_m3', robot.buoyancy_volume_m3 || 0.015))
    const foamThickness = THREE.MathUtils.clamp(H * 0.28 * Math.cbrt(buoyVol / Math.max(0.0005, robot.buoyancy_volume_m3 || 0.015)), H * 0.14, H * 0.55)

    const hullGroup = new THREE.Group()
    const rail = Math.min(H, W) * .052
    for (const side of [-1, 1]) {
      const skid = new THREE.Mesh(new THREE.BoxGeometry(L * .95, rail, rail), darkTrim)
      skid.position.set(0, -H * .46, side * W * .34)
      hullGroup.add(skid)
      for (const end of [-1, 1]) {
        const post = new THREE.Mesh(new THREE.CylinderGeometry(rail*.6, rail*.6, H*.76, 10), darkTrim)
        post.position.set(end*L*.26, -H*.09, side*W*.34)
        hullGroup.add(post)
      }
    }

    const foam = new THREE.Mesh(
      new THREE.BoxGeometry(L * 0.86, foamThickness, W * 0.86),
      new THREE.MeshStandardMaterial({ color: robot.id === 'blueye_x3' ? 0xffb832 : robot.id === 'fifish_v6' ? 0xe1edf2 : 0x0ea5e9, metalness: 0.15, roughness: 0.42 }),
    )
    foam.position.y = H * 0.24
    foam.castShadow = true
    hullGroup.add(foam)

    const tube = new THREE.Mesh(new THREE.CylinderGeometry(H * 0.24, H * 0.24, L * 0.72, 20), alloy)
    tube.rotation.z = Math.PI / 2
    tube.position.y = -H * 0.08
    hullGroup.add(tube)
    addTagged(hullGroup, 'hull')

    // Front dome payload camera -> 'payload_gimbal'
    const payload = new THREE.Group()
    payload.position.set(L * 0.36 + gimbalMountX, -H * 0.08 + gimbalMountZ, 0)
    const dome = new THREE.Mesh(new THREE.SphereGeometry(H * 0.24 * gimbalScale, 18, 14), glassMat)
    payload.add(dome)
    addTagged(payload, 'payload_gimbal')

    // Subsea battery pressure cylinder -> 'battery'
    const batt = new THREE.Mesh(
      new THREE.CylinderGeometry(H * 0.14 * battPackScale, H * 0.14 * battPackScale, L * 0.52 * battPackScale, 16),
      battMat,
    )
    batt.rotation.z = Math.PI / 2
    batt.position.set(0, -H * 0.34 + battMountZ, 0)
    addTagged(batt, 'battery')

    // Sonar / beacon mast -> 'sensors'
    const sensors = new THREE.Group()
    const sMastH = Math.max(H * 0.22, sensorMastAdd + H * 0.22)
    const sMast = new THREE.Mesh(new THREE.CylinderGeometry(H * 0.05, H * 0.06, sMastH, 10), alloy)
    sMast.position.set(-L * 0.2, H * 0.38 + sMastH * 0.5, 0)
    sensors.add(sMast)
    const sonar = new THREE.Mesh(new THREE.CylinderGeometry(H * 0.12, H * 0.12, H * 0.16, 16), lidarOn ? makeAccentMaterial(0x22d3ee, 0.65) : carbon)
    sonar.position.set(-L * 0.2, H * 0.38 + sMastH, 0)
    sensors.add(sonar)
    addTagged(sensors, 'sensors')

    // Subsea LED spotlights
    for (const side of [-1, 1]) {
      addNavLed(new THREE.Vector3(L * 0.44, H * 0.12, side * W * 0.3), 0xe0f2fe, false, H * 0.09)
    }

    // Ducted vectored thrusters -> 'thrusters'
    const thrustersGroup = new THREE.Group()
    robot.actuators.forEach((act, idx) => {
      const bellScale = readOvNum(ov, 'thrusters', 'bell_scale', 1.0, act.id)
      const tp = enuToThree(act.position)
      const radius = (rotorOptsFor(act).propDiameterOverrideM ?? .08) * .56
      const shroud = new THREE.Mesh(new THREE.TorusGeometry(radius, .12 * radius * bellScale, 10, 20), carbon)
      shroud.position.copy(tp)
      shroud.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), enuToThree(act.axis).normalize())
      thrustersGroup.add(shroud)
      addRotorAssembly(
        propulsionRoot,
        act,
        idx,
        s,
        propSpinners,
        thrustArrows,
        failedMarkers,
        false,
        rotorOptsFor(act, { motorComponentId: 'thrusters', rotorPlaneMount: true }),
      )
    })
    addTagged(thrustersGroup, 'thrusters')
  }

  return g
}

function buildDebugGizmos(robot: RobotSpec) {
  const gizmoGroup = new THREE.Group()
  gizmoGroup.name = 'PhysicsDebugGizmos'

  const dims = enuToThree(robot.dimensions_m ?? [0.5, 0.5, 0.2])
  const baseSpan = Math.max(0.18, Math.max(Math.abs(dims.x), Math.abs(dims.z), robot.wheelbase_m || 0.3))

  // 1. Center of Mass (CoM) 3D Crosshair
  const comGizmo = new THREE.Group()
  const comPos = enuToThree(robot.com_offset_m ?? [0, 0, 0])
  comGizmo.position.copy(comPos)
  const rCom = THREE.MathUtils.clamp(baseSpan * 0.055, 0.018, 0.065)
  const core = new THREE.Mesh(
    new THREE.SphereGeometry(rCom, 16, 16),
    new THREE.MeshBasicMaterial({ color: 0xf59e0b, depthTest: false, transparent: true, opacity: 0.95 }),
  )
  core.renderOrder = 10
  comGizmo.add(core)
  const armLen = rCom * 3.8
  comGizmo.add(new THREE.AxesHelper(armLen))
  const comRing = new THREE.Mesh(
    new THREE.TorusGeometry(rCom * 1.85, rCom * 0.14, 8, 28),
    new THREE.MeshBasicMaterial({ color: 0xfbbf24, depthTest: false, transparent: true, opacity: 0.75 }),
  )
  comRing.rotation.x = Math.PI / 2
  comRing.renderOrder = 10
  comGizmo.add(comRing)
  gizmoGroup.add(comGizmo)

  // 2. 3x3 Inertia Ellipsoid derived from eigenvalues of inertia_matrix
  const { eigenvalues, eigenvectors } = eigenSymmetric3x3(robot.inertia_matrix)
  // Principal semi-axes of the uniform ellipsoid with this inertia tensor.
  // eigenvectors already carries the ENU to Three.js rotation.
  const trace = eigenvalues.reduce((sum, moment) => sum + moment, 0)
  const mass = Math.max(.001, robot.mass_kg + robot.payload_kg)
  const [rx, ry, rz] = eigenvalues.map(moment =>
    Math.sqrt(Math.max(1e-8, 2.5 * (trace - 2 * moment) / mass)))

  const inertiaGizmo = new THREE.Group()
  inertiaGizmo.position.copy(comPos)
  const qEig = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().setFromMatrix3(eigenvectors))
  inertiaGizmo.quaternion.copy(qEig)

  const ellGeo = new THREE.SphereGeometry(1, 24, 18)
  const ellFill = new THREE.Mesh(
    ellGeo,
    new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.045,
      depthWrite: false,
      side: THREE.DoubleSide,
    }),
  )
  ellFill.scale.set(rx, ry, rz)
  inertiaGizmo.add(ellFill)

  const ellWire = new THREE.Mesh(
    new THREE.SphereGeometry(1, 16, 12),
    new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.18,
      depthWrite: false,
    }),
  )
  ellWire.scale.set(rx, ry, rz)
  inertiaGizmo.add(ellWire)
  gizmoGroup.add(inertiaGizmo)

  // 3. Net Velocity Vector Arrow (in world space, detached or re-oriented in update)
  const velocityArrow = new THREE.ArrowHelper(
    new THREE.Vector3(1, 0, 0),
    new THREE.Vector3(0, 0, 0),
    0.4,
    0xf59e0b,
    0.1,
    0.055,
  )
  velocityArrow.visible = false
  gizmoGroup.add(velocityArrow)

  // 4. Caliper Engineering Bounding Box
  const caliperBox = new THREE.Group()
  const boxL = Math.max(0.12, Math.abs(dims.x))
  const boxH = Math.max(0.08, Math.abs(dims.y))
  const boxW = Math.max(0.12, Math.abs(dims.z))
  const boxEdges = new THREE.EdgesGeometry(new THREE.BoxGeometry(boxL, boxH, boxW))
  const boxLines = new THREE.LineSegments(
    boxEdges,
    new THREE.LineBasicMaterial({ color: 0x3291ff, transparent: true, opacity: 0.6 }),
  )
  caliperBox.add(boxLines)
  const lblX = makeDimensionSprite(`L ${robot.dimensions_m[0].toFixed(2)}m`)
  lblX.position.set(0, -boxH * 0.55 - 0.05, boxW * 0.5 + 0.08)
  caliperBox.add(lblX)
  const lblY = makeDimensionSprite(`W ${robot.dimensions_m[1].toFixed(2)}m`)
  lblY.position.set(boxL * 0.5 + 0.14, -boxH * 0.55 - 0.05, 0)
  caliperBox.add(lblY)
  const lblZ = makeDimensionSprite(`H ${robot.dimensions_m[2].toFixed(2)}m`)
  lblZ.position.set(-boxL * 0.5 - 0.12, 0, boxW * 0.5 + 0.06)
  caliperBox.add(lblZ)
  gizmoGroup.add(caliperBox)

  return { gizmoGroup, comGizmo, inertiaGizmo, velocityArrow, caliperBox }
}

function loadCustomAsset(
  url: string,
  formatHint: string | null | undefined,
  robot: RobotSpec,
  onLoaded: (obj: THREE.Object3D) => void,
  onFailed: () => void,
) {
  const ext = (formatHint || url.split('.').pop() || '').toLowerCase().replace('.', '')
  const normalize = (raw: THREE.Object3D) => {
    const box = new THREE.Box3().setFromObject(raw)
    if (box.isEmpty()) {
      disposeObject3D(raw)
      onFailed()
      return
    }
    if (!robot.model_asset_source) {
      const size = box.getSize(new THREE.Vector3())
      const center = box.getCenter(new THREE.Vector3())
      const maxDim = Math.max(size.x, size.y, size.z, 1e-4)
      const targetMax = Math.max(0.25, ...robot.dimensions_m.map(Math.abs))
      const scale = targetMax / maxDim
      raw.position.sub(center).multiplyScalar(scale)
      raw.scale.setScalar(scale)
    }
    raw.traverse((c) => {
      if ((c as THREE.Mesh).isMesh) {
        c.castShadow = true
        c.receiveShadow = true
      }
    })
    onLoaded(raw)
  }

  const defaultMat = new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.45, roughness: 0.35 })

  if (ext === 'glb' || ext === 'gltf') {
    new GLTFLoader().load(url, (gltf) => normalize(gltf.scene), undefined, onFailed)
  } else if (ext === 'obj') {
    new OBJLoader().load(url, (obj) => normalize(obj), undefined, onFailed)
  } else if (ext === 'stl') {
    new STLLoader().load(
      url,
      (geo) => {
        geo.computeVertexNormals()
        normalize(new THREE.Mesh(geo, defaultMat))
      },
      undefined,
      onFailed,
    )
  } else if (ext === 'dae') {
    new ColladaLoader().load(url, (collada) => normalize(collada.scene), undefined, onFailed)
  } else if (ext === 'ply') {
    new PLYLoader().load(
      url,
      (geo) => {
        geo.computeVertexNormals()
        normalize(new THREE.Mesh(geo, defaultMat))
      },
      undefined,
      onFailed,
    )
  } else {
    onFailed()
  }
}

export function buildRobotRig(
  robot: RobotSpec,
  initialGizmos: DebugGizmos,
  rigOptions: RobotRigOptions = {},
): RobotRig {
  const root = new THREE.Group()
  root.name = `RobotRig_${robot.id}`

  const modelRoot = new THREE.Group()
  root.add(modelRoot)

  const propSpinners: PropSpinner[] = []
  const thrustArrows: ThrustArrowRef[] = []
  const wheelRefs: WheelRef[] = []
  const failedMarkers: THREE.Mesh[] = []
  const navLeds: { mesh: THREE.Mesh; baseColor: number; blink?: boolean }[] = []

  // Procedural model immediately renders with zero loading flash
  const propulsion = new THREE.Group()
  const procedural = buildProceduralRobot(robot, propulsion, propSpinners, thrustArrows, wheelRefs, failedMarkers, navLeds)
  modelRoot.add(procedural, propulsion)

  let loadedAsset: THREE.Object3D | null = null
  const loadedAssetBaseScale = new THREE.Vector3(1, 1, 1)
  const baseDims = rigOptions.baseDims ?? [
    robot.dimensions_m?.[0] ?? 0.5,
    robot.dimensions_m?.[1] ?? 0.5,
    robot.dimensions_m?.[2] ?? 0.2,
  ]
  let disposed = false
  let currentShaderMode: ShaderMode = 'pbr'
  let selectedComponentId: string | null = rigOptions.selectedComponentId ?? null
  let forceParametric = Boolean(rigOptions.forceParametric)
  let contourMat: THREE.ShaderMaterial | null = null
  let thermalMat: THREE.ShaderMaterial | null = null
  const origMaterials = new WeakMap<THREE.Mesh, THREE.Material | THREE.Material[]>()
  const highlightClones = new WeakMap<THREE.Mesh, THREE.Material>()
  const allocatedHighlightMats: THREE.Material[] = []

  const syncModelVisibility = () => {
    const mountsEdited = robot.structure_profile?.rotor_plane_mounts && getMergedOverrides(robot).arms
    const showParametric = !loadedAsset || forceParametric || selectedComponentId !== null || Boolean(mountsEdited)
    procedural.visible = showParametric
    propulsion.visible = showParametric || robot.model_asset_source?.has_baked_rotors === false
    if (loadedAsset) {
      loadedAsset.visible = !showParametric
      if (!showParametric) {
        const sx = Math.max(0.25, Math.min(4, (robot.dimensions_m?.[0] ?? baseDims[0]) / Math.max(1e-4, baseDims[0])))
        const sy = Math.max(0.25, Math.min(4, (robot.dimensions_m?.[2] ?? baseDims[2]) / Math.max(1e-4, baseDims[2])))
        const sz = Math.max(0.25, Math.min(4, (robot.dimensions_m?.[1] ?? baseDims[1]) / Math.max(1e-4, baseDims[1])))
        loadedAsset.scale.set(loadedAssetBaseScale.x * sx, loadedAssetBaseScale.y * sy, loadedAssetBaseScale.z * sz)
      }
    }
  }

  const isMeshSelected = (mesh: THREE.Mesh): boolean => {
    if (!selectedComponentId || mesh.userData.skipHighlight) return false
    let cur: THREE.Object3D | null = mesh
    while (cur && cur !== modelRoot) {
      if (cur.userData.componentId === selectedComponentId) return true
      if (cur.userData.componentId) return false
      cur = cur.parent
    }
    return false
  }

  const getHighlightedMaterial = (mesh: THREE.Mesh, orig: THREE.Material): THREE.Material => {
    const cached = highlightClones.get(mesh)
    if (cached) return cached
    const cloned = orig.clone()
    if ('emissive' in cloned && (cloned as THREE.MeshStandardMaterial).emissive) {
      const std = cloned as THREE.MeshStandardMaterial
      std.emissive = new THREE.Color(0x38bdf8)
      std.emissiveIntensity = 0.32
    } else if ('color' in cloned && (cloned as THREE.MeshBasicMaterial).color) {
      const bas = cloned as THREE.MeshBasicMaterial
      bas.color = bas.color.clone().lerp(new THREE.Color(0x38bdf8), 0.45)
    }
    allocatedHighlightMats.push(cloned)
    highlightClones.set(mesh, cloned)
    return cloned
  }

  const refreshMaterials = () => {
    const mode = currentShaderMode
    if (mode === 'contour' && !contourMat) contourMat = createCadShaderMaterial('contour')
    if (mode === 'thermal' && !thermalMat) thermalMat = createCadShaderMaterial('thermal')

    modelRoot.traverse((child) => {
      const mesh = child as THREE.Mesh
      if (!mesh.isMesh) return
      // Skip thrust arrows, failed-motor rings, blur discs, downwash cones, and nav LEDs
      if (mesh.parent instanceof THREE.ArrowHelper) return
      if (propSpinners.some((p) => p.blurDisc === mesh || p.downwash === mesh)) return
      if (failedMarkers.includes(mesh)) return
      if (navLeds.some((l) => l.mesh === mesh)) return
      if (!origMaterials.has(mesh)) {
        origMaterials.set(mesh, mesh.material)
      }
      const orig = origMaterials.get(mesh)!
      if (mode === 'contour' && contourMat) {
        mesh.material = contourMat
        return
      }
      if (mode === 'thermal' && thermalMat) {
        mesh.material = thermalMat
        return
      }
      const selected = isMeshSelected(mesh)
      if (selected && !Array.isArray(orig)) {
        const hl = getHighlightedMaterial(mesh, orig)
        if ('wireframe' in hl) {
          ;(hl as THREE.MeshStandardMaterial).wireframe = mode === 'wireframe'
        }
        mesh.material = hl
      } else {
        mesh.material = orig
        if (!Array.isArray(orig) && 'wireframe' in orig) {
          ;(orig as THREE.MeshStandardMaterial).wireframe = mode === 'wireframe'
        }
      }
    })
  }

  if (robot.model_asset_url) {
    loadCustomAsset(
      resolveAssetUrl(robot.model_asset_url),
      robot.model_format,
      robot,
      (obj) => {
        if (disposed) {
          disposeObject3D(obj)
          return
        }
        tagLoadedAssetTree(obj, robot.category)
        loadedAssetBaseScale.copy(obj.scale)
        loadedAsset = obj
        modelRoot.add(obj)
        syncModelVisibility()
        refreshMaterials()
      },
      () => {
        // Keep procedural fallback seamlessly
        syncModelVisibility()
      },
    )
  }

  const { gizmoGroup, comGizmo, inertiaGizmo, velocityArrow, caliperBox } = buildDebugGizmos(robot)
  root.add(gizmoGroup)

  let activeGizmos = { ...initialGizmos }
  const setGizmos = (gz: DebugGizmos) => {
    activeGizmos = { ...gz }
    comGizmo.visible = gz.com
    inertiaGizmo.visible = gz.inertia
    caliperBox.visible = gz.caliper
    thrustArrows.forEach((t) => {
      t.arrow.visible = gz.thrust
    })
    velocityArrow.visible = gz.velocity
  }
  setGizmos(activeGizmos)

  const applyShaderMode = (mode: ShaderMode) => {
    currentShaderMode = mode
    refreshMaterials()
  }

  const setSelectedComponent = (componentId: string | null) => {
    selectedComponentId = componentId
    syncModelVisibility()
    refreshMaterials()
  }

  const setForceParametric = (force: boolean) => {
    forceParametric = force
    syncModelVisibility()
    refreshMaterials()
  }

  syncModelVisibility()
  if (selectedComponentId) refreshMaterials()

  const tmpVelLocal = new THREE.Vector3()
  const invRootQuat = new THREE.Quaternion()

  const update: RobotRig['update'] = (dt, elapsed, opts) => {
    if (contourMat) contourMat.uniforms.uTime.value = elapsed
    if (thermalMat) thermalMat.uniforms.uTime.value = elapsed

    const preview = opts.previewSpin ?? false
    const rpms = opts.motorRpms
    const outs = opts.actuatorOutputs
    const failed = opts.failedMotors ?? []

    // Spin rotors & modulate thrust vectors
    propSpinners.forEach((p, propIndex) => {
      const idx = p.actuatorIndex
      const isFailed = failed.includes(idx)
      if (failedMarkers[idx]) {
        failedMarkers[idx].visible = isFailed
        if (isFailed) {
          const pulse = 0.45 + 0.55 * Math.sin(elapsed * 18)
          ;(failedMarkers[idx].material as THREE.MeshBasicMaterial).opacity = pulse
        }
      }

      const norm = isFailed
        ? 0
        : outs && outs[idx] !== undefined
          ? THREE.MathUtils.clamp(Math.abs(outs[idx]), 0, 1)
          : preview
            ? 0.46 + 0.06 * Math.sin(elapsed * 2.4 + idx)
            : 0
      const rpm = isFailed
        ? 0
        : rpms && rpms[idx] !== undefined
          ? rpms[idx]
          : norm * p.maxRpm
      const visualRadPerSec = THREE.MathUtils.clamp((rpm / 60) * 0.28, -48, 48)
      p.group.rotation.y += p.spinDir * visualRadPerSec * dt

      const blurMat = p.blurDisc.material as THREE.MeshBasicMaterial
      blurMat.opacity = norm * 0.28
      if (p.downwashMat && p.downwash) {
        p.downwash.visible = !isFailed && norm > 0.08
        p.downwashMat.uniforms.uTime.value = elapsed
        p.downwashMat.uniforms.uPower.value = norm
      }

      const ta = thrustArrows[propIndex]
      if (ta) {
        ta.arrow.visible = activeGizmos.thrust && !isFailed && norm > 0.02
        const len = Math.max(0.06, ta.maxForce * norm)
        ta.arrow.setLength(len, len * 0.26, len * 0.14)
        const lm = ta.arrow.line.material as THREE.Material & { color?: THREE.Color }
        const cm = ta.arrow.cone.material as THREE.Material & { color?: THREE.Color }
        if (lm?.color && cm?.color) {
          ta.arrow.setColor(norm > 0.78 ? 0xf59e0b : 0x10b981)
        }
      }
    })

    // Wheels
    wheelRefs.forEach((w, idx) => {
      const cmd = outs && outs[idx] !== undefined ? outs[idx] : preview ? 0.35 : 0
      w.mesh.rotateOnAxis(w.spinAxis, cmd * dt * 6)
    })

    // Blink strobe LEDs
    navLeds.forEach((l) => {
      if (l.blink) {
        const m = l.mesh.material as THREE.MeshStandardMaterial
        const flash = Math.sin(elapsed * 7.5) > 0.72 ? 2.8 : 0.25
        m.emissiveIntensity = flash
      }
    })

    // Net Velocity Vector (transform world ENU vel into robot local frame)
    if (activeGizmos.velocity && opts.velocityEnu) {
      enuToThree(opts.velocityEnu, tmpVelLocal)
      const spd = tmpVelLocal.length()
      if (spd > 0.15) {
        velocityArrow.visible = true
        invRootQuat.copy(root.quaternion).invert()
        tmpVelLocal.applyQuaternion(invRootQuat).normalize()
        velocityArrow.setDirection(tmpVelLocal)
        const vLen = THREE.MathUtils.clamp(spd * 0.14, 0.22, 1.8)
        velocityArrow.setLength(vLen, vLen * 0.24, vLen * 0.12)
      } else {
        velocityArrow.visible = false
      }
    } else {
      velocityArrow.visible = false
    }
  }

  const dispose = () => {
    disposed = true
    if (contourMat) contourMat.dispose()
    if (thermalMat) thermalMat.dispose()
    allocatedHighlightMats.forEach((m) => m.dispose())
    disposeObject3D(root)
    if (loadedAsset && loadedAsset.parent !== modelRoot) disposeObject3D(loadedAsset)
  }

  return { root, modelRoot, update, setGizmos, applyShaderMode, setSelectedComponent, setForceParametric, dispose }
}
