import * as THREE from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'
import { ColladaLoader } from 'three/examples/jsm/loaders/ColladaLoader.js'
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader.js'
import { resolveAssetUrl } from '@/lib/runtimeConfig'
import type { ActuatorSpec, DebugGizmos, RobotSpec, ShaderMode } from '@/types/dronelab'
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
  dispose: () => void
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
  const pos = enuToThree(act.position)
  const axis = enuToThree(act.axis).normalize()
  if (axis.lengthSq() < 0.01) axis.set(0, 1, 0)

  const mount = new THREE.Group()
  mount.position.copy(pos)
  const alignQ = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), axis)
  mount.quaternion.copy(alignQ)
  parent.add(mount)

  const propR = Math.max(0.012, (act.prop_diameter_m || 0.22) * 0.5)
  const motorR = THREE.MathUtils.clamp(propR * 0.22, 0.0038, 0.056 * Math.max(0.4, bodyScale))
  const motorH = motorR * 1.15
  const dirSign = opts.isCoaxialLower ? -1 : 1

  // Motor mount plate
  const plate = new THREE.Mesh(
    new THREE.CylinderGeometry(motorR * 1.28, motorR * 1.35, motorH * 0.3, 16),
    makeCarbonMaterial(),
  )
  plate.position.y = dirSign * -motorH * 0.45
  plate.castShadow = true
  mount.add(plate)

  // Copper stator hint
  const stator = new THREE.Mesh(
    new THREE.CylinderGeometry(motorR * 0.86, motorR * 0.86, motorH * 0.52, 16),
    new THREE.MeshStandardMaterial({ color: 0xb46232, metalness: 0.78, roughness: 0.35 }),
  )
  stator.position.y = dirSign * -motorH * 0.08
  mount.add(stator)

  // Brushless motor bell (inverted cleanly on coaxial lower rotor so stacked bells never clip)
  const bellColor = act.spin_direction >= 0 ? 0x2b3648 : 0x232933
  const bell = new THREE.Mesh(
    new THREE.CylinderGeometry(motorR, motorR * 0.96, motorH, 20),
    makeMetalMaterial(bellColor, 0.28),
  )
  bell.position.y = dirSign * motorH * 0.1
  bell.castShadow = true
  mount.add(bell)

  // Direction indicator collar ring (cyan CCW / amber CW)
  const collar = new THREE.Mesh(
    new THREE.TorusGeometry(motorR * 1.02, Math.max(0.0008, motorR * 0.095), 8, 24),
    makeAccentMaterial(act.spin_direction >= 0 ? 0x22d3ee : 0xf59e0b, 0.65),
  )
  collar.rotation.x = Math.PI / 2
  collar.position.y = dirSign * motorH * 0.45
  mount.add(collar)

  // Failed-motor alert ring (hidden unless motor_failure triggers)
  const failRing = new THREE.Mesh(
    new THREE.TorusGeometry(propR * 0.75, Math.max(0.002, propR * 0.05), 10, 28),
    new THREE.MeshBasicMaterial({ color: 0xff2a55, transparent: true, opacity: 0.9 }),
  )
  failRing.rotation.x = Math.PI / 2
  failRing.position.y = dirSign * motorH * 0.82
  failRing.visible = false
  mount.add(failRing)
  failedMarkers[idx] = failRing

  // Spinner + blades
  const spinner = new THREE.Group()
  spinner.position.y = dirSign * motorH * 0.78
  mount.add(spinner)

  const hub = new THREE.Mesh(
    new THREE.ConeGeometry(motorR * 0.45, motorH * 0.56, 12),
    makeMetalMaterial(0xd1d5db, 0.18),
  )
  hub.position.y = dirSign * motorH * 0.2
  if (opts.isCoaxialLower) hub.rotation.x = Math.PI
  spinner.add(hub)

  const blades = Math.max(2, Math.min(4, act.blade_count || 2))
  const bladeMat = new THREE.MeshStandardMaterial({
    color: 0x0f131a,
    metalness: 0.2,
    roughness: 0.45,
  })
  for (let b = 0; b < blades; b++) {
    const bladeWrap = new THREE.Group()
    bladeWrap.rotation.y = (b / blades) * Math.PI * 2
    const blade = new THREE.Mesh(
      new THREE.BoxGeometry(propR * 1.94 * 0.5, Math.max(0.0012, propR * 0.025), Math.max(0.003, propR * 0.16)),
      bladeMat,
    )
    blade.position.x = propR * 0.5
    blade.rotation.x = 0.16 * (act.spin_direction || 1)
    blade.castShadow = true
    bladeWrap.add(blade)
    spinner.add(bladeWrap)
  }

  // Translucent motion-blur rotor disc
  const blurDisc = new THREE.Mesh(
    new THREE.RingGeometry(motorR * 0.7, propR, 32),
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
  mount.add(blurDisc)

  // Prop-guard duct shroud (for cinewhoops, TinyWhoops, Avata, ducted quads)
  if (opts.withPropGuard) {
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
    mount.add(duct)

    const lipTop = new THREE.Mesh(new THREE.TorusGeometry(guardR, wallT * 0.65, 8, 32), ductMat)
    lipTop.rotation.x = Math.PI / 2
    lipTop.position.y = ductCenterY + ductH * 0.5
    mount.add(lipTop)

    const lipBot = new THREE.Mesh(new THREE.TorusGeometry(guardR * 0.96, wallT * 0.65, 8, 32), ductMat)
    lipBot.rotation.x = Math.PI / 2
    lipBot.position.y = ductCenterY - ductH * 0.5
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

  const dims = enuToThree(robot.dimensions_m ?? [0.5, 0.5, 0.2])
  const length = Math.max(0.055, Math.abs(dims.x))
  const height = Math.max(0.032, Math.abs(dims.y))
  const width = Math.max(0.055, Math.abs(dims.z))
  const wb = Math.max(0.06, robot.wheelbase_m || Math.max(length, width))
  const s = wb / 0.5 // scale relative to Holybro X500
  const hasPropGuard = Boolean(robot.structure_profile?.prop_guard)
  const isTiny = wb < 0.14

  const carbon = makeCarbonMaterial()
  const alloy = makeMetalMaterial(0x94a3b8, 0.26)
  const darkTrim = new THREE.MeshStandardMaterial({ color: 0x0b0e14, metalness: 0.35, roughness: 0.55 })
  const glassMat = new THREE.MeshPhysicalMaterial({
    color: 0x0b1628,
    metalness: 0.1,
    roughness: 0.08,
    transmission: 0.45,
    thickness: 0.05,
    clearcoat: 1,
  })
  const cat = robot.category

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
    g.add(led)
    navLeds.push({ mesh: led, baseColor: color, blink })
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

    // Lower & upper carbon deck plates
    const lowerPlate = new THREE.Mesh(new THREE.BoxGeometry(bodyLen, bodyH * 0.25, bodyWid), carbon)
    lowerPlate.position.y = -bodyH * 0.35
    lowerPlate.castShadow = true
    g.add(lowerPlate)

    const upperPlate = new THREE.Mesh(new THREE.BoxGeometry(bodyLen * 0.94, bodyH * 0.22, bodyWid * 0.92), carbon)
    upperPlate.position.y = bodyH * 0.35
    upperPlate.castShadow = true
    g.add(upperPlate)

    // Sculpted avionics canopy
    const canopy = new THREE.Mesh(new THREE.BoxGeometry(bodyLen * 0.72, bodyH * 0.72, bodyWid * 0.72), darkTrim)
    canopy.position.set(bodyLen * 0.04, bodyH * 0.72, 0)
    canopy.castShadow = true
    g.add(canopy)

    // Forward accent nose stripe (+X = front!)
    const noseBar = new THREE.Mesh(
      new THREE.BoxGeometry(bodyLen * 0.1, bodyH * 0.22, bodyWid * 0.62),
      makeAccentMaterial(0x3291ff, 1.35),
    )
    noseBar.position.set(bodyLen * 0.48, 0.0, 0)
    g.add(noseBar)

    // LiPo battery pack strapped underneath
    const batt = new THREE.Mesh(
      new THREE.BoxGeometry(bodyLen * 0.58, bodyH * 0.68, bodyWid * 0.58),
      new THREE.MeshStandardMaterial({ color: 0x1d4ed8, metalness: 0.2, roughness: 0.48 }),
    )
    batt.position.set(-bodyLen * 0.04, -bodyH * 0.85, 0)
    batt.castShadow = true
    g.add(batt)

    // GPS mast + ceramic puck (skip on tiny indoor nano quads)
    if (!isTiny) {
      const mastH = Math.max(0.014, bodyH * 1.35)
      const mastR = THREE.MathUtils.clamp(0.004 * s, 0.0014, 0.012)
      const mast = new THREE.Mesh(new THREE.CylinderGeometry(mastR, mastR * 1.2, mastH, 8), alloy)
      mast.position.set(-bodyLen * 0.18, bodyH * 1.05 + mastH * 0.5, 0)
      g.add(mast)
      const gpsPuck = new THREE.Mesh(new THREE.CylinderGeometry(bodyWid * 0.17, bodyWid * 0.17, bodyH * 0.2, 16), carbon)
      gpsPuck.position.set(-bodyLen * 0.18, bodyH * 1.05 + mastH, 0)
      g.add(gpsPuck)
    }

    // Gimbal camera pod in front
    const gimbal = new THREE.Mesh(new THREE.SphereGeometry(bodyWid * 0.22, 16, 12), alloy)
    gimbal.position.set(bodyLen * 0.38, -bodyH * 0.72, 0)
    g.add(gimbal)
    const lens = new THREE.Mesh(new THREE.CylinderGeometry(bodyWid * 0.1, bodyWid * 0.11, bodyWid * 0.14, 14), glassMat)
    lens.rotation.z = Math.PI / 2
    lens.position.set(bodyLen * 0.52, -bodyH * 0.72, 0)
    g.add(lens)

    // Landing skids (scaled cleanly from 65mm nano to 2.2m heavy-lift)
    const skidDrop = Math.max(0.014, height * 0.48)
    const skidX = bodyLen * 0.92
    const skidZ = bodyWid * 0.72
    const legR = THREE.MathUtils.clamp(wb * 0.013, 0.0018, 0.022)
    for (const side of [-1, 1]) {
      const rail = new THREE.Mesh(new THREE.CylinderGeometry(legR, legR, skidX, 10), carbon)
      rail.rotation.z = Math.PI / 2
      rail.position.set(0, -skidDrop, side * skidZ)
      rail.castShadow = true
      g.add(rail)

      for (const fx of [-1, 1]) {
        const start = new THREE.Vector3(fx * bodyLen * 0.28, -bodyH * 0.35, side * bodyWid * 0.34)
        const end = new THREE.Vector3(fx * bodyLen * 0.28, -skidDrop, side * skidZ)
        const strutLen = start.distanceTo(end)
        const strut = new THREE.Mesh(new THREE.CylinderGeometry(legR * 0.85, legR * 0.85, strutLen, 8), carbon)
        strut.position.copy(start).lerp(end, 0.5)
        strut.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), end.clone().sub(start).normalize())
        strut.castShadow = true
        g.add(strut)
      }
    }

    // Arms & Rotors matched directly to robot.actuators (with clean coaxial pairing & prop guards)
    const rotorActs = robot.actuators.filter((a) => a.type === 'rotor' || a.type === 'thruster')
    const armR = THREE.MathUtils.clamp(wb * 0.022, 0.002, 0.036)
    const pairTol = Math.max(0.012, wb * 0.08)

    // Group rotors sharing the same horizontal (x, z) column to detect coaxial stacks
    const columnMap = new Map<number, number[]>()
    const colMembers: number[][] = []
    rotorActs.forEach((act, idx) => {
      const mp = enuToThree(act.position)
      let foundCol = -1
      for (let c = 0; c < colMembers.length; c++) {
        const refPos = enuToThree(rotorActs[colMembers[c][0]].position)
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

    const drawnColumns = new Set<string>()
    rotorActs.forEach((act, idx) => {
      const motorPos = enuToThree(act.position)
      const col = columnMap.get(idx) ?? [idx]
      const isCoax = col.length >= 2 || Boolean(robot.structure_profile?.coaxial_stack)
      let isLower = false
      let isUpper = false
      let pairSpanY = 0
      if (col.length >= 2) {
        const ys = col.map((i) => ({ i, y: enuToThree(rotorActs[i].position).y })).sort((a, b) => a.y - b.y)
        isLower = ys[0].i === idx
        isUpper = ys[ys.length - 1].i === idx
        pairSpanY = ys[ys.length - 1].y - ys[0].y
      }

      const colKey = `${Math.round(motorPos.x / pairTol)}_${Math.round(motorPos.z / pairTol)}`
      if (!drawnColumns.has(colKey)) {
        drawnColumns.add(colKey)
        const avgY =
          col.reduce((acc, i) => acc + enuToThree(rotorActs[i].position).y, 0) / col.length
        const armTarget =
          col.length >= 2
            ? new THREE.Vector3(motorPos.x, avgY, motorPos.z)
            : new THREE.Vector3(motorPos.x, motorPos.y - 0.018 * Math.max(0.25, s), motorPos.z)
        const armLen = armTarget.length()
        if (armLen > 0.012) {
          const arm = new THREE.Mesh(new THREE.CylinderGeometry(armR * 0.85, armR * 1.05, armLen, 10), carbon)
          arm.position.copy(armTarget).multiplyScalar(0.5)
          arm.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), armTarget.clone().normalize())
          arm.castShadow = true
          g.add(arm)
        }
        // Coaxial vertical hub spacer between lower and upper rotor mounts
        if (col.length >= 2 && pairSpanY > 0.008) {
          const podR = THREE.MathUtils.clamp((act.prop_diameter_m || 0.22) * 0.14, 0.006, 0.06)
          const pod = new THREE.Mesh(new THREE.CylinderGeometry(podR, podR, pairSpanY * 0.9, 14), carbon)
          pod.position.set(motorPos.x, avgY, motorPos.z)
          pod.castShadow = true
          g.add(pod)
        }
      }

      const propR = Math.max(0.012, (act.prop_diameter_m || 0.22) * 0.5)
      const shouldDrawGuard = hasPropGuard && !(col.length >= 2 && isLower)
      const ductHeight =
        col.length >= 2 && isUpper ? Math.max(pairSpanY + propR * 0.32, propR * 0.55) : undefined
      const ductOffsetY = col.length >= 2 && isUpper ? -pairSpanY * 0.5 : undefined

      addRotorAssembly(propulsionRoot, act, idx, s, propSpinners, thrustArrows, failedMarkers, true, {
        isCoaxialPair: isCoax,
        isCoaxialLower: col.length >= 2 && isLower,
        withPropGuard: shouldDrawGuard,
        ductHeight,
        ductOffsetY,
      })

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
    addNavLed(new THREE.Vector3(-bodyLen * 0.52, bodyH * 0.4, 0), 0xf8fafc, true)
  }

  // ---- FIXED WING ----
  else if (cat === 'fixed_wing') {
    const span = Math.max(0.8, width)
    const fuseLen = Math.max(0.55, length)
    const fuseR = Math.max(0.045, height * 0.28)

    const fuse = new THREE.Mesh(new THREE.CylinderGeometry(fuseR * 0.55, fuseR, fuseLen * 0.82, 16), carbon)
    fuse.rotation.z = -Math.PI / 2
    fuse.castShadow = true
    g.add(fuse)
    const noseCone = new THREE.Mesh(new THREE.ConeGeometry(fuseR * 0.9, fuseLen * 0.25, 16), alloy)
    noseCone.rotation.z = -Math.PI / 2
    noseCone.position.x = fuseLen * 0.5
    g.add(noseCone)

    // Swept main wing
    const wing = new THREE.Mesh(new THREE.BoxGeometry(fuseLen * 0.28, fuseR * 0.22, span), carbon)
    wing.position.set(fuseLen * 0.05, fuseR * 0.35, 0)
    wing.castShadow = true
    g.add(wing)

    // Wingtip winglets + LEDs
    for (const side of [-1, 1]) {
      const tip = new THREE.Mesh(new THREE.BoxGeometry(fuseLen * 0.2, fuseR * 1.15, fuseR * 0.14), makeAccentMaterial(0x3291ff, 0.3))
      tip.position.set(-fuseLen * 0.01, fuseR * 0.85, side * span * 0.5)
      g.add(tip)
      addNavLed(new THREE.Vector3(fuseLen * 0.04, fuseR * 0.95, side * span * 0.5), side < 0 ? 0xff3b30 : 0x22c55e, false, 0.018)
    }

    // Horizontal & vertical tail stabilizers
    const hTail = new THREE.Mesh(new THREE.BoxGeometry(fuseLen * 0.16, fuseR * 0.15, span * 0.34), alloy)
    hTail.position.set(-fuseLen * 0.38, fuseR * 0.4, 0)
    g.add(hTail)
    const vTail = new THREE.Mesh(new THREE.BoxGeometry(fuseLen * 0.18, fuseR * 1.8, fuseR * 0.14), carbon)
    vTail.position.set(-fuseLen * 0.38, fuseR * 1.1, 0)
    g.add(vTail)

    // Canopy visor
    const canopy = new THREE.Mesh(new THREE.SphereGeometry(fuseR * 0.72, 16, 10), glassMat)
    canopy.scale.set(1.9, 0.7, 0.9)
    canopy.position.set(fuseLen * 0.2, fuseR * 0.58, 0)
    g.add(canopy)

    robot.actuators.forEach((act, idx) => {
      if (act.type === 'rotor' || act.type === 'thruster') {
        addRotorAssembly(propulsionRoot, act, idx, s, propSpinners, thrustArrows, failedMarkers, false)
      }
    })
  }

  // ---- VTOL TILTROTOR / QUADPLANE ----
  else if (cat === 'vtol_tiltrotor') {
    const span = Math.max(0.95, width)
    const fuseLen = Math.max(0.65, length)
    const fuseR = Math.max(0.05, height * 0.25)

    const fuse = new THREE.Mesh(new THREE.BoxGeometry(fuseLen * 0.78, fuseR * 1.5, fuseR * 1.65), carbon)
    fuse.castShadow = true
    g.add(fuse)
    const nose = new THREE.Mesh(new THREE.ConeGeometry(fuseR * 0.95, fuseLen * 0.28, 12), glassMat)
    nose.rotation.z = -Math.PI / 2
    nose.position.x = fuseLen * 0.52
    g.add(nose)

    const wing = new THREE.Mesh(new THREE.BoxGeometry(fuseLen * 0.26, fuseR * 0.22, span), alloy)
    wing.position.set(fuseLen * 0.04, fuseR * 0.55, 0)
    wing.castShadow = true
    g.add(wing)

    // Twin VTOL booms
    for (const side of [-1, 1]) {
      const boom = new THREE.Mesh(new THREE.CylinderGeometry(fuseR * 0.16, fuseR * 0.16, fuseLen * 0.85, 10), carbon)
      boom.rotation.z = Math.PI / 2
      boom.position.set(0, fuseR * 0.42, side * span * 0.28)
      g.add(boom)
      addNavLed(new THREE.Vector3(fuseLen * 0.08, fuseR * 0.58, side * span * 0.5), side < 0 ? 0xff3b30 : 0x22c55e, false, 0.016)
    }
    const tailBar = new THREE.Mesh(new THREE.BoxGeometry(fuseLen * 0.13, fuseR * 0.15, span * 0.58), carbon)
    tailBar.position.set(-fuseLen * 0.42, fuseR * 0.95, 0)
    g.add(tailBar)

    robot.actuators.forEach((act, idx) => {
      if (act.type === 'rotor' || act.type === 'thruster') {
        addRotorAssembly(propulsionRoot, act, idx, s, propSpinners, thrustArrows, failedMarkers, true)
      }
    })
  }

  // ---- UGV ROVER ----
  else if (cat === 'ugv_rover') {
    const chL = Math.max(0.28, length * 0.85)
    const chW = Math.max(0.2, width * 0.72)
    const chH = Math.max(0.08, height * 0.42)

    const deck = new THREE.Mesh(new THREE.BoxGeometry(chL, chH, chW), carbon)
    deck.position.y = chH * 0.8
    deck.castShadow = true
    g.add(deck)
    const topArmor = new THREE.Mesh(new THREE.BoxGeometry(chL * 0.82, chH * 0.35, chW * 0.82), makeMetalMaterial(0x3b82f6, 0.35))
    topArmor.position.y = chH * 1.4
    g.add(topArmor)
    // LiDAR turret
    const lidar = new THREE.Mesh(new THREE.CylinderGeometry(chW * 0.18, chW * 0.18, chH * 0.52, 20), alloy)
    lidar.position.set(chL * 0.15, chH * 1.8, 0)
    g.add(lidar)
    // Headlight strip
    const headlight = new THREE.Mesh(new THREE.BoxGeometry(0.02, chH * 0.22, chW * 0.65), makeAccentMaterial(0xe0f2fe, 2.0))
    headlight.position.set(chL * 0.5, chH * 0.85, 0)
    g.add(headlight)

    const wheelR = Math.max(0.045, height * 0.36)
    const wheelW = Math.max(0.032, wheelR * 0.65)
    const wheelMat = new THREE.MeshStandardMaterial({ color: 0x111318, roughness: 0.92, metalness: 0.1 })
    const wheelActs = robot.actuators.filter((a) => a.type === 'wheel')
    const wheelPositions = wheelActs.length >= 2
      ? wheelActs.map((a) => enuToThree(a.position))
      : [
          new THREE.Vector3(chL * 0.36, wheelR, chW * 0.6),
          new THREE.Vector3(chL * 0.36, wheelR, -chW * 0.6),
          new THREE.Vector3(-chL * 0.36, wheelR, chW * 0.6),
          new THREE.Vector3(-chL * 0.36, wheelR, -chW * 0.6),
        ]
    wheelPositions.forEach((wp) => {
      const wheel = new THREE.Group()
      wheel.position.set(wp.x, Math.max(wp.y, wheelR * 0.85), wp.z)
      const tire = new THREE.Mesh(new THREE.CylinderGeometry(wheelR, wheelR, wheelW, 20), wheelMat)
      tire.rotation.x = Math.PI / 2
      tire.castShadow = true
      wheel.add(tire)
      const rim = new THREE.Mesh(new THREE.CylinderGeometry(wheelR * 0.55, wheelR * 0.55, wheelW + 0.006, 8), alloy)
      rim.rotation.x = Math.PI / 2
      wheel.add(rim)
      g.add(wheel)
      wheelRefs.push({ mesh: wheel, spinAxis: new THREE.Vector3(0, 0, 1) })
    })
  }

  // ---- QUADRUPED (Go2 / Spot / ANYmal) ----
  else if (cat === 'quadruped') {
    const bL = Math.max(0.45, length * 0.72)
    const bW = Math.max(0.18, width * 0.62)
    const bH = Math.max(0.12, height * 0.32)
    const bodyY = Math.max(0.26, height * 0.66)

    const torso = new THREE.Mesh(new THREE.BoxGeometry(bL, bH, bW), alloy)
    torso.position.y = bodyY
    torso.castShadow = true
    g.add(torso)
    const shell = new THREE.Mesh(new THREE.BoxGeometry(bL * 0.9, bH * 0.42, bW * 0.88), carbon)
    shell.position.y = bodyY + bH * 0.52
    g.add(shell)
    // Visor camera face
    const visor = new THREE.Mesh(new THREE.BoxGeometry(bL * 0.14, bH * 0.56, bW * 0.76), makeAccentMaterial(0x0ea5e9, 0.85))
    visor.position.set(bL * 0.5, bodyY + bH * 0.05, 0)
    g.add(visor)

    const upperLen = bodyY * 0.55
    const lowerLen = bodyY * 0.52
    for (const fx of [-1, 1]) {
      for (const side of [-1, 1]) {
        const hip = new THREE.Vector3(fx * bL * 0.38, bodyY - bH * 0.1, side * bW * 0.58)
        const knee = new THREE.Vector3(hip.x - fx * 0.06, hip.y - upperLen * 0.86, hip.z)
        const paw = new THREE.Vector3(hip.x + fx * 0.02, 0.025, hip.z)

        const hipJoint = new THREE.Mesh(new THREE.CylinderGeometry(bW * 0.16, bW * 0.16, bW * 0.2, 14), carbon)
        hipJoint.rotation.x = Math.PI / 2
        hipJoint.position.copy(hip)
        g.add(hipJoint)

        const femur = new THREE.Mesh(new THREE.BoxGeometry(bW * 0.14, upperLen, bW * 0.12), alloy)
        femur.position.copy(hip).lerp(knee, 0.5)
        femur.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), knee.clone().sub(hip).normalize())
        femur.castShadow = true
        g.add(femur)

        const tibia = new THREE.Mesh(new THREE.CylinderGeometry(bW * 0.06, bW * 0.045, lowerLen, 10), carbon)
        tibia.position.copy(knee).lerp(paw, 0.5)
        tibia.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), paw.clone().sub(knee).normalize())
        tibia.castShadow = true
        g.add(tibia)

        const foot = new THREE.Mesh(new THREE.SphereGeometry(bW * 0.09, 10, 10), darkTrim)
        foot.position.copy(paw)
        g.add(foot)
      }
    }
    addNavLed(new THREE.Vector3(-bL * 0.48, bodyY + bH * 0.4, 0), 0x10b981, true, 0.014)
  }

  // ---- HUMANOID (Unitree G1) ----
  else if (cat === 'humanoid') {
    const H = Math.max(1.1, height)
    const torsoW = Math.max(0.24, width * 0.62)
    const torsoD = Math.max(0.16, length * 0.65)
    const hipY = H * 0.52

    const pelvis = new THREE.Mesh(new THREE.BoxGeometry(torsoD * 0.9, H * 0.08, torsoW * 0.85), carbon)
    pelvis.position.y = hipY
    g.add(pelvis)

    const chest = new THREE.Mesh(new THREE.BoxGeometry(torsoD, H * 0.24, torsoW), alloy)
    chest.position.y = hipY + H * 0.18
    chest.castShadow = true
    g.add(chest)

    const head = new THREE.Mesh(new THREE.SphereGeometry(torsoW * 0.28, 18, 16), darkTrim)
    head.position.y = hipY + H * 0.39
    head.castShadow = true
    g.add(head)
    const visor = new THREE.Mesh(new THREE.BoxGeometry(torsoW * 0.12, torsoW * 0.14, torsoW * 0.42), makeAccentMaterial(0x38bdf8, 1.4))
    visor.position.set(torsoW * 0.23, hipY + H * 0.39, 0)
    g.add(visor)

    for (const side of [-1, 1]) {
      // Arms
      const sh = new THREE.Vector3(0, hipY + H * 0.26, side * torsoW * 0.66)
      const arm = new THREE.Mesh(new THREE.CylinderGeometry(H * 0.028, H * 0.022, H * 0.36, 10), carbon)
      arm.position.set(sh.x + 0.02, sh.y - H * 0.18, sh.z)
      arm.rotation.z = 0.08
      g.add(arm)

      // Legs
      const leg = new THREE.Mesh(new THREE.CylinderGeometry(H * 0.042, H * 0.032, hipY, 12), alloy)
      leg.position.set(0, hipY * 0.5, side * torsoW * 0.28)
      leg.castShadow = true
      g.add(leg)

      const foot = new THREE.Mesh(new THREE.BoxGeometry(H * 0.14, H * 0.035, H * 0.065), carbon)
      foot.position.set(H * 0.035, H * 0.018, side * torsoW * 0.28)
      g.add(foot)
    }
  }

  // ---- AUV UNDERWATER (BlueROV2 Heavy) ----
  else {
    const L = Math.max(0.38, length)
    const W = Math.max(0.28, width)
    const H = Math.max(0.18, height)

    const frame = new THREE.Mesh(new THREE.BoxGeometry(L * 0.9, H * 0.65, W * 0.9), darkTrim)
    frame.material.wireframe = true
    g.add(frame)

    // Buoyancy syntactic foam top block
    const foam = new THREE.Mesh(
      new THREE.BoxGeometry(L * 0.86, H * 0.28, W * 0.86),
      new THREE.MeshStandardMaterial({ color: 0x0ea5e9, metalness: 0.15, roughness: 0.42 }),
    )
    foam.position.y = H * 0.24
    foam.castShadow = true
    g.add(foam)

    // Main electronics pressure tube
    const tube = new THREE.Mesh(new THREE.CylinderGeometry(H * 0.24, H * 0.24, L * 0.72, 20), alloy)
    tube.rotation.z = Math.PI / 2
    tube.position.y = -H * 0.08
    g.add(tube)

    // Clear acrylic front dome
    const dome = new THREE.Mesh(new THREE.SphereGeometry(H * 0.24, 18, 14), glassMat)
    dome.position.set(L * 0.36, -H * 0.08, 0)
    g.add(dome)

    // Subsea LED spotlights
    for (const side of [-1, 1]) {
      addNavLed(new THREE.Vector3(L * 0.44, H * 0.12, side * W * 0.3), 0xe0f2fe, false, H * 0.09)
    }

    // Ducted vectored thrusters
    robot.actuators.forEach((act, idx) => {
      const tp = enuToThree(act.position)
      const shroud = new THREE.Mesh(new THREE.TorusGeometry(0.045, 0.011, 10, 20), carbon)
      shroud.position.copy(tp)
      shroud.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), enuToThree(act.axis).normalize())
      g.add(shroud)
      addRotorAssembly(propulsionRoot, act, idx, s, propSpinners, thrustArrows, failedMarkers, false)
    })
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
  const avgEig = Math.max(1e-5, (eigenvalues[0] + eigenvalues[1] + eigenvalues[2]) / 3)
  const targetRadius = baseSpan * 0.34
  const rx = THREE.MathUtils.clamp(Math.sqrt(eigenvalues[0] / avgEig) * targetRadius, targetRadius * 0.35, targetRadius * 2.2)
  const ry = THREE.MathUtils.clamp(Math.sqrt(eigenvalues[2] / avgEig) * targetRadius, targetRadius * 0.35, targetRadius * 2.2)
  const rz = THREE.MathUtils.clamp(Math.sqrt(eigenvalues[1] / avgEig) * targetRadius, targetRadius * 0.35, targetRadius * 2.2)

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
      opacity: 0.11,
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
      opacity: 0.36,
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

export function buildRobotRig(robot: RobotSpec, initialGizmos: DebugGizmos): RobotRig {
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
  let disposed = false
  let currentShaderMode: ShaderMode = 'pbr'
  let contourMat: THREE.ShaderMaterial | null = null
  let thermalMat: THREE.ShaderMaterial | null = null
  const origMaterials = new WeakMap<THREE.Mesh, THREE.Material | THREE.Material[]>()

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
        procedural.visible = false
        propulsion.visible = robot.model_asset_source?.has_baked_rotors === false
        loadedAsset = obj
        modelRoot.add(obj)
        applyShaderMode(currentShaderMode)
      },
      () => {
        // Keep procedural fallback seamlessly
        procedural.visible = true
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
      if (mode === 'pbr') {
        mesh.material = orig
        if (!Array.isArray(orig) && 'wireframe' in orig) {
          ;(orig as THREE.MeshStandardMaterial).wireframe = false
        }
      } else if (mode === 'wireframe') {
        mesh.material = orig
        if (!Array.isArray(orig) && 'wireframe' in orig) {
          ;(orig as THREE.MeshStandardMaterial).wireframe = true
        }
      } else if (mode === 'contour' && contourMat) {
        mesh.material = contourMat
      } else if (mode === 'thermal' && thermalMat) {
        mesh.material = thermalMat
      }
    })
  }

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
    disposeObject3D(root)
    if (loadedAsset && loadedAsset.parent !== modelRoot) disposeObject3D(loadedAsset)
  }

  return { root, modelRoot, update, setGizmos, applyShaderMode, dispose }
}
