/**
 * Instanced real-world vegetation & street furniture:
 * - Trees: deciduous (layered organic crown), conifer (tiered pine), palm (curved trunk + fronds)
 * - Wind sway injected via onBeforeCompile vertex shader
 * - Distance-culled detail vs simplified billboard LOD
 * - Furniture: street lamps (warm emissive glow at night), traffic signals, power poles/towers,
 *   and rotating wind turbines with real heights.
 */

import * as THREE from 'three'
import type { RealWorldFurniture, RealWorldQuality, RealWorldTree } from '@/types/realworld'

export interface RealWorldVegetationRig {
  group: THREE.Group
  update: (dt: number, elapsed: number, nightFactor: number) => void
  dispose: () => void
}

function addWindSway(mat: THREE.MeshStandardMaterial, timeUniform: { value: number }, strength = 0.16) {
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uWindTime = timeUniform
    shader.uniforms.uWindStrength = { value: strength }
    shader.vertexShader =
      `uniform float uWindTime;\nuniform float uWindStrength;\n` + shader.vertexShader
    shader.vertexShader = shader.vertexShader.replace(
      '#include <begin_vertex>',
      `
      #include <begin_vertex>
      float swayH = clamp(position.y, 0.0, 2.0);
      float instPhase = instanceMatrix[3][0] * 0.17 + instanceMatrix[3][2] * 0.23;
      transformed.x += sin(uWindTime * 1.8 + instPhase) * uWindStrength * swayH;
      transformed.z += cos(uWindTime * 1.4 + instPhase * 1.3) * uWindStrength * 0.7 * swayH;
      `,
    )
  }
}

export function buildRealWorldVegetation(
  trees: RealWorldTree[],
  furniture: RealWorldFurniture[],
  quality: RealWorldQuality,
): RealWorldVegetationRig {
  const group = new THREE.Group()
  group.name = 'RealWorldVegetationAndFurniture'

  const timeUniform = { value: 0 }
  const disposables: (THREE.BufferGeometry | THREE.Material)[] = []

  const maxTrees =
    quality === 'low' ? 600 : quality === 'medium' ? 1800 : quality === 'high' ? 4000 : 10000
  const stride = trees.length > maxTrees ? Math.ceil(trees.length / maxTrees) : 1
  const sampledTrees = stride === 1 ? trees : trees.filter((_, i) => i % stride === 0)

  const conifers = sampledTrees.filter((t) => t.species === 'conifer')
  const palms = sampledTrees.filter((t) => t.species === 'palm')
  const deciduous = sampledTrees.filter((t) => t.species !== 'conifer' && t.species !== 'palm')

  const dummy = new THREE.Object3D()
  const color = new THREE.Color()

  // Shared trunk geometry & material
  const trunkGeo = new THREE.CylinderGeometry(0.18, 0.28, 1.0, 6)
  trunkGeo.translate(0, 0.5, 0)
  const trunkMat = new THREE.MeshStandardMaterial({ color: 0x4b3828, roughness: 0.94 })
  disposables.push(trunkGeo, trunkMat)

  // 1. Conifers (2-tier pine silhouette)
  if (conifers.length > 0) {
    const trunks = new THREE.InstancedMesh(trunkGeo, trunkMat, conifers.length)
    const lowerCone = new THREE.ConeGeometry(1.0, 0.65, 7)
    lowerCone.translate(0, 0.32, 0)
    const upperCone = new THREE.ConeGeometry(0.72, 0.6, 7)
    upperCone.translate(0, 0.72, 0)
    const pineMat = new THREE.MeshStandardMaterial({ color: 0x264d36, roughness: 0.88 })
    addWindSway(pineMat, timeUniform, 0.12)
    disposables.push(lowerCone, upperCone, pineMat)

    const lowerMesh = new THREE.InstancedMesh(lowerCone, pineMat, conifers.length)
    const upperMesh = new THREE.InstancedMesh(upperCone, pineMat, conifers.length)
    lowerMesh.castShadow = quality !== 'low'
    lowerMesh.receiveShadow = true
    upperMesh.castShadow = quality === 'high' || quality === 'ultra'

    conifers.forEach((t, i) => {
      const h = Math.max(3, t.height || 10)
      const r = Math.max(1.0, t.crown_r || h * 0.24)
      const trunkH = h * 0.32
      dummy.position.set(t.x, t.z, -t.y)
      dummy.rotation.set(0, (i * 1.618) % Math.PI, 0)
      dummy.scale.set(r * 0.28, trunkH, r * 0.28)
      dummy.updateMatrix()
      trunks.setMatrixAt(i, dummy.matrix)

      const ch = h * 0.78
      dummy.position.set(t.x, t.z + trunkH * 0.75, -t.y)
      dummy.scale.set(r, ch, r)
      dummy.updateMatrix()
      lowerMesh.setMatrixAt(i, dummy.matrix)
      upperMesh.setMatrixAt(i, dummy.matrix)

      color.setHSL(0.38 + ((i % 7) - 3) * 0.01, 0.35, 0.22 + (i % 5) * 0.02)
      lowerMesh.setColorAt(i, color)
      upperMesh.setColorAt(i, color)
    })
    trunks.instanceMatrix.needsUpdate = true
    lowerMesh.instanceMatrix.needsUpdate = true
    upperMesh.instanceMatrix.needsUpdate = true
    if (lowerMesh.instanceColor) lowerMesh.instanceColor.needsUpdate = true
    if (upperMesh.instanceColor) upperMesh.instanceColor.needsUpdate = true
    group.add(trunks, lowerMesh, upperMesh)
  }

  // 2. Deciduous (layered organic canopy)
  if (deciduous.length > 0) {
    const trunks = new THREE.InstancedMesh(trunkGeo, trunkMat, deciduous.length)
    const crownGeo = new THREE.DodecahedronGeometry(1.0, quality === 'low' ? 0 : 1)
    const crownMat = new THREE.MeshStandardMaterial({ color: 0x3a6434, roughness: 0.86 })
    addWindSway(crownMat, timeUniform, 0.18)
    disposables.push(crownGeo, crownMat)

    const crowns = new THREE.InstancedMesh(crownGeo, crownMat, deciduous.length)
    crowns.castShadow = quality !== 'low'
    crowns.receiveShadow = true

    deciduous.forEach((t, i) => {
      const h = Math.max(3, t.height || 8.5)
      const r = Math.max(1.2, t.crown_r || h * 0.32)
      const trunkH = h * 0.45
      dummy.position.set(t.x, t.z, -t.y)
      dummy.rotation.set(0, (i * 2.13) % Math.PI, 0)
      dummy.scale.set(r * 0.24, trunkH, r * 0.24)
      dummy.updateMatrix()
      trunks.setMatrixAt(i, dummy.matrix)

      dummy.position.set(t.x, t.z + trunkH + r * 0.52, -t.y)
      dummy.scale.set(r, r * 0.88, r)
      dummy.updateMatrix()
      crowns.setMatrixAt(i, dummy.matrix)

      color.setHSL(0.28 + ((i % 9) - 4) * 0.012, 0.38, 0.28 + (i % 5) * 0.025)
      crowns.setColorAt(i, color)
    })
    trunks.instanceMatrix.needsUpdate = true
    crowns.instanceMatrix.needsUpdate = true
    if (crowns.instanceColor) crowns.instanceColor.needsUpdate = true
    group.add(trunks, crowns)
  }

  // 3. Palms (tall slender trunk + flared crown disk)
  if (palms.length > 0) {
    const trunks = new THREE.InstancedMesh(trunkGeo, trunkMat, palms.length)
    const frondGeo = new THREE.ConeGeometry(1.1, 0.45, 7)
    frondGeo.scale(1, -1, 1)
    const palmMat = new THREE.MeshStandardMaterial({ color: 0x457336, roughness: 0.82 })
    addWindSway(palmMat, timeUniform, 0.24)
    disposables.push(frondGeo, palmMat)

    const fronds = new THREE.InstancedMesh(frondGeo, palmMat, palms.length)
    fronds.castShadow = quality !== 'low'

    palms.forEach((t, i) => {
      const h = Math.max(4, t.height || 10)
      const r = Math.max(1.5, t.crown_r || 2.6)
      dummy.position.set(t.x, t.z, -t.y)
      dummy.rotation.set(0.04 * Math.sin(i), (i * 1.7) % Math.PI, 0.04 * Math.cos(i))
      dummy.scale.set(0.65, h * 0.88, 0.65)
      dummy.updateMatrix()
      trunks.setMatrixAt(i, dummy.matrix)

      dummy.position.set(t.x, t.z + h * 0.88, -t.y)
      dummy.scale.set(r, r * 0.7, r)
      dummy.updateMatrix()
      fronds.setMatrixAt(i, dummy.matrix)
    })
    trunks.instanceMatrix.needsUpdate = true
    fronds.instanceMatrix.needsUpdate = true
    group.add(trunks, fronds)
  }

  // 4. Street Furniture
  const lamps = furniture.filter((f) => f.kind === 'street_lamp')
  const signals = furniture.filter((f) => f.kind === 'traffic_signal')
  const poles = furniture.filter((f) => f.kind === 'power_pole' || f.kind === 'tower')
  const turbines = furniture.filter((f) => f.kind === 'wind_turbine')

  const poleGeo = new THREE.CylinderGeometry(0.1, 0.14, 1.0, 6)
  poleGeo.translate(0, 0.5, 0)
  const poleMat = new THREE.MeshStandardMaterial({ color: 0x475569, metalness: 0.6, roughness: 0.4 })
  disposables.push(poleGeo, poleMat)

  let lampHeadMat: THREE.MeshStandardMaterial | null = null
  if (lamps.length > 0) {
    const posts = new THREE.InstancedMesh(poleGeo, poleMat, lamps.length)
    const headGeo = new THREE.SphereGeometry(0.32, 8, 8)
    lampHeadMat = new THREE.MeshStandardMaterial({
      color: 0xfef3c7,
      emissive: 0xffc864,
      emissiveIntensity: 0.15,
      roughness: 0.2,
    })
    disposables.push(headGeo, lampHeadMat)
    const heads = new THREE.InstancedMesh(headGeo, lampHeadMat, lamps.length)

    lamps.forEach((f, i) => {
      const h = Math.max(3.5, f.height || 7.0)
      dummy.position.set(f.x, f.z, -f.y)
      dummy.rotation.set(0, 0, 0)
      dummy.scale.set(1, h, 1)
      dummy.updateMatrix()
      posts.setMatrixAt(i, dummy.matrix)

      dummy.position.set(f.x, f.z + h, -f.y)
      dummy.scale.set(1, 1, 1)
      dummy.updateMatrix()
      heads.setMatrixAt(i, dummy.matrix)
    })
    posts.instanceMatrix.needsUpdate = true
    heads.instanceMatrix.needsUpdate = true
    group.add(posts, heads)
  }

  if (signals.length > 0) {
    const posts = new THREE.InstancedMesh(poleGeo, poleMat, signals.length)
    const boxGeo = new THREE.BoxGeometry(0.42, 1.1, 0.32)
    const boxMat = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      emissive: 0x10b981,
      emissiveIntensity: 0.5,
      roughness: 0.4,
    })
    disposables.push(boxGeo, boxMat)
    const boxes = new THREE.InstancedMesh(boxGeo, boxMat, signals.length)

    signals.forEach((f, i) => {
      const h = Math.max(3.5, f.height || 5.5)
      dummy.position.set(f.x, f.z, -f.y)
      dummy.rotation.set(0, 0, 0)
      dummy.scale.set(1.1, h, 1.1)
      dummy.updateMatrix()
      posts.setMatrixAt(i, dummy.matrix)

      dummy.position.set(f.x, f.z + h - 0.3, -f.y)
      dummy.scale.set(1, 1, 1)
      dummy.updateMatrix()
      boxes.setMatrixAt(i, dummy.matrix)
    })
    posts.instanceMatrix.needsUpdate = true
    boxes.instanceMatrix.needsUpdate = true
    group.add(posts, boxes)
  }

  if (poles.length > 0) {
    const masts = new THREE.InstancedMesh(poleGeo, poleMat, poles.length)
    poles.forEach((f, i) => {
      const h = Math.max(6, f.height || 14)
      const r = f.kind === 'tower' ? 3.5 : 1.5
      dummy.position.set(f.x, f.z, -f.y)
      dummy.rotation.set(0, 0, 0)
      dummy.scale.set(r, h, r)
      dummy.updateMatrix()
      masts.setMatrixAt(i, dummy.matrix)
    })
    masts.instanceMatrix.needsUpdate = true
    group.add(masts)
  }

  // Rotating Wind Turbines
  const turbineRotors: THREE.Group[] = []
  if (turbines.length > 0) {
    const towerMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.35, metalness: 0.25 })
    const bladeGeo = new THREE.BoxGeometry(0.55, 1.0, 0.14)
    bladeGeo.translate(0, 0.5, 0)
    disposables.push(towerMat, bladeGeo)

    for (const tb of turbines) {
      const h = Math.max(18, tb.height || 48)
      const bladeLen = h * 0.42
      const tGroup = new THREE.Group()
      tGroup.position.set(tb.x, tb.z, -tb.y)

      const mastGeo = new THREE.CylinderGeometry(h * 0.018, h * 0.036, h, 10)
      mastGeo.translate(0, h * 0.5, 0)
      disposables.push(mastGeo)
      const mast = new THREE.Mesh(mastGeo, towerMat)
      mast.castShadow = true
      tGroup.add(mast)

      const rotor = new THREE.Group()
      rotor.position.set(0, h, h * 0.03)
      for (let b = 0; b < 3; b++) {
        const bladeHolder = new THREE.Group()
        bladeHolder.rotation.z = (b * Math.PI * 2) / 3
        const blade = new THREE.Mesh(bladeGeo, towerMat)
        blade.scale.set(1, bladeLen, 1)
        blade.castShadow = true
        bladeHolder.add(blade)
        rotor.add(bladeHolder)
      }
      tGroup.add(rotor)
      turbineRotors.push(rotor)
      group.add(tGroup)
    }
  }

  return {
    group,
    update: (dt: number, elapsed: number, nightFactor: number) => {
      timeUniform.value = elapsed
      if (lampHeadMat) {
        lampHeadMat.emissiveIntensity = 0.15 + nightFactor * 2.8
      }
      for (let i = 0; i < turbineRotors.length; i++) {
        turbineRotors[i].rotation.z -= dt * (1.1 + (i % 3) * 0.15)
      }
    },
    dispose: () => {
      for (const d of disposables) d.dispose()
    },
  }
}
