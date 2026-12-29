import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'
import type { RobotSpec } from '@/types/dronelab'

/** Cross sections along the forward axis, with beam and depth in hull units. */
function loft(length: number, beam: number, depth: number, sections: number[][]) {
  const vertices: number[] = [], indices: number[] = []
  const sides = 28
  sections.forEach(([x, radius], row) => {
    for (let j = 0; j < sides; j++) {
      const a = 2 * Math.PI * j / sides
      vertices.push(x * length, .5 * depth * radius * Math.cos(a), .5 * beam * radius * Math.sin(a))
      if (row === 0) continue
      const k = (row - 1) * sides + j
      const next = (row - 1) * sides + (j + 1) % sides
      indices.push(k, next, k + sides, next, next + sides, k + sides)
    }
  })
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3))
  geo.setIndex(indices)
  geo.computeVertexNormals()
  return geo
}

export function surveyHull(robot: RobotSpec, l: number, b: number, h: number, mastAdd: number, packScale: number) {
  const hull = new THREE.Group(), sensors = new THREE.Group(), battery = new THREE.Group()
  const kind = robot.structure_profile?.hull_type
  const paint = (color: number, metalness = .15) => new THREE.MeshStandardMaterial({color, roughness: .4, metalness})
  const dark = paint(0x172731), white = paint(0xe5edf0), metal = paint(0x8398a3, .7)
  const safety = paint(robot.id === 'blueboat' ? 0x0d96da : robot.id === 'iver3' ? 0xed5532 : 0xffb52c)
  const part = (group: THREE.Group, geo: THREE.BufferGeometry, mat: THREE.Material, x: number, y: number, z: number) => {
    const mesh = new THREE.Mesh(geo, mat)
    mesh.position.set(x, y, z)
    mesh.castShadow = true
    group.add(mesh)
    return mesh
  }
  const box = (group: THREE.Group, mat: THREE.Material, x: number, y: number, z: number, dx: number, dy: number, dz: number) =>
    part(group, new RoundedBoxGeometry(dx, dy, dz, 2, Math.min(dx, dy, dz) * .22), mat, x, y, z)
  if (robot.category === 'usv_surface') {
    const twin = kind === 'catamaran'
    const sections = [[-.465,0],[-.462,.8],[-.4,.97],[-.2,1],[.22,1],[.37,.86],[.46,.52],[.5,0]]
    for (const side of twin ? [-1,1] : [0]) {
      const z = side*b*.39, beam = b*(twin ? .22 : 1)
      part(hull, loft(l,beam,.88*h,sections), safety, 0,0,z)
      part(hull, loft(l,beam*1.007,.15*h,sections), dark, 0,.06*h,z)
      box(hull,white,-.055*l,.37*h,z,.7*l,.11*h,.64*beam)
      for (const x of [-.31, .18]) box(hull,dark,x*l,.43*h,z,.11*l,.035*h,.56*beam)
    }
    for (const sign of [-1,1]) {
      if (twin) box(hull,metal,sign*.22*l,.46*h,0,.065*l,.12*h,.86*b)
      box(hull,dark,-.41*l,-.17*h,sign*b*(twin?.39:.25),.04*l,.38*h,.045*b)
      box(hull,sign < 0 ? paint(0xfc463c) : paint(0x25d691),.22*l,.54*h,sign*.395*b,.04*l,.052*h,.05*b)
    }
    box(hull,dark,0,.54*h,0,.52*l,.08*h,.49*b)
    box(battery,white,-.04*l,.72*h,0,.32*l,.30*h*packScale,.36*b)
    box(battery,safety,-.04*l,.88*h,0,.33*l,.06*h,.37*b)
    const mast = .87*h + mastAdd
    part(sensors,new THREE.CylinderGeometry(.021*h,.044*h,mast,14),metal,0,.9*h+mast*.5,0)
    part(sensors,new THREE.CylinderGeometry(.17*h,.15*h,.09*h,24),white,0,.9*h+mast,0)
    box(sensors,dark,0,.9*h+mast*.6,0,.05*l,.052*h,.27*b)
    part(sensors,new THREE.CylinderGeometry(.09*h,.12*h,.55*h,16),dark,.2*l,.25*h,0)
  } else {
    const glider = kind === 'glider'
    const span = Number(robot.structure_profile?.wing_span_m ?? 1)
    const sections = [[-.5,0],[-.47,.26],[-.38,.60],[-.25,.94],[-.16,1],[.34,1],[.405,.94],[.46,.72],[.49,.4],[.5,0]]
    part(hull,loft(l,b,h,sections),safety,0,0,0)
    for (const x of [-.15, .19, .32]) {
      part(hull,new THREE.CylinderGeometry(.505*b,.505*b,.018*l,28),dark,x*l,0,0).rotation.z = Math.PI/2
    }
    part(battery,new THREE.CylinderGeometry(.507*b,.507*b,.18*l*packScale,28),white,0,0,0).rotation.z = Math.PI/2
    part(sensors,new THREE.SphereGeometry(.23*b,20,14),dark,.467*l,0,0)
    for (const sign of [-1,1]) {
      const halfWing = glider ? span*.5 : b*1.1
      const x = (glider ? -.05 : -.4)*l
      box(hull,glider ? dark : safety,x,0,sign*halfWing*.48,glider ? l*.13 : l*.08,h*.058,halfWing)
        .rotation.y = sign*.22
      box(hull,dark,-.415*l,.5*sign*h,0,.088*l,.77*h,.077*b).rotation.z = sign*.37
    }
    if (glider) part(sensors,new THREE.CylinderGeometry(.015*b,.032*b,.33*l,10),metal,-.59*l,.1*h,0).rotation.z = 1.36
  }
  return {hull, sensors, battery}
}
