import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import * as THREE from 'three'
import { createServer } from 'vite'

let vite
let build
before(async () => {
  vite = await createServer({ server: { middlewareMode: true, hmr: false }, appType: 'custom' })
  ;({ buildRealWorldBuildings: build } = await vite.ssrLoadModule('/src/realworld/buildingBuilder.ts'))
})
after(async () => vite?.close())

function testBuilding(t, footprint, roofShape, holes = []) {
  const rig = build([{
    id: 'test', kind: 'office', material: 'concrete', footprint, holes,
    base_z: 3, min_height: 1, height: 11, roof: { shape: roofShape, height: 3 },
  }], 'high')
  t.after(() => rig.dispose())
  rig.group.updateMatrixWorld(true)
  return (position, direction) => new THREE.Raycaster(
    new THREE.Vector3(...position), new THREE.Vector3(...direction),
  ).intersectObjects(rig.raycastMeshes, false)[0]?.point
}

test('a flat footprint has outward-facing walls, roof and underside around its open courtyard', (t) => {
  const ray = testBuilding(t, [[0, 0], [0, 12], [12, 12], [12, 0], [0, 0]], 'flat', [
    [[4, 4], [8, 4], [8, 8], [4, 8], [4, 4]],
  ])
  assert.equal(ray([3, 30, -6], [0, -1, 0])?.y, 14)
  assert.equal(ray([3, 0, -6], [0, 1, 0])?.y, 4)
  assert.equal(ray([6, 30, -6], [0, -1, 0]), undefined)
  assert.equal(ray([-5, 8, -6], [1, 0, 0])?.x, 0)
  assert.equal(ray([6, 8, -6], [1, 0, 0])?.x, 8)
})

test('gabled roofs and end walls extend to the ridge within the exact footprint', (t) => {
  const ray = testBuilding(t, [[0, 0], [12, 0], [12, 8], [0, 8]], 'gabled')
  assert.equal(ray([6, 30, -4], [0, -1, 0])?.y, 14)
  assert.ok(Math.abs(ray([6, 30, -2], [0, -1, 0])?.y - 12.5) < 1e-6)
  assert.equal(ray([-5, 12, -4], [1, 0, 0])?.x, 0)
})

test('sloped roofs leave the open part of concave footprints clear', (t) => {
  const ray = testBuilding(t, [[0, 0], [12, 0], [12, 2], [3, 2], [3, 7], [0, 7]], 'gambrel')
  assert.ok(ray([1, 30, -4], [0, -1, 0]))
  assert.equal(ray([8, 30, -4], [0, -1, 0]), undefined)
})
