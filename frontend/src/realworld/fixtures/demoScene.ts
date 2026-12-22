/**
 * Realistic RealWorldScene dev fixture (?rwfixture=1) for offline development and self-checks.
 * Contains 16 varied buildings (including courtyard holes, building:part tower, and every roof shape:
 * flat, gabled, hipped, pyramidal, skillion, dome, gambrel, mansard, round), multi-class roads with
 * a bridge, river + pond water, landcover, 3 tree species, street furniture, plus procedural
 * Float32Array terrain (129x129) and a procedural satellite imagery canvas data URL.
 */

import type {
  RealWorldBuilding,
  RealWorldFurniture,
  RealWorldLandcover,
  RealWorldRoad,
  RealWorldScene,
  RealWorldSceneSummary,
  RealWorldTree,
  RealWorldWater,
} from '@/types/realworld'

export const FIXTURE_SCENE_ID = 'rw_fixture_shibuya_bay'
const SIZE_X = 640
const SIZE_Y = 640
const COLS = 129
const ROWS = 129

/** Deterministic height function (m relative to origin.alt_m) */
export function fixtureTerrainHeight(x: number, y: number): number {
  // Gentle coastal slope rising from south-east water basin toward north-west ridge
  const hill1 = 14.0 * Math.exp(-((x + 150) ** 2 + (y - 160) ** 2) / (190 * 190))
  const hill2 = 9.5 * Math.exp(-((x - 170) ** 2 + (y - 140) ** 2) / (160 * 160))
  // River channel carving around y = -110 + 25*sin(x/110)
  const riverCenterY = -110 + 28 * Math.sin(x / 115)
  const distRiver = Math.abs(y - riverCenterY)
  const channel = -3.8 * Math.exp(-(distRiver * distRiver) / (34 * 34))
  // Pond basin around (145, -165)
  const distPond = Math.hypot(x - 145, y + 165)
  const pond = -2.8 * Math.exp(-(distPond * distPond) / (46 * 46))
  // Gentle urban terrace flattening near origin
  const terrace = 1.6 * Math.sin(x * 0.008) * Math.cos(y * 0.008)
  return hill1 + hill2 + channel + pond + terrace
}

export function generateFixtureTerrainF32(): Float32Array {
  const arr = new Float32Array(ROWS * COLS)
  const halfX = SIZE_X * 0.5
  const halfY = SIZE_Y * 0.5
  for (let r = 0; r < ROWS; r++) {
    // Contract: row 0 = SOUTH edge, col 0 = WEST edge
    const y = -halfY + (r / (ROWS - 1)) * SIZE_Y
    for (let c = 0; c < COLS; c++) {
      const x = -halfX + (c / (COLS - 1)) * SIZE_X
      arr[r * COLS + c] = fixtureTerrainHeight(x, y)
    }
  }
  return arr
}

/** Generate a crisp 512x512 procedural satellite mosaic data URL (browser only; returns empty string in Node). */
export function generateFixtureImageryDataUrl(): string {
  if (typeof document === 'undefined') return ''
  const canvas = document.createElement('canvas')
  canvas.width = 512
  canvas.height = 512
  const ctx = canvas.getContext('2d')
  if (!ctx) return ''

  // Base urban/coastal ortho tone
  const grad = ctx.createLinearGradient(0, 0, 512, 512)
  grad.addColorStop(0, '#3e4a3b')
  grad.addColorStop(0.45, '#4c4f4d')
  grad.addColorStop(0.8, '#3b4240')
  grad.addColorStop(1, '#2a3a45')
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, 512, 512)

  // Park / greenbelt patches
  const toPx = (x: number, y: number): [number, number] => [
    ((x + SIZE_X * 0.5) / SIZE_X) * 512,
    ((SIZE_Y * 0.5 - y) / SIZE_Y) * 512, // north-up imagery
  ]

  // Forest northwest hill
  ctx.fillStyle = '#2d4b2d'
  ctx.beginPath()
  const [fx, fy] = toPx(-150, 160)
  ctx.ellipse(fx, fy, 105, 80, -0.3, 0, Math.PI * 2)
  ctx.fill()

  // City park
  ctx.fillStyle = '#365a34'
  const [px, py] = toPx(-110, -25)
  ctx.fillRect(px - 45, py - 35, 90, 70)

  // Concrete urban plaza around origin
  ctx.fillStyle = '#606366'
  const [ox, oy] = toPx(0, 20)
  ctx.fillRect(ox - 135, oy - 115, 270, 200)

  // Subtle city block texture lines
  ctx.strokeStyle = 'rgba(30, 34, 38, 0.45)'
  ctx.lineWidth = 2
  for (let i = -240; i <= 240; i += 40) {
    const [x1, y1] = toPx(i, -260)
    const [x2, y2] = toPx(i, 260)
    ctx.beginPath()
    ctx.moveTo(x1, y1)
    ctx.lineTo(x2, y2)
    ctx.stroke()
  }

  // River ribbon in imagery
  ctx.strokeStyle = '#1d465e'
  ctx.lineWidth = 26
  ctx.beginPath()
  for (let x = -SIZE_X * 0.5; x <= SIZE_X * 0.5; x += 16) {
    const y = -110 + 28 * Math.sin(x / 115)
    const [rx, ry] = toPx(x, y)
    if (x === -SIZE_X * 0.5) ctx.moveTo(rx, ry)
    else ctx.lineTo(rx, ry)
  }
  ctx.stroke()

  // Subtle micro-grain so imagery feels realistic up close
  const imgData = ctx.getImageData(0, 0, 512, 512)
  const d = imgData.data
  let seed = 1337
  for (let i = 0; i < d.length; i += 4) {
    seed = (seed * 1664525 + 1013904223) >>> 0
    const n = ((seed >>> 24) & 31) - 16
    d[i] = Math.max(0, Math.min(255, d[i] + n * 0.45))
    d[i + 1] = Math.max(0, Math.min(255, d[i + 1] + n * 0.45))
    d[i + 2] = Math.max(0, Math.min(255, d[i + 2] + n * 0.45))
  }
  ctx.putImageData(imgData, 0, 0)
  return canvas.toDataURL('image/jpeg', 0.88)
}

function rectCCW(cx: number, cy: number, w: number, h: number, angleRad = 0): [number, number][] {
  const hw = w * 0.5
  const hh = h * 0.5
  const corners: [number, number][] = [
    [-hw, -hh],
    [hw, -hh],
    [hw, hh],
    [-hw, hh],
  ]
  const c = Math.cos(angleRad)
  const s = Math.sin(angleRad)
  return corners.map(([x, y]) => [cx + x * c - y * s, cy + x * s + y * c])
}

function rectCW(cx: number, cy: number, w: number, h: number): [number, number][] {
  const hw = w * 0.5
  const hh = h * 0.5
  return [
    [cx - hw, cy - hh],
    [cx - hw, cy + hh],
    [cx + hw, cy + hh],
    [cx + hw, cy - hh],
  ]
}

function regularPolyCCW(cx: number, cy: number, r: number, sides: number): [number, number][] {
  const pts: [number, number][] = []
  for (let i = 0; i < sides; i++) {
    const a = (i / sides) * Math.PI * 2
    pts.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r])
  }
  return pts
}

function buildFixtureBuildings(): RealWorldBuilding[] {
  const zAt = (x: number, y: number) => fixtureTerrainHeight(x, y)

  const buildings: RealWorldBuilding[] = [
    // 1. Glass skyscraper with building:part setback tower + flat roof with parapet
    {
      id: 'b_tower_01',
      osm: 'way/1001',
      name: 'Shibuya Scramble Tower',
      kind: 'commercial',
      footprint: rectCCW(42, 46, 36, 28, 0.08),
      holes: [],
      base_z: zAt(42, 46),
      min_height: 0,
      height: 22,
      levels: 6,
      roof: { shape: 'flat', height: 1.2, colour: '#475569', material: 'concrete' },
      colour: '#7ea6c8',
      material: 'glass',
      parts: [
        {
          name: 'Upper Spire',
          kind: 'commercial',
          footprint: rectCCW(42, 46, 20, 18, 0.08),
          holes: [],
          base_z: zAt(42, 46),
          min_height: 22,
          height: 74,
          levels: 16,
          roof: { shape: 'flat', height: 1.5, colour: '#334155', material: 'metal' },
          colour: '#93c5fd',
          material: 'glass',
        },
      ],
    },
    // 2. Courtyard apartment block WITH A HOLE + hipped tile roof
    {
      id: 'b_courtyard_02',
      osm: 'way/1002',
      name: 'Sakura Courtyard Residences',
      kind: 'apartments',
      footprint: rectCCW(-48, 42, 46, 38),
      holes: [rectCW(-48, 42, 20, 16)],
      base_z: zAt(-48, 42),
      min_height: 0,
      height: 19,
      levels: 5,
      roof: { shape: 'hipped', height: 3.6, colour: '#8b4534', material: 'tile' },
      colour: '#d6c7b2',
      material: 'plaster',
    },
    // 3. Historic brick hall with gabled roof
    {
      id: 'b_gable_03',
      osm: 'way/1003',
      name: 'Old Brick Station',
      kind: 'public',
      footprint: rectCCW(-14, 92, 42, 18, -0.05),
      holes: [],
      base_z: zAt(-14, 92),
      min_height: 0,
      height: 13.5,
      levels: 3,
      roof: { shape: 'gabled', height: 4.5, colour: '#6b3a2e', material: 'tile' },
      colour: '#a85a48',
      material: 'brick',
    },
    // 4. Civic observatory with DOME roof
    {
      id: 'b_dome_04',
      osm: 'way/1004',
      name: 'Bay Observatory',
      kind: 'civic',
      footprint: regularPolyCCW(98, 22, 16, 16),
      holes: [],
      base_z: zAt(98, 22),
      min_height: 0,
      height: 18,
      levels: 3,
      roof: { shape: 'dome', height: 8.5, colour: '#cbd5e1', material: 'metal' },
      colour: '#e2dcd2',
      material: 'stone',
    },
    // 5. Pyramidal pavilion
    {
      id: 'b_pyramid_05',
      osm: 'way/1005',
      name: 'Harbor Pavilion',
      kind: 'commercial',
      footprint: rectCCW(94, -34, 24, 24, 0.25),
      holes: [],
      base_z: zAt(94, -34),
      min_height: 0,
      height: 14,
      levels: 3,
      roof: { shape: 'pyramidal', height: 6.5, colour: '#2f6f68', material: 'metal' },
      colour: '#c2c8cc',
      material: 'concrete',
    },
    // 6. Modern skillion (shed-roof) gallery
    {
      id: 'b_skillion_06',
      osm: 'way/1006',
      name: 'Design Museum',
      kind: 'commercial',
      footprint: rectCCW(-92, 82, 30, 18, 0.12),
      holes: [],
      base_z: zAt(-92, 82),
      min_height: 0,
      height: 14.5,
      levels: 3,
      roof: { shape: 'skillion', height: 4.2, colour: '#3f4752', material: 'metal' },
      colour: '#d4d8dc',
      material: 'concrete',
    },
    // 7. Mansard-roofed boutique hotel
    {
      id: 'b_mansard_07',
      osm: 'way/1007',
      name: 'Grand Boulevard Hotel',
      kind: 'hotel',
      footprint: rectCCW(44, -28, 32, 22),
      holes: [],
      base_z: zAt(44, -28),
      min_height: 0,
      height: 24,
      levels: 6,
      roof: { shape: 'mansard', height: 4.0, colour: '#374151', material: 'slate' },
      colour: '#dfd5c3',
      material: 'stone',
    },
    // 8. Gambrel warehouse
    {
      id: 'b_gambrel_08',
      osm: 'way/1008',
      name: 'Dockside Hangar',
      kind: 'industrial',
      footprint: rectCCW(-142, -54, 38, 20),
      holes: [],
      base_z: zAt(-142, -54),
      min_height: 0,
      height: 12.5,
      levels: 2,
      roof: { shape: 'gambrel', height: 4.4, colour: '#525b66', material: 'metal' },
      colour: '#9aa3ad',
      material: 'metal',
    },
    // 9. Round-roof sports arena
    {
      id: 'b_round_09',
      osm: 'way/1009',
      name: 'Metro Velodrome',
      kind: 'sports_centre',
      footprint: rectCCW(145, 76, 48, 28, -0.1),
      holes: [],
      base_z: zAt(145, 76),
      min_height: 0,
      height: 17,
      levels: 3,
      roof: { shape: 'round', height: 6.0, colour: '#94a3b8', material: 'metal' },
      colour: '#b8c0c8',
      material: 'concrete',
    },
    // 10-16. Surrounding urban fabric blocks
    {
      id: 'b_midrise_10',
      osm: 'way/1010',
      name: 'Westgate Offices',
      kind: 'commercial',
      footprint: rectCCW(-108, 22, 26, 22),
      holes: [],
      base_z: zAt(-108, 22),
      min_height: 0,
      height: 36,
      levels: 10,
      roof: { shape: 'flat', height: 1.0, colour: '#475569', material: 'concrete' },
      colour: '#8fa9be',
      material: 'glass',
    },
    {
      id: 'b_res_11',
      osm: 'way/1011',
      name: 'Hillside Terrace A',
      kind: 'house',
      footprint: rectCCW(-155, 118, 16, 12, 0.2),
      holes: [],
      base_z: zAt(-155, 118),
      min_height: 0,
      height: 9.2,
      levels: 2,
      roof: { shape: 'gabled', height: 3.0, colour: '#7f3f33', material: 'tile' },
      colour: '#e3d7c6',
      material: 'plaster',
    },
    {
      id: 'b_res_12',
      osm: 'way/1012',
      name: 'Hillside Terrace B',
      kind: 'house',
      footprint: rectCCW(-128, 132, 16, 12, -0.15),
      holes: [],
      base_z: zAt(-128, 132),
      min_height: 0,
      height: 9.5,
      levels: 2,
      roof: { shape: 'hipped', height: 2.8, colour: '#4b5563', material: 'slate' },
      colour: '#d5cbbd',
      material: 'wood',
    },
    {
      id: 'b_tower_13',
      osm: 'way/1013',
      name: 'Eastbay Financial',
      kind: 'commercial',
      footprint: rectCCW(98, 86, 26, 26),
      holes: [],
      base_z: zAt(98, 86),
      min_height: 0,
      height: 54,
      levels: 15,
      roof: { shape: 'flat', height: 1.4, colour: '#334155', material: 'concrete' },
      colour: '#6c95b5',
      material: 'glass',
    },
    {
      id: 'b_south_14',
      osm: 'way/1014',
      name: 'Riverside Lofts',
      kind: 'apartments',
      footprint: rectCCW(-38, -172, 42, 18),
      holes: [],
      base_z: zAt(-38, -172),
      min_height: 0,
      height: 22,
      levels: 6,
      roof: { shape: 'flat', height: 1.0, colour: '#4b5563', material: 'concrete' },
      colour: '#b8725b',
      material: 'brick',
    },
    {
      id: 'b_south_15',
      osm: 'way/1015',
      name: 'South Pier Customs',
      kind: 'commercial',
      footprint: rectCCW(44, -178, 34, 20),
      holes: [],
      base_z: zAt(44, -178),
      min_height: 0,
      height: 16,
      levels: 4,
      roof: { shape: 'hipped', height: 3.2, colour: '#52606d', material: 'slate' },
      colour: '#c8bfb2',
      material: 'stone',
    },
    {
      id: 'b_skybridge_16',
      osm: 'way/1016',
      name: 'Skywalk Connector',
      kind: 'commercial',
      footprint: rectCCW(70, 66, 24, 7, 0.45),
      holes: [],
      base_z: zAt(70, 66),
      min_height: 14,
      height: 20,
      levels: 2,
      roof: { shape: 'flat', height: 0.6, colour: '#64748b', material: 'metal' },
      colour: '#93c5fd',
      material: 'glass',
    },
  ]

  return buildings
}

function sampleRoadPoints(coords: [number, number][], bridgeOffset = 0): [number, number, number][] {
  return coords.map(([x, y]) => [x, y, fixtureTerrainHeight(x, y) + bridgeOffset])
}

function buildFixtureRoads(): RealWorldRoad[] {
  return [
    {
      id: 'r_avenue_ew',
      class: 'primary',
      name: 'Scramble Boulevard',
      width_m: 14,
      lanes: 4,
      oneway: false,
      surface: 'asphalt',
      bridge: false,
      tunnel: false,
      layer: 0,
      speed_kph: 60,
      points: sampleRoadPoints([
        [-280, 0],
        [-160, 0],
        [-70, 0],
        [0, 0],
        [72, 0],
        [160, 0],
        [280, 0],
      ]),
    },
    {
      id: 'r_central_ns_north',
      class: 'primary',
      name: 'Central Avenue',
      width_m: 12,
      lanes: 4,
      oneway: false,
      surface: 'asphalt',
      bridge: false,
      tunnel: false,
      layer: 0,
      speed_kph: 50,
      points: sampleRoadPoints([
        [0, 260],
        [0, 140],
        [0, 68],
        [0, 0],
        [0, -68],
      ]),
    },
    {
      id: 'r_central_bridge',
      class: 'primary',
      name: 'Central River Bridge',
      width_m: 12,
      lanes: 4,
      oneway: false,
      surface: 'asphalt',
      bridge: true,
      tunnel: false,
      layer: 1,
      speed_kph: 50,
      points: [
        [0, -68, fixtureTerrainHeight(0, -68) + 0.3],
        [0, -90, Math.max(fixtureTerrainHeight(0, -90), 2.5) + 3.2],
        [0, -110, Math.max(fixtureTerrainHeight(0, -110), 2.5) + 4.2],
        [0, -130, Math.max(fixtureTerrainHeight(0, -130), 2.5) + 3.2],
        [0, -152, fixtureTerrainHeight(0, -152) + 0.3],
      ],
    },
    {
      id: 'r_central_ns_south',
      class: 'primary',
      name: 'Central Avenue South',
      width_m: 12,
      lanes: 4,
      oneway: false,
      surface: 'asphalt',
      bridge: false,
      tunnel: false,
      layer: 0,
      speed_kph: 50,
      points: sampleRoadPoints([
        [0, -152],
        [0, -210],
        [0, -280],
      ]),
    },
    {
      id: 'r_north_ring',
      class: 'secondary',
      name: 'Observatory Way',
      width_m: 9,
      lanes: 2,
      oneway: false,
      surface: 'asphalt',
      bridge: false,
      tunnel: false,
      layer: 0,
      speed_kph: 40,
      points: sampleRoadPoints([
        [-160, 0],
        [-160, 68],
        [-70, 68],
        [0, 68],
        [72, 68],
        [160, 68],
        [160, 0],
      ]),
    },
    {
      id: 'r_west_st',
      class: 'residential',
      name: 'Sakura Lane',
      width_m: 7,
      lanes: 2,
      oneway: false,
      surface: 'asphalt',
      bridge: false,
      tunnel: false,
      layer: 0,
      speed_kph: 30,
      points: sampleRoadPoints([
        [-70, 140],
        [-70, 68],
        [-70, 0],
        [-70, -68],
        [0, -68],
      ]),
    },
    {
      id: 'r_east_st',
      class: 'tertiary',
      name: 'Harbor Promenade',
      width_m: 8.5,
      lanes: 2,
      oneway: false,
      surface: 'asphalt',
      bridge: false,
      tunnel: false,
      layer: 0,
      speed_kph: 40,
      points: sampleRoadPoints([
        [72, 140],
        [72, 68],
        [72, 0],
        [72, -68],
        [0, -68],
      ]),
    },
    {
      id: 'r_park_path',
      class: 'footway',
      name: 'Greenbelt Trail',
      width_m: 3.2,
      lanes: 1,
      oneway: false,
      surface: 'dirt',
      bridge: false,
      tunnel: false,
      layer: 0,
      points: sampleRoadPoints([
        [-160, 68],
        [-190, 110],
        [-150, 160],
        [-95, 165],
        [-70, 140],
      ]),
    },
    {
      id: 'r_rail',
      class: 'rail',
      name: 'Bay Commuter Line',
      width_m: 4.5,
      lanes: 2,
      oneway: false,
      surface: 'ballast',
      bridge: false,
      tunnel: false,
      layer: 0,
      points: sampleRoadPoints([
        [-290, 140],
        [-120, 140],
        [0, 140],
        [120, 140],
        [290, 140],
      ]),
    },
  ]
}

function buildFixtureWater(): RealWorldWater[] {
  const riverLine: [number, number, number][] = []
  for (let x = -SIZE_X * 0.5; x <= SIZE_X * 0.5; x += 20) {
    const y = -110 + 28 * Math.sin(x / 115)
    riverLine.push([x, y, -1.2])
  }
  return [
    {
      id: 'w_river',
      kind: 'river',
      rings: [],
      holes: [],
      level_z: -1.2,
      line: riverLine,
      width_m: 34,
    },
    {
      id: 'w_pond',
      kind: 'pond',
      rings: [regularPolyCCW(145, -165, 36, 18)],
      holes: [],
      level_z: -1.0,
      line: null,
      width_m: null,
    },
  ]
}

function buildFixtureTrees(): RealWorldTree[] {
  const trees: RealWorldTree[] = []
  let s = 42
  const rand = () => {
    s = (s * 1664525 + 1013904223) >>> 0
    return (s & 0xffff) / 0xffff
  }

  // Northwest conifer hillside
  for (let i = 0; i < 65; i++) {
    const a = rand() * Math.PI * 2
    const r = 20 + rand() * 88
    const x = -165 + Math.cos(a) * r
    const y = 170 + Math.sin(a) * r * 0.72
    if (Math.abs(y - 140) < 10) continue
    trees.push({
      x,
      y,
      z: fixtureTerrainHeight(x, y),
      height: 8 + rand() * 8,
      crown_r: 2.2 + rand() * 1.6,
      species: 'conifer',
      source: 'scatter',
    })
  }

  // Urban deciduous park + boulevard rows
  for (let i = 0; i < 38; i++) {
    const x = -140 + rand() * 58
    const y = -52 + rand() * 42
    trees.push({
      x,
      y,
      z: fixtureTerrainHeight(x, y),
      height: 7 + rand() * 5,
      crown_r: 2.5 + rand() * 1.5,
      species: 'deciduous',
      source: 'osm_node',
    })
  }

  // Waterfront palm trees
  for (let x = -220; x <= 220; x += 32) {
    if (Math.abs(x) < 18) continue
    const y = -82 + 28 * Math.sin(x / 115)
    trees.push({
      x,
      y,
      z: fixtureTerrainHeight(x, y),
      height: 9 + rand() * 3,
      crown_r: 2.6,
      species: 'palm',
      source: 'osm_row',
    })
  }

  return trees
}

function buildFixtureFurniture(): RealWorldFurniture[] {
  const items: RealWorldFurniture[] = []
  // Street lamps along Scramble Boulevard and Central Avenue
  for (let x = -220; x <= 220; x += 36) {
    if (Math.abs(x) < 14) continue
    items.push({ kind: 'street_lamp', x, y: 9.5, z: fixtureTerrainHeight(x, 9.5), height: 7.5 })
    items.push({ kind: 'street_lamp', x, y: -9.5, z: fixtureTerrainHeight(x, -9.5), height: 7.5 })
  }
  // Traffic signals at main intersection
  items.push(
    { kind: 'traffic_signal', x: 9, y: 9, z: fixtureTerrainHeight(9, 9), height: 5.8 },
    { kind: 'traffic_signal', x: -9, y: -9, z: fixtureTerrainHeight(-9, -9), height: 5.8 },
  )
  // Power poles along railway
  for (let x = -240; x <= 240; x += 60) {
    items.push({ kind: 'power_pole', x, y: 146, z: fixtureTerrainHeight(x, 146), height: 14 })
  }
  // Two coastal wind turbines on northeast ridge
  items.push(
    { kind: 'wind_turbine', x: 185, y: 165, z: fixtureTerrainHeight(185, 165), height: 48 },
    { kind: 'wind_turbine', x: 235, y: 145, z: fixtureTerrainHeight(235, 145), height: 52 },
  )
  return items
}

let cachedScene: RealWorldScene | null = null

export function getFixtureRealWorldScene(): RealWorldScene {
  if (cachedScene) return cachedScene
  const buildings = buildFixtureBuildings()
  const roads = buildFixtureRoads()
  const water = buildFixtureWater()
  const trees = buildFixtureTrees()
  const furniture = buildFixtureFurniture()
  const landcover: RealWorldLandcover[] = [
    {
      id: 'lc_park',
      kind: 'park',
      rings: [rectCCW(-110, -28, 72, 54)],
      holes: [],
    },
    {
      id: 'lc_forest',
      kind: 'forest',
      rings: [regularPolyCCW(-165, 170, 95, 12)],
      holes: [],
    },
  ]

  let minZ = Infinity
  let maxZ = -Infinity
  const t = generateFixtureTerrainF32()
  for (let i = 0; i < t.length; i++) {
    if (t[i] < minZ) minZ = t[i]
    if (t[i] > maxZ) maxZ = t[i]
  }

  cachedScene = {
    version: 1,
    id: FIXTURE_SCENE_ID,
    name: 'Shibuya Bay Demo (Fixture)',
    created_at: '2026-12-21T12:00:00Z',
    bbox: {
      south: 35.6566,
      west: 139.6968,
      north: 35.6624,
      east: 139.7040,
    },
    origin: {
      lat: 35.6595,
      lon: 139.7004,
      alt_m: 18.0,
    },
    size_m: [SIZE_X, SIZE_Y],
    terrain: {
      cols: COLS,
      rows: ROWS,
      cell_m: [SIZE_X / (COLS - 1), SIZE_Y / (ROWS - 1)],
      min_z: minZ,
      max_z: maxZ,
      heights_url: '__fixture__/terrain.f32',
      source: 'dev fixture procedural heightfield',
    },
    imagery: {
      url: '__fixture__/imagery.jpg',
      width: 512,
      height: 512,
      zoom: 18,
      source: 'dev fixture procedural satellite',
    },
    buildings,
    roads,
    water,
    landcover,
    trees,
    furniture,
    attribution: [
      '© OpenStreetMap contributors (ODbL)',
      'Imagery © Esri',
      'Terrain: AWS Terrain Tiles (Mapzen/USGS/NASA/etc.)',
      'Dev Fixture Mode (?rwfixture=1)',
    ],
    stats: {
      buildings: buildings.length,
      roads_km: 2.45,
      trees: trees.length,
      build_seconds: 0.4,
    },
    source_status: {
      terrain: 'fixture',
      imagery: 'fixture',
      vector: 'fixture',
    },
  }
  return cachedScene
}

export function getFixtureSceneSummary(): RealWorldSceneSummary {
  const s = getFixtureRealWorldScene()
  return {
    id: s.id,
    name: s.name,
    bbox: s.bbox,
    created_at: s.created_at,
    stats: s.stats,
  }
}
