/**
 * WGS84 Geodetic <-> ECEF <-> Local Tangent-Plane ENU coordinate transforms.
 * Accuracy: < 0.005 m within 5 km of origin (closed-form WGS84 ellipsoid).
 *
 * Conventions (matching docs/REALWORLD_CONTRACT.md):
 * - ENU: +x = East (m), +y = North (m), +z = Up (m, relative to origin.alt_m)
 * - Three.js Y-up: [x, z_up, -y]
 */

import type { RealWorldBBox, RealWorldOrigin } from '@/types/realworld'

const WGS84_A = 6378137.0 // semi-major axis (m)
const WGS84_F = 1 / 298.257223563
const WGS84_E2 = WGS84_F * (2 - WGS84_F) // first eccentricity squared
const DEG2RAD = Math.PI / 180
const RAD2DEG = 180 / Math.PI

export function geodeticToEcef(latDeg: number, lonDeg: number, altM = 0): [number, number, number] {
  const lat = latDeg * DEG2RAD
  const lon = lonDeg * DEG2RAD
  const sinLat = Math.sin(lat)
  const cosLat = Math.cos(lat)
  const sinLon = Math.sin(lon)
  const cosLon = Math.cos(lon)
  const N = WGS84_A / Math.sqrt(1 - WGS84_E2 * sinLat * sinLat)
  const x = (N + altM) * cosLat * cosLon
  const y = (N + altM) * cosLat * sinLon
  const z = (N * (1 - WGS84_E2) + altM) * sinLat
  return [x, y, z]
}

export function ecefToGeodetic(x: number, y: number, z: number): [number, number, number] {
  // Bowring / iterative closed-form conversion
  const b = WGS84_A * (1 - WGS84_F)
  const ep2 = (WGS84_A * WGS84_A - b * b) / (b * b)
  const p = Math.hypot(x, y)
  const lon = Math.atan2(y, x)
  if (p < 1e-10) {
    const lat = z >= 0 ? Math.PI / 2 : -Math.PI / 2
    return [lat * RAD2DEG, 0, Math.abs(z) - b]
  }
  const th = Math.atan2(WGS84_A * z, b * p)
  const sinTh = Math.sin(th)
  const cosTh = Math.cos(th)
  let lat = Math.atan2(
    z + ep2 * b * sinTh * sinTh * sinTh,
    p - WGS84_E2 * WGS84_A * cosTh * cosTh * cosTh,
  )
  // 2 refinement iterations for sub-millimetre precision
  for (let i = 0; i < 2; i++) {
    const sinLat = Math.sin(lat)
    const N = WGS84_A / Math.sqrt(1 - WGS84_E2 * sinLat * sinLat)
    lat = Math.atan2(z + WGS84_E2 * N * sinLat, p)
  }
  const sinLat = Math.sin(lat)
  const cosLat = Math.cos(lat)
  const N = WGS84_A / Math.sqrt(1 - WGS84_E2 * sinLat * sinLat)
  const alt = Math.abs(cosLat) > 1e-6 ? p / cosLat - N : Math.abs(z) / Math.abs(sinLat) - N * (1 - WGS84_E2)
  return [lat * RAD2DEG, lon * RAD2DEG, alt]
}

export function geodeticToEnu(
  latDeg: number,
  lonDeg: number,
  altM: number,
  origin: RealWorldOrigin,
): [number, number, number] {
  const [x, y, z] = geodeticToEcef(latDeg, lonDeg, altM)
  const [x0, y0, z0] = geodeticToEcef(origin.lat, origin.lon, origin.alt_m)
  const dx = x - x0
  const dy = y - y0
  const dz = z - z0

  const lat0 = origin.lat * DEG2RAD
  const lon0 = origin.lon * DEG2RAD
  const sinLat = Math.sin(lat0)
  const cosLat = Math.cos(lat0)
  const sinLon = Math.sin(lon0)
  const cosLon = Math.cos(lon0)

  const e = -sinLon * dx + cosLon * dy
  const n = -sinLat * cosLon * dx - sinLat * sinLon * dy + cosLat * dz
  const u = cosLat * cosLon * dx + cosLat * sinLon * dy + sinLat * dz
  return [e, n, u]
}

export function enuToGeodetic(
  eastM: number,
  northM: number,
  upM: number,
  origin: RealWorldOrigin,
): [number, number, number] {
  const [x0, y0, z0] = geodeticToEcef(origin.lat, origin.lon, origin.alt_m)
  const lat0 = origin.lat * DEG2RAD
  const lon0 = origin.lon * DEG2RAD
  const sinLat = Math.sin(lat0)
  const cosLat = Math.cos(lat0)
  const sinLon = Math.sin(lon0)
  const cosLon = Math.cos(lon0)

  const dx = -sinLon * eastM - sinLat * cosLon * northM + cosLat * cosLon * upM
  const dy = cosLon * eastM - sinLat * sinLon * northM + cosLat * sinLon * upM
  const dz = cosLat * northM + sinLat * upM

  return ecefToGeodetic(x0 + dx, y0 + dy, z0 + dz)
}

export function enuPointToThree(x: number, y: number, z: number): [number, number, number] {
  return [x, z, -y]
}

export function threePointToEnu(tx: number, ty: number, tz: number): [number, number, number] {
  return [tx, -tz, ty]
}

/**
 * Compute physical width (East-West m), height (North-South m), and area (km^2) of a lat/lon bbox.
 */
export function bboxDimensionsM(bbox: RealWorldBBox): {
  widthM: number
  heightM: number
  areaKm2: number
  centerLat: number
  centerLon: number
} {
  const centerLat = (bbox.south + bbox.north) * 0.5
  const centerLon = (bbox.west + bbox.east) * 0.5
  const origin: RealWorldOrigin = { lat: centerLat, lon: centerLon, alt_m: 0 }
  const [wE] = geodeticToEnu(centerLat, bbox.west, 0, origin)
  const [eE] = geodeticToEnu(centerLat, bbox.east, 0, origin)
  const [, sN] = geodeticToEnu(bbox.south, centerLon, 0, origin)
  const [, nN] = geodeticToEnu(bbox.north, centerLon, 0, origin)
  const widthM = Math.abs(eE - wE)
  const heightM = Math.abs(nN - sN)
  return {
    widthM,
    heightM,
    areaKm2: (widthM * heightM) / 1_000_000,
    centerLat,
    centerLon,
  }
}

export const MAX_MAP_LATITUDE = 85.0511287798066

/**
 * Build a lat/lon bounding box centered at (lat, lon) with widthM (E-W) and heightM (N-S).
 */
export function bboxFromCenterAndMeters(
  centerLat: number,
  centerLon: number,
  widthM: number,
  heightM = widthM,
): RealWorldBBox {
  const safeLat = Math.max(-MAX_MAP_LATITUDE, Math.min(MAX_MAP_LATITUDE, centerLat))
  const origin: RealWorldOrigin = { lat: safeLat, lon: centerLon, alt_m: 0 }
  const halfW = widthM * 0.5
  const halfH = heightM * 0.5
  const [south] = enuToGeodetic(0, -halfH, 0, origin)
  const [north] = enuToGeodetic(0, halfH, 0, origin)
  const [, west] = enuToGeodetic(-halfW, 0, 0, origin)
  const [, east] = enuToGeodetic(halfW, 0, 0, origin)
  return {
    south: Math.max(-MAX_MAP_LATITUDE, south),
    north: Math.min(MAX_MAP_LATITUDE, north),
    west: west > centerLon ? -180 : west,
    east: east < centerLon ? 180 : east,
  }
}

/**
 * Parse raw coordinate input like "37.7749, -122.4194", "37.7749 -122.4194",
 * DMS ("35°39'34.2\"N 139°42'01.8\"E"), or Google Maps / OSM URLs.
 */
export function parseRawCoordinates(input: string): { lat: number; lon: number } | null {
  const s = input.trim()
  if (!s) return null

  // Google Maps / OSM URL patterns: @lat,lon or #map=z/lat/lon
  const atMatch = s.match(/@(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)/)
  if (atMatch) {
    const lat = Number(atMatch[1])
    const lon = Number(atMatch[2])
    if (Math.abs(lat) <= 90 && Math.abs(lon) <= 180) return { lat, lon }
  }
  const osmMatch = s.match(/#map=\d+\/(-?\d+(?:\.\d+)?)\/(-?\d+(?:\.\d+)?)/)
  if (osmMatch) {
    const lat = Number(osmMatch[1])
    const lon = Number(osmMatch[2])
    if (Math.abs(lat) <= 90 && Math.abs(lon) <= 180) return { lat, lon }
  }

  // DMS format: e.g. 35°39'34.2"N 139°42'01.8"E or 35° 39' 34" N, 139° 42' 2" E
  const dmsRegex =
    /^(\d{1,2})\s*[°d]\s*(\d{1,2})\s*['′m]\s*(\d{1,2}(?:\.\d+)?)\s*(?:["″s])?\s*([NSns])\s*[,\s]+\s*(\d{1,3})\s*[°d]\s*(\d{1,2})\s*['′m]\s*(\d{1,2}(?:\.\d+)?)\s*(?:["″s])?\s*([EWew])$/
  const dmsMatch = s.match(dmsRegex)
  if (dmsMatch) {
    const latDeg = Number(dmsMatch[1]) + Number(dmsMatch[2]) / 60 + Number(dmsMatch[3]) / 3600
    const lonDeg = Number(dmsMatch[5]) + Number(dmsMatch[6]) / 60 + Number(dmsMatch[7]) / 3600
    const lat = dmsMatch[4].toUpperCase() === 'S' ? -latDeg : latDeg
    const lon = dmsMatch[8].toUpperCase() === 'W' ? -lonDeg : lonDeg
    if (Math.abs(lat) <= 90 && Math.abs(lon) <= 180) return { lat, lon }
  }

  // Plain decimal pair: "35.6595, 139.7004" or "35.6595 139.7004"
  const decMatch = s.match(/^(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)$/)
  if (decMatch) {
    const lat = Number(decMatch[1])
    const lon = Number(decMatch[2])
    if (Math.abs(lat) <= 90 && Math.abs(lon) <= 180) return { lat, lon }
  }

  return null
}
