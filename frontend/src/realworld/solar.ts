/**
 * NOAA Solar Position Algorithm (compact astronomical implementation).
 * Given UTC Date and geodetic (latDeg, lonDeg), returns solar elevation (deg),
 * azimuth (deg clockwise from North), and unit direction vector in Three.js Y-up space
 * (+X East, +Y Up, -Z North).
 */

const DEG2RAD = Math.PI / 180
const RAD2DEG = 180 / Math.PI

export interface SolarPosition {
  elevationDeg: number
  azimuthDeg: number // clockwise from North (0 = N, 90 = E, 180 = S, 270 = W)
  /** Unit vector pointing FROM origin TOWARD the sun in Three.js Y-up (+X East, +Y Up, -Z North) */
  sunDirThree: [number, number, number]
  /** 0 = full daylight, 1 = deep night */
  nightFactor: number
  /** 0 = noon/night, 1 = peak golden hour */
  twilightFactor: number
}

function julianDayFromDate(date: Date): number {
  return date.getTime() / 86400000 + 2440587.5
}

export function computeSolarPosition(latDeg: number, lonDeg: number, utcDate: Date): SolarPosition {
  const jd = julianDayFromDate(utcDate)
  const T = (jd - 2451545.0) / 36525.0 // Julian century

  // Geometric Mean Longitude of the Sun (deg)
  const L0 = (280.46646 + T * (36000.76983 + T * 0.0003032)) % 360
  // Geometric Mean Anomaly of the Sun (deg)
  const M = 357.52911 + T * (35999.05029 - 0.0001537 * T)
  const Mrad = M * DEG2RAD
  // Eccentricity of Earth's orbit
  const e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T)

  // Sun's Equation of Center
  const C =
    Math.sin(Mrad) * (1.914602 - T * (0.004817 + 0.000014 * T)) +
    Math.sin(2 * Mrad) * (0.019993 - 0.000101 * T) +
    Math.sin(3 * Mrad) * 0.000289

  const trueLong = L0 + C
  const omega = 125.04 - 1934.136 * T
  const lambda = trueLong - 0.00569 - 0.00478 * Math.sin(omega * DEG2RAD)

  // Mean & Corrected Obliquity of the Ecliptic (deg)
  const eps0 = 23 + (26 + (21.448 - T * (46.815 + T * (0.00059 - T * 0.001813))) / 60) / 60
  const eps = eps0 + 0.00256 * Math.cos(omega * DEG2RAD)

  // Solar Declination (rad)
  const sinDecl = Math.sin(eps * DEG2RAD) * Math.sin(lambda * DEG2RAD)
  const decl = Math.asin(Math.max(-1, Math.min(1, sinDecl)))

  // Equation of Time (minutes)
  const y = Math.tan((eps * DEG2RAD) / 2) ** 2
  const L0rad = L0 * DEG2RAD
  const eqTimeMin =
    4 *
    RAD2DEG *
    (y * Math.sin(2 * L0rad) -
      2 * e * Math.sin(Mrad) +
      4 * e * y * Math.sin(Mrad) * Math.cos(2 * L0rad) -
      0.5 * y * y * Math.sin(4 * L0rad) -
      1.25 * e * e * Math.sin(2 * Mrad))

  // True Solar Time (minutes)
  const utcMinutes =
    utcDate.getUTCHours() * 60 +
    utcDate.getUTCMinutes() +
    utcDate.getUTCSeconds() / 60 +
    utcDate.getUTCMilliseconds() / 60000
  const tst = ((utcMinutes + eqTimeMin + 4 * lonDeg) % 1440 + 1440) % 1440

  // Hour Angle (deg)
  const haDeg = tst / 4 < 0 ? tst / 4 + 180 : tst / 4 - 180
  const haRad = haDeg * DEG2RAD
  const latRad = latDeg * DEG2RAD

  // Solar Zenith & Elevation
  const cosZenith = Math.max(
    -1,
    Math.min(1, Math.sin(latRad) * Math.sin(decl) + Math.cos(latRad) * Math.cos(decl) * Math.cos(haRad)),
  )
  const zenithRad = Math.acos(cosZenith)
  const rawElevDeg = 90 - zenithRad * RAD2DEG

  // Approximate atmospheric refraction (deg)
  let refraction = 0
  if (rawElevDeg > 85) {
    refraction = 0
  } else if (rawElevDeg > 5) {
    const te = Math.tan(rawElevDeg * DEG2RAD)
    refraction = (58.1 / te - 0.07 / (te * te * te) + 0.000086 / (te ** 5)) / 3600
  } else if (rawElevDeg > -0.575) {
    refraction =
      (1735 + rawElevDeg * (-518.2 + rawElevDeg * (103.4 + rawElevDeg * (-12.79 + rawElevDeg * 0.711)))) /
      3600
  } else {
    refraction = -20.774 / Math.tan(rawElevDeg * DEG2RAD) / 3600
  }
  const elevationDeg = rawElevDeg + refraction

  // Solar Azimuth (deg clockwise from North)
  const denom = Math.cos(latRad) * Math.sin(zenithRad)
  let azimuthDeg = 180
  if (Math.abs(denom) > 1e-6) {
    const cosAz = Math.max(-1, Math.min(1, (Math.sin(latRad) * cosZenith - Math.sin(decl)) / denom))
    const az = Math.acos(cosAz) * RAD2DEG
    azimuthDeg = haDeg > 0 ? (az + 180) % 360 : (540 - az) % 360
  }

  // Convert (elevation, azimuth) -> ENU -> Three.js Y-up
  // ENU: E = cos(el)*sin(az), N = cos(el)*cos(az), U = sin(el)
  // Three.js: [E, U, -N]
  const elRad = elevationDeg * DEG2RAD
  const azRad = azimuthDeg * DEG2RAD
  const east = Math.cos(elRad) * Math.sin(azRad)
  const north = Math.cos(elRad) * Math.cos(azRad)
  const up = Math.sin(elRad)
  const sunDirThree: [number, number, number] = [east, up, -north]

  // Lighting mood factors
  const nightFactor = Math.max(0, Math.min(1, (-elevationDeg + 4) / 14))
  const twilightFactor = Math.max(0, Math.min(1, 1 - Math.abs(elevationDeg - 4) / 14))

  return {
    elevationDeg,
    azimuthDeg,
    sunDirThree,
    nightFactor,
    twilightFactor,
  }
}

/**
 * Helper: build a UTC Date from local solar hour (0..24) at a given longitude and day-of-year (default summer solstice-ish Jun 21).
 */
export function dateFromLocalHour(localHour: number, lonDeg: number, year = 2026, month = 6, day = 21): Date {
  const tzOffsetHours = Math.round(lonDeg / 15)
  const utcHours = localHour - tzOffsetHours
  const wholeHours = Math.floor(utcHours)
  const mins = Math.round((utcHours - wholeHours) * 60)
  return new Date(Date.UTC(year, month - 1, day, wholeHours, mins, 0))
}
