import { estimateModelRequirements, formatParamSize } from './ModelSelector'
import type {
  ComputeBudgetSummary,
  ComputeExecutionTarget,
  EarthSeason,
  EarthThermalConditions,
  HardwareRealismIssue,
  HardwareRealismValidation,
  ModelCatalogEntry,
  RLConfig,
  RobotSpec,
} from '@/types/dronelab'

/**
 * Deterministic ISA + latitude + solar-zenith offline Earth thermal resolver.
 * Used as instant fallback when `/api/world/earth-thermal` is unreachable.
 */
export function computeOfflineEarthThermal(params: {
  lat: number
  lon: number
  elevation_m?: number
  time_of_day_hours?: number
  season?: EarthSeason
  location_name?: string
}): EarthThermalConditions {
  const lat = Math.max(-90, Math.min(90, params.lat))
  const lon = Math.max(-180, Math.min(180, params.lon))
  const elevation_m = params.elevation_m ?? 50
  const time_of_day_hours = params.time_of_day_hours ?? 14.0
  const season: EarthSeason = params.season ?? 'summer'
  const absLat = Math.abs(lat)

  // Seasonal declination offset (hemisphere-aware)
  const hemi = lat >= 0 ? 1 : -1
  const seasonShift =
    season === 'summer' ? 8 * hemi : season === 'winter' ? -9 * hemi : 0

  // Base sea-level mean temp by latitude
  const seaLevelMeanC = 28 - 0.56 * absLat + seasonShift * (absLat / 45)
  // Diurnal swing peaks ~15:00 local solar time
  const diurnalPhase = Math.cos(((time_of_day_hours - 15) / 24) * Math.PI * 2)
  const diurnalAmp = absLat < 15 ? 4.5 : absLat < 35 ? 8.0 : 5.5
  // ISA troposphere lapse rate: -6.5 C per 1000m
  const lapseC = -(elevation_m / 1000) * 6.5
  const ambient_temp_c = Number((seaLevelMeanC + diurnalAmp * diurnalPhase + lapseC).toFixed(1))

  // Barometric pressure (ISA formula)
  const tempK = Math.max(200, ambient_temp_c + 273.15)
  const pressure_hpa = Number(
    (1013.25 * Math.pow(Math.max(0.1, 1 - (0.0065 * elevation_m) / 288.15), 5.255)).toFixed(1),
  )

  // Humidity & biome approximation
  let humidity_pct = 55
  let biome = 'temperate'
  let albedo = 0.22
  if (absLat >= 66) {
    biome = 'polar'
    humidity_pct = 62
    albedo = 0.72
  } else if (elevation_m >= 2200) {
    biome = 'alpine'
    humidity_pct = 42
    albedo = 0.45
  } else if (absLat >= 16 && absLat <= 32 && lon > -20 && lon < 65) {
    biome = 'desert'
    humidity_pct = 18
    albedo = 0.36
  } else if (absLat < 14) {
    biome = 'tropical'
    humidity_pct = 82
    albedo = 0.16
  }

  // Solar irradiance from solar hour & latitude
  const solarElev = Math.max(
    0,
    Math.sin(((time_of_day_hours - 6) / 12) * Math.PI) * Math.cos((absLat * Math.PI) / 210),
  )
  const clearSkyPeak = 1020 + Math.min(200, elevation_m * 0.04)
  const solar_irradiance_wm2 = Math.round(solarElev * clearSkyPeak)

  // Moist air density (kg/m^3)
  const air_density_kgm3 = Number(((pressure_hpa * 100) / (287.058 * tempK)).toFixed(3))

  const wind_speed_mps = Number(
    (biome === 'alpine' ? 7.5 : biome === 'polar' ? 6.8 : biome === 'desert' ? 5.2 : 3.4).toFixed(1),
  )

  return {
    lat: Number(lat.toFixed(4)),
    lon: Number(lon.toFixed(4)),
    elevation_m: Math.round(elevation_m),
    location_name: params.location_name || `${lat.toFixed(2)}°, ${lon.toFixed(2)}°`,
    biome,
    source: 'physics-isa',
    ambient_temp_c,
    humidity_pct,
    pressure_hpa,
    air_density_kgm3,
    solar_irradiance_wm2,
    albedo,
    wind_speed_mps,
    wind_direction_deg: 240,
    cloud_cover_pct: biome === 'tropical' ? 45 : biome === 'desert' ? 8 : 25,
    time_of_day_hours,
    season,
  }
}

/**
 * Req #8 — Client-side Hardware / Model Realism Validator & Per-Task Onboard Compute Budget.
 * Mirrors backend physics/hardware rules for instant inline feedback before network roundtrip.
 */
export function evaluateHardwareRealismClient(params: {
  robot: RobotSpec
  rlConfig: RLConfig
  models: ModelCatalogEntry[]
  selectedModelId: string
  executionTarget: ComputeExecutionTarget
  thermalThrottleFactor?: number
}): HardwareRealismValidation {
  const { robot, rlConfig, models, selectedModelId, executionTarget } = params
  const edge = robot.edge_target
  const thermalThrottle = Math.max(0.25, Math.min(1, params.thermalThrottleFactor ?? 1.0))

  const model =
    models.find((m) => m.model_id === selectedModelId) ??
    models.find((m) => m.architecture === rlConfig.policy_type) ??
    models[models.length - 1]

  const reqs = model
    ? estimateModelRequirements(model, edge.precision)
    : { vramMb: 4, minTops: 0.05, estLatencyMs: 1.0 }

  const effectiveTops = Number((edge.tops * thermalThrottle).toFixed(2))
  const controlPeriodMs = Number((1000 / Math.max(1, edge.target_hz)).toFixed(1))

  // Compute realistic per-step inference latency on the drone's onboard chip
  const baseLatencyMs =
    model && model.param_count >= 300_000_000
      ? (reqs.minTops / Math.max(0.05, effectiveTops)) * 38
      : (reqs.minTops / Math.max(0.05, effectiveTops)) * 2.2 + 0.35
  const inferenceLatencyMs = Number(Math.max(0.25, baseLatencyMs).toFixed(2))
  const maxControlHz = Math.max(1, Math.min(400, Math.floor(1000 / Math.max(0.5, inferenceLatencyMs))))

  const tdpW = edge.tdp_w ?? robot.thermal?.compute_tdp_w ?? robot.battery.compute_power_w ?? 12
  const maxBatteryPowerW =
    (robot.battery.capacity_mah / 1000) * robot.battery.c_rating * robot.battery.nominal_voltage_v

  const issues: HardwareRealismIssue[] = []

  // 1. VRAM capacity check
  if (reqs.vramMb > edge.vram_mb * 0.92) {
    issues.push({
      code: 'vram_exceeded',
      severity: 'error',
      metric: 'Onboard VRAM',
      message: `${model?.display_name ?? selectedModelId} exceeds onboard memory`,
      required: reqs.vramMb >= 1024 ? `${(reqs.vramMb / 1024).toFixed(1)} GB` : `${reqs.vramMb} MB`,
      available: edge.vram_mb >= 1024 ? `${(edge.vram_mb / 1024).toFixed(1)} GB` : `${edge.vram_mb} MB`,
    })
  }

  // 2. TOPS compute budget check
  if (reqs.minTops > edge.tops * 1.05) {
    issues.push({
      code: 'tops_insufficient',
      severity: 'error',
      metric: 'Onboard TOPS',
      message: `${edge.device_name} lacks TOPS for ${formatParamSize(model?.param_count ?? 0, model?.size_label)} policy`,
      required: `${reqs.minTops} TOPS`,
      available: `${edge.tops} TOPS`,
    })
  }

  // 3. Control loop real-time latency deadline check
  if (inferenceLatencyMs > controlPeriodMs * 1.5) {
    issues.push({
      code: 'latency_exceeds_loop',
      severity: 'error',
      metric: 'Control Latency',
      message: `Inference (${inferenceLatencyMs} ms) misses ${edge.target_hz} Hz control deadline (${controlPeriodMs} ms)`,
      required: `≤ ${controlPeriodMs} ms`,
      available: `${inferenceLatencyMs} ms`,
    })
  } else if (inferenceLatencyMs > controlPeriodMs * 0.85) {
    issues.push({
      code: 'latency_tight',
      severity: 'warning',
      metric: 'Control Headroom',
      message: `Inference (${inferenceLatencyMs} ms) leaves tight margin for ${edge.target_hz} Hz loop; thermal throttling may drop Hz`,
      required: `≤ ${controlPeriodMs} ms`,
      available: `${inferenceLatencyMs} ms`,
    })
  }

  // 4. Power/TDP realism check (onboard compute cannot drain >45% of pack continuous power)
  if (tdpW > maxBatteryPowerW * 0.45) {
    issues.push({
      code: 'tdp_exceeds_power_budget',
      severity: 'error',
      metric: 'Power Budget',
      message: `Compute TDP (${tdpW} W) exceeds realistic share of battery power (${Math.round(maxBatteryPowerW)} W max)`,
      required: `${tdpW} W`,
      available: `${Math.round(maxBatteryPowerW * 0.45)} W cap`,
    })
  }

  const hasError = issues.some((i) => i.severity === 'error')
  const hasWarn = issues.some((i) => i.severity === 'warning')

  const recommended_model_ids = [...models]
    .sort((a, b) => (b.param_count ?? 0) - (a.param_count ?? 0))
    .filter((m) => {
      const r = estimateModelRequirements(m, edge.precision)
      const lat =
        m.param_count >= 300_000_000
          ? (r.minTops / Math.max(0.05, effectiveTops)) * 38
          : (r.minTops / Math.max(0.05, effectiveTops)) * 2.2 + 0.35
      return r.vramMb <= edge.vram_mb * 0.85 && r.minTops <= edge.tops && lat <= controlPeriodMs
    })
    .slice(0, 3)
    .map((m) => m.model_id)

  const budget: ComputeBudgetSummary = {
    device_name: edge.device_name,
    max_tops: edge.tops,
    effective_tops: effectiveTops,
    vram_mb: edge.vram_mb,
    required_vram_mb: reqs.vramMb,
    required_tops: reqs.minTops,
    tdp_w: tdpW,
    inference_latency_ms: inferenceLatencyMs,
    control_period_ms: controlPeriodMs,
    max_control_hz: maxControlHz,
    target_hz: edge.target_hz,
    thermal_throttle_factor: thermalThrottle,
    num_parallel_envs: rlConfig.num_envs ?? 4,
    per_task_capped: rlConfig.enforce_onboard_budget ?? true,
    execution_target: executionTarget,
  }

  const firstError = issues.find((i) => i.severity === 'error')
  const firstWarn = issues.find((i) => i.severity === 'warning')

  return {
    valid: !hasError,
    rejected: hasError,
    status: hasError ? 'rejected' : hasWarn ? 'warning' : 'compatible',
    reason: hasError
      ? firstError?.message || 'Selected model exceeds drone onboard hardware capabilities.'
      : hasWarn
        ? firstWarn?.message || 'Tight onboard compute margin.'
        : `Fits ${edge.device_name} (${edge.tops} TOPS · ${edge.vram_mb >= 1024 ? `${(edge.vram_mb / 1024).toFixed(0)} GB` : `${edge.vram_mb} MB`}) at ~${inferenceLatencyMs} ms/step.`,
    bottleneck: firstError?.metric ?? firstWarn?.metric ?? null,
    issues,
    recommended_model_ids,
    budget,
  }
}
