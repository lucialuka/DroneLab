import type {
  ComputeBudgetSummary,
  ComputeExecutionTarget,
  EarthSeason,
  EarthThermalConditions,
  EdgeHardwareTarget,
  HardwareRealismIssue,
  HardwareRealismValidation,
  ModelCatalogEntry,
  RLConfig,
  RobotSpec,
} from '@/types/dronelab'

export type FitLevel = 'fit' | 'barely_fit' | 'not_fit'

export type FitRatios = {
  vram_ratio: number
  tops_ratio: number
  latency_ratio: number
  tdp_ratio: number
  [key: string]: number
}

export type HardwareRealismValidationWithFit = HardwareRealismValidation & {
  fit_level?: FitLevel
  fit_label?: string
  fit_ratios?: FitRatios
  warnings?: string[]
}

export interface ModelFitEvaluation {
  level: FitLevel
  label: 'Fit' | 'Barely Fit' | 'Not Fit'
  reason: string
  vramRatio: number
  topsRatio: number
  latencyRatio: number
  tdpRatio: number
  warnings: string[]
  inferenceLatencyMs: number
  controlPeriodMs: number
  maxControlHz: number
  vramMb: number
  minTops: number
  tdpW: number
  powerBudgetW: number
  isLLM: boolean
}

const MAX_MODEL_PARAMS = 2_000_000_000
const NON_AERIAL_CATEGORIES = new Set(['ugv_rover', 'quadruped', 'humanoid', 'auv_underwater', 'usv_surface'])
const FIT_LABELS: Record<FitLevel, 'Fit' | 'Barely Fit' | 'Not Fit'> = {
  fit: 'Fit',
  barely_fit: 'Barely Fit',
  not_fit: 'Not Fit',
}
const PREC_LLM_MEM_MULT: Record<EdgeHardwareTarget['precision'], number> = {
  int8: 0.58,
  fp16: 1.0,
  fp32: 1.95,
}
const PREC_MIN_TOPS_MULT: Record<EdgeHardwareTarget['precision'], number> = {
  int8: 0.75,
  fp16: 1.0,
  fp32: 1.6,
}
const PREC_BYTES: Record<EdgeHardwareTarget['precision'], number> = {
  fp32: 4.0,
  fp16: 2.0,
  int8: 1.0,
}
const PREC_TOPS_MULT: Record<EdgeHardwareTarget['precision'], number> = {
  int8: 1.0,
  fp16: 0.55,
  fp32: 0.25,
}

// Mirrors `backend/rl/compute_budget.py` `_CHIP_PROFILES`: (min_tdp_w, mem_bw_gbps, util)
const CHIP_PROFILES: [string, number, number, number][] = [
  ['stm32f4', 0.3, 1.0, 0.35],
  ['stm32f7', 0.4, 1.5, 0.35],
  ['stm32h7', 0.5, 2.0, 0.35],
  ['gap8', 0.3, 1.0, 0.35],
  ['pixhawk', 0.5, 2.0, 0.35],
  ['jetson nano', 5.0, 25.6, 0.3],
  ['raspberry pi zero', 1.5, 6.0, 0.25],
  ['raspberry pi 5', 5.0, 17.0, 0.25],
  ['jetson tx2', 7.5, 59.7, 0.32],
  ['coral', 2.0, 8.0, 0.45],
  ['edge tpu', 2.0, 8.0, 0.45],
  ['rk3588', 6.0, 34.0, 0.35],
  ['hailo-8l', 2.5, 16.0, 0.45],
  ['voxl 2', 3.8, 44.0, 0.38],
  ['jetson xavier nx', 10.0, 51.2, 0.38],
  ['hailo-8', 3.5, 24.0, 0.45],
  ['jetson orin nano', 7.0, 68.0, 0.38],
  ['jetson orin soc', 7.0, 68.0, 0.38],
  ['apple m', 15.0, 120.0, 0.4],
  ['jetson orin nx', 10.0, 102.0, 0.4],
  ['jetson agx orin', 15.0, 204.0, 0.42],
  ['rtx 4090', 250.0, 1008.0, 0.45],
  ['rtx 4080', 200.0, 716.0, 0.45],
  ['rtx', 150.0, 450.0, 0.42],
  ['a100', 250.0, 1555.0, 0.45],
  ['h100', 350.0, 2000.0, 0.45],
].sort((a, b) => (b[0] as string).length - (a[0] as string).length) as [
  string,
  number,
  number,
  number,
][]

function lookupChipProfile(deviceName: string, tops: number): {
  minTdpW: number
  memBwGbps: number
  util: number
} {
  const dn = (deviceName || '').trim().toLowerCase()
  for (const [key, minTdpW, memBwGbps, util] of CHIP_PROFILES) {
    if (dn.includes(key)) return { minTdpW, memBwGbps, util }
  }
  return {
    minTdpW: Math.max(0.3, Math.min(120.0, tops / 16.0)),
    memBwGbps: Math.max(2.0, Math.min(300.0, 1.8 * tops + 4.0)),
    util: 0.35,
  }
}

export function formatParamSize(count: number, sizeLabel?: string): string {
  if (sizeLabel) return sizeLabel
  if (!Number.isFinite(count) || count <= 0) return '—'
  if (count >= 1e9) return `${(count / 1e9).toFixed(2)}B`
  if (count >= 1e6) return `${Math.round(count / 1e6)}M`
  if (count >= 1e3) return `${Math.round(count / 1e3)}K`
  return String(count)
}

export function estimateModelRequirements(
  model: ModelCatalogEntry,
  precision: EdgeHardwareTarget['precision'],
): { vramMb: number; minTops: number; estLatencyMs: number } {
  const prec: EdgeHardwareTarget['precision'] =
    precision === 'int8' || precision === 'fp32' ? precision : 'fp16'
  const bpp = PREC_BYTES[prec]
  const isLLM = model.family === 'hf_llm' || model.param_count >= 300_000_000

  let vramMb: number
  if (isLLM && model.memory_mb !== undefined) {
    vramMb = Number((model.memory_mb * PREC_LLM_MEM_MULT[prec]).toFixed(2))
  } else if (model.family === 'decision_model') {
    vramMb = Number(((model.param_count * bpp) / (1024 * 1024) + 6.0).toFixed(2))
  } else if (model.family === 'neural_policy') {
    const runtimeMb = model.model_id === 'edge_mlp' && prec === 'int8' ? 0.25 : 2.5
    vramMb = Number(((model.param_count * bpp) / (1024 * 1024) + runtimeMb).toFixed(2))
  } else {
    const weightsMb = (model.param_count * bpp) / (1024 * 1024)
    vramMb = Number((weightsMb + Math.max(180.0, 0.22 * weightsMb)).toFixed(2))
  }

  // Realistic TOPS demand scales with parameter count & family
  const defaultTops =
    model.min_tops_required ??
    (model.param_count >= 1_200_000_000
      ? 45
      : model.param_count >= 600_000_000
        ? 24
        : model.param_count >= 300_000_000
          ? 14
          : model.param_count >= 150_000
            ? 0.4
            : model.param_count >= 80_000
              ? 0.15
              : 0.02)

  const minTops = Number((defaultTops * PREC_MIN_TOPS_MULT[prec]).toFixed(3))
  const estLatencyMs = model.est_latency_ms ?? (isLLM ? 42 : 1.5)
  return { vramMb, minTops, estLatencyMs }
}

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
    source: 'physics_climate_fallback',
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
 * Mirror of `backend/rl/compute_budget.py` HuggingFace-style 3-level fit classification:
 *   - `'fit'`: comfortable headroom across VRAM, TOPS, latency, and TDP
 *   - `'barely_fit'`: tight headroom, training allowed with advisory warnings
 *   - `'not_fit'`: exceeds hard physical limit, blocked
 */
export function evaluateModelFitLevel(
  model: ModelCatalogEntry | null | undefined,
  edge: EdgeHardwareTarget,
  robot?: RobotSpec,
  controlHz?: number,
  thermalThrottle?: number,
): ModelFitEvaluation {
  const throttle = Math.max(0.15, Math.min(1.0, thermalThrottle ?? 1.0))
  const reqs = model
    ? estimateModelRequirements(model, edge.precision)
    : { vramMb: 4, minTops: 0.05, estLatencyMs: 1.0 }

  const prec: EdgeHardwareTarget['precision'] =
    edge.precision === 'int8' || edge.precision === 'fp32' ? edge.precision : 'fp16'
  const ratedTops = Math.max(0.01, Number(edge.tops || 0.01))
  const isLLM = Boolean(model && (model.family === 'hf_llm' || model.param_count >= 300_000_000))
  const paramCount = model?.param_count ?? 30_000
  const flopsPerStep =
    typeof model?.flops_per_step === 'number' && model.flops_per_step > 0
      ? model.flops_per_step
      : Math.round(paramCount * (isLLM ? 32 : 8))
  const chip = lookupChipProfile(edge.device_name, ratedTops)

  // Mirror `backend/rl/compute_budget.py` roofline latency model verbatim
  const effectiveTops = Math.max(1e-4, ratedTops * PREC_TOPS_MULT[prec] * chip.util * throttle)
  const effectiveRatedTops = Number((ratedTops * throttle).toFixed(3))
  const flopsBudgetPerSec = effectiveTops * 1e12
  const computeMs = (flopsPerStep / flopsBudgetPerSec) * 1000.0
  const bpp = PREC_BYTES[prec]
  const bytesMovedGb = (paramCount * bpp * (isLLM ? 16.0 : 1.5)) / 1e9
  const overheadMs = isLLM ? 1.5 : ratedTops < 0.25 ? 0.8 : 0.12
  const bwMs = (bytesMovedGb / Math.max(0.5, chip.memBwGbps * throttle)) * 1000.0
  const inferenceLatencyMs = Number(Math.max(0.05, Math.max(computeMs, bwMs) + overheadMs).toFixed(3))

  const targetHz = Math.max(1, controlHz ?? edge.target_hz ?? 30)
  const controlPeriodMs = Number((1000 / targetHz).toFixed(3))
  const maxControlHz = Number(Math.min(1000.0, 1000.0 / Math.max(0.05, inferenceLatencyMs)).toFixed(2))

  const declaredComputeW = Math.max(
    0.1,
    edge.tdp_w ?? robot?.thermal?.compute_tdp_w ?? robot?.battery?.compute_power_w ?? 10,
  )
  const tdpW = Number(Math.max(declaredComputeW, chip.minTdpW).toFixed(2))

  let maxBatteryPowerW = Infinity
  let powerBudgetW = Infinity
  let avionicsW = 8
  if (robot) {
    maxBatteryPowerW =
      Math.max(1, robot.battery.nominal_voltage_v) *
      Math.max(0.05, robot.battery.capacity_mah / 1000) *
      Math.max(1, robot.battery.c_rating)
    const isAerial = !NON_AERIAL_CATEGORIES.has(robot.category)
    const massPowerCapW = Math.max(1.5, robot.mass_kg * (isAerial ? 35 : 50))
    powerBudgetW = Number(Math.min(maxBatteryPowerW * 0.45, massPowerCapW).toFixed(2))
    avionicsW = robot.battery.avionics_power_w ?? 8
  }

  const vramRatio = reqs.vramMb / Math.max(1, edge.vram_mb)
  const topsRatio = reqs.minTops / Math.max(0.01, effectiveRatedTops)
  const latencyRatio = inferenceLatencyMs / Math.max(0.1, controlPeriodMs)
  const tdpRatio = Number.isFinite(powerBudgetW) ? tdpW / Math.max(0.5, powerBudgetW) : 0

  const paramExceeded = (model?.param_count ?? 0) > MAX_MODEL_PARAMS
  const vramExceeded = vramRatio > 1.05
  const topsExceeded = topsRatio > 1.85
  const hardLatLimit = isLLM ? 15.0 : 2.5
  const latencyExceeded = latencyRatio > hardLatLimit
  const tdpExceeded =
    robot !== undefined &&
    (tdpRatio > 1.35 || tdpW + avionicsW > maxBatteryPowerW * 0.85)

  const warnings: string[] = []
  if (throttle < 0.99) {
    warnings.push(`Thermal throttling active (${Math.round(throttle * 100)}% compute capacity).`)
  }

  const comfortLatLimit = isLLM ? 4.0 : 1.0
  let level: FitLevel
  if (paramExceeded || vramExceeded || topsExceeded || latencyExceeded || tdpExceeded) {
    level = 'not_fit'
  } else if (
    vramRatio <= 0.7 &&
    topsRatio <= 0.85 &&
    latencyRatio <= comfortLatLimit &&
    tdpRatio <= 1.0
  ) {
    level = 'fit'
  } else {
    level = 'barely_fit'
    const tightParts: string[] = []
    if (vramRatio > 0.7) tightParts.push(`VRAM ${Math.round(vramRatio * 100)}% (comfort ≤70%)`)
    if (topsRatio > 0.85) tightParts.push(`TOPS ${topsRatio.toFixed(2)}× (comfort ≤0.85×)`)
    if (latencyRatio > comfortLatLimit) {
      tightParts.push(`latency ${latencyRatio.toFixed(2)}× period (comfort ≤${comfortLatLimit.toFixed(1)}×)`)
    }
    if (tdpRatio > 1.0) tightParts.push(`TDP ${tdpRatio.toFixed(2)}× budget (comfort ≤1.0×)`)
    if (tightParts.length > 0) {
      warnings.push(
        `Barely Fit on ${edge.device_name}: tight resources — ${tightParts.join(', ')}. Training is allowed but may run slower or benefit from INT8 / lower Hz.`,
      )
    }
  }

  const label = FIT_LABELS[level]
  const sizeLabel = formatParamSize(model?.param_count ?? 0, model?.size_label)
  let reason: string
  if (level === 'not_fit') {
    if (paramExceeded) {
      reason = `${model?.display_name ?? 'Model'} exceeds the 2B parameter cap.`
    } else if (vramExceeded) {
      reason = `${model?.display_name ?? 'Model'} (${sizeLabel}) needs ${reqs.vramMb} MB VRAM (${Math.round(vramRatio * 100)}% of ${edge.vram_mb} MB), exceeding ${edge.device_name}'s 105% hard limit.`
    } else if (topsExceeded) {
      reason = `${model?.display_name ?? 'Model'} (${sizeLabel}) requires ${reqs.minTops} TOPS (${topsRatio.toFixed(2)}× ${edge.device_name}'s ${effectiveRatedTops.toFixed(1)} TOPS), exceeding 1.85× hard limit.`
    } else if (latencyExceeded) {
      reason = `Inference (${inferenceLatencyMs} ms) is ${latencyRatio.toFixed(2)}× the ${targetHz} Hz control period (${controlPeriodMs} ms), exceeding ${hardLatLimit.toFixed(1)}× hard limit.`
    } else {
      reason = `Onboard compute TDP (${tdpW} W) exceeds ${robot?.name ?? 'platform'}'s power budget (${powerBudgetW.toFixed(1)} W, ${tdpRatio.toFixed(2)}×).`
    }
  } else if (level === 'barely_fit') {
    reason = `Barely Fit: ${model?.display_name ?? 'model'} (${sizeLabel}) can run on ${edge.device_name} at ${targetHz} Hz with tight headroom (~${inferenceLatencyMs} ms/step).`
  } else {
    reason = `Fits ${edge.device_name} (${edge.tops} TOPS · ${edge.vram_mb >= 1024 ? `${(edge.vram_mb / 1024).toFixed(0)} GB` : `${edge.vram_mb} MB`}) at ~${inferenceLatencyMs} ms/step.`
  }

  return {
    level,
    label,
    reason,
    vramRatio: Number(vramRatio.toFixed(4)),
    topsRatio: Number(topsRatio.toFixed(4)),
    latencyRatio: Number(latencyRatio.toFixed(4)),
    tdpRatio: Number(tdpRatio.toFixed(4)),
    warnings,
    inferenceLatencyMs,
    controlPeriodMs,
    maxControlHz,
    vramMb: reqs.vramMb,
    minTops: reqs.minTops,
    tdpW,
    powerBudgetW: Number.isFinite(powerBudgetW) ? powerBudgetW : tdpW,
    isLLM,
  }
}

/**
 * Req #8 — Client-side Hardware / Model Realism Validator & Per-Task Onboard Compute Budget.
 * Mirrors backend `backend/rl/compute_budget.py` 3-level Fit / Barely Fit / Not Fit rules.
 */
export function evaluateHardwareRealismClient(params: {
  robot: RobotSpec
  rlConfig: RLConfig
  models: ModelCatalogEntry[]
  selectedModelId: string
  executionTarget: ComputeExecutionTarget
  thermalThrottleFactor?: number
}): HardwareRealismValidationWithFit {
  const { robot, rlConfig, models, selectedModelId, executionTarget } = params
  const edge = robot.edge_target
  const thermalThrottle = Math.max(0.15, Math.min(1, params.thermalThrottleFactor ?? 1.0))

  const model =
    models.find((m) => m.model_id === selectedModelId) ??
    models.find((m) => m.architecture === rlConfig.policy_type) ??
    models[models.length - 1]

  const cfgHz = Math.max(1, rlConfig.target_sim_hz || edge.target_hz || 30)
  const fit = evaluateModelFitLevel(model, edge, robot, cfgHz, thermalThrottle)
  const effectiveTops = Number((edge.tops * thermalThrottle).toFixed(2))
  const maxBatteryPowerW =
    Math.max(1, robot.battery.nominal_voltage_v) *
    Math.max(0.05, robot.battery.capacity_mah / 1000) *
    Math.max(1, robot.battery.c_rating)
  const avionicsW = robot.battery.avionics_power_w ?? 8

  const issues: HardwareRealismIssue[] = []
  const hardLatLimit = fit.isLLM ? 15.0 : 2.5
  const comfortLatLimit = fit.isLLM ? 4.0 : 1.0

  // Hard errors (only these produce `not_fit`)
  if ((model?.param_count ?? 0) > MAX_MODEL_PARAMS) {
    issues.push({
      code: 'param_cap_exceeded',
      severity: 'error',
      metric: 'Parameters',
      message: `${model?.display_name ?? selectedModelId} exceeds 2B parameter cap`,
      required: formatParamSize(model?.param_count ?? 0, model?.size_label),
      available: '2.00B max',
    })
  }
  if (fit.vramRatio > 1.05) {
    issues.push({
      code: 'vram_exceeded',
      severity: 'error',
      metric: 'Onboard VRAM',
      message: `${model?.display_name ?? selectedModelId} exceeds onboard memory (105% hard limit)`,
      required: fit.vramMb >= 1024 ? `${(fit.vramMb / 1024).toFixed(1)} GB` : `${fit.vramMb} MB`,
      available: edge.vram_mb >= 1024 ? `${(edge.vram_mb / 1024).toFixed(1)} GB` : `${edge.vram_mb} MB`,
    })
  }
  if (fit.topsRatio > 1.85) {
    issues.push({
      code: 'tops_insufficient',
      severity: 'error',
      metric: 'Onboard TOPS',
      message: `${edge.device_name} lacks TOPS for ${formatParamSize(model?.param_count ?? 0, model?.size_label)} policy (1.85× limit)`,
      required: `${fit.minTops} TOPS`,
      available: `${effectiveTops} TOPS`,
    })
  }
  if (fit.latencyRatio > hardLatLimit) {
    issues.push({
      code: 'latency_exceeds_loop',
      severity: 'error',
      metric: 'Control Latency',
      message: `Inference (${fit.inferenceLatencyMs} ms) exceeds ${hardLatLimit.toFixed(1)}× ${cfgHz} Hz control period (${fit.controlPeriodMs} ms)`,
      required: `≤ ${(fit.controlPeriodMs * hardLatLimit).toFixed(1)} ms`,
      available: `${fit.inferenceLatencyMs} ms`,
    })
  }
  if (fit.tdpRatio > 1.35 || fit.tdpW + avionicsW > maxBatteryPowerW * 0.85) {
    issues.push({
      code: 'tdp_exceeds_power_budget',
      severity: 'error',
      metric: 'Power Budget',
      message: `Compute TDP (${fit.tdpW} W) exceeds realistic power budget (${fit.powerBudgetW.toFixed(1)} W)`,
      required: `${fit.tdpW} W`,
      available: `${fit.powerBudgetW.toFixed(1)} W budget`,
    })
  }

  // Soft warnings (for `barely_fit` — do NOT block training)
  if (fit.level === 'barely_fit') {
    if (fit.vramRatio > 0.7) {
      issues.push({
        code: 'vram_tight',
        severity: 'warning',
        metric: 'VRAM Headroom',
        message: `Uses ${Math.round(fit.vramRatio * 100)}% of onboard VRAM (comfort ≤70%)`,
        required: fit.vramMb >= 1024 ? `${(fit.vramMb / 1024).toFixed(1)} GB` : `${fit.vramMb} MB`,
        available: edge.vram_mb >= 1024 ? `${(edge.vram_mb / 1024).toFixed(1)} GB` : `${edge.vram_mb} MB`,
      })
    }
    if (fit.topsRatio > 0.85) {
      issues.push({
        code: 'tops_tight',
        severity: 'warning',
        metric: 'TOPS Headroom',
        message: `Uses ${fit.topsRatio.toFixed(2)}× rated TOPS (comfort ≤0.85×)`,
        required: `${fit.minTops} TOPS`,
        available: `${effectiveTops} TOPS`,
      })
    }
    if (fit.latencyRatio > comfortLatLimit) {
      issues.push({
        code: 'latency_tight',
        severity: 'warning',
        metric: 'Control Headroom',
        message: `Inference (${fit.inferenceLatencyMs} ms) is ${fit.latencyRatio.toFixed(2)}× period; consider strided inference or lower Hz`,
        required: `≤ ${(fit.controlPeriodMs * comfortLatLimit).toFixed(1)} ms`,
        available: `${fit.inferenceLatencyMs} ms`,
      })
    }
    if (fit.tdpRatio > 1.0) {
      issues.push({
        code: 'tdp_tight',
        severity: 'warning',
        metric: 'Power Headroom',
        message: `Compute TDP (${fit.tdpW} W) slightly exceeds ${fit.powerBudgetW.toFixed(1)} W comfort budget`,
        required: `${fit.tdpW} W`,
        available: `${fit.powerBudgetW.toFixed(1)} W`,
      })
    }
  }

  const isNotFit = fit.level === 'not_fit'
  const isBarelyFit = fit.level === 'barely_fit'

  const recommended_model_ids = models
    .filter((m) => m.model_id !== (model?.model_id ?? selectedModelId))
    .map((m) => ({
      model: m,
      eval: evaluateModelFitLevel(m, edge, robot, cfgHz, thermalThrottle),
    }))
    .filter((entry) => entry.eval.level !== 'not_fit')
    .sort((a, b) => {
      if (a.eval.level !== b.eval.level) {
        return a.eval.level === 'fit' ? -1 : 1
      }
      return (b.model.param_count ?? 0) - (a.model.param_count ?? 0)
    })
    .slice(0, 4)
    .map((entry) => entry.model.model_id)

  const budget: ComputeBudgetSummary = {
    device_name: edge.device_name,
    max_tops: edge.tops,
    effective_tops: effectiveTops,
    vram_mb: edge.vram_mb,
    required_vram_mb: fit.vramMb,
    required_tops: fit.minTops,
    tdp_w: fit.tdpW,
    inference_latency_ms: fit.inferenceLatencyMs,
    control_period_ms: fit.controlPeriodMs,
    max_control_hz: fit.maxControlHz,
    target_hz: cfgHz,
    thermal_throttle_factor: thermalThrottle,
    num_parallel_envs: rlConfig.num_envs ?? 4,
    per_task_capped: rlConfig.enforce_onboard_budget ?? true,
    execution_target: executionTarget,
  }

  const firstError = issues.find((i) => i.severity === 'error')
  const firstWarn = issues.find((i) => i.severity === 'warning')

  return {
    valid: !isNotFit,
    rejected: isNotFit,
    status: isNotFit ? 'rejected' : isBarelyFit ? 'warning' : 'compatible',
    fit_level: fit.level,
    fit_label: fit.label,
    fit_ratios: {
      vram_ratio: fit.vramRatio,
      tops_ratio: fit.topsRatio,
      latency_ratio: fit.latencyRatio,
      tdp_ratio: fit.tdpRatio,
    },
    warnings: fit.warnings,
    reason: fit.reason,
    bottleneck: firstError?.metric ?? firstWarn?.metric ?? null,
    issues,
    recommended_model_ids,
    budget,
  }
}
