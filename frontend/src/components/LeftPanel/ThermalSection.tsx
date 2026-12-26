import { HugeiconsIcon } from '@hugeicons/react'
import { AiChipIcon, ThermometerWarmIcon } from '@hugeicons/core-free-icons'
import { GlassSelect } from '@/components/liquid-glass/glass-select'
import { RangeSlider } from '@/components/liquid-glass/controls/RangeSlider'
import { Switch } from '@/components/liquid-glass/controls/Switch'
import { CollapsibleSection, SegmentedBar } from './PanelPrimitives'
import { formatNum } from '@/lib/utils'
import type {
  CoolingProfile,
  EdgeHardwareTarget,
  PrecisionType,
  ThermalConfig,
  ThermalTelemetry,
} from '@/types/dronelab'

export interface EdgeHardwarePreset {
  value: string
  label: string
  tops: number
  vram_mb: number
  tdp_w: number
  throttle_temp_c: number
  cooling: CoolingProfile
}

export const EDGE_HARDWARE_PRESETS: EdgeHardwarePreset[] = [
  {
    value: 'Jetson AGX Orin',
    label: 'Jetson AGX Orin (275 TOPS · 64GB)',
    tops: 275,
    vram_mb: 65536,
    tdp_w: 60,
    throttle_temp_c: 92,
    cooling: 'active_fan',
  },
  {
    value: 'Jetson Orin NX',
    label: 'Jetson Orin NX (100 TOPS · 16GB)',
    tops: 100,
    vram_mb: 16384,
    tdp_w: 25,
    throttle_temp_c: 88,
    cooling: 'active_fan',
  },
  {
    value: 'Jetson Orin Nano',
    label: 'Jetson Orin Nano (40 TOPS · 8GB)',
    tops: 40,
    vram_mb: 8192,
    tdp_w: 15,
    throttle_temp_c: 85,
    cooling: 'heatsink',
  },
  {
    value: 'Intel NUC / Core Ultra',
    label: 'Intel Core Ultra NPU (34 TOPS · 16GB)',
    tops: 34,
    vram_mb: 16384,
    tdp_w: 28,
    throttle_temp_c: 95,
    cooling: 'active_fan',
  },
  {
    value: 'Raspberry Pi 5 + Hailo-8',
    label: 'RPi 5 + Hailo-8 (26 TOPS · 8GB)',
    tops: 26,
    vram_mb: 8192,
    tdp_w: 12,
    throttle_temp_c: 82,
    cooling: 'heatsink',
  },
  {
    value: 'Qualcomm RB5 Flight',
    label: 'Qualcomm RB5 Flight (15 TOPS · 8GB)',
    tops: 15,
    vram_mb: 8192,
    tdp_w: 10,
    throttle_temp_c: 82,
    cooling: 'propwash',
  },
  {
    value: 'STM32H7 Flight MCU',
    label: 'STM32H7 TinyML MCU (0.05 TOPS · 1MB)',
    tops: 0.05,
    vram_mb: 1,
    tdp_w: 1.5,
    throttle_temp_c: 85,
    cooling: 'passive',
  },
]

const PRECISION_OPTIONS: { value: PrecisionType; label: string }[] = [
  { value: 'fp32', label: 'FP32' },
  { value: 'fp16', label: 'FP16' },
  { value: 'int8', label: 'INT8' },
]

const COOLING_OPTIONS: { id: CoolingProfile; label: string }[] = [
  { id: 'passive', label: 'Passive' },
  { id: 'propwash', label: 'Propwash' },
  { id: 'heatsink', label: 'Heatsink' },
  { id: 'active_fan', label: 'Active Fan' },
]

export const DEFAULT_THERMAL_CONFIG: ThermalConfig = {
  cooling_profile: 'active_fan',
  motor_max_temp_c: 140,
  motor_derate_start_c: 105,
  battery_max_temp_c: 55,
  battery_min_temp_c: 10,
  compute_tdp_w: 15,
  compute_throttle_temp_c: 82,
  compute_shutdown_temp_c: 105,
  thermal_throttling_enabled: true,
  solar_heating_enabled: true,
}

export interface ThermalSectionProps {
  edgeTarget: EdgeHardwareTarget
  thermal?: ThermalConfig | null
  computePowerW: number
  telemetry?: ThermalTelemetry | null
  onChangeEdge: (next: EdgeHardwareTarget, computeTdpW?: number) => void
  onChangeThermal: (next: ThermalConfig) => void
}

export function ThermalSection({
  edgeTarget,
  thermal,
  computePowerW,
  telemetry,
  onChangeEdge,
  onChangeThermal,
}: ThermalSectionProps) {
  const th: ThermalConfig = {
    ...DEFAULT_THERMAL_CONFIG,
    compute_tdp_w: edgeTarget.tdp_w ?? computePowerW ?? 15,
    ...(thermal ?? {}),
  }

  const patchThermal = (partial: Partial<ThermalConfig>) => {
    onChangeThermal({ ...th, ...partial })
  }

  const throttled = Boolean(telemetry && telemetry.compute_throttle_factor < 0.99)
  const throttlePct = telemetry ? Math.round((1 - telemetry.compute_throttle_factor) * 100) : 0

  return (
    <div className="flex flex-col gap-3">
      {/* Live 3-Node Thermal Status (shown when live sim telemetry exists) */}
      {telemetry && (
        <div className="studio-section flex flex-col gap-2 rounded-xl p-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <HugeiconsIcon
                icon={ThermometerWarmIcon}
                className={`size-4 ${throttled ? 'text-amber-400' : 'text-cyan-400'}`}
              />
              <span className="text-[11.5px] font-semibold text-ink">Live 3-Node Thermal</span>
            </div>
            {throttled ? (
              <span className="rounded-full border border-amber-500/45 bg-amber-500/15 px-2 py-0.5 font-mono text-[9.5px] font-semibold text-amber-200">
                THROTTLE −{throttlePct}%
              </span>
            ) : (
              <span className="rounded-full border border-emerald-500/35 bg-emerald-500/12 px-2 py-0.5 font-mono text-[9.5px] font-semibold text-emerald-300">
                NOMINAL
              </span>
            )}
          </div>
          <div className="grid grid-cols-3 gap-1.5 font-mono text-[10px] tabular-nums">
            <div className="rounded-lg border border-white/[0.07] bg-white/[0.02] p-1.5">
              <div className="text-[9px] text-faint">Motor/ESC</div>
              <div
                className={`font-semibold ${
                  telemetry.motor_temp_c >= th.motor_derate_start_c
                    ? 'text-rose-400'
                    : 'text-ink'
                }`}
              >
                {formatNum(telemetry.motor_temp_c, 1)}°C
              </div>
            </div>
            <div className="rounded-lg border border-white/[0.07] bg-white/[0.02] p-1.5">
              <div className="text-[9px] text-faint">Battery</div>
              <div
                className={`font-semibold ${
                  telemetry.battery_temp_c >= th.battery_max_temp_c - 6 ||
                  telemetry.battery_temp_c <= th.battery_min_temp_c
                    ? 'text-amber-300'
                    : 'text-ink'
                }`}
              >
                {formatNum(telemetry.battery_temp_c, 1)}°C
              </div>
            </div>
            <div className="rounded-lg border border-white/[0.07] bg-white/[0.02] p-1.5">
              <div className="text-[9px] text-faint">NPU / SoC</div>
              <div
                className={`font-semibold ${
                  telemetry.compute_junction_temp_c >= th.compute_throttle_temp_c
                    ? 'text-rose-400'
                    : 'text-cyan-300'
                }`}
              >
                {formatNum(telemetry.compute_junction_temp_c, 1)}°C
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Onboard Compute Hardware (Req #8) */}
      <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <HugeiconsIcon icon={AiChipIcon} className="size-3.5 text-accent" />
            <span className="text-[11px] font-semibold tracking-[0.06em] text-muted uppercase">
              Onboard NPU / GPU
            </span>
          </div>
          <span className="rounded-md bg-white/[0.06] px-2 py-0.5 font-mono text-[10px] font-semibold tabular-nums text-cyan-300">
            {edgeTarget.tops} TOPS
          </span>
        </div>

        <GlassSelect
          label="Compute Module"
          className="w-full"
          value={edgeTarget.device_name}
          onValueChange={(val) => {
            if (!val) return
            const preset = EDGE_HARDWARE_PRESETS.find((p) => p.value === val)
            if (preset) {
              onChangeEdge(
                {
                  ...edgeTarget,
                  device_name: preset.value,
                  tops: preset.tops,
                  vram_mb: preset.vram_mb,
                  tdp_w: preset.tdp_w,
                  cooling_profile: preset.cooling,
                  throttle_temp_c: preset.throttle_temp_c,
                },
                preset.tdp_w,
              )
              patchThermal({
                compute_tdp_w: preset.tdp_w,
                cooling_profile: preset.cooling,
                compute_throttle_temp_c: preset.throttle_temp_c,
              })
            }
          }}
          options={EDGE_HARDWARE_PRESETS.map((p) => ({ value: p.value, label: p.label }))}
        />

        <div className="grid grid-cols-3 gap-1.5 rounded-lg border border-white/[0.07] bg-white/[0.02] p-2 font-mono text-[10px] tabular-nums">
          <div>
            <div className="text-[9px] text-faint">VRAM</div>
            <div className="text-ink">
              {edgeTarget.vram_mb >= 1024
                ? `${(edgeTarget.vram_mb / 1024).toFixed(0)} GB`
                : `${edgeTarget.vram_mb} MB`}
            </div>
          </div>
          <div>
            <div className="text-[9px] text-faint">TDP</div>
            <div className="text-amber-300">{formatNum(th.compute_tdp_w, 1)} W</div>
          </div>
          <div>
            <div className="text-[9px] text-faint">Loop</div>
            <div className="text-emerald-400">{edgeTarget.target_hz} Hz</div>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <GlassSelect
            label="Inference Precision"
            className="w-full"
            value={edgeTarget.precision}
            onValueChange={(val) => {
              if (!val) return
              onChangeEdge({ ...edgeTarget, precision: val as PrecisionType })
            }}
            options={PRECISION_OPTIONS}
          />
          <label className="flex flex-col justify-end gap-1.5 text-[12px] font-medium text-muted">
            Control Loop (Hz)
            <input
              type="number"
              min={5}
              max={400}
              step={5}
              value={edgeTarget.target_hz}
              onChange={(e) =>
                onChangeEdge({
                  ...edgeTarget,
                  target_hz: Math.max(5, Math.min(400, Number(e.target.value) || 50)),
                })
              }
              className="studio-input h-9 font-mono text-[12.5px]"
            />
          </label>
        </div>

        <RangeSlider
          label={`Compute TDP Budget (${formatNum(th.compute_tdp_w, 0)} W)`}
          size="sm"
          showValue={false}
          min={1}
          max={80}
          step={1}
          value={th.compute_tdp_w}
          onChange={(v) => {
            onChangeEdge({ ...edgeTarget, tdp_w: v }, v)
            patchThermal({ compute_tdp_w: v })
          }}
        />
      </div>

      {/* Cooling & Thermal Model Controls (Req #9) */}
      <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
        <span className="text-[11px] font-semibold tracking-[0.06em] text-muted uppercase">
          Thermal Management &amp; Cooling
        </span>

        <div className="flex flex-col gap-1.5">
          <span className="text-[11px] font-medium text-muted">Cooling Profile</span>
          <SegmentedBar<CoolingProfile>
            ariaLabel="Cooling profile"
            value={th.cooling_profile}
            onChange={(cooling_profile) => {
              patchThermal({ cooling_profile })
              onChangeEdge({ ...edgeTarget, cooling_profile })
            }}
            options={COOLING_OPTIONS}
          />
        </div>

        <div className="flex flex-col gap-2">
          <Switch
            size="sm"
            label="Compute Thermal Throttling"
            description="Reduces effective TOPS & adds latency above throttle °C"
            checked={th.thermal_throttling_enabled}
            onChange={(thermal_throttling_enabled) =>
              patchThermal({ thermal_throttling_enabled })
            }
          />
          <Switch
            size="sm"
            label="Solar Radiative Heating"
            description="Couples world solar irradiance & albedo into hull temps"
            checked={th.solar_heating_enabled}
            onChange={(solar_heating_enabled) => patchThermal({ solar_heating_enabled })}
          />
        </div>

        <CollapsibleSection
          title="Thermal Limits (Motor · Battery · SoC)"
          subtitle={`SoC ${th.compute_throttle_temp_c}°C · Motor ${th.motor_max_temp_c}°C · Batt ${th.battery_max_temp_c}°C`}
        >
          <div className="grid grid-cols-2 gap-2">
            <label className="flex flex-col gap-1 text-[10.5px] text-muted">
              Compute Throttle (°C)
              <input
                type="number"
                min={55}
                max={105}
                value={th.compute_throttle_temp_c}
                onChange={(e) =>
                  patchThermal({ compute_throttle_temp_c: Number(e.target.value) || 85 })
                }
                className="studio-input h-8 font-mono text-[11.5px]"
              />
            </label>
            <label className="flex flex-col gap-1 text-[10.5px] text-muted">
              Compute Shutdown (°C)
              <input
                type="number"
                min={70}
                max={120}
                value={th.compute_shutdown_temp_c}
                onChange={(e) =>
                  patchThermal({ compute_shutdown_temp_c: Number(e.target.value) || 100 })
                }
                className="studio-input h-8 font-mono text-[11.5px]"
              />
            </label>
            <label className="flex flex-col gap-1 text-[10.5px] text-muted">
              Motor Max Temp (°C)
              <input
                type="number"
                min={60}
                max={160}
                value={th.motor_max_temp_c}
                onChange={(e) => patchThermal({ motor_max_temp_c: Number(e.target.value) || 110 })}
                className="studio-input h-8 font-mono text-[11.5px]"
              />
            </label>
            <label className="flex flex-col gap-1 text-[10.5px] text-muted">
              Motor Derate Start (°C)
              <input
                type="number"
                min={50}
                max={140}
                value={th.motor_derate_start_c}
                onChange={(e) =>
                  patchThermal({ motor_derate_start_c: Number(e.target.value) || 85 })
                }
                className="studio-input h-8 font-mono text-[11.5px]"
              />
            </label>
            <label className="flex flex-col gap-1 text-[10.5px] text-muted">
              Battery Max (°C)
              <input
                type="number"
                min={40}
                max={75}
                value={th.battery_max_temp_c}
                onChange={(e) => patchThermal({ battery_max_temp_c: Number(e.target.value) || 58 })}
                className="studio-input h-8 font-mono text-[11.5px]"
              />
            </label>
            <label className="flex flex-col gap-1 text-[10.5px] text-muted">
              Battery Cold Derate (°C)
              <input
                type="number"
                min={-20}
                max={20}
                value={th.battery_min_temp_c}
                onChange={(e) => patchThermal({ battery_min_temp_c: Number(e.target.value) || 5 })}
                className="studio-input h-8 font-mono text-[11.5px]"
              />
            </label>
          </div>
        </CollapsibleSection>
      </div>
    </div>
  )
}
