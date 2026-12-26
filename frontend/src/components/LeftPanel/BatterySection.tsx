import { HugeiconsIcon } from '@hugeicons/react'
import { BatteryCharging01Icon, BatteryFullIcon, BatteryLowIcon } from '@hugeicons/core-free-icons'
import { GlassSelect } from '@/components/liquid-glass/glass-select'
import { RangeSlider } from '@/components/liquid-glass/controls/RangeSlider'
import { CollapsibleSection } from './PanelPrimitives'
import { formatNum } from '@/lib/utils'
import type { BatteryChemistry, BatterySpec, BatteryTelemetry } from '@/types/dronelab'

interface ChemistrySpec {
  value: BatteryChemistry
  label: string
  nomPerCell: number
  maxPerCell: number
  cutoffPerCell: number
  defaultCRate: number
  defaultIrMohm: number
  peukert: number
}

const CHEMISTRY_SPECS: ChemistrySpec[] = [
  {
    value: 'LiPo',
    label: 'LiPo (High Discharge)',
    nomPerCell: 3.7,
    maxPerCell: 4.2,
    cutoffPerCell: 3.3,
    defaultCRate: 50,
    defaultIrMohm: 20,
    peukert: 1.05,
  },
  {
    value: 'LiHV',
    label: 'LiHV (4.35V High Density)',
    nomPerCell: 3.8,
    maxPerCell: 4.35,
    cutoffPerCell: 3.35,
    defaultCRate: 60,
    defaultIrMohm: 18,
    peukert: 1.05,
  },
  {
    value: 'Li-ion NMC',
    label: 'Li-ion NMC (Long Endurance)',
    nomPerCell: 3.6,
    maxPerCell: 4.2,
    cutoffPerCell: 2.9,
    defaultCRate: 10,
    defaultIrMohm: 38,
    peukert: 1.08,
  },
  {
    value: 'Li-ion NCA',
    label: 'Li-ion NCA (21700 High Wh/kg)',
    nomPerCell: 3.6,
    maxPerCell: 4.2,
    cutoffPerCell: 2.8,
    defaultCRate: 12,
    defaultIrMohm: 35,
    peukert: 1.08,
  },
  {
    value: 'LiFePO4',
    label: 'LiFePO4 (Thermal Safe)',
    nomPerCell: 3.2,
    maxPerCell: 3.65,
    cutoffPerCell: 2.5,
    defaultCRate: 20,
    defaultIrMohm: 28,
    peukert: 1.04,
  },
  {
    value: 'Solid-State',
    label: 'Solid-State (Next-Gen High Wh)',
    nomPerCell: 3.8,
    maxPerCell: 4.3,
    cutoffPerCell: 3.0,
    defaultCRate: 25,
    defaultIrMohm: 22,
    peukert: 1.03,
  },
]

function getChemSpec(chemistry: string): ChemistrySpec {
  const key = chemistry.toLowerCase().replace(/[^a-z0-9]/g, '')
  const normalized = key === 'liion' ? 'liionnmc' : key
  return (
    CHEMISTRY_SPECS.find((c) => c.value.toLowerCase().replace(/[^a-z0-9]/g, '') === normalized) ??
    CHEMISTRY_SPECS[0]
  )
}

export interface BatterySectionProps {
  battery: BatterySpec
  telemetry?: BatteryTelemetry | null
  liveVoltageV?: number
  liveSoc?: number
  livePowerW?: number
  onChange: (next: BatterySpec) => void
}

export function BatterySection({
  battery,
  telemetry,
  liveVoltageV,
  liveSoc,
  livePowerW,
  onChange,
}: BatterySectionProps) {
  const chem = getChemSpec(battery.chemistry)
  const cellsS = Math.max(1, Math.round(battery.cells_s || 4))
  const cellsP = Math.max(1, Math.round(battery.cells_p ?? 1))
  const sohPct = battery.soh_pct ?? 100
  const lowWarnPct = battery.low_soc_warning_pct ?? 25
  const rtlReservePct = battery.rtl_soc_pct ?? 15
  const criticalPct = battery.critical_soc_pct ?? 8

  const effectiveMah = (battery.capacity_mah * sohPct) / 100
  const energyWh = (effectiveMah / 1000) * battery.nominal_voltage_v
  const maxContinuousA = (battery.capacity_mah / 1000) * battery.c_rating

  const patch = (partial: Partial<BatterySpec>) => onChange({ ...battery, ...partial })

  const handleChemistryChange = (val: string | null) => {
    if (!val) return
    const nextChem = getChemSpec(val)
    patch({
      chemistry: nextChem.value,
      nominal_voltage_v: Number((cellsS * nextChem.nomPerCell).toFixed(2)),
      max_voltage_v: Number((cellsS * nextChem.maxPerCell).toFixed(2)),
      cutoff_voltage_v: Number((cellsS * nextChem.cutoffPerCell).toFixed(2)),
      c_rating: nextChem.defaultCRate,
      internal_resistance_ohm: Number(((nextChem.defaultIrMohm / 1000) * (cellsS / cellsP)).toFixed(4)),
      peukert_exponent: nextChem.peukert,
    })
  }

  const handleCellsChange = (nextS: number, nextP: number) => {
    const s = Math.max(1, Math.min(16, Math.round(nextS)))
    const p = Math.max(1, Math.min(8, Math.round(nextP)))
    patch({
      cells_s: s,
      cells_p: p,
      nominal_voltage_v: Number((s * chem.nomPerCell).toFixed(2)),
      max_voltage_v: Number((s * chem.maxPerCell).toFixed(2)),
      cutoff_voltage_v: Number((s * chem.cutoffPerCell).toFixed(2)),
    })
  }

  const socPct =
    telemetry?.soc_pct ?? (typeof liveSoc === 'number' ? Math.round(liveSoc * 100) : null)
  const voltageV = telemetry?.terminal_voltage_v ?? liveVoltageV ?? null
  const powerW = telemetry?.power_w ?? livePowerW ?? null
  const failsafe = telemetry?.failsafe_state ?? (socPct !== null && socPct <= rtlReservePct ? 'critical_rtl' : socPct !== null && socPct <= lowWarnPct ? 'low_warning' : 'nominal')

  const failsafeTone =
    failsafe === 'cutoff' || failsafe === 'forced_land'
      ? 'border-rose-500/45 bg-rose-500/15 text-rose-300'
      : failsafe === 'critical_rtl' || failsafe === 'low_warning'
        ? 'border-amber-500/45 bg-amber-500/15 text-amber-200'
        : 'border-emerald-500/35 bg-emerald-500/12 text-emerald-300'

  const BattIcon =
    socPct !== null && socPct < 25
      ? BatteryLowIcon
      : socPct !== null && socPct > 85
        ? BatteryFullIcon
        : BatteryCharging01Icon

  return (
    <div className="flex flex-col gap-3">
      {/* Live BMS Telemetry Banner (shown when live sim state exists) */}
      {socPct !== null && (
        <div className="studio-section flex flex-col gap-2 rounded-xl p-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <HugeiconsIcon icon={BattIcon} className="size-4 text-emerald-400" />
              <span className="text-[11.5px] font-semibold text-ink">Live BMS Telemetry</span>
            </div>
            <span className={`rounded-full border px-2 py-0.5 font-mono text-[9.5px] font-semibold uppercase ${failsafeTone}`}>
              {String(failsafe).replace(/_/g, ' ')}
            </span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
            <div
              className={`h-full rounded-full transition-[width] duration-300 ${
                socPct <= rtlReservePct
                  ? 'bg-rose-400'
                  : socPct <= lowWarnPct
                    ? 'bg-amber-400'
                    : 'bg-emerald-400'
              }`}
              style={{ width: `${Math.max(0, Math.min(100, socPct))}%` }}
            />
          </div>
          <div className="grid grid-cols-4 gap-1.5 font-mono text-[10px] tabular-nums">
            <div>
              <div className="text-[9px] text-faint">SoC</div>
              <div className="font-semibold text-ink">{Math.round(socPct)}%</div>
            </div>
            <div>
              <div className="text-[9px] text-faint">Pack V</div>
              <div className="font-semibold text-cyan-300">
                {voltageV !== null ? `${formatNum(voltageV, 2)}V` : '—'}
              </div>
            </div>
            <div>
              <div className="text-[9px] text-faint">Draw</div>
              <div className="font-semibold text-ink">
                {powerW !== null ? `${formatNum(powerW, 0)}W` : '—'}
              </div>
            </div>
            <div>
              <div className="text-[9px] text-faint">Sag</div>
              <div className="font-semibold text-amber-300">
                {telemetry?.voltage_sag_v !== undefined
                  ? `−${formatNum(telemetry.voltage_sag_v, 2)}V`
                  : '—'}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Pack Configuration Card */}
      <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-semibold tracking-[0.06em] text-muted uppercase">
            Battery Pack Architecture
          </span>
          <span className="rounded-md bg-white/[0.06] px-2 py-0.5 font-mono text-[10.5px] font-semibold tabular-nums text-ink">
            {cellsS}S{cellsP}P · {formatNum(energyWh, 0)} Wh
          </span>
        </div>

        <GlassSelect
          label="Cell Chemistry"
          className="w-full"
          value={chem.value}
          onValueChange={handleChemistryChange}
          options={CHEMISTRY_SPECS.map((c) => ({ value: c.value, label: c.label }))}
        />

        <div className="grid grid-cols-2 gap-2">
          <label className="flex flex-col gap-1 text-[10.5px] text-muted">
            Series Cells (S)
            <input
              type="number"
              min={1}
              max={16}
              step={1}
              value={cellsS}
              onChange={(e) => handleCellsChange(Number(e.target.value) || 1, cellsP)}
              className="studio-input h-8 font-mono text-[12px]"
            />
          </label>
          <label className="flex flex-col gap-1 text-[10.5px] text-muted">
            Parallel Cells (P)
            <input
              type="number"
              min={1}
              max={8}
              step={1}
              value={cellsP}
              onChange={(e) => handleCellsChange(cellsS, Number(e.target.value) || 1)}
              className="studio-input h-8 font-mono text-[12px]"
            />
          </label>
        </div>

        <RangeSlider
          label="Pack Capacity (mAh)"
          size="sm"
          min={250}
          max={40000}
          step={250}
          value={battery.capacity_mah}
          onChange={(v) => patch({ capacity_mah: v })}
        />

        <div className="grid grid-cols-2 gap-2">
          <label className="flex flex-col gap-1 text-[10.5px] text-muted">
            Discharge (C-Rating)
            <input
              type="number"
              min={1}
              max={150}
              step={5}
              value={battery.c_rating}
              onChange={(e) => patch({ c_rating: Math.max(1, Number(e.target.value) || 10) })}
              className="studio-input h-8 font-mono text-[12px]"
            />
          </label>
          <label className="flex flex-col gap-1 text-[10.5px] text-muted">
            State of Health (%)
            <input
              type="number"
              min={50}
              max={100}
              step={1}
              value={sohPct}
              onChange={(e) =>
                patch({ soh_pct: Math.max(50, Math.min(100, Number(e.target.value) || 100)) })
              }
              className="studio-input h-8 font-mono text-[12px]"
            />
          </label>
        </div>

        {/* Computed Electrical Summary Strip */}
        <div className="grid grid-cols-3 gap-1.5 rounded-lg border border-white/[0.07] bg-white/[0.02] p-2 font-mono text-[10px] tabular-nums">
          <div>
            <div className="text-[9px] text-faint">Nom / Max</div>
            <div className="text-ink">
              {formatNum(battery.nominal_voltage_v, 1)} / {formatNum(battery.max_voltage_v, 1)}V
            </div>
          </div>
          <div>
            <div className="text-[9px] text-faint">Cutoff</div>
            <div className="text-amber-300">{formatNum(battery.cutoff_voltage_v, 1)}V</div>
          </div>
          <div>
            <div className="text-[9px] text-faint">Max Cont.</div>
            <div className="text-emerald-400">{formatNum(maxContinuousA, 0)}A</div>
          </div>
        </div>
      </div>

      {/* Failsafe & RTL Reserve */}
      <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
        <span className="text-[11px] font-semibold tracking-[0.06em] text-muted uppercase">
          Failsafe &amp; Reserve Thresholds
        </span>
        <RangeSlider
          label={`Low Battery Warning (${lowWarnPct}%)`}
          size="sm"
          showValue={false}
          min={10}
          max={50}
          step={1}
          value={lowWarnPct}
          onChange={(v) => patch({ low_soc_warning_pct: Math.round(v) })}
        />
        <RangeSlider
          label={`Auto-RTL Reserve (${rtlReservePct}%)`}
          size="sm"
          showValue={false}
          min={5}
          max={40}
          step={1}
          value={rtlReservePct}
          onChange={(v) => patch({ rtl_soc_pct: Math.round(v) })}
        />
      </div>

      {/* Advanced BMS Electrical Parameters */}
      <CollapsibleSection
        title="Advanced BMS & Power Draw"
        subtitle={`R_int ${(battery.internal_resistance_ohm * 1000).toFixed(0)} mΩ · Avionics ${battery.avionics_power_w}W`}
      >
        <div className="grid grid-cols-2 gap-2">
          <label className="flex flex-col gap-1 text-[10.5px] text-muted">
            Internal Resistance (mΩ)
            <input
              type="number"
              min={2}
              max={500}
              step={2}
              value={Math.round(battery.internal_resistance_ohm * 1000)}
              onChange={(e) =>
                patch({ internal_resistance_ohm: Math.max(0.002, (Number(e.target.value) || 20) / 1000) })
              }
              className="studio-input h-8 font-mono text-[11.5px]"
            />
          </label>
          <label className="flex flex-col gap-1 text-[10.5px] text-muted">
            Critical Cutoff (%)
            <input
              type="number"
              min={3}
              max={25}
              step={1}
              value={criticalPct}
              onChange={(e) =>
                patch({ critical_soc_pct: Math.max(3, Math.min(25, Number(e.target.value) || 10)) })
              }
              className="studio-input h-8 font-mono text-[11.5px]"
            />
          </label>
          <label className="flex flex-col gap-1 text-[10.5px] text-muted">
            Avionics Power (W)
            <input
              type="number"
              min={1}
              max={80}
              step={1}
              value={battery.avionics_power_w}
              onChange={(e) => patch({ avionics_power_w: Math.max(0.5, Number(e.target.value) || 8) })}
              className="studio-input h-8 font-mono text-[11.5px]"
            />
          </label>
          <label className="flex flex-col gap-1 text-[10.5px] text-muted">
            Peukert Exponent
            <input
              type="number"
              min={1.0}
              max={1.3}
              step={0.01}
              value={battery.peukert_exponent ?? chem.peukert}
              onChange={(e) =>
                patch({
                  peukert_exponent: Math.max(1, Math.min(1.3, Number(e.target.value) || 1.05)),
                })
              }
              className="studio-input h-8 font-mono text-[11.5px]"
            />
          </label>
        </div>
      </CollapsibleSection>
    </div>
  )
}
