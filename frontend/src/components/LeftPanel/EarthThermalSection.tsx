import { useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import { EarthIcon, RefreshIcon, Sun03Icon } from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { RangeSlider } from '@/components/liquid-glass/controls/RangeSlider'
import { CollapsibleSection, SegmentedBar } from './PanelPrimitives'
import { formatNum } from '@/lib/utils'
import type { EarthSeason, EarthThermalConditions } from '@/types/dronelab'

interface GlobalPreset {
  name: string
  lat: number
  lon: number
  elevation_m: number
  season: EarthSeason
}

const EARTH_QUICK_PLACES: GlobalPreset[] = [
  { name: 'San Francisco', lat: 37.7749, lon: -122.4194, elevation_m: 16, season: 'summer' },
  { name: 'Sahara (Tamanrasset)', lat: 22.785, lon: 5.5228, elevation_m: 1370, season: 'summer' },
  { name: 'Svalbard Arctic', lat: 78.2232, lon: 15.6267, elevation_m: 28, season: 'winter' },
  { name: 'Swiss Alps', lat: 46.5472, lon: 7.9821, elevation_m: 2450, season: 'winter' },
  { name: 'Singapore Equator', lat: 1.3521, lon: 103.8198, elevation_m: 15, season: 'summer' },
  { name: 'Everest Base', lat: 28.0026, lon: 86.8528, elevation_m: 5364, season: 'spring' },
]

const SEASONS: { id: EarthSeason; label: string }[] = [
  { id: 'spring', label: 'Spring' },
  { id: 'summer', label: 'Summer' },
  { id: 'autumn', label: 'Autumn' },
  { id: 'winter', label: 'Winter' },
]

function formatSolarHour(h: number): string {
  const wrapped = ((h % 24) + 24) % 24
  const hh = Math.floor(wrapped)
  const mm = Math.round((wrapped - hh) * 60) % 60
  return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`
}

export interface EarthThermalSectionProps {
  conditions: EarthThermalConditions
  syncing: boolean
  onSyncLocation: (params: {
    lat: number
    lon: number
    elevation_m?: number
    time_of_day_hours?: number
    season?: EarthSeason
    location_name?: string
  }) => Promise<void>
  onEditConditions: (patch: Partial<EarthThermalConditions>) => void
  onOpenGlobe: (initialQuery?: string) => void
}

export function EarthThermalSection({
  conditions,
  syncing,
  onSyncLocation,
  onEditConditions,
  onOpenGlobe,
}: EarthThermalSectionProps) {
  const [placeInput, setPlaceInput] = useState('')
  const [latDraft, setLatDraft] = useState(String(conditions.lat))
  const [lonDraft, setLonDraft] = useState(String(conditions.lon))

  const handleCoordinateSync = async (e: React.FormEvent) => {
    e.preventDefault()
    const raw = placeInput.trim()
    const coordMatch = raw.match(/^(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)$/)
    if (coordMatch) {
      const lat = Math.max(-90, Math.min(90, Number(coordMatch[1])))
      const lon = Math.max(-180, Math.min(180, Number(coordMatch[2])))
      setLatDraft(lat.toFixed(4))
      setLonDraft(lon.toFixed(4))
      await onSyncLocation({
        lat,
        lon,
        time_of_day_hours: conditions.time_of_day_hours,
        season: conditions.season,
        location_name: `${lat.toFixed(2)}°, ${lon.toFixed(2)}°`,
      })
      return
    }
    if (raw) {
      onOpenGlobe(raw)
      return
    }
    const lat = Math.max(-90, Math.min(90, Number(latDraft) || conditions.lat))
    const lon = Math.max(-180, Math.min(180, Number(lonDraft) || conditions.lon))
    await onSyncLocation({
      lat,
      lon,
      elevation_m: conditions.elevation_m,
      time_of_day_hours: conditions.time_of_day_hours,
      season: conditions.season,
      location_name: conditions.location_name,
    })
  }

  return (
    <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-1.5">
          <HugeiconsIcon icon={EarthIcon} className="size-3.5 shrink-0 text-cyan-400" />
          <span className="truncate text-[11px] font-semibold tracking-[0.06em] text-muted uppercase">
            Earth Location &amp; Thermal
          </span>
        </div>
        <span className="shrink-0 rounded-full border border-cyan-400/30 bg-cyan-500/12 px-2 py-0.5 font-mono text-[9.5px] text-cyan-300">
          {conditions.biome || conditions.source || 'ISA'}
        </span>
      </div>

      {/* Quick place or lat,lon bar */}
      <form onSubmit={handleCoordinateSync} className="flex gap-1.5">
        <input
          type="text"
          value={placeInput}
          onChange={(e) => setPlaceInput(e.target.value)}
          placeholder="City or lat, lon (e.g. 46.55, 7.98)"
          className="studio-input h-8 flex-1 text-[11.5px]"
        />
        <GlassButton
          type="submit"
          size="sm"
          material="tinted"
          disabled={syncing}
          className="h-8 bg-ink px-3 text-[11px] text-black"
          icon={<HugeiconsIcon icon={RefreshIcon} />}
          iconPosition="start"
        >
          {syncing ? 'Sync…' : 'Sync'}
        </GlassButton>
      </form>

      {/* Global climate quick-select chips */}
      <div className="flex flex-wrap gap-1">
        {EARTH_QUICK_PLACES.map((p) => {
          const isCurrent =
            Math.abs(conditions.lat - p.lat) < 0.05 && Math.abs(conditions.lon - p.lon) < 0.05
          return (
            <button
              key={p.name}
              type="button"
              disabled={syncing}
              onClick={() => {
                setLatDraft(p.lat.toFixed(4))
                setLonDraft(p.lon.toFixed(4))
                void onSyncLocation({
                  lat: p.lat,
                  lon: p.lon,
                  elevation_m: p.elevation_m,
                  time_of_day_hours: conditions.time_of_day_hours,
                  season: p.season,
                  location_name: p.name,
                })
              }}
              className={`cursor-pointer rounded-full border px-2 py-0.5 text-[10px] font-medium transition-colors ${
                isCurrent
                  ? 'border-accent bg-accent/18 text-accent'
                  : 'border-white/10 bg-white/[0.03] text-muted hover:border-white/25 hover:text-ink'
              }`}
            >
              {p.name}
            </button>
          )
        })}
      </div>

      {/* Coordinates + Elevation compact grid */}
      <div className="grid grid-cols-3 gap-1.5">
        <label className="flex flex-col gap-0.5 text-[10px] text-faint">
          Lat (°)
          <input
            type="number"
            step="0.01"
            min={-90}
            max={90}
            value={latDraft}
            onChange={(e) => setLatDraft(e.target.value)}
            onBlur={() => {
              const v = Number(latDraft)
              if (Number.isFinite(v)) onEditConditions({ lat: Math.max(-90, Math.min(90, v)) })
            }}
            className="studio-input h-7 px-2 font-mono text-[11px]"
          />
        </label>
        <label className="flex flex-col gap-0.5 text-[10px] text-faint">
          Lon (°)
          <input
            type="number"
            step="0.01"
            min={-180}
            max={180}
            value={lonDraft}
            onChange={(e) => setLonDraft(e.target.value)}
            onBlur={() => {
              const v = Number(lonDraft)
              if (Number.isFinite(v)) onEditConditions({ lon: Math.max(-180, Math.min(180, v)) })
            }}
            className="studio-input h-7 px-2 font-mono text-[11px]"
          />
        </label>
        <label className="flex flex-col gap-0.5 text-[10px] text-faint">
          Elev (m)
          <input
            type="number"
            step="50"
            min={-400}
            max={8850}
            value={Math.round(conditions.elevation_m)}
            onChange={(e) =>
              onEditConditions({ elevation_m: Number(e.target.value) || 0 })
            }
            className="studio-input h-7 px-2 font-mono text-[11px]"
          />
        </label>
      </div>

      {/* Season + Solar Time */}
      <SegmentedBar<EarthSeason>
        ariaLabel="Earth season"
        value={conditions.season}
        onChange={(season) => {
          onEditConditions({ season })
          void onSyncLocation({
            lat: conditions.lat,
            lon: conditions.lon,
            elevation_m: conditions.elevation_m,
            time_of_day_hours: conditions.time_of_day_hours,
            season,
            location_name: conditions.location_name,
          })
        }}
        options={SEASONS}
      />

      <RangeSlider
        label={`Solar Time (${formatSolarHour(conditions.time_of_day_hours)})`}
        size="sm"
        showValue={false}
        min={0}
        max={24}
        step={0.25}
        value={conditions.time_of_day_hours}
        onChange={(time_of_day_hours) => onEditConditions({ time_of_day_hours })}
      />

      {/* Core editable thermal parameters */}
      <div className="grid grid-cols-2 gap-2">
        <label className="flex flex-col gap-0.5 text-[10px] text-muted">
          Ambient Temp (°C)
          <input
            type="number"
            step="1"
            min={-60}
            max={60}
            value={Number(conditions.ambient_temp_c.toFixed(1))}
            onChange={(e) => onEditConditions({ ambient_temp_c: Number(e.target.value) || 0 })}
            className="studio-input h-8 font-mono text-[11.5px]"
          />
        </label>
        <label className="flex flex-col gap-0.5 text-[10px] text-muted">
          Solar Irradiance (W/m²)
          <input
            type="number"
            step="25"
            min={0}
            max={1350}
            value={Math.round(conditions.solar_irradiance_wm2)}
            onChange={(e) =>
              onEditConditions({
                solar_irradiance_wm2: Math.max(0, Math.min(1350, Number(e.target.value) || 0)),
              })
            }
            className="studio-input h-8 font-mono text-[11.5px]"
          />
        </label>
        <label className="flex flex-col gap-0.5 text-[10px] text-muted">
          Humidity (%)
          <input
            type="number"
            step="5"
            min={0}
            max={100}
            value={Math.round(conditions.humidity_pct)}
            onChange={(e) =>
              onEditConditions({
                humidity_pct: Math.max(0, Math.min(100, Number(e.target.value) || 0)),
              })
            }
            className="studio-input h-8 font-mono text-[11.5px]"
          />
        </label>
        <label className="flex flex-col gap-0.5 text-[10px] text-muted">
          Wind Speed (m/s)
          <input
            type="number"
            step="0.5"
            min={0}
            max={40}
            value={Number(conditions.wind_speed_mps.toFixed(1))}
            onChange={(e) =>
              onEditConditions({
                wind_speed_mps: Math.max(0, Number(e.target.value) || 0),
              })
            }
            className="studio-input h-8 font-mono text-[11.5px]"
          />
        </label>
      </div>

      {/* Derived Atmospheric Density & Pressure */}
      <CollapsibleSection
        title="Air Density, Pressure & Albedo"
        subtitle={`ρ ${formatNum(conditions.air_density_kgm3, 3)} kg/m³ · ${Math.round(conditions.pressure_hpa)} hPa`}
      >
        <div className="grid grid-cols-3 gap-1.5">
          <label className="flex flex-col gap-0.5 text-[10px] text-muted">
            ρ (kg/m³)
            <input
              type="number"
              step="0.01"
              min={0.3}
              max={1.6}
              value={Number(conditions.air_density_kgm3.toFixed(3))}
              onChange={(e) =>
                onEditConditions({ air_density_kgm3: Math.max(0.1, Number(e.target.value) || 1.225) })
              }
              className="studio-input h-7 px-1.5 font-mono text-[10.5px]"
            />
          </label>
          <label className="flex flex-col gap-0.5 text-[10px] text-muted">
            hPa
            <input
              type="number"
              step="5"
              min={300}
              max={1080}
              value={Math.round(conditions.pressure_hpa)}
              onChange={(e) =>
                onEditConditions({ pressure_hpa: Math.max(300, Number(e.target.value) || 1013) })
              }
              className="studio-input h-7 px-1.5 font-mono text-[10.5px]"
            />
          </label>
          <label className="flex flex-col gap-0.5 text-[10px] text-muted">
            Albedo
            <input
              type="number"
              step="0.05"
              min={0.05}
              max={0.95}
              value={Number(conditions.albedo.toFixed(2))}
              onChange={(e) =>
                onEditConditions({
                  albedo: Math.max(0.05, Math.min(0.95, Number(e.target.value) || 0.25)),
                })
              }
              className="studio-input h-7 px-1.5 font-mono text-[10.5px]"
            />
          </label>
        </div>
        <div className="flex items-center gap-1.5 text-[10px] text-faint">
          <HugeiconsIcon icon={Sun03Icon} className="size-3.5 text-amber-400" />
          <span>Air density scales rotor thrust; temp + solar feed drone thermal nodes.</span>
        </div>
      </CollapsibleSection>
    </div>
  )
}
