import { useRef, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  Alert02Icon,
  Delete02Icon,
  FlashIcon,
  Globe02Icon,
  PlusSignIcon,
  Upload01Icon,
} from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { GlassSelect } from '@/components/liquid-glass/glass-select'
import { RangeSlider } from '@/components/liquid-glass/controls/RangeSlider'
import { Switch } from '@/components/liquid-glass/controls/Switch'
import { toast } from '@/components/liquid-glass/glass-toast'
import { api } from '@/lib/api'
import { formatNum } from '@/lib/utils'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type {
  EnvSource,
  EnvironmentSpec,
  IncidentSpec,
  IncidentType,
  TriggerMode,
  WeatherType,
} from '@/types/dronelab'

const SOURCE_OPTIONS = [
  { value: 'real_world_map', label: 'Real-World Map (AWS + OSM)' },
  { value: 'preset', label: 'Preset Biome' },
  { value: 'imported_3d', label: '3D Scene Import' },
  { value: 'ai_generated', label: 'AI Scenario' },
]

const WEATHER_OPTIONS = [
  { value: 'clear', label: 'Clear Sky' },
  { value: 'overcast', label: 'Overcast' },
  { value: 'fog', label: 'Dense Fog' },
  { value: 'rain', label: 'Rain & Shear' },
  { value: 'night', label: 'Night Ops' },
]

const INCIDENT_TYPE_OPTIONS: { value: IncidentType; label: string }[] = [
  { value: 'dropped_object', label: 'Dropped Object (Bottle)' },
  { value: 'bird_strike', label: 'Bird Strike Intercept' },
  { value: 'projectile_bullet', label: 'Projectile / Bullet' },
  { value: 'wind_gust', label: 'Wind Microburst Gust' },
  { value: 'moving_obstacle', label: 'Moving Obstacle' },
  { value: 'motor_failure', label: 'Motor / ESC Failure' },
  { value: 'gps_jamming', label: 'GPS Jamming' },
]

const TRIGGER_MODE_OPTIONS: { value: TriggerMode; label: string }[] = [
  { value: 'manual', label: 'Manual Trigger' },
  { value: 'time_s', label: 'Time (s)' },
  { value: 'proximity_m', label: 'Proximity (m)' },
  { value: 'random_interval', label: 'Random Interval' },
]

const MATERIAL_OPTIONS = [
  { value: 'asphalt', label: 'Asphalt' },
  { value: 'concrete', label: 'Concrete' },
  { value: 'grass', label: 'Grass' },
  { value: 'sand', label: 'Sand' },
  { value: 'rock', label: 'Alpine Rock' },
  { value: 'ice', label: 'Ice / Snow' },
]

export function EnvironmentPanel() {
  const env = useDroneLabStore((s) => s.env)
  const presets = useDroneLabStore((s) => s.presets)
  const setEnv = useDroneLabStore((s) => s.setEnv)
  const saveEnv = useDroneLabStore((s) => s.saveEnv)
  const setMapPickerOpen = useDroneLabStore((s) => s.setMapPickerOpen)
  const triggerIncidentLive = useDroneLabStore((s) => s.triggerIncidentLive)

  const [subTab, setSubTab] = useState<'world' | 'physics' | 'incidents'>('world')
  const [saving, setSaving] = useState(false)
  const [uploadingWorld, setUploadingWorld] = useState(false)
  const [newIncType, setNewIncType] = useState<IncidentType>('bird_strike')
  const worldFileRef = useRef<HTMLInputElement>(null)

  const commitEnv = async (next: EnvironmentSpec, label = 'Environment updated') => {
    setEnv(next)
    setSaving(true)
    try {
      await saveEnv(next)
      toast.success(label, { description: next.name })
    } catch (err) {
      toast.error('Failed to save environment', {
        description: err instanceof Error ? err.message : String(err),
      })
    } finally {
      setSaving(false)
    }
  }

  const handleWorldUpload = async (file: File) => {
    setUploadingWorld(true)
    try {
      const updated = await api.uploadEnv3D(file)
      setEnv(updated)
      toast.success('3D world imported', { description: file.name })
    } catch (err) {
      toast.error('World upload failed', {
        description: err instanceof Error ? err.message : String(err),
      })
    } finally {
      setUploadingWorld(false)
    }
  }

  const addIncident = () => {
    const label = INCIDENT_TYPE_OPTIONS.find((o) => o.value === newIncType)?.label ?? newIncType
    const inc: IncidentSpec = {
      id: `inc_${Date.now().toString(36)}`,
      name: label,
      type: newIncType,
      enabled: true,
      trigger_mode: 'random_interval',
      trigger_value: 8.0,
      spawn_offset_m: newIncType === 'dropped_object' ? [2, 1, 14] : [14, 3, 2],
      velocity_mps:
        newIncType === 'projectile_bullet'
          ? [-42, 0, 0]
          : newIncType === 'bird_strike'
            ? [-12, -2, -0.5]
            : [0, 0, -2],
      mass_kg: newIncType === 'projectile_bullet' ? 0.02 : newIncType === 'dropped_object' ? 0.6 : 0.45,
      radius_m: newIncType === 'projectile_bullet' ? 0.08 : newIncType === 'moving_obstacle' ? 1.2 : 0.35,
      target_drone: true,
      randomize: true,
      motor_index: newIncType === 'motor_failure' ? 0 : null,
      gust_mps: newIncType === 'wind_gust' ? [12, -6, -3] : null,
      duration_s: newIncType === 'gps_jamming' ? 6.0 : 4.0,
    }
    commitEnv({ ...env, incidents: [...env.incidents, inc] }, 'Incident added')
  }

  const updateIncident = (id: string, patch: Partial<IncidentSpec>) => {
    setEnv({
      ...env,
      incidents: env.incidents.map((i) => (i.id === id ? { ...i, ...patch } : i)),
    })
  }

  const removeIncident = (id: string) => {
    commitEnv({ ...env, incidents: env.incidents.filter((i) => i.id !== id) }, 'Incident removed')
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <h2 className="truncate text-[15px] font-semibold text-white">{env.name}</h2>
          <p className="mt-0.5 truncate text-[12px] text-neutral-400">
            {env.source.replace(/_/g, ' ')} · {env.weather}
          </p>
        </div>
        <GlassButton
          size="sm"
          material="tinted"
          onClick={() => setMapPickerOpen(true)}
          className="bg-emerald-600 text-white"
          icon={<HugeiconsIcon icon={Globe02Icon} />}
          iconPosition="start"
        >
          Globe
        </GlassButton>
      </div>

      {/* Sub-navigation */}
      <div className="grid grid-cols-3 gap-1 rounded-xl border border-white/10 bg-white/[0.03] p-1">
        {(
          [
            ['world', 'Terrain'],
            ['physics', 'Physics'],
            ['incidents', `Incidents (${env.incidents.length})`],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setSubTab(id)}
            className={`h-7 cursor-pointer rounded-lg text-[12px] font-medium transition-colors ${
              subTab === id
                ? 'bg-[#3291ff] text-white'
                : 'text-neutral-400 hover:bg-white/[0.06] hover:text-white'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* SUBTAB: WORLD / MAP / PRESETS */}
      {subTab === 'world' && (
        <div className="flex flex-col gap-3">
          <GlassSelect
            label="Environment Source"
            className="w-full"
            value={env.source}
            onValueChange={(val) => {
              if (!val) return
              setEnv({ ...env, source: val as EnvSource })
            }}
            options={SOURCE_OPTIONS}
          />

          <GlassButton
            size="md"
            material="tinted"
            onClick={() => setMapPickerOpen(true)}
            className="w-full bg-emerald-600 text-white"
            icon={<HugeiconsIcon icon={Globe02Icon} />}
            iconPosition="start"
          >
            Open 3D Globe &amp; Map Area Picker
          </GlassButton>

          {/* Geography Summary */}
          <div className="grid grid-cols-4 gap-1.5">
            <div className="studio-section rounded-xl p-2 text-center">
              <div className="text-[10px] text-neutral-500 uppercase">Bldg</div>
              <div className="text-[13px] font-semibold text-white">{env.buildings.length}</div>
            </div>
            <div className="studio-section rounded-xl p-2 text-center">
              <div className="text-[10px] text-neutral-500 uppercase">Trees</div>
              <div className="text-[13px] font-semibold text-emerald-400">{env.trees.length}</div>
            </div>
            <div className="studio-section rounded-xl p-2 text-center">
              <div className="text-[10px] text-neutral-500 uppercase">Water</div>
              <div className="text-[13px] font-semibold text-cyan-400">{env.water_zones.length}</div>
            </div>
            <div className="studio-section rounded-xl p-2 text-center">
              <div className="text-[10px] text-neutral-500 uppercase">ΔElev</div>
              <div className="text-[13px] font-semibold text-amber-300">
                {formatNum(env.terrain.max_height_m - env.terrain.min_height_m, 0)}m
              </div>
            </div>
          </div>

          {env.geo_bbox && (
            <div className="studio-section rounded-xl p-2.5 text-[11px] text-neutral-300">
              <div className="font-semibold text-emerald-400">{env.geo_bbox.location_name}</div>
              <div className="mt-0.5 font-mono text-neutral-400">
                {formatNum(env.geo_bbox.center_lat, 4)}°, {formatNum(env.geo_bbox.center_lon, 4)}° · z
                {env.geo_bbox.zoom}
              </div>
            </div>
          )}

          {/* Weather Selector */}
          <GlassSelect
            label="Atmosphere & Weather"
            className="w-full"
            value={env.weather}
            onValueChange={(val) => {
              if (!val) return
              commitEnv({ ...env, weather: val as WeatherType }, 'Weather updated')
            }}
            options={WEATHER_OPTIONS}
          />

          {/* Preset Biomes */}
          <div className="flex flex-col gap-1.5">
            <span className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
              Preset Biomes ({presets.length})
            </span>
            <div className="flex flex-col gap-1.5">
              {presets.map((p) => {
                const active = p.id === env.id
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => commitEnv(p, 'Loaded biome preset')}
                    className={`cursor-pointer rounded-xl border p-2.5 text-left transition-all ${
                      active
                        ? 'border-[#3291ff] bg-[#3291ff]/12'
                        : 'border-white/8 bg-white/[0.02] hover:border-white/20 hover:bg-white/[0.05]'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-[13px] font-medium text-white">{p.name}</span>
                      <span className="text-[10px] text-neutral-500 uppercase">{p.weather}</span>
                    </div>
                    <p className="mt-0.5 line-clamp-2 text-[11px] text-neutral-400">
                      {p.description}
                    </p>
                  </button>
                )
              })}
            </div>
          </div>

          {/* 3D World Import */}
          <div className="studio-section flex items-center justify-between gap-2 rounded-xl p-3">
            <div className="min-w-0">
              <div className="text-[12px] font-semibold text-white">Import 3D Environment</div>
              <div className="text-[11px] text-neutral-400">GLB, GLTF, OBJ, STL mesh world</div>
            </div>
            <GlassButton
              size="sm"
              material="tinted"
              disabled={uploadingWorld}
              onClick={() => worldFileRef.current?.click()}
              className="bg-[#1e2636] text-white"
              icon={<HugeiconsIcon icon={Upload01Icon} />}
              iconPosition="start"
            >
              {uploadingWorld ? 'Loading' : 'Upload'}
            </GlassButton>
            <input
              ref={worldFileRef}
              type="file"
              className="hidden"
              accept=".glb,.gltf,.obj,.stl,.ply"
              onChange={(e) => {
                const file = e.target.files?.[0]
                if (file) handleWorldUpload(file)
                e.target.value = ''
              }}
            />
          </div>
        </div>
      )}

      {/* SUBTAB: PHYSICS PARAMS */}
      {subTab === 'physics' && (
        <div className="flex flex-col gap-3">
          <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
            <div className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
              Gravity &amp; Atmosphere
            </div>
            <RangeSlider
              label="Gravity (m/s²)"
              size="sm"
              min={1.62}
              max={20}
              step={0.05}
              value={env.physics.gravity_mps2}
              onChange={(v) => setEnv({ ...env, physics: { ...env.physics, gravity_mps2: v } })}
            />
            <RangeSlider
              label="Air Density (kg/m³)"
              size="sm"
              min={0.1}
              max={3.0}
              step={0.02}
              value={env.physics.air_density_kgm3}
              onChange={(v) =>
                setEnv({ ...env, physics: { ...env.physics, air_density_kgm3: v } })
              }
            />
            <div className="grid grid-cols-3 gap-1.5">
              <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                Temp (°C)
                <input
                  type="number"
                  value={env.physics.temperature_c}
                  onChange={(e) =>
                    setEnv({
                      ...env,
                      physics: { ...env.physics, temperature_c: Number(e.target.value) || 0 },
                    })
                  }
                  className="studio-input h-8 text-[11px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                hPa
                <input
                  type="number"
                  value={env.physics.pressure_hpa}
                  onChange={(e) =>
                    setEnv({
                      ...env,
                      physics: { ...env.physics, pressure_hpa: Number(e.target.value) || 1013 },
                    })
                  }
                  className="studio-input h-8 text-[11px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                Humidity %
                <input
                  type="number"
                  value={env.physics.humidity_pct}
                  onChange={(e) =>
                    setEnv({
                      ...env,
                      physics: { ...env.physics, humidity_pct: Number(e.target.value) || 0 },
                    })
                  }
                  className="studio-input h-8 text-[11px]"
                />
              </label>
            </div>
          </div>

          <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
            <div className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
              3D Wind &amp; Dryden Turbulence
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              {(['X', 'Y', 'Z'] as const).map((axis, i) => (
                <label key={axis} className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                  Wind {axis} (m/s)
                  <input
                    type="number"
                    step="0.5"
                    value={env.physics.wind_mps[i]}
                    onChange={(e) => {
                      const wind = [...env.physics.wind_mps] as [number, number, number]
                      wind[i] = Number(e.target.value) || 0
                      setEnv({ ...env, physics: { ...env.physics, wind_mps: wind } })
                    }}
                    className="studio-input h-8 text-[11px]"
                  />
                </label>
              ))}
            </div>
            <RangeSlider
              label="Turbulence Intensity"
              size="sm"
              min={0}
              max={1}
              step={0.05}
              value={env.physics.turbulence_intensity}
              onChange={(v) =>
                setEnv({ ...env, physics: { ...env.physics, turbulence_intensity: v } })
              }
            />
            <div className="flex flex-col gap-2">
              <Switch
                size="sm"
                label="Ground Effect"
                checked={env.physics.ground_effect_enabled}
                onChange={(checked) =>
                  setEnv({ ...env, physics: { ...env.physics, ground_effect_enabled: checked } })
                }
              />
              <Switch
                size="sm"
                label="Vortex Ring State"
                checked={env.physics.vortex_ring_enabled}
                onChange={(checked) =>
                  setEnv({ ...env, physics: { ...env.physics, vortex_ring_enabled: checked } })
                }
              />
            </div>
          </div>

          <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
            <div className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
              Surface Friction &amp; Water
            </div>
            <GlassSelect
              label="Ground Material"
              className="w-full"
              value={env.physics.ground_material}
              onValueChange={(val) => {
                if (!val) return
                setEnv({ ...env, physics: { ...env.physics, ground_material: val } })
              }}
              options={MATERIAL_OPTIONS}
            />
            <RangeSlider
              label="Static Friction (μ_s)"
              size="sm"
              min={0.05}
              max={1.5}
              step={0.05}
              value={env.physics.ground_friction_static}
              onChange={(v) =>
                setEnv({ ...env, physics: { ...env.physics, ground_friction_static: v } })
              }
            />
            <RangeSlider
              label="Dynamic Friction (μ_d)"
              size="sm"
              min={0.05}
              max={1.2}
              step={0.05}
              value={env.physics.ground_friction_dynamic}
              onChange={(v) =>
                setEnv({ ...env, physics: { ...env.physics, ground_friction_dynamic: v } })
              }
            />
            <Switch
              size="sm"
              label="Enable Water Physics"
              checked={env.physics.water_enabled}
              onChange={(checked) =>
                setEnv({ ...env, physics: { ...env.physics, water_enabled: checked } })
              }
            />
            {env.physics.water_enabled && (
              <div className="grid grid-cols-2 gap-2">
                <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                  Water Level (m)
                  <input
                    type="number"
                    step="0.5"
                    value={env.physics.water_level_m}
                    onChange={(e) =>
                      setEnv({
                        ...env,
                        physics: { ...env.physics, water_level_m: Number(e.target.value) || 0 },
                      })
                    }
                    className="studio-input h-8 text-[11px]"
                  />
                </label>
                <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                  Density (kg/m³)
                  <input
                    type="number"
                    value={env.physics.water_density_kgm3}
                    onChange={(e) =>
                      setEnv({
                        ...env,
                        physics: {
                          ...env.physics,
                          water_density_kgm3: Number(e.target.value) || 1000,
                        },
                      })
                    }
                    className="studio-input h-8 text-[11px]"
                  />
                </label>
              </div>
            )}
          </div>

          <GlassButton
            size="md"
            material="tinted"
            disabled={saving}
            onClick={() => commitEnv(env, 'Physics applied live')}
            className="w-full bg-[#3291ff] text-white"
          >
            {saving ? 'Applying...' : 'Apply World Physics'}
          </GlassButton>
        </div>
      )}

      {/* SUBTAB: DYNAMIC INCIDENTS */}
      {subTab === 'incidents' && (
        <div className="flex flex-col gap-3">
          <div className="flex items-end gap-2">
            <GlassSelect
              label="Add Hazard / Incident"
              className="flex-1"
              value={newIncType}
              onValueChange={(val) => {
                if (val) setNewIncType(val as IncidentType)
              }}
              options={INCIDENT_TYPE_OPTIONS}
            />
            <GlassButton
              size="lg"
              material="tinted"
              aria-label="Add incident"
              onClick={addIncident}
              className="w-12 !px-0 bg-[#3291ff] text-white"
            >
              <HugeiconsIcon icon={PlusSignIcon} />
            </GlassButton>
          </div>

          <div className="flex flex-col gap-2">
            {env.incidents.map((inc) => (
              <div key={inc.id} className="studio-section flex flex-col gap-2 rounded-xl p-3">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2">
                    <HugeiconsIcon icon={Alert02Icon} className="size-3.5 shrink-0 text-amber-400" />
                    <span className="truncate text-[13px] font-medium text-white">{inc.name}</span>
                  </div>
                  <Switch
                    size="sm"
                    label=""
                    checked={inc.enabled}
                    onChange={(checked) => updateIncident(inc.id, { enabled: checked })}
                  />
                </div>

                <div className="grid grid-cols-2 gap-1.5">
                  <select
                    value={inc.trigger_mode}
                    onChange={(e) =>
                      updateIncident(inc.id, { trigger_mode: e.target.value as TriggerMode })
                    }
                    className="studio-input h-8 text-[11px]"
                  >
                    {TRIGGER_MODE_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                  <input
                    type="number"
                    step="0.5"
                    aria-label="Trigger value"
                    value={inc.trigger_value}
                    onChange={(e) =>
                      updateIncident(inc.id, { trigger_value: Number(e.target.value) || 0 })
                    }
                    className="studio-input h-8 text-[11px]"
                    title="Trigger value (s or m)"
                  />
                </div>

                <div className="flex items-center gap-2 pt-0.5">
                  <GlassButton
                    size="sm"
                    material="tinted"
                    onClick={async () => {
                      await triggerIncidentLive(inc)
                      toast(`Triggered: ${inc.name}`)
                    }}
                    className="flex-1 bg-[#d97706] text-white"
                    icon={<HugeiconsIcon icon={FlashIcon} />}
                    iconPosition="start"
                  >
                    Trigger Now
                  </GlassButton>
                  <GlassButton
                    size="sm"
                    material="tinted"
                    aria-label={`Delete ${inc.name}`}
                    onClick={() => removeIncident(inc.id)}
                    className="w-8 !px-0 bg-[#2a1720] text-rose-300"
                  >
                    <HugeiconsIcon icon={Delete02Icon} />
                  </GlassButton>
                </div>
              </div>
            ))}

            {env.incidents.length === 0 && (
              <div className="studio-section rounded-xl p-5 text-center text-[12px] text-neutral-500">
                No dynamic incidents configured. Add Bird Strike, Dropped Bottle, Bullet, or Gust above.
              </div>
            )}
          </div>

          {env.incidents.length > 0 && (
            <GlassButton
              size="md"
              material="tinted"
              disabled={saving}
              onClick={() => commitEnv(env, 'Incident profile saved')}
              className="w-full bg-[#1e2636] text-white"
            >
              Save Incident Profile
            </GlassButton>
          )}
        </div>
      )}
    </div>
  )
}
