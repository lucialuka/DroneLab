import { useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  Alert02Icon,
  Delete02Icon,
  FlashIcon,
  Globe02Icon,
  PlusSignIcon,
} from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { GlassSelect } from '@/components/liquid-glass/glass-select'
import { RangeSlider } from '@/components/liquid-glass/controls/RangeSlider'
import { Switch } from '@/components/liquid-glass/controls/Switch'
import { OceanControls } from './MarineControls'
import { EarthThermalSection } from './EarthThermalSection'
import { ImportCadCard } from './ImportCadCard'
import {
  CollapsibleSection,
  InlineNotice,
  MetricTile,
  SegmentedBar,
} from './PanelPrimitives'
import { api } from '@/lib/api'
import { formatNum } from '@/lib/utils'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type {
  CourseBuildRequest,
  CourseType,
  EarthSeason,
  EarthThermalConditions,
  EnvironmentSpec,
  IncidentSpec,
  IncidentType,
  TriggerMode,
  WeatherType,
} from '@/types/dronelab'

type WorldTab = 'location' | 'hazards' | 'course'

interface BathymetrySummaryLike {
  has_marine?: boolean
  sea_level_z?: number
  min_depth_m?: number
  max_depth_m?: number
  mean_depth_m?: number
  ocean_fraction?: number
  domain?: string
  water_temp_c?: number
  regional_status?: 'used' | 'no_coverage' | 'unavailable'
  regional_cell_m?: [number, number]
  regional_coverage?: number
}

interface UrbanProfileSummaryLike {
  building_count?: number
  max_building_height_m?: number
  density_per_km2?: number
  has_bridges?: boolean
  bridge_count?: number
  drivable_road_km?: number
  walkable_path_km?: number
  complexity_tier?: string
}

function getEnvBathymetry(
  env: EnvironmentSpec,
  scene: { bathymetry?: BathymetrySummaryLike | null } | null,
): BathymetrySummaryLike | null {
  const meta = env.source_metadata
  if (meta && typeof meta === 'object' && meta.bathymetry && typeof meta.bathymetry === 'object') {
    return meta.bathymetry as BathymetrySummaryLike
  }
  return scene?.bathymetry ?? null
}

function getEnvUrbanProfile(
  env: EnvironmentSpec,
  scene: { urban_profile?: UrbanProfileSummaryLike | null } | null,
): UrbanProfileSummaryLike | null {
  if (scene?.urban_profile) return scene.urban_profile
  const meta = env.source_metadata
  if (
    meta &&
    typeof meta === 'object' &&
    meta.urban_profile &&
    typeof meta.urban_profile === 'object'
  ) {
    return meta.urban_profile as UrbanProfileSummaryLike
  }
  return null
}

function formatComplexityTier(tier?: string): string {
  const raw = String(tier ?? 'urban').toLowerCase()
  return raw.replace(/_/g, ' ').replace(/\b\w/g, (ch) => ch.toUpperCase())
}

const WEATHER_OPTIONS = [
  { value: 'clear', label: 'Clear Sky' },
  { value: 'overcast', label: 'Overcast' },
  { value: 'fog', label: 'Dense Fog' },
  { value: 'rain', label: 'Rain & Shear' },
  { value: 'night', label: 'Night Ops' },
]

const INCIDENT_TYPE_OPTIONS: { value: IncidentType; label: string }[] = [
  { value: 'fish_school', label: 'School of fish' },
  { value: 'current_surge', label: 'Current surge' },
  { value: 'bird_strike', label: 'Bird Strike Intercept' },
  { value: 'wind_gust', label: 'Wind Microburst Gust' },
  { value: 'motor_failure', label: 'Motor / ESC Failure' },
  { value: 'dropped_object', label: 'Dropped Object' },
  { value: 'moving_obstacle', label: 'Moving Obstacle' },
  { value: 'gps_jamming', label: 'GPS Jamming' },
  { value: 'projectile_bullet', label: 'High-Speed Projectile' },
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

const COURSE_TYPE_OPTIONS: { value: CourseType; label: string }[] = [
  { value: 'pillars', label: 'Pillars Field' },
  { value: 'slalom', label: 'Slalom Gates' },
  { value: 'corridor', label: 'Obstacle Corridor' },
  { value: 'urban_canyon', label: 'Urban Canyon' },
]

export function EnvironmentPanel() {
  const env = useDroneLabStore((s) => s.env)
  const presets = useDroneLabStore((s) => s.presets)
  const setEnv = useDroneLabStore((s) => s.setEnv)
  const saveEnv = useDroneLabStore((s) => s.saveEnv)
  const earthThermal = useDroneLabStore((s) => s.earthThermal)
  const setEarthThermal = useDroneLabStore((s) => s.setEarthThermal)
  const fetchEarthThermal = useDroneLabStore((s) => s.fetchEarthThermal)
  const setMapPickerOpen = useDroneLabStore((s) => s.setMapPickerOpen)
  const setPickerInitialQuery = useDroneLabStore((s) => s.setPickerInitialQuery)
  const setActiveStage = useDroneLabStore((s) => s.setActiveStage)
  const triggerIncidentLive = useDroneLabStore((s) => s.triggerIncidentLive)
  const buildCourseEnv = useDroneLabStore((s) => s.buildCourseEnv)
  const addObstacle = useDroneLabStore((s) => s.addObstacle)
  const updateObstacle = useDroneLabStore((s) => s.updateObstacle)
  const removeObstacle = useDroneLabStore((s) => s.removeObstacle)
  const setSpawnPosition = useDroneLabStore((s) => s.setSpawnPosition)
  const addWaypoint = useDroneLabStore((s) => s.addWaypoint)
  const moveWaypoint = useDroneLabStore((s) => s.moveWaypoint)
  const removeWaypoint = useDroneLabStore((s) => s.removeWaypoint)

  const realWorldScene = useDroneLabStore((s) => s.realWorldScene)
  const recentRealWorldScenes = useDroneLabStore((s) => s.recentRealWorldScenes)
  const loadRealWorldScene = useDroneLabStore((s) => s.loadRealWorldScene)
  const clearRealWorldScene = useDroneLabStore((s) => s.clearRealWorldScene)
  const showCollisionOverlay = useDroneLabStore((s) => s.showCollisionOverlay)
  const toggleCollisionOverlay = useDroneLabStore((s) => s.toggleCollisionOverlay)

  const [tab, setTab] = useState<WorldTab>('location')
  const [saving, setSaving] = useState(false)
  const [syncingThermal, setSyncingThermal] = useState(false)
  const [importingWorld, setImportingWorld] = useState(false)
  const [loadingSceneId, setLoadingSceneId] = useState<string | null>(null)
  const [buildingCourse, setBuildingCourse] = useState(false)
  const [newIncType, setNewIncType] = useState<IncidentType>('bird_strike')
  const [courseReq, setCourseReq] = useState<CourseBuildRequest>({
    course_type: 'pillars',
    num_obstacles: 12,
    area_size_m: 120,
    min_height_m: 6,
    max_height_m: 24,
    seed: 42,
    include_trees: false,
    add_waypoints: true,
  })
  const [notice, setNotice] = useState<{ kind: 'success' | 'error'; text: string } | null>(null)

  const commitEnv = async (next: EnvironmentSpec, label = 'World updated', silent = false) => {
    setEnv(next)
    setSaving(true)
    if (!silent) setNotice(null)
    try {
      await saveEnv(next)
      if (!silent) setNotice({ kind: 'success', text: `${label} · ${next.name}` })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Failed to save world: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setSaving(false)
    }
  }

  const updatePhysics = (patch: Partial<EnvironmentSpec['physics']>) => {
    setEnv({ ...env, physics: { ...env.physics, ...patch } })
  }

  const handleSyncEarthLocation = async (params: {
    lat: number
    lon: number
    elevation_m?: number
    time_of_day_hours?: number
    season?: EarthSeason
    location_name?: string
  }) => {
    setSyncingThermal(true)
    setNotice(null)
    try {
      const resolved = await fetchEarthThermal(params)
      const latestEnv = useDroneLabStore.getState().env
      await saveEnv(latestEnv).catch(() => {})
      setNotice({
        kind: 'success',
        text: `Earth thermal synced · ${resolved.location_name} (${resolved.ambient_temp_c}°C, ${resolved.solar_irradiance_wm2} W/m²)`,
      })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Thermal sync failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setSyncingThermal(false)
    }
  }

  const handleEditEarthConditions = (patch: Partial<EarthThermalConditions>) => {
    setEarthThermal({ ...earthThermal, ...patch })
  }

  const handleOpenGlobe = (initialQuery?: string) => {
    if (initialQuery?.trim()) setPickerInitialQuery(initialQuery.trim())
    setMapPickerOpen(true)
  }

  const handleLoadCachedScene = async (sceneId: string, name: string) => {
    setLoadingSceneId(sceneId)
    setNotice(null)
    try {
      const scene = await loadRealWorldScene(sceneId)
      void fetchEarthThermal({
        lat: scene.origin.lat,
        lon: scene.origin.lon,
        elevation_m: scene.origin.alt_m,
        time_of_day_hours: earthThermal.time_of_day_hours,
        season: earthThermal.season,
        location_name: scene.name,
      })
      setActiveStage('world')
      setNotice({ kind: 'success', text: `Real-world scene loaded · ${name}` })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Failed to load scene: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setLoadingSceneId(null)
    }
  }

  const handleWorldMeshImport = async (file: File) => {
    setImportingWorld(true)
    setNotice(null)
    try {
      const updated = await api.uploadEnv3D(file)
      clearRealWorldScene()
      setEnv(updated)
      setActiveStage('world')
      setNotice({ kind: 'success', text: `3D world imported · ${file.name}` })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Import failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setImportingWorld(false)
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
    if (newIncType === 'fish_school') Object.assign(inc, {
      velocity_mps: [-.45, 1, 0], spawn_offset_m: [3, -4, -.6], target_drone: false, randomize: false, duration_s: 10,
    })
    if (newIncType === 'current_surge') inc.gust_mps = [.5, .1, 0]
    void commitEnv({ ...env, incidents: [...env.incidents, inc] }, 'Hazard added')
  }

  const updateIncident = (id: string, patch: Partial<IncidentSpec>, persist = false) => {
    const nextEnv: EnvironmentSpec = {
      ...env,
      incidents: env.incidents.map((i) => (i.id === id ? { ...i, ...patch } : i)),
    }
    if (persist) void commitEnv(nextEnv, 'Hazard updated', true)
    else setEnv(nextEnv)
  }

  const handleGenerateCourse = async () => {
    setBuildingCourse(true)
    setNotice(null)
    try {
      const built = await buildCourseEnv(courseReq)
      setActiveStage('world')
      setNotice({
        kind: 'success',
        text: `Course built · ${built.buildings?.length ?? 0} obstacles · ${built.waypoints?.length ?? 0} waypoints`,
      })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Course build failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setBuildingCourse(false)
    }
  }

  const windMag = Math.hypot(
    env.physics.wind_mps?.[0] ?? 0,
    env.physics.wind_mps?.[1] ?? 0,
    env.physics.wind_mps?.[2] ?? 0,
  )
  const activeBathymetry = getEnvBathymetry(env, realWorldScene)
  const showMarineCard = Boolean(activeBathymetry?.has_marine) || env.id === 'deep_sea_trench'
  const activeUrbanProfile = getEnvUrbanProfile(env, realWorldScene)
  const showUrbanCard = Boolean(activeUrbanProfile) || env.id === 'metropolis_av_district'

  return (
    <div className="flex flex-col gap-3.5">
      <button
        type="button"
        onClick={() => handleOpenGlobe()}
        aria-label="Select on 3D Globe"
        className="studio-glass group flex min-h-17 w-full cursor-pointer items-center gap-3 rounded-2xl border border-emerald-500/35 px-4 py-3 text-left text-ink transition-colors hover:border-emerald-400/70"
      >
        <span className="flex size-10 shrink-0 items-center justify-center rounded-xl bg-go text-go-ink">
          <HugeiconsIcon icon={Globe02Icon} className="size-6" />
        </span>
        <span className="min-w-0 flex-1">
          <span className="block font-serif-display text-[19px] leading-tight">Select on 3D Globe</span>
          <span className="mt-1 block text-xs text-muted">Choose an area to load into the simulator</span>
        </span>
        <span aria-hidden className="text-ink/70">→</span>
      </button>

      {/* Active World Header */}
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 flex-1">
          <h2 className="truncate text-[15px] font-semibold tracking-[-0.015em] text-ink">
            {env.name}
          </h2>
          <p className="mt-0.5 truncate text-[11.5px] text-muted">
            {realWorldScene ? 'Real-World 3D GIS' : env.source.replace(/_/g, ' ')} · {env.weather}
          </p>
        </div>
      </div>

      {/* 4-Tile Atmospheric & Thermal Summary */}
      <div className="grid grid-cols-4 gap-1.5">
        <MetricTile
          label="Temp"
          value={`${formatNum(env.physics.temperature_c, 0)}°C`}
          tone={
            env.physics.temperature_c >= 38
              ? 'danger'
              : env.physics.temperature_c <= 0
                ? 'accent'
                : 'default'
          }
          onClick={() => setTab('location')}
        />
        <MetricTile
          label="Solar"
          value={`${Math.round(earthThermal.solar_irradiance_wm2)}`}
          sub="W/m²"
          onClick={() => setTab('location')}
        />
        <MetricTile
          label="Wind"
          value={`${formatNum(windMag, 1)}`}
          sub="m/s"
          tone={windMag >= 10 ? 'warn' : 'default'}
          onClick={() => setTab('hazards')}
        />
        <MetricTile
          label="Air ρ"
          value={formatNum(env.physics.air_density_kgm3, 2)}
          sub="kg/m³"
          onClick={() => setTab('location')}
        />
      </div>

      {/* Clean 3-Segment Switcher */}
      <SegmentedBar<WorldTab>
        ariaLabel="World configuration sections"
        value={tab}
        onChange={setTab}
        options={[
          { id: 'location', label: 'Location' },
          { id: 'hazards', label: 'Hazards', badge: env.incidents.length || undefined },
          { id: 'course', label: 'Course', badge: env.buildings?.length || undefined },
        ]}
      />

      <InlineNotice notice={notice} onDismiss={() => setNotice(null)} />

      {/* TAB 1: LOCATION, EARTH THERMAL PROFILE & WORLD SOURCE */}
      {tab === 'location' && (
        <div className="flex flex-col gap-3">
          {/* Marine Bathymetry Card */}
          {showMarineCard && (
            <div className="studio-section flex flex-col gap-2 rounded-xl border border-cyan-400/25 bg-cyan-500/[0.06] p-3">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11.5px] font-semibold tracking-[-0.01em] text-cyan-100">
                  Marine Bathymetry
                </span>
                <span className="rounded-full border border-cyan-400/35 bg-cyan-500/15 px-2 py-0.5 font-mono text-[9px] font-semibold text-cyan-200 uppercase">
                  {activeBathymetry?.domain || 'marine'}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-1.5 font-mono text-[10px] tabular-nums">
                <div className="rounded-lg border border-white/[0.07] bg-black/25 px-2 py-1.5">
                  <div className="text-[9px] text-faint">Depth</div>
                  <div className="font-semibold text-cyan-100">
                    {formatNum(activeBathymetry?.min_depth_m ?? 6, 0)}–
                    {formatNum(activeBathymetry?.max_depth_m ?? 48, 0)} m
                  </div>
                </div>
                <div className="rounded-lg border border-white/[0.07] bg-black/25 px-2 py-1.5">
                  <div className="text-[9px] text-faint">Sea level (local)</div>
                  <div className="font-semibold text-ink">
                    {formatNum(activeBathymetry?.sea_level_z ?? env.physics.water_level_m ?? 0, 1)} m
                  </div>
                </div>
                <div className="rounded-lg border border-white/[0.07] bg-black/25 px-2 py-1.5">
                  <div className="text-[9px] text-faint">Sea surface</div>
                  <div className="font-semibold text-ink">
                    {formatNum(env.physics.water_temperature_c ?? activeBathymetry?.water_temp_c ?? 12, 1)}°C
                  </div>
                </div>
                <div className="rounded-lg border border-white/[0.07] bg-black/25 px-2 py-1.5">
                  <div className="text-[9px] text-faint">Ocean</div>
                  <div className="font-semibold text-cyan-200">
                    {Math.round((activeBathymetry?.ocean_fraction ?? 1) * 100)}%
                  </div>
                </div>
              </div>
              <OceanControls env={env} onChange={setEnv} onSeason={(season) => {
                const conditions = { ...(env.earth_thermal ?? earthThermal), season }
                useDroneLabStore.setState({ earthThermal: conditions })
                void commitEnv({ ...env, earth_thermal: conditions }, 'Ocean season updated')
              }} onApply={() => void commitEnv(env, 'Sea state updated')} />
              {activeBathymetry?.regional_status && (
                <div className="text-[10px] text-neutral-300">
                  {activeBathymetry.regional_status === 'used'
                    ? `GMRT multibeam · ${Math.round((activeBathymetry.regional_coverage ?? 0) * 100)}% of wet cells`
                    : activeBathymetry.regional_status === 'no_coverage'
                      ? 'Global bathymetry · no GMRT coverage in this area'
                      : 'Global bathymetry · GMRT was unavailable'}
                  {activeBathymetry.regional_cell_m && (
                    <span className="block text-faint">
                      Survey spacing {activeBathymetry.regional_cell_m.map((cell) => formatNum(cell, 0)).join(' × ')} m
                    </span>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Urban 3D Complexity Card */}
          {showUrbanCard && (
            <div className="studio-section flex flex-col gap-2 rounded-xl border border-violet-400/25 bg-violet-500/[0.06] p-3">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11.5px] font-semibold tracking-[-0.01em] text-violet-100">
                  Urban 3D Complexity
                </span>
                <span className="rounded-full border border-violet-400/35 bg-violet-500/15 px-2 py-0.5 font-mono text-[9px] font-semibold text-violet-200 uppercase">
                  {formatComplexityTier(activeUrbanProfile?.complexity_tier ?? 'dense_urban')}
                </span>
              </div>
              <div className="grid grid-cols-3 gap-1.5 font-mono text-[10px] tabular-nums">
                <div className="rounded-lg border border-white/[0.07] bg-black/25 px-2 py-1.5">
                  <div className="text-[9px] text-faint">Buildings</div>
                  <div className="font-semibold text-ink">
                    {activeUrbanProfile?.building_count ?? env.buildings?.length ?? 0}
                  </div>
                </div>
                <div className="rounded-lg border border-white/[0.07] bg-black/25 px-2 py-1.5">
                  <div className="text-[9px] text-faint">Bridges</div>
                  <div className="font-semibold text-ink">
                    {activeUrbanProfile?.bridge_count !== undefined
                      ? activeUrbanProfile.bridge_count
                      : activeUrbanProfile?.has_bridges
                        ? 'Yes'
                        : '0'}
                  </div>
                </div>
                <div className="rounded-lg border border-white/[0.07] bg-black/25 px-2 py-1.5">
                  <div className="text-[9px] text-faint">Drivable / Walk</div>
                  <div className="font-semibold text-violet-100">
                    {activeUrbanProfile?.drivable_road_km !== undefined ||
                    activeUrbanProfile?.walkable_path_km !== undefined
                      ? `${formatNum(activeUrbanProfile?.drivable_road_km ?? 0, 1)} / ${formatNum(activeUrbanProfile?.walkable_path_km ?? 0, 1)} km`
                      : 'AV Grid'}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Req #9: Global Earth Thermal Conditions */}
          <EarthThermalSection
            conditions={earthThermal}
            syncing={syncingThermal}
            onSyncLocation={handleSyncEarthLocation}
            onEditConditions={handleEditEarthConditions}
            onOpenGlobe={handleOpenGlobe}
          />

          <GlassButton
            size="md"
            material="tinted"
            disabled={saving}
            onClick={() => void commitEnv(env, 'Earth thermal & atmosphere applied')}
            className="w-full bg-ink text-black"
          >
            {saving ? 'Applying…' : 'Apply Thermal & Atmospheric Profile'}
          </GlassButton>

          {/* Progressive Disclosure: Saved Real-World Scenes & Synthetic Arenas */}
          {recentRealWorldScenes.length > 0 && (
            <CollapsibleSection
              title="Cached Real-World Scenes"
              subtitle={`${recentRealWorldScenes.length} downloaded GIS areas`}
            >
              <div className="flex flex-col gap-1.5">
                {recentRealWorldScenes.map((sc) => {
                  const active = realWorldScene?.id === sc.id
                  return (
                    <button
                      key={sc.id}
                      type="button"
                      disabled={loadingSceneId !== null}
                      onClick={() => void handleLoadCachedScene(sc.id, sc.name)}
                      className={`flex cursor-pointer items-center justify-between gap-2 rounded-xl border p-2.5 text-left transition ${
                        active
                          ? 'border-emerald-400/65 bg-emerald-500/12'
                          : 'border-white/[0.08] bg-white/[0.02] hover:border-white/20'
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="truncate text-[12px] font-medium text-ink">{sc.name}</div>
                        <div className="font-mono text-[10px] text-faint">
                          {sc.stats
                            ? `${sc.stats.buildings} bldgs · ${sc.stats.roads_km.toFixed(1)} km roads`
                            : sc.id}
                        </div>
                      </div>
                      <span className="shrink-0 text-[10px] font-semibold text-emerald-300">
                        {loadingSceneId === sc.id ? 'Loading…' : active ? 'Active' : 'Load'}
                      </span>
                    </button>
                  )
                })}
              </div>
            </CollapsibleSection>
          )}

          <CollapsibleSection
            title="Synthetic Test Arenas"
            subtitle={`${presets.length} physics-ready benchmark arenas`}
            defaultOpen
          >
            <div className="flex max-h-[320px] flex-col gap-1.5 overflow-y-auto pr-0.5">
              {presets.map((p) => {
                const active = !realWorldScene && p.id === env.id
                const presetBathy = getEnvBathymetry(p, null)
                const presetUrban = getEnvUrbanProfile(p, null)
                const isMarinePreset = Boolean(presetBathy?.has_marine) || p.id === 'deep_sea_trench'
                const isUrbanAvPreset = Boolean(presetUrban) || p.id === 'metropolis_av_district'
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => {
                      clearRealWorldScene()
                      void commitEnv(p, 'Loaded arena')
                    }}
                    className={`cursor-pointer rounded-xl border p-2.5 text-left transition ${
                      active
                        ? 'border-accent/65 bg-accent/12'
                        : 'border-white/[0.08] bg-white/[0.02] hover:border-white/20'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex min-w-0 items-center gap-1.5">
                        <span className="truncate text-[12px] font-medium text-ink">{p.name}</span>
                        {isMarinePreset && (
                          <span className="shrink-0 rounded-full border border-cyan-400/35 bg-cyan-500/15 px-1.5 py-0.2 font-mono text-[8.5px] font-semibold text-cyan-200 uppercase">
                            Marine
                          </span>
                        )}
                        {isUrbanAvPreset && (
                          <span className="shrink-0 rounded-full border border-violet-400/35 bg-violet-500/15 px-1.5 py-0.2 font-mono text-[8.5px] font-semibold text-violet-200 uppercase">
                            Urban AV
                          </span>
                        )}
                      </div>
                      <span className="shrink-0 font-mono text-[9.5px] text-faint uppercase">
                        {p.weather}
                      </span>
                    </div>
                    <p className="mt-0.5 line-clamp-2 text-[10.5px] text-muted">{p.description}</p>
                  </button>
                )
              })}
            </div>
          </CollapsibleSection>

          <ImportCadCard
            title="Import 3D Mesh World"
            formatsLabel="GLB, GLTF, OBJ, STL custom flight arena"
            accept=".glb,.gltf,.obj,.stl"
            busy={importingWorld}
            onFileSelected={handleWorldMeshImport}
          />
        </div>
      )}

      {/* TAB 2: WEATHER, WIND, HAZARDS & AERODYNAMICS */}
      {tab === 'hazards' && (
        <div className="flex flex-col gap-3">
          <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
            <GlassSelect
              label="Weather & Visibility"
              className="w-full"
              value={env.weather}
              onValueChange={(val) => {
                if (val) void commitEnv({ ...env, weather: val as WeatherType }, 'Weather updated', true)
              }}
              options={WEATHER_OPTIONS}
            />

            <div className="grid grid-cols-3 gap-1.5">
              {(['Wind X', 'Wind Y', 'Wind Z'] as const).map((lbl, i) => (
                <label key={lbl} className="flex flex-col gap-0.5 text-[10px] text-muted">
                  {lbl} (m/s)
                  <input
                    type="number"
                    step="0.5"
                    value={env.physics.wind_mps[i]}
                    onChange={(e) => {
                      const wind = [...env.physics.wind_mps] as [number, number, number]
                      wind[i] = Number(e.target.value) || 0
                      updatePhysics({ wind_mps: wind })
                    }}
                    className="studio-input h-8 font-mono text-[11px]"
                  />
                </label>
              ))}
            </div>

            <RangeSlider
              label={`Dryden Turbulence (${formatNum(env.physics.turbulence_intensity, 2)})`}
              size="sm"
              showValue={false}
              min={0}
              max={1}
              step={0.05}
              value={env.physics.turbulence_intensity}
              onChange={(turbulence_intensity) => updatePhysics({ turbulence_intensity })}
            />
          </div>

          {/* Dynamic Incidents / Hazards */}
          <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
            <div className="flex items-end gap-2">
              <GlassSelect
                label="Add Dynamic Hazard"
                className="flex-1"
                value={newIncType}
                onValueChange={(val) => val && setNewIncType(val as IncidentType)}
                options={INCIDENT_TYPE_OPTIONS}
              />
              <GlassButton
                size="md"
                material="tinted"
                aria-label="Add hazard"
                onClick={addIncident}
                className="h-9 w-10 !px-0 bg-ink text-black"
              >
                <HugeiconsIcon icon={PlusSignIcon} />
              </GlassButton>
            </div>

            {env.incidents.map((inc) => (
              <div
                key={inc.id}
                className="flex flex-col gap-2 rounded-xl border border-white/[0.08] bg-white/[0.02] p-2.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-1.5">
                    <HugeiconsIcon icon={Alert02Icon} className="size-3.5 shrink-0 text-amber-400" />
                    <span className="truncate text-[12px] font-medium text-ink">{inc.name}</span>
                  </div>
                  <Switch
                    size="sm"
                    label=""
                    checked={inc.enabled}
                    onChange={(enabled) => updateIncident(inc.id, { enabled }, true)}
                  />
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  <select
                    value={inc.trigger_mode}
                    onChange={(e) =>
                      updateIncident(inc.id, { trigger_mode: e.target.value as TriggerMode }, true)
                    }
                    className="studio-input h-7 text-[10.5px]"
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
                      updateIncident(inc.id, { trigger_value: Number(e.target.value) || 0 }, false)
                    }
                    onBlur={() => void commitEnv(env, 'Hazard updated', true)}
                    className="studio-input h-7 font-mono text-[10.5px]"
                  />
                </div>
                <div className="flex items-center gap-1.5">
                  <GlassButton
                    size="sm"
                    material="tinted"
                    onClick={async () => {
                      await triggerIncidentLive(inc)
                      setNotice({ kind: 'success', text: `Triggered · ${inc.name}` })
                    }}
                    className="flex-1 bg-[#d97706] text-[#fff]"
                    icon={<HugeiconsIcon icon={FlashIcon} />}
                    iconPosition="start"
                  >
                    Trigger Now
                  </GlassButton>
                  <GlassButton
                    size="sm"
                    material="tinted"
                    aria-label={`Remove ${inc.name}`}
                    onClick={() =>
                      void commitEnv(
                        { ...env, incidents: env.incidents.filter((i) => i.id !== inc.id) },
                        'Hazard removed',
                      )
                    }
                    className="w-8 !px-0 bg-danger-soft text-rose-300"
                  >
                    <HugeiconsIcon icon={Delete02Icon} />
                  </GlassButton>
                </div>
              </div>
            ))}
            {env.incidents.length === 0 && (
              <div className="py-2 text-center text-[11px] text-faint">
                No hazards active. Add Bird Strike, Microburst Gust, or Motor Failure above.
              </div>
            )}
          </div>

          {/* Progressive Disclosure: Ground Physics, Aerodynamics, Water & Collision Overlay */}
          <CollapsibleSection
            title="Aerodynamics, Ground & Water Physics"
            subtitle={`g=${formatNum(env.physics.gravity_mps2, 2)} · ${env.physics.physics_hz} Hz · ${env.physics.ground_material}`}
          >
            <div className="flex flex-col gap-2">
              <Switch
                size="sm"
                label="3D Collision Wireframe Overlay"
                checked={showCollisionOverlay}
                onChange={() => toggleCollisionOverlay()}
              />
              <Switch
                size="sm"
                label="Ground Effect"
                checked={env.physics.ground_effect_enabled}
                onChange={(ground_effect_enabled) => updatePhysics({ ground_effect_enabled })}
              />
              <Switch
                size="sm"
                label="Vortex Ring State"
                checked={env.physics.vortex_ring_enabled}
                onChange={(vortex_ring_enabled) => updatePhysics({ vortex_ring_enabled })}
              />
              <Switch
                size="sm"
                label="Water Surface Physics"
                checked={env.physics.water_enabled}
                onChange={(water_enabled) => updatePhysics({ water_enabled })}
              />
            </div>

            <GlassSelect
              label="Ground Surface"
              className="w-full"
              value={env.physics.ground_material}
              onValueChange={(val) => val && updatePhysics({ ground_material: val })}
              options={MATERIAL_OPTIONS}
            />

            <RangeSlider
              label={`Gravity (${formatNum(env.physics.gravity_mps2, 2)} m/s²)`}
              size="sm"
              showValue={false}
              min={1.62}
              max={20}
              step={0.05}
              value={env.physics.gravity_mps2}
              onChange={(gravity_mps2) => updatePhysics({ gravity_mps2 })}
            />

            <RangeSlider
              label={`Physics Step Rate (${env.physics.physics_hz} Hz)`}
              size="sm"
              showValue={false}
              min={60}
              max={480}
              step={30}
              value={env.physics.physics_hz}
              onChange={(physics_hz) => updatePhysics({ physics_hz })}
            />
          </CollapsibleSection>

          <GlassButton
            size="md"
            material="tinted"
            disabled={saving}
            onClick={() => void commitEnv(env, 'Environment physics applied')}
            className="w-full bg-ink text-black"
          >
            {saving ? 'Applying…' : 'Apply Wind & Physics'}
          </GlassButton>
        </div>
      )}

      {/* TAB 3: COURSE BUILDER, SPAWN & WAYPOINTS */}
      {tab === 'course' && (
        <div className="flex flex-col gap-3">
          <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
            <GlassSelect
              label="Procedural Course Layout"
              className="w-full"
              value={courseReq.course_type}
              onValueChange={(val) =>
                val && setCourseReq({ ...courseReq, course_type: val as CourseType })
              }
              options={COURSE_TYPE_OPTIONS}
            />

            <RangeSlider
              label={`Obstacles (${courseReq.num_obstacles})`}
              size="sm"
              showValue={false}
              min={2}
              max={40}
              step={1}
              value={courseReq.num_obstacles}
              onChange={(v) => setCourseReq({ ...courseReq, num_obstacles: Math.round(v) })}
            />

            <div className="grid grid-cols-3 gap-1.5">
              <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                Area (m)
                <input
                  type="number"
                  min={40}
                  max={300}
                  value={courseReq.area_size_m}
                  onChange={(e) =>
                    setCourseReq({ ...courseReq, area_size_m: Number(e.target.value) || 120 })
                  }
                  className="studio-input h-8 font-mono text-[11px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                Min H (m)
                <input
                  type="number"
                  min={2}
                  max={40}
                  value={courseReq.min_height_m}
                  onChange={(e) =>
                    setCourseReq({ ...courseReq, min_height_m: Number(e.target.value) || 6 })
                  }
                  className="studio-input h-8 font-mono text-[11px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                Seed
                <input
                  type="number"
                  value={courseReq.seed}
                  onChange={(e) =>
                    setCourseReq({ ...courseReq, seed: Number(e.target.value) || 42 })
                  }
                  className="studio-input h-8 font-mono text-[11px]"
                />
              </label>
            </div>

            <div className="flex items-center justify-between gap-2">
              <Switch
                size="sm"
                label="Trees"
                checked={courseReq.include_trees}
                onChange={(include_trees) => setCourseReq({ ...courseReq, include_trees })}
              />
              <Switch
                size="sm"
                label="Auto Waypoints"
                checked={courseReq.add_waypoints}
                onChange={(add_waypoints) => setCourseReq({ ...courseReq, add_waypoints })}
              />
            </div>

            <GlassButton
              size="md"
              material="tinted"
              disabled={buildingCourse}
              onClick={handleGenerateCourse}
              className="w-full bg-ink text-black"
            >
              {buildingCourse ? 'Generating…' : 'Generate Course'}
            </GlassButton>
          </div>

          <CollapsibleSection
            title="Spawn & Waypoints"
            subtitle={`${env.waypoints?.length ?? 0} waypoints · Spawn [${(env.spawn_position ?? [0, 0, 2.5]).map((n) => n.toFixed(0)).join(', ')}]`}
          >
            <div className="grid grid-cols-3 gap-1.5">
              {(['Spawn X', 'Spawn Y', 'Spawn Z'] as const).map((lbl, idx) => (
                <label key={lbl} className="flex flex-col gap-0.5 text-[10px] text-muted">
                  {lbl}
                  <input
                    type="number"
                    step="0.5"
                    value={env.spawn_position?.[idx] ?? 0}
                    onChange={(e) => {
                      const next = [...(env.spawn_position ?? [0, 0, 2.5])] as [number, number, number]
                      next[idx] = Number(e.target.value) || 0
                      void setSpawnPosition(next, false)
                    }}
                    onBlur={() => void commitEnv(env, 'Spawn saved', true)}
                    className="studio-input h-7 font-mono text-[11px]"
                  />
                </label>
              ))}
            </div>
            <div className="flex justify-end">
              <GlassButton
                size="sm"
                material="tinted"
                onClick={() => {
                  const last = env.waypoints?.[env.waypoints.length - 1] ?? env.spawn_position
                  void addWaypoint([
                    Number(((last?.[0] ?? 0) + 12).toFixed(1)),
                    Number((last?.[1] ?? 0).toFixed(1)),
                    Number(Math.max(3, last?.[2] ?? 6).toFixed(1)),
                  ])
                }}
                className="h-7 bg-raised text-ink"
                icon={<HugeiconsIcon icon={PlusSignIcon} />}
                iconPosition="start"
              >
                Add Waypoint
              </GlassButton>
            </div>
            <div className="flex max-h-36 flex-col gap-1 overflow-y-auto">
              {(env.waypoints ?? []).map((wp, idx) => (
                <div key={idx} className="flex items-center gap-1">
                  <span className="w-6 shrink-0 font-mono text-[10px] font-semibold text-cyan-300">
                    W{idx + 1}
                  </span>
                  {[0, 1, 2].map((ax) => (
                    <input
                      key={ax}
                      type="number"
                      step="0.5"
                      aria-label={`Waypoint ${idx + 1} axis ${ax}`}
                      value={wp[ax] ?? 0}
                      onChange={(e) => {
                        const next = [...wp] as [number, number, number]
                        next[ax] = Number(e.target.value) || 0
                        void moveWaypoint(idx, next)
                      }}
                      className="studio-input h-7 flex-1 px-1.5 font-mono text-[10px]"
                    />
                  ))}
                  <button
                    type="button"
                    onClick={() => void removeWaypoint(idx)}
                    aria-label={`Remove waypoint ${idx + 1}`}
                    className="cursor-pointer rounded px-1.5 py-1 text-[10px] text-rose-300 hover:bg-rose-500/20"
                  >
                    ✕
                  </button>
                </div>
              ))}
            </div>
          </CollapsibleSection>

          <CollapsibleSection
            title="Manual Obstacle Boxes"
            subtitle={`${env.buildings?.length ?? 0} obstacles in arena`}
          >
            <div className="flex gap-1.5">
              <GlassButton
                size="sm"
                material="tinted"
                onClick={() => void addObstacle()}
                className="flex-1 bg-accent text-[#fff]"
                icon={<HugeiconsIcon icon={PlusSignIcon} />}
                iconPosition="start"
              >
                Add Box
              </GlassButton>
              <GlassButton
                size="sm"
                material="tinted"
                disabled={saving}
                onClick={() => void commitEnv(env, 'Obstacles synced')}
                className="bg-go text-go-ink"
              >
                Sync
              </GlassButton>
            </div>
            <div className="flex max-h-56 flex-col gap-1.5 overflow-y-auto">
              {(env.buildings ?? []).map((b, i) => (
                <div
                  key={b.id || i}
                  className="flex flex-col gap-1.5 rounded-lg border border-white/[0.08] bg-white/[0.02] p-2"
                >
                  <div className="flex items-center justify-between text-[10.5px]">
                    <span className="truncate font-mono font-semibold text-amber-300">{b.id}</span>
                    <button
                      type="button"
                      onClick={() => void removeObstacle(b.id)}
                      className="cursor-pointer text-[10px] text-rose-300 hover:underline"
                    >
                      Remove
                    </button>
                  </div>
                  <div className="grid grid-cols-3 gap-1">
                    {(['X', 'Y', 'H'] as const).map((lbl, idx) => {
                      const isHeight = idx === 2
                      const val = isHeight ? (b.size?.[2] ?? 10) : (b.position?.[idx] ?? 0)
                      return (
                        <label key={lbl} className="flex flex-col text-[9px] text-faint">
                          {lbl} (m)
                          <input
                            type="number"
                            step="0.5"
                            value={val}
                            onChange={(e) => {
                              const n = Number(e.target.value) || 0
                              if (isHeight) {
                                const sz = [...(b.size ?? [5, 5, 10])] as [number, number, number]
                                sz[2] = Math.max(0.5, n)
                                void updateObstacle(b.id, { size: sz }, false)
                              } else {
                                const pos = [...(b.position ?? [0, 0, 0])] as [number, number, number]
                                pos[idx] = n
                                void updateObstacle(b.id, { position: pos }, false)
                              }
                            }}
                            onBlur={() => void commitEnv(env, 'Obstacle saved', true)}
                            className="studio-input h-7 px-1.5 font-mono text-[10px]"
                          />
                        </label>
                      )
                    })}
                  </div>
                </div>
              ))}
            </div>
          </CollapsibleSection>
        </div>
      )}
    </div>
  )
}
