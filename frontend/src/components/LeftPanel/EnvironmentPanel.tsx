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
import { api } from '@/lib/api'
import { formatNum } from '@/lib/utils'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type {
  CourseBuildRequest,
  CourseType,
  EnvironmentSpec,
  IncidentSpec,
  IncidentType,
  TriggerMode,
  WeatherType,
} from '@/types/dronelab'
import type { RealWorldQuality } from '@/types/realworld'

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

const QUALITY_OPTIONS: { value: RealWorldQuality; label: string }[] = [
  { value: 'low', label: 'Low (Fastest)' },
  { value: 'medium', label: 'Medium' },
  { value: 'high', label: 'High (Recommended)' },
  { value: 'ultra', label: 'Ultra (4K Shadows)' },
]

const COURSE_TYPE_OPTIONS: { value: CourseType; label: string }[] = [
  { value: 'pillars', label: 'Pillars Field' },
  { value: 'slalom', label: 'Slalom Gates' },
  { value: 'corridor', label: 'Obstacle Corridor' },
  { value: 'urban_canyon', label: 'Urban Canyon' },
]

function formatSolarHour(h: number): string {
  const wrapped = ((h % 24) + 24) % 24
  const hh = Math.floor(wrapped)
  const mm = Math.round((wrapped - hh) * 60) % 60
  return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`
}

export function EnvironmentPanel() {
  const env = useDroneLabStore((s) => s.env)
  const presets = useDroneLabStore((s) => s.presets)
  const setEnv = useDroneLabStore((s) => s.setEnv)
  const saveEnv = useDroneLabStore((s) => s.saveEnv)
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

  // Real-World state & actions
  const geoCapabilities = useDroneLabStore((s) => s.geoCapabilities)
  const realWorldScene = useDroneLabStore((s) => s.realWorldScene)
  const recentRealWorldScenes = useDroneLabStore((s) => s.recentRealWorldScenes)
  const loadRealWorldScene = useDroneLabStore((s) => s.loadRealWorldScene)
  const clearRealWorldScene = useDroneLabStore((s) => s.clearRealWorldScene)
  const realWorldRenderMode = useDroneLabStore((s) => s.realWorldRenderMode)
  const setRealWorldRenderMode = useDroneLabStore((s) => s.setRealWorldRenderMode)
  const realWorldQuality = useDroneLabStore((s) => s.realWorldQuality)
  const setRealWorldQuality = useDroneLabStore((s) => s.setRealWorldQuality)
  const timeOfDayHours = useDroneLabStore((s) => s.timeOfDayHours)
  const setTimeOfDayHours = useDroneLabStore((s) => s.setTimeOfDayHours)
  const showCollisionOverlay = useDroneLabStore((s) => s.showCollisionOverlay)
  const toggleCollisionOverlay = useDroneLabStore((s) => s.toggleCollisionOverlay)
  const showRoadLabels = useDroneLabStore((s) => s.showRoadLabels)
  const toggleRoadLabels = useDroneLabStore((s) => s.toggleRoadLabels)

  const [subTab, setSubTab] = useState<'world' | 'course' | 'physics' | 'incidents'>('world')
  const [quickPlaceQuery, setQuickPlaceQuery] = useState('')
  const [loadingSceneId, setLoadingSceneId] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [physicsDirty, setPhysicsDirty] = useState(false)
  const [uploadingWorld, setUploadingWorld] = useState(false)
  const [buildingCourse, setBuildingCourse] = useState(false)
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
  const [newIncType, setNewIncType] = useState<IncidentType>('bird_strike')
  const [notice, setNotice] = useState<{ kind: 'success' | 'error'; text: string } | null>(null)
  const worldFileRef = useRef<HTMLInputElement>(null)

  const google3dEnabled = Boolean(geoCapabilities?.google_photorealistic_3d)

  const commitEnv = async (next: EnvironmentSpec, label = 'Environment updated', silent = false) => {
    setEnv(next)
    setSaving(true)
    if (!silent) setNotice(null)
    try {
      await saveEnv(next)
      setPhysicsDirty(false)
      if (!silent) setNotice({ kind: 'success', text: `${label} · ${next.name}` })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Failed to save environment: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setSaving(false)
    }
  }

  const updatePhysics = (patch: Partial<EnvironmentSpec['physics']>) => {
    setEnv({ ...env, physics: { ...env.physics, ...patch } })
    setPhysicsDirty(true)
  }

  const handleQuickPlaceSearch = (e: React.FormEvent) => {
    e.preventDefault()
    if (quickPlaceQuery.trim()) {
      setPickerInitialQuery(quickPlaceQuery.trim())
    }
    setMapPickerOpen(true)
  }

  const handleLoadCachedScene = async (sceneId: string, name: string) => {
    setLoadingSceneId(sceneId)
    setNotice(null)
    try {
      await loadRealWorldScene(sceneId)
      setActiveStage('world')
      setNotice({ kind: 'success', text: `Real-world scene loaded · ${name}` })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Failed to load real-world scene: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setLoadingSceneId(null)
    }
  }

  const handleWorldUpload = async (file: File) => {
    setUploadingWorld(true)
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
        text: `World upload failed: ${err instanceof Error ? err.message : String(err)}`,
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

  const updateIncident = (id: string, patch: Partial<IncidentSpec>, persistNow = false) => {
    const nextEnv: EnvironmentSpec = {
      ...env,
      incidents: env.incidents.map((i) => (i.id === id ? { ...i, ...patch } : i)),
    }
    if (persistNow) {
      commitEnv(nextEnv, 'Incident updated', true)
    } else {
      setEnv(nextEnv)
    }
  }

  const handleGenerateCourse = async () => {
    setBuildingCourse(true)
    setNotice(null)
    try {
      const built = await buildCourseEnv(courseReq)
      setActiveStage('world')
      setNotice({
        kind: 'success',
        text: `Obstacle course generated · ${built.buildings?.length ?? 0} obstacles · ${built.waypoints?.length ?? 0} waypoints`,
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

  const removeIncident = (id: string) => {
    commitEnv({ ...env, incidents: env.incidents.filter((i) => i.id !== id) }, 'Incident removed')
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <h2 className="truncate text-[15px] font-semibold text-white">{env.name}</h2>
          <p className="mt-0.5 truncate text-[12px] text-neutral-400">
            {realWorldScene ? 'Real-World 3D GIS' : env.source.replace(/_/g, ' ')} · {env.weather}
          </p>
        </div>
        <GlassButton
          size="sm"
          material="tinted"
          onClick={() => setMapPickerOpen(true)}
          className="bg-[#1f3b2b] text-[#E6F7EC]"
          icon={<HugeiconsIcon icon={Globe02Icon} />}
          iconPosition="start"
        >
          Globe
        </GlassButton>
      </div>

      {/* Sub-navigation */}
      <div className="grid grid-cols-4 gap-1 rounded-xl border border-white/10 bg-white/[0.03] p-1">
        {(
          [
            ['world', 'World'],
            ['course', `Course (${env.buildings?.length ?? 0})`],
            ['physics', 'Physics'],
            ['incidents', `Hazards (${env.incidents.length})`],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setSubTab(id)}
            className={`h-7 cursor-pointer rounded-lg px-1 text-[11px] font-medium whitespace-nowrap transition-colors ${
              subTab === id
                ? 'bg-[#F5F4F0] text-black'
                : 'text-neutral-400 hover:bg-white/[0.06] hover:text-white'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {notice && (
        <div
          role={notice.kind === 'error' ? 'alert' : 'status'}
          className={`flex items-start justify-between gap-2 rounded-xl border px-3 py-2 text-[11px] leading-snug ${
            notice.kind === 'error'
              ? 'border-rose-500/30 bg-rose-500/10 text-rose-200'
              : 'border-emerald-500/25 bg-emerald-500/10 text-emerald-200'
          }`}
        >
          <span className="min-w-0 break-words">{notice.text}</span>
          <button
            type="button"
            onClick={() => setNotice(null)}
            aria-label="Dismiss notice"
            className="shrink-0 cursor-pointer text-[10px] opacity-70 hover:opacity-100"
          >
            ✕
          </button>
        </div>
      )}

      {/* SUBTAB: REAL-WORLD 3D ENVIRONMENT (PRIMARY) + LEGACY SYNTHETIC ARENAS */}
      {subTab === 'world' && (
        <div className="flex flex-col gap-3">
          {/* Primary Real-World Search & Globe Picker Card */}
          <div className="studio-section flex flex-col gap-2.5 rounded-xl border border-cyan-500/25 p-3">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold tracking-wider text-cyan-300 uppercase">
                Real-World 3D Environment
              </span>
              <span className="inline-flex items-center rounded-full border border-emerald-400/35 bg-emerald-500/15 px-2 py-0.5 text-[9px] font-semibold text-emerald-200 uppercase">
                OSM + DEM
              </span>
            </div>

            {/* Inline Quick Place Search */}
            <form onSubmit={handleQuickPlaceSearch} className="flex gap-1.5">
              <input
                type="text"
                value={quickPlaceQuery}
                onChange={(e) => setQuickPlaceQuery(e.target.value)}
                placeholder="Jump to city, landmark, or lat,lon…"
                className="studio-input h-8 flex-1 text-[11px]"
              />
              <GlassButton
                type="submit"
                size="sm"
                material="tinted"
                className="h-8 bg-[#0891b2] px-3 text-[11px] text-white"
              >
                Go
              </GlassButton>
            </form>

            <GlassButton
              size="md"
              material="tinted"
              onClick={() => setMapPickerOpen(true)}
              className="w-full bg-[#1f3b2b] text-[#E6F7EC]"
              icon={<HugeiconsIcon icon={Globe02Icon} />}
              iconPosition="start"
            >
              Open 3D Globe &amp; Map Picker
            </GlassButton>
          </div>

          {/* Active Real-World Scene Stats & Render Controls */}
          {realWorldScene && (
            <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
              <div className="flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <div className="truncate text-[12px] font-semibold text-emerald-300">
                    {realWorldScene.name}
                  </div>
                  <div className="font-mono text-[10px] text-neutral-400">
                    {formatNum(realWorldScene.origin.lat, 4)}°, {formatNum(realWorldScene.origin.lon, 4)}° ·{' '}
                    {Math.round(realWorldScene.size_m[0])}×{Math.round(realWorldScene.size_m[1])}m
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-4 gap-1.5">
                <div className="rounded-lg border border-white/8 bg-black/35 p-1.5 text-center">
                  <div className="text-[9px] text-neutral-500 uppercase">Bldgs</div>
                  <div className="text-[12px] font-semibold text-white">
                    {realWorldScene.stats.buildings}
                  </div>
                </div>
                <div className="rounded-lg border border-white/8 bg-black/35 p-1.5 text-center">
                  <div className="text-[9px] text-neutral-500 uppercase">Roads</div>
                  <div className="text-[12px] font-semibold text-cyan-300">
                    {realWorldScene.stats.roads_km.toFixed(1)}km
                  </div>
                </div>
                <div className="rounded-lg border border-white/8 bg-black/35 p-1.5 text-center">
                  <div className="text-[9px] text-neutral-500 uppercase">Trees</div>
                  <div className="text-[12px] font-semibold text-emerald-300">
                    {realWorldScene.stats.trees}
                  </div>
                </div>
                <div className="rounded-lg border border-white/8 bg-black/35 p-1.5 text-center">
                  <div className="text-[9px] text-neutral-500 uppercase">DEM</div>
                  <div className="text-[12px] font-semibold text-amber-300">
                    {realWorldScene.terrain.cols}²
                  </div>
                </div>
              </div>

              {realWorldScene.source_status && (
                <div className="flex flex-wrap gap-1">
                  {Object.entries(realWorldScene.source_status).map(([k, v]) => (
                    <span
                      key={k}
                      className="rounded-full border border-white/10 bg-white/[0.04] px-2 py-0.5 font-mono text-[9px] text-neutral-300"
                    >
                      {k}: {v}
                    </span>
                  ))}
                </div>
              )}

              {/* Render Mode Toggle */}
              <div className="flex flex-col gap-1">
                <span className="text-[10px] font-semibold tracking-wider text-neutral-400 uppercase">
                  Render Mode
                </span>
                <div className="grid grid-cols-2 gap-1 rounded-xl border border-white/10 bg-black/40 p-1">
                  <button
                    type="button"
                    onClick={() => setRealWorldRenderMode('reconstructed')}
                    className={`h-7 cursor-pointer rounded-lg text-[11px] font-semibold transition ${
                      realWorldRenderMode === 'reconstructed'
                        ? 'bg-[#F5F4F0] text-black'
                        : 'text-neutral-400 hover:text-white'
                    }`}
                  >
                    Reconstructed
                  </button>
                  <button
                    type="button"
                    disabled={!google3dEnabled}
                    title={
                      google3dEnabled
                        ? 'Google Photorealistic 3D Tiles'
                        : 'Add GOOGLE_MAPS_API_KEY to .env (Map Tiles API enabled) and restart backend'
                    }
                    onClick={() => setRealWorldRenderMode('photorealistic')}
                    className={`h-7 rounded-lg text-[11px] font-semibold transition ${
                      !google3dEnabled
                        ? 'cursor-not-allowed text-neutral-600'
                        : realWorldRenderMode === 'photorealistic'
                          ? 'cursor-pointer bg-[#1f3b2b] text-[#E6F7EC]'
                          : 'cursor-pointer text-neutral-400 hover:text-white'
                    }`}
                  >
                    Photorealistic
                  </button>
                </div>
              </div>

              {/* Time-of-Day Solar Lighting */}
              <RangeSlider
                label={`Solar Time (${formatSolarHour(timeOfDayHours)})`}
                size="sm"
                min={0}
                max={24}
                step={0.25}
                value={timeOfDayHours}
                onChange={setTimeOfDayHours}
              />

              {/* Visual Quality */}
              <GlassSelect
                label="3D Render Quality"
                className="w-full"
                value={realWorldQuality}
                onValueChange={(val) => {
                  if (val) setRealWorldQuality(val as RealWorldQuality)
                }}
                options={QUALITY_OPTIONS}
              />

              <div className="flex flex-col gap-1.5 pt-0.5">
                <Switch
                  size="sm"
                  label="Collision Wireframe Overlay"
                  checked={showCollisionOverlay}
                  onChange={() => toggleCollisionOverlay()}
                />
                <Switch
                  size="sm"
                  label="3D Road Name Labels"
                  checked={showRoadLabels}
                  onChange={() => toggleRoadLabels()}
                />
              </div>

              {realWorldScene.attribution?.length > 0 && (
                <div className="border-t border-white/8 pt-2 text-[9px] leading-relaxed text-neutral-500">
                  {realWorldScene.attribution.join(' · ')}
                </div>
              )}
            </div>
          )}

          {/* Recent Cached Real-World Scenes */}
          {recentRealWorldScenes.length > 0 && (
            <div className="flex flex-col gap-1.5">
              <span className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
                Recent Cached Real-World Scenes ({recentRealWorldScenes.length})
              </span>
              <div className="flex flex-col gap-1.5">
                {recentRealWorldScenes.map((sc) => {
                  const active = realWorldScene?.id === sc.id
                  return (
                    <button
                      key={sc.id}
                      type="button"
                      disabled={loadingSceneId !== null}
                      onClick={() => handleLoadCachedScene(sc.id, sc.name)}
                      className={`flex cursor-pointer items-center justify-between gap-2 rounded-xl border p-2.5 text-left transition-all ${
                        active
                          ? 'border-emerald-400/70 bg-emerald-500/12'
                          : 'border-white/8 bg-white/[0.02] hover:border-white/20 hover:bg-white/[0.05]'
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="truncate text-[12px] font-medium text-white">{sc.name}</div>
                        <div className="mt-0.5 font-mono text-[10px] text-neutral-400">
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
            </div>
          )}

          {/* Weather Selector (applies to physics & synthetic arenas) */}
          <GlassSelect
            label="Atmosphere & Weather"
            className="w-full"
            value={env.weather}
            onValueChange={(val) => {
              if (!val) return
              commitEnv({ ...env, weather: val as WeatherType }, 'Weather updated', true)
            }}
            options={WEATHER_OPTIONS}
          />

          {/* 3D World Mesh Import */}
          <div className="studio-section flex items-center justify-between gap-2 rounded-xl p-3">
            <div className="min-w-0">
              <div className="text-[12px] font-semibold text-white">Import 3D Mesh World</div>
              <div className="text-[11px] text-neutral-400">GLB, GLTF, OBJ, STL custom arena</div>
            </div>
            <GlassButton
              size="sm"
              material="tinted"
              disabled={uploadingWorld}
              onClick={() => worldFileRef.current?.click()}
              className="bg-[#1f1f1f] text-white"
              icon={<HugeiconsIcon icon={Upload01Icon} />}
              iconPosition="start"
            >
              {uploadingWorld ? 'Loading' : 'Upload'}
            </GlassButton>
            <input
              ref={worldFileRef}
              type="file"
              className="hidden"
              accept=".glb,.gltf,.obj,.stl"
              onChange={(e) => {
                const file = e.target.files?.[0]
                if (file) handleWorldUpload(file)
                e.target.value = ''
              }}
            />
          </div>

          {/* 3D Collision Inspection Toggle (synthetic arenas; real-world card renders its own toggle above) */}
          {!realWorldScene && (
            <div className="studio-section flex flex-col gap-1.5 rounded-xl p-3">
              <Switch
                size="sm"
                label="3D Collision Wireframe Overlay"
                description="Inspect building OBBs & tree collision hulls"
                checked={showCollisionOverlay}
                onChange={() => toggleCollisionOverlay()}
              />
            </div>
          )}

          {/* Collapsed Legacy Synthetic Test Arenas */}
          <details className="studio-section rounded-xl p-3">
            <summary className="cursor-pointer text-[11px] font-semibold tracking-wider text-neutral-400 uppercase select-none hover:text-white">
              Synthetic Test Arenas (Legacy) ({presets.length})
            </summary>
            <div className="mt-2.5 flex flex-col gap-1.5">
              {presets.map((p) => {
                const active = !realWorldScene && p.id === env.id
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => {
                      clearRealWorldScene()
                      commitEnv(p, 'Loaded legacy synthetic arena')
                    }}
                    className={`cursor-pointer rounded-xl border p-2.5 text-left transition-all ${
                      active
                        ? 'border-[#D97757]/60 bg-[#D97757]/12'
                        : 'border-white/8 bg-white/[0.02] hover:border-white/20 hover:bg-white/[0.05]'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-[12px] font-medium text-white">{p.name}</span>
                      <span className="text-[10px] text-neutral-500 uppercase">{p.weather}</span>
                    </div>
                    <p className="mt-0.5 line-clamp-2 text-[11px] text-neutral-400">
                      {p.description}
                    </p>
                  </button>
                )
              })}
            </div>
          </details>
        </div>
      )}

      {/* SUBTAB: OBSTACLE COURSE BUILDER */}
      {subTab === 'course' && (
        <div className="flex flex-col gap-3">
          {/* Procedural Course Generator */}
          <div className="studio-section flex flex-col gap-2.5 rounded-xl border border-cyan-500/25 p-3">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold tracking-wider text-cyan-300 uppercase">
                Obstacle Course Builder
              </span>
              <span className="font-mono text-[10px] text-neutral-400">
                {env.buildings?.length ?? 0} bldgs · {env.trees?.length ?? 0} trees
              </span>
            </div>

            <GlassSelect
              label="Course Layout"
              className="w-full"
              value={courseReq.course_type}
              onValueChange={(val) => {
                if (val) setCourseReq({ ...courseReq, course_type: val as CourseType })
              }}
              options={COURSE_TYPE_OPTIONS}
            />

            <RangeSlider
              label={`Obstacles (${courseReq.num_obstacles})`}
              size="sm"
              min={2}
              max={40}
              step={1}
              value={courseReq.num_obstacles}
              onChange={(v) => setCourseReq({ ...courseReq, num_obstacles: Math.round(v) })}
            />

            <div className="grid grid-cols-3 gap-1.5">
              <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                Area (m)
                <input
                  type="number"
                  min={40}
                  max={300}
                  value={courseReq.area_size_m}
                  onChange={(e) =>
                    setCourseReq({ ...courseReq, area_size_m: Number(e.target.value) || 120 })
                  }
                  className="studio-input h-8 text-[11px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                Min H (m)
                <input
                  type="number"
                  min={2}
                  max={40}
                  value={courseReq.min_height_m}
                  onChange={(e) =>
                    setCourseReq({ ...courseReq, min_height_m: Number(e.target.value) || 6 })
                  }
                  className="studio-input h-8 text-[11px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                Seed
                <input
                  type="number"
                  value={courseReq.seed}
                  onChange={(e) =>
                    setCourseReq({ ...courseReq, seed: Number(e.target.value) || 42 })
                  }
                  className="studio-input h-8 text-[11px]"
                />
              </label>
            </div>

            <div className="flex flex-col gap-1.5">
              <Switch
                size="sm"
                label="Include Trees"
                checked={courseReq.include_trees}
                onChange={(checked) => setCourseReq({ ...courseReq, include_trees: checked })}
              />
              <Switch
                size="sm"
                label="Auto-Generate Waypoints"
                checked={courseReq.add_waypoints}
                onChange={(checked) => setCourseReq({ ...courseReq, add_waypoints: checked })}
              />
              <Switch
                size="sm"
                label="3D Collision Wireframe Overlay"
                checked={showCollisionOverlay}
                onChange={() => toggleCollisionOverlay()}
              />
            </div>

            <GlassButton
              size="md"
              material="tinted"
              disabled={buildingCourse}
              onClick={handleGenerateCourse}
              className="w-full bg-[#F5F4F0] text-black"
            >
              {buildingCourse ? 'Generating Course…' : 'Generate Course'}
            </GlassButton>
          </div>

          {/* Spawn & Waypoints Editor */}
          <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
                Spawn &amp; Waypoints (ENU m)
              </span>
              <GlassButton
                size="sm"
                material="tinted"
                onClick={() => {
                  const last = env.waypoints?.[env.waypoints.length - 1] ?? env.spawn_position
                  addWaypoint([
                    Number(((last?.[0] ?? 0) + 12).toFixed(1)),
                    Number((last?.[1] ?? 0).toFixed(1)),
                    Number(Math.max(3, last?.[2] ?? 6).toFixed(1)),
                  ])
                }}
                className="h-6 bg-[#1f1f1f] px-2 text-[10px] text-white"
                icon={<HugeiconsIcon icon={PlusSignIcon} />}
                iconPosition="start"
              >
                Waypoint
              </GlassButton>
            </div>

            <div className="grid grid-cols-3 gap-1.5">
              {(['Spawn X', 'Spawn Y', 'Spawn Z'] as const).map((lbl, idx) => (
                <label key={lbl} className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                  {lbl}
                  <input
                    type="number"
                    step="0.5"
                    value={env.spawn_position?.[idx] ?? 0}
                    onChange={(e) => {
                      const next = [...(env.spawn_position ?? [0, 0, 2.5])] as [
                        number,
                        number,
                        number,
                      ]
                      next[idx] = Number(e.target.value) || 0
                      setSpawnPosition(next, false)
                    }}
                    onBlur={() => commitEnv(env, 'Spawn position saved', true)}
                    className="studio-input h-7 text-[11px]"
                  />
                </label>
              ))}
            </div>

            <div className="flex max-h-40 flex-col gap-1.5 overflow-y-auto pr-0.5">
              {(env.waypoints ?? []).map((wp, idx) => (
                <div
                  key={idx}
                  className="flex items-center gap-1 rounded-lg border border-white/8 bg-white/[0.02] p-1.5"
                >
                  <span className="w-6 shrink-0 font-mono text-[10px] font-bold text-cyan-300">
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
                        moveWaypoint(idx, next)
                      }}
                      className="studio-input h-7 w-16 px-1.5 text-[10px]"
                    />
                  ))}
                  <button
                    type="button"
                    onClick={() => removeWaypoint(idx)}
                    aria-label={`Remove waypoint ${idx + 1}`}
                    className="cursor-pointer rounded px-1.5 py-1 text-[10px] text-rose-300 hover:bg-rose-500/20"
                  >
                    ✕
                  </button>
                </div>
              ))}
              {(env.waypoints?.length ?? 0) === 0 && (
                <div className="py-2 text-center text-[11px] text-neutral-500">
                  No waypoints defined. Add a waypoint above.
                </div>
              )}
            </div>
          </div>

          {/* Individual Building Obstacles Editor */}
          <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
                Obstacles ({env.buildings?.length ?? 0})
              </span>
              <div className="flex items-center gap-1.5">
                <GlassButton
                  size="sm"
                  material="tinted"
                  onClick={() => addObstacle()}
                  className="h-7 bg-[#D97757] px-2.5 text-[10px] text-white"
                  icon={<HugeiconsIcon icon={PlusSignIcon} />}
                  iconPosition="start"
                >
                  Add Box
                </GlassButton>
                <GlassButton
                  size="sm"
                  material="tinted"
                  disabled={saving}
                  onClick={() => commitEnv(env, 'Obstacles synced to physics')}
                  className="h-7 bg-[#047857] px-2.5 text-[10px] text-white"
                >
                  {saving ? 'Sync…' : 'Sync'}
                </GlassButton>
              </div>
            </div>

            <div className="flex max-h-72 flex-col gap-2 overflow-y-auto pr-0.5">
              {(env.buildings ?? []).map((b, i) => (
                <div
                  key={b.id || i}
                  className="flex flex-col gap-1.5 rounded-lg border border-white/10 bg-black/35 p-2"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-mono text-[11px] font-semibold text-amber-300">
                      {b.id} · {b.kind || 'building'}
                    </span>
                    <button
                      type="button"
                      onClick={() => removeObstacle(b.id)}
                      aria-label={`Remove obstacle ${b.id}`}
                      className="cursor-pointer rounded px-1.5 py-0.5 text-[10px] text-rose-300 hover:bg-rose-500/20"
                    >
                      Remove
                    </button>
                  </div>

                  <div className="grid grid-cols-3 gap-1">
                    {(['Pos X', 'Pos Y', 'Pos Z'] as const).map((lbl, ax) => (
                      <label key={lbl} className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                        {lbl}
                        <input
                          type="number"
                          step="0.5"
                          value={b.position?.[ax] ?? 0}
                          onChange={(e) => {
                            const pos = [...(b.position ?? [0, 0, 0])] as [number, number, number]
                            pos[ax] = Number(e.target.value) || 0
                            updateObstacle(b.id, { position: pos }, false)
                          }}
                          onBlur={() => commitEnv(env, 'Obstacle updated', true)}
                          className="studio-input h-7 px-1.5 text-[10px]"
                        />
                      </label>
                    ))}
                    {(['Size W', 'Size D', 'Height'] as const).map((lbl, ax) => (
                      <label key={lbl} className="flex flex-col gap-0.5 text-[9px] text-neutral-400">
                        {lbl}
                        <input
                          type="number"
                          min={0.5}
                          step="0.5"
                          value={b.size?.[ax] ?? 5}
                          onChange={(e) => {
                            const sz = [...(b.size ?? [5, 5, 10])] as [number, number, number]
                            sz[ax] = Math.max(0.5, Number(e.target.value) || 0.5)
                            updateObstacle(b.id, { size: sz }, false)
                          }}
                          onBlur={() => commitEnv(env, 'Obstacle resized', true)}
                          className="studio-input h-7 px-1.5 text-[10px]"
                        />
                      </label>
                    ))}
                  </div>

                  <div className="flex items-center gap-2 pt-0.5">
                    <span className="text-[10px] text-neutral-400">Yaw (rad)</span>
                    <input
                      type="range"
                      min={-3.14}
                      max={3.14}
                      step={0.05}
                      value={b.rotation_y ?? 0}
                      onChange={(e) =>
                        updateObstacle(b.id, { rotation_y: Number(e.target.value) || 0 }, false)
                      }
                      onMouseUp={() => commitEnv(env, 'Obstacle rotated', true)}
                      onTouchEnd={() => commitEnv(env, 'Obstacle rotated', true)}
                      className="h-1 flex-1 cursor-pointer accent-amber-400"
                    />
                    <span className="w-14 text-right font-mono text-[10px] text-amber-200">
                      {(b.rotation_y ?? 0).toFixed(2)}
                    </span>
                  </div>
                </div>
              ))}
              {(env.buildings?.length ?? 0) === 0 && (
                <div className="py-4 text-center text-[11px] text-neutral-500">
                  No synthetic obstacles. Click &ldquo;Generate Course&rdquo; or &ldquo;Add Box&rdquo; above.
                </div>
              )}
            </div>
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
              onChange={(v) => updatePhysics({ gravity_mps2: v })}
            />
            <RangeSlider
              label="Air Density (kg/m³)"
              size="sm"
              min={0.1}
              max={3.0}
              step={0.02}
              value={env.physics.air_density_kgm3}
              onChange={(v) => updatePhysics({ air_density_kgm3: v })}
            />
            <div className="grid grid-cols-3 gap-1.5">
              <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                Temp (°C)
                <input
                  type="number"
                  value={env.physics.temperature_c}
                  onChange={(e) => updatePhysics({ temperature_c: Number(e.target.value) || 0 })}
                  className="studio-input h-8 text-[11px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                hPa
                <input
                  type="number"
                  value={env.physics.pressure_hpa}
                  onChange={(e) => updatePhysics({ pressure_hpa: Number(e.target.value) || 1013 })}
                  className="studio-input h-8 text-[11px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                Humidity %
                <input
                  type="number"
                  value={env.physics.humidity_pct}
                  onChange={(e) => updatePhysics({ humidity_pct: Number(e.target.value) || 0 })}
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
                      updatePhysics({ wind_mps: wind })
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
              onChange={(v) => updatePhysics({ turbulence_intensity: v })}
            />
            <div className="flex flex-col gap-2">
              <Switch
                size="sm"
                label="Ground Effect"
                checked={env.physics.ground_effect_enabled}
                onChange={(checked) => updatePhysics({ ground_effect_enabled: checked })}
              />
              <Switch
                size="sm"
                label="Vortex Ring State"
                checked={env.physics.vortex_ring_enabled}
                onChange={(checked) => updatePhysics({ vortex_ring_enabled: checked })}
              />
            </div>
          </div>

          <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
            <div className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
              Surface Friction, Water &amp; Solver
            </div>
            <GlassSelect
              label="Ground Material"
              className="w-full"
              value={env.physics.ground_material}
              onValueChange={(val) => {
                if (!val) return
                updatePhysics({ ground_material: val })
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
              onChange={(v) => updatePhysics({ ground_friction_static: v })}
            />
            <RangeSlider
              label="Dynamic Friction (μ_d)"
              size="sm"
              min={0.05}
              max={1.2}
              step={0.05}
              value={env.physics.ground_friction_dynamic}
              onChange={(v) => updatePhysics({ ground_friction_dynamic: v })}
            />
            <Switch
              size="sm"
              label="Enable Water Physics"
              checked={env.physics.water_enabled}
              onChange={(checked) => updatePhysics({ water_enabled: checked })}
            />
            {env.physics.water_enabled && (
              <div className="grid grid-cols-2 gap-2">
                <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                  Water Level (m)
                  <input
                    type="number"
                    step="0.5"
                    value={env.physics.water_level_m}
                    onChange={(e) => updatePhysics({ water_level_m: Number(e.target.value) || 0 })}
                    className="studio-input h-8 text-[11px]"
                  />
                </label>
                <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                  Density (kg/m³)
                  <input
                    type="number"
                    value={env.physics.water_density_kgm3}
                    onChange={(e) =>
                      updatePhysics({ water_density_kgm3: Number(e.target.value) || 1000 })
                    }
                    className="studio-input h-8 text-[11px]"
                  />
                </label>
                <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                  Current X (m/s)
                  <input
                    type="number"
                    step="0.2"
                    value={env.physics.water_current_mps?.[0] ?? 0}
                    onChange={(e) => {
                      const cur = [...(env.physics.water_current_mps ?? [0, 0, 0])] as [number, number, number]
                      cur[0] = Number(e.target.value) || 0
                      updatePhysics({ water_current_mps: cur })
                    }}
                    className="studio-input h-8 text-[11px]"
                  />
                </label>
                <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                  Current Y (m/s)
                  <input
                    type="number"
                    step="0.2"
                    value={env.physics.water_current_mps?.[1] ?? 0}
                    onChange={(e) => {
                      const cur = [...(env.physics.water_current_mps ?? [0, 0, 0])] as [number, number, number]
                      cur[1] = Number(e.target.value) || 0
                      updatePhysics({ water_current_mps: cur })
                    }}
                    className="studio-input h-8 text-[11px]"
                  />
                </label>
              </div>
            )}
            <RangeSlider
              label={`Physics Step Rate (${env.physics.physics_hz} Hz)`}
              size="sm"
              min={60}
              max={480}
              step={30}
              value={env.physics.physics_hz}
              onChange={(v) => updatePhysics({ physics_hz: v })}
            />
          </div>

          <GlassButton
            size="md"
            material="tinted"
            disabled={saving}
            onClick={() => commitEnv(env, 'Physics applied live')}
            className={physicsDirty ? 'w-full bg-[#F5F4F0] text-black' : 'w-full bg-[#F5F4F0] text-black'}
          >
            {saving
              ? 'Applying…'
              : physicsDirty
                ? 'Apply Unsaved World Physics'
                : 'Apply World Physics'}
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
              className="w-12 !px-0 bg-[#F5F4F0] text-black"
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
                    onChange={(checked) => updateIncident(inc.id, { enabled: checked }, true)}
                  />
                </div>

                <div className="grid grid-cols-2 gap-1.5">
                  <select
                    value={inc.trigger_mode}
                    onChange={(e) =>
                      updateIncident(inc.id, { trigger_mode: e.target.value as TriggerMode }, true)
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
                      updateIncident(inc.id, { trigger_value: Number(e.target.value) || 0 }, false)
                    }
                    onBlur={() => commitEnv(env, 'Incident trigger updated', true)}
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
                      setNotice({ kind: 'success', text: `Triggered: ${inc.name}` })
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
                    className="w-8 !px-0 bg-[#241416] text-rose-300"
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
              className="w-full bg-[#1f1f1f] text-white"
            >
              Save Incident Profile
            </GlassButton>
          )}
        </div>
      )}
    </div>
  )
}
