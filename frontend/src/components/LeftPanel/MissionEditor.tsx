import { useState } from 'react'
import { GlassButton } from '@/components/liquid-glass'
import { missionPointFromSurface } from '@/realworld/mission'
import { makeTerrainSampler } from '@/realworld/terrainMesh'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type { MissionPoint } from '@/types/dronelab'

const AXES = ['East', 'North', 'Up']

export function MissionEditor() {
  const env = useDroneLabStore((s) => s.env)
  const [coordinates, setCoordinates] = useState(['', '', ''])
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const plan = env.resolved_mission
  const spawn = plan?.spawn_position ?? env.spawn_position
  const stops = env.waypoints
  const ready = coordinates.slice(0, 2).every((value) => value.trim() && Number.isFinite(Number(value)))

  const save = async (action: () => Promise<unknown>) => {
    setSaving(true)
    setError(null)
    try {
      await action()
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : String(problem))
    } finally {
      setSaving(false)
    }
  }

  const setPoint = (start: boolean) => {
    const { robot, realWorldScene, realWorldTerrain, navWaypointAglM, setSpawnPosition, addWaypoint } = useDroneLabStore.getState()
    const [east, north] = coordinates.map(Number)
    const terrain = env.terrain
    const sample = realWorldScene && realWorldTerrain
      ? makeTerrainSampler(realWorldTerrain, realWorldScene.terrain.cols, realWorldScene.terrain.rows, ...realWorldScene.size_m)
      : makeTerrainSampler(terrain.heights, terrain.grid_size, terrain.grid_size, terrain.size_m, terrain.size_m)
    const point = missionPointFromSurface(robot, env, east, north, sample(east, north), navWaypointAglM)
    if (coordinates[2].trim()) point[2] = Number(coordinates[2])
    void save(async () => {
      if (start) await setSpawnPosition(point, true)
      else await addWaypoint(point)
      setCoordinates(['', '', ''])
    })
  }

  const pick = (role: 'start' | 'waypoint') => {
    const { setNavPlacement, setNavToolActive } = useDroneLabStore.getState()
    setNavPlacement(role)
    setNavToolActive(true)
  }

  return <div className="flex flex-col gap-2.5">
    <div className="flex items-center justify-between gap-2 text-xs">
      <span>Start <span className="font-mono text-muted">{spawn.map((value) => value.toFixed(1)).join(', ')} m</span></span>
      <button type="button" className="text-accent" disabled={!env.spawn_user_defined || saving}
        onClick={() => void save(() => useDroneLabStore.getState().saveEnv({ ...env, spawn_user_defined: false }))}>
        {env.spawn_user_defined ? 'Use automatic start' : 'Automatic'}
      </button>
    </div>
    <div className="grid grid-cols-3 gap-1.5">
      {AXES.map((axis, i) => <label key={axis} className="flex min-w-0 flex-col gap-1 text-[10px] text-muted">
        {axis} (m)
        <input type="number" step="any" value={coordinates[i]} placeholder={i === 2 ? 'Auto' : undefined}
          onChange={(e) => setCoordinates(coordinates.map((value, index) => index === i ? e.target.value : value))}
          className="studio-input h-7 min-w-0 font-mono text-[11px]" />
      </label>)}
    </div>
    <div className="flex flex-wrap gap-1.5">
      <GlassButton size="sm" disabled={!ready || saving} onClick={() => setPoint(true)}>Set start</GlassButton>
      <GlassButton size="sm" disabled={!ready || saving} onClick={() => setPoint(false)}>Add waypoint</GlassButton>
      <GlassButton size="sm" onClick={() => pick('start')}>Pick start in 3D</GlassButton>
      <GlassButton size="sm" onClick={() => pick('waypoint')}>Pick waypoint in 3D</GlassButton>
    </div>
    {(error || plan?.error) && <p role="status" className="text-xs text-rose-300">{error ?? plan?.error}</p>}
    {!stops.length && !plan?.error && <p className="text-xs text-muted">Add a waypoint to set the finish.</p>}
    <ol className="flex max-h-52 flex-col gap-1.5 overflow-y-auto">
      {stops.map((point, index) => <li key={`${index}-${point.join(',')}`} className="flex items-center gap-1 text-xs">
        <span className="w-12 shrink-0 text-muted">{index === stops.length - 1 ? 'Finish' : `Via ${index + 1}`}</span>
        {point.map((value, axis) => <input key={axis} type="number" step="any" defaultValue={Number(value.toFixed(2))}
          aria-label={`Waypoint ${index + 1} ${AXES[axis]}`}
          onBlur={(e) => {
            const next = e.currentTarget.valueAsNumber
            if (!Number.isFinite(next) || next === Number(value.toFixed(2))) return
            const updated = [...point] as MissionPoint
            updated[axis] = next
            void save(() => useDroneLabStore.getState().moveWaypoint(index, updated))
          }} className="studio-input h-7 min-w-0 flex-1 px-1 font-mono text-[10px]" />)}
        <button type="button" disabled={saving || index === 0} aria-label={`Move waypoint ${index + 1} earlier`}
          onClick={() => void save(() => useDroneLabStore.getState().reorderWaypoint(index, index - 1))}>↑</button>
        <button type="button" disabled={saving || index === stops.length - 1} aria-label={`Move waypoint ${index + 1} later`}
          onClick={() => void save(() => useDroneLabStore.getState().reorderWaypoint(index, index + 1))}>↓</button>
        <button type="button" disabled={saving} aria-label={`Remove waypoint ${index + 1}`} className="text-rose-300"
          onClick={() => void save(() => useDroneLabStore.getState().removeWaypoint(index))}>✕</button>
      </li>)}
    </ol>
  </div>
}
