import { useState } from 'react'
import type { EnvironmentSpec, RobotSpec, EarthSeason } from '@/types/dronelab'
import { GlassButton } from '@/components/liquid-glass'
import { SectionLabel } from './PanelPrimitives'

type Field = [string, number, number, number, number, (v: number) => void]

function NumberField({ field }: { field: Field }) {
  const [label,value,min,max,step,set] = field
  const [draft,setDraft] = useState<string | null>(null)
  return <label className="flex flex-col gap-1 text-[10.5px] text-muted">
    {label}
    <input className="studio-input h-8 w-full px-2 font-mono text-xs" type="number"
      value={draft ?? Number(value.toFixed(5))} min={min} max={max} step={step}
      onChange={e => setDraft(e.target.value)}
      onKeyDown={e => { if (e.key === 'Enter') e.currentTarget.blur() }}
      onBlur={e => {
        const n = e.target.valueAsNumber
        setDraft(null)
        if (draft !== null && Number.isFinite(n)) set(Math.max(min,Math.min(max,n)))
      }} />
  </label>
}

function Fields({ fields }: { fields: Field[] }) {
  return <div className="grid grid-cols-2 gap-x-2 gap-y-1.5">
    {fields.map(field => <NumberField key={field[0]} field={field} />)}
  </div>
}

export function MarineControls({ robot, setRobot, density, saving, onApply }: {
  robot: RobotSpec
  setRobot: (robot: RobotSpec) => void
  density: number
  saving: boolean
  onApply: () => void
}) {
  const profile = robot.structure_profile ?? {}
  const surface = robot.category === 'usv_surface'
  const glider = profile.hull_type === 'glider'
  const patch = (changes: Partial<RobotSpec>) => setRobot({ ...robot, ...changes })
  const update = (changes: Record<string, unknown>) => patch({ structure_profile: { ...profile, ...changes } })
  const cb = Array.isArray(profile.cb_offset_m) ? profile.cb_offset_m : [0, 0, .025]
  const added = Array.isArray(profile.added_mass_ratio) ? profile.added_mass_ratio : [0, 1, 2].map(() => Number(profile.added_mass_ratio ?? .5))
  const mass = robot.mass_kg + robot.payload_kg
  const supported = robot.buoyancy_volume_m3 * density
  const axes = ['Surge', 'Sway', 'Heave']
  const thrust = robot.actuators.filter((a) => a.type === 'thruster')
  const motor = thrust[0]
  const editThrusters = (values: Partial<typeof motor>) => patch({
    actuators: robot.actuators.map((a) => a.type === 'thruster' ? { ...a, ...values } : a),
  })
  return <div className="flex flex-col gap-3">
    <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
      <SectionLabel title={surface ? 'Waterline & stability' : 'Hull & buoyancy'} />
      <div className="text-[11px] leading-relaxed text-muted">
        {surface ? 'Twin screws · surge and differential steering' : glider ? 'Buoyancy pump · trim mass · steering'
          : profile.hull_type === 'torpedo' ? 'Stern screw · planes and rudder' : 'Vectored thrust · depth and attitude control'}
      </div>
      <Fields fields={[
        ['Dry mass (kg)', robot.mass_kg, .1, 5000, .1, mass_kg => patch({ mass_kg })],
        ['Payload (kg)', robot.payload_kg, 0, 1000, .1, payload_kg => patch({ payload_kg })],
        ['Displacement (L)', robot.buoyancy_volume_m3*1000, .1, 10000, .05, v => patch({ buoyancy_volume_m3: v/1000 })],
        surface
          ? ['Metacentric ht (m)', Number(profile.metacentric_height_m), .01, 3, .01, v => update({ metacentric_height_m: v })]
          : ['Depth rating (m)', Number(profile.depth_rating_m ?? 100), 1, 11000, 1, v => update({ depth_rating_m: v })],
        ...(!surface ? [['Buoyancy Z (m)', Number(cb[2]), -.5, .5, .001, (v: number) => update({ cb_offset_m: [cb[0], cb[1], v] })] as Field] : []),
        ...(!surface ? [['Light reach (m)', Number(profile.camera_lights_m ?? (robot.sensors.camera_enabled ? 8 : 0)), 0, 40, .5, (v: number) => update({ camera_lights_m: v })] as Field] : []),
        ...(glider ? [['Ballast stroke (L)', Number(profile.ballast_range_l), .01, 5, .01, (v: number) => update({ ballast_range_l: v })] as Field] : []),
      ]} />
      <div className="rounded-lg bg-cyan-500/10 p-2 font-mono text-[10.5px] text-cyan-200">
        {surface ? `Static immersion ${(100*mass/supported).toFixed(1)}%` : `Net lift ${((supported-mass)*9.80665).toFixed(2)} N`} · {density.toFixed(1)} kg/m³
      </div>
      {surface && mass >= supported && <div className="text-xs text-amber-300">Increase displacement or reduce load to float.</div>}
      {!surface && <button type="button" className="cursor-pointer text-left text-xs text-accent"
        onClick={() => patch({ buoyancy_volume_m3: mass / density })}>Trim for neutral buoyancy</button>}
    </div>
    <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
      <SectionLabel title="Hydrodynamics" />
      <Fields fields={axes.flatMap((axis, i): Field[] => [
        [axis + ' drag Cd', robot.drag_coeffs[i], .01, 5, .01, v => {
          const coeffs = [...robot.drag_coeffs] as RobotSpec['drag_coeffs']
          coeffs[i] = v
          patch({ drag_coeffs: coeffs })
        }],
        [axis + ' added mass ×', added[i], 0, 3, .05, v => update({ added_mass_ratio: added.map((a, j) => i === j ? v : a) })],
      ])} />
    </div>
    <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
      <SectionLabel title={motor ? 'Thrusters & ranging' : 'Navigation'} />
      <Fields fields={[
        ...(motor ? [
          ['Max RPM', motor.max_rpm, 100, 15000, 50, (max_rpm: number) => editThrusters({ max_rpm })],
          ['Spool time (s)', motor.motor_time_constant_s, .01, 2, .01, (v: number) => editThrusters({ motor_time_constant_s: v, motor_tau_down_s: v*1.5 })],
          ['Static thrust (N)', motor.thrust_coeff_kt*(motor.max_rpm*Math.PI/30)**2, .1, 2000, 1,
            (v: number) => editThrusters({ thrust_coeff_kt: v/(motor.max_rpm*Math.PI/30)**2 })],
        ] as Field[] : []),
        [surface ? 'Radar range (m)' : 'Sonar range (m)', robot.sensors.lidar_max_range_m, 2, 150, 1,
          v => patch({ sensors: { ...robot.sensors, lidar_max_range_m: v } })],
      ]} />
    </div>
    <GlassButton size="md" material="tinted" disabled={saving} onClick={onApply} className="w-full bg-ink text-black">
      {saving ? 'Applying…' : 'Apply marine settings'}
    </GlassButton>
  </div>
}

export function OceanControls({ env, onChange, onSeason, onApply }: {
  env: EnvironmentSpec
  onChange: (env: EnvironmentSpec) => void
  onSeason: (season: EarthSeason) => void
  onApply: () => void
}) {
  const p = env.physics
  const meta = env.source_metadata?.bathymetry as Record<string, unknown> | undefined
  const offshore = p.salinity_psu !== 0 && Number(meta?.mean_depth_m ?? 0) > 200
  const patch = (values: Partial<typeof p>) => onChange({
    ...env, physics: { ...p, ...values },
    water_zones: env.water_zones.map(z => z.kind === 'ocean' && values.water_current_mps ? { ...z, flow_mps: values.water_current_mps } : z),
  })
  const current = p.water_current_mps
  const changeWater = (water_temperature_c: number, salinity_psu: number) => patch({
    water_temperature_c, salinity_psu, water_density_kgm3: 1026 + .77*(salinity_psu-35) - .20*(water_temperature_c-15),
  })
  return <>
    <div className="flex items-center justify-between gap-1 border-t border-white/10 pt-2 text-xs">
      <span>Local season</span>
      <select aria-label="Ocean season" className="studio-input h-7 px-2" value={String(meta?.season ?? 'summer')}
        onChange={e => onSeason(e.target.value as EarthSeason)}>
        {['spring','summer','autumn','winter'].map(s => <option key={s} value={s}>{s[0].toUpperCase()+s.slice(1)}</option>)}
      </select>
    </div>
    <div className="text-[10.5px] text-muted">{String(meta?.water_conditions_source ?? 'Scene settings')} · {env.incidents.find(i => i.type === 'fish_school')?.name ?? 'Local waters'}</div>
    <Fields fields={[
      ['East flow (m/s)', current[0], -5, 5, .05, v => patch({water_current_mps:[v,current[1],current[2]]})],
      ['North flow (m/s)', current[1], -5, 5, .05, v => patch({water_current_mps:[current[0],v,current[2]]})],
      ['Surface temp (°C)', p.water_temperature_c ?? 12, -2, 40, .5, v => changeWater(v, p.salinity_psu ?? 35)],
      ['Salinity (PSU)', p.salinity_psu ?? 35, 0, 45, .5, v => changeWater(p.water_temperature_c ?? 12, v)],
      ['Wave height (m)', p.wave_height_m ?? 0, 0, 8, .05, v => patch({wave_height_m:v})],
      ['Period (s)', p.wave_period_s ?? 6, 1, 30, .5, v => patch({wave_period_s:v})],
      ['Direction (° from E)', p.wave_heading_deg ?? 0, -180, 180, 5, v => patch({wave_heading_deg:v})],
      ['Upwelling (m/s)', current[2], -1, 1, .01, v => patch({water_current_mps:[current[0],current[1],v]})],
      ['Water clarity (m)', p.water_visibility_m ?? (offshore ? 26 : 9), 0.2, 100, .5, v => patch({water_visibility_m:v})],
      ['Acoustic clutter', p.acoustic_clutter ?? (offshore ? .17 : .36), 0, 1, .01, v => patch({acoustic_clutter:v})],
      ['Marine snow', p.marine_snow ?? (offshore ? .18 : .40), 0, 1, .01, v => patch({marine_snow:v})],
    ]} />
    <button type="button" className="text-left text-xs text-accent" onClick={() => patch({water_visibility_m:null, acoustic_clutter:null, marine_snow:null})}>
      Restore local visibility and acoustics defaults
    </button>
    <GlassButton size="sm" material="tinted" onClick={onApply} className="w-full">Apply sea state</GlassButton>
  </>
}
