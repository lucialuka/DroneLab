import { useMemo, useRef, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  CheckmarkCircle02Icon,
  Download01Icon,
  DroneIcon,
  File02Icon,
  Search01Icon,
} from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { GlassSelect } from '@/components/liquid-glass/glass-select'
import { RangeSlider } from '@/components/liquid-glass/controls/RangeSlider'
import { Switch } from '@/components/liquid-glass/controls/Switch'
import { MarineControls } from './MarineControls'
import { BatterySection } from './BatterySection'
import { ImportCadCard } from './ImportCadCard'
import {
  CollapsibleSection,
  InlineNotice,
  MetricTile,
  SectionLabel,
  SegmentedBar,
} from './PanelPrimitives'
import { ThermalSection } from './ThermalSection'
import { api } from '@/lib/api'
import { formatNum, triggerFileDownload } from '@/lib/utils'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type {
  ActuatorSpec,
  ControlMode,
  ManualExtractionResult,
  RobotCategory,
  RobotFamily,
  RobotSpec,
} from '@/types/dronelab'

type DeviceTab = 'fleet' | 'airframe' | 'power' | 'compute'
type DomainFilter = 'All' | 'Air' | 'Land' | 'Marine'
type CategoryFilterId = 'all' | 'multirotor' | 'vtol_wing' | 'legged' | 'rover' | 'surface' | 'underwater'
const DOMAIN_FILTERS: DomainFilter[] = ['All', 'Air', 'Land', 'Marine']

const CATEGORY_FILTERS: { id: CategoryFilterId; label: string }[] = [
  { id: 'all', label: 'All' },
  { id: 'multirotor', label: 'Multirotor' },
  { id: 'vtol_wing', label: 'VTOL & Wing' },
  { id: 'legged', label: 'Legged' },
  { id: 'rover', label: 'Rover' },
  { id: 'surface', label: 'Surface vessels' },
  { id: 'underwater', label: 'Submersibles' },
]

const CONTROL_MODE_OPTIONS = [
  { value: 'ctbr', label: 'CTBR (Thrust + Body Rates)' },
  { value: 'direct_motor', label: 'Direct Motor / Rotor' },
  { value: 'attitude', label: 'Attitude + Throttle' },
  { value: 'rover_ackermann', label: 'Rover Ackermann' },
  { value: 'quadruped_vel', label: 'Quadruped Velocity' },
  { value: 'auv_wrench', label: 'AUV 6-DoF Wrench' },
]

function matchesCategoryFilter(category: RobotCategory, filter: CategoryFilterId): boolean {
  if (filter === 'all') return true
  if (filter === 'multirotor') {
    return (
      category === 'quadrotor_x' ||
      category === 'quadrotor_plus' ||
      category === 'hexarotor' ||
      category === 'octorotor' ||
      category === 'coaxial' ||
      category === 'custom'
    )
  }
  if (filter === 'vtol_wing') return category === 'fixed_wing' || category === 'vtol_tiltrotor'
  if (filter === 'legged') return category === 'quadruped' || category === 'humanoid'
  if (filter === 'rover') return category === 'ugv_rover'
  return filter === 'surface' ? category === 'usv_surface' : category === 'auv_underwater'
}

function matchesDomain(robot: RobotSpec, filter: DomainFilter): boolean {
  const marine = robot.category === 'usv_surface' || robot.category === 'auv_underwater'
  const land = matchesCategoryFilter(robot.category, 'legged') || matchesCategoryFilter(robot.category, 'rover')
  return filter === 'All' ||
    (filter === 'Air' && !land && !marine) ||
    (filter === 'Land' && land) ||
    (filter === 'Marine' && (marine || robot.structure_profile?.amphibious === true))
}

function propulsionCount(robot: RobotSpec): number {
  return robot.actuators.filter(({ type }) => type === 'rotor' || type === 'thruster' || type === 'wheel').length
}

export function DevicePanel() {
  const robot = useDroneLabStore((s) => s.robot)
  const catalog = useDroneLabStore((s) => s.catalog)
  const robotFamilies = useDroneLabStore((s) => s.robotFamilies)
  const simFrame = useDroneLabStore((s) => s.simFrame)
  const saveRobot = useDroneLabStore((s) => s.saveRobot)
  const setRobot = useDroneLabStore((s) => s.setRobot)
  const validateHardwareRealism = useDroneLabStore((s) => s.validateHardwareRealism)

  const [tab, setTab] = useState<DeviceTab>('fleet')
  const [query, setQuery] = useState('')
  const [domainFilter, setDomainFilter] = useState<DomainFilter>('All')
  const [categoryFilter, setCategoryFilter] = useState<CategoryFilterId>('all')
  const [motorCount, setMotorCount] = useState('')
  const [saving, setSaving] = useState(false)
  const [importingCad, setImportingCad] = useState(false)
  const [parsingManual, setParsingManual] = useState(false)
  const [manualResult, setManualResult] = useState<ManualExtractionResult | null>(null)
  const [notice, setNotice] = useState<{ kind: 'success' | 'error'; text: string } | null>(null)

  const manualInputRef = useRef<HTMLInputElement>(null)
  const latestSave = useRef(0)

  const families = useMemo<RobotFamily[]>(() =>
      robotFamilies.length > 0
        ? robotFamilies
        : (() => {
            const grouped = new Map<string, RobotSpec[]>()
            for (const r of catalog) {
              const fid = r.family_id || r.id
              const list = grouped.get(fid)
              if (list) list.push(r)
              else grouped.set(fid, [r])
            }
            return Array.from(grouped.entries()).map(([fid, vars]) => {
              const sorted = [...vars].sort(
                (a, b) => (a.size_rank ?? 0) - (b.size_rank ?? 0) || a.mass_kg - b.mass_kg,
              )
              const head = sorted[0]
              return {
                family_id: fid,
                family_name: head.family_name || head.name,
                manufacturer: head.manufacturer,
                category: head.category,
                variant_count: sorted.length,
                variants: sorted,
              }
            })
          })(), [catalog, robotFamilies])

  const motorCounts = useMemo(() =>
    Array.from(new Set(families.flatMap((family) => family.variants.map(propulsionCount))))
      .sort((a, b) => a - b), [families])

  const filteredFamilies = useMemo<RobotFamily[]>(() => {
    const terms = query.trim().toLowerCase().split(/\s+/).filter(Boolean)
    return families.flatMap((family) => {
      const variants = family.variants.filter((variant) => {
        if (!matchesDomain(variant, domainFilter) || !matchesCategoryFilter(variant.category, categoryFilter)) return false
        if (motorCount !== '' && propulsionCount(variant) !== Number(motorCount)) return false
        const searchable = [
          variant.id, variant.model_asset_source?.id, variant.name, variant.manufacturer, variant.category,
          family.family_name, variant.size_label, variant.description,
        ].join(' ').toLowerCase()
        return terms.every((term) => searchable.includes(term))
      })
      return variants.length ? [{ ...family, variants, variant_count: variants.length }] : []
    })
  }, [families, query, domainFilter, categoryFilter, motorCount])

  const filteredVariantCount = useMemo(
    () => filteredFamilies.reduce((sum, f) => sum + f.variants.length, 0),
    [filteredFamilies],
  )
  const filtersActive = Boolean(query || domainFilter !== 'All' || categoryFilter !== 'all' || motorCount !== '')
  const clearFilters = () => {
    setQuery('')
    setDomainFilter('All')
    setCategoryFilter('all')
    setMotorCount('')
  }

  const commitRobot = async (next: RobotSpec, label?: string, silent = false) => {
    const saveAttempt = ++latestSave.current
    setRobot(next)
    setSaving(true)
    if (!silent) setNotice(null)
    try {
      await saveRobot(next)
      if (saveAttempt !== latestSave.current) return
      validateHardwareRealism().catch(() => {})
      if (!silent) setNotice({ kind: 'success', text: label || `Saved · ${next.name}` })
    } catch (err) {
      if (saveAttempt !== latestSave.current) return
      setNotice({
        kind: 'error',
        text: `Failed to save drone: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      if (saveAttempt === latestSave.current) setSaving(false)
    }
  }

  const updateAllActuators = (patch: Partial<ActuatorSpec>) => {
    setRobot({
      ...robot,
      actuators: robot.actuators.map((a) => ({ ...a, ...patch })),
    })
  }

  const updateActuator = (idx: number, patch: Partial<ActuatorSpec>) => {
    setRobot({
      ...robot,
      actuators: robot.actuators.map((a, i) => (i === idx ? { ...a, ...patch } : a)),
    })
  }

  const updateInertiaCell = (row: number, col: number, val: number) => {
    const mat = robot.inertia_matrix.map((r) => [...r]) as RobotSpec['inertia_matrix']
    mat[row][col] = Number.isFinite(val) ? val : 0
    if (row !== col) mat[col][row] = mat[row][col]
    setRobot({ ...robot, inertia_matrix: mat })
  }

  const handleCadImport = async (file: File) => {
    setImportingCad(true)
    setNotice(null)
    try {
      const res = await api.uploadRobotCad(file)
      const nextRobot = 'robot' in res ? res.robot : res
      setRobot(nextRobot)
      validateHardwareRealism().catch(() => {})
      setNotice({ kind: 'success', text: `Imported CAD model · ${nextRobot.name || file.name}` })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Import failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setImportingCad(false)
    }
  }

  const handleManualParse = async (file: File) => {
    setParsingManual(true)
    setNotice(null)
    try {
      const res = await api.uploadRobotManual(file, true)
      setManualResult(res)
      if (res.robot) setRobot(res.robot)
      setNotice({
        kind: 'success',
        text: `Datasheet parsed · ${res.applied_fields?.length ?? 0} specs applied`,
      })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Manual parse failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setParsingManual(false)
    }
  }

  const density = useDroneLabStore((s) => s.env.physics.water_density_kgm3)
  const marine = robot.category === 'usv_surface' || robot.category === 'auv_underwater'
  const surface = robot.category === 'usv_surface'
  const metrics = robot.derived_metrics
  const hoverTwr = metrics?.hover_twr ?? 0
  const maxThrust = metrics?.max_total_thrust_n ?? 0
  const endurance = metrics?.est_endurance_min ?? 0
  const leadAct = robot.actuators[0]
  const totalMass = robot.mass_kg + robot.payload_kg

  return (
    <div className="flex flex-col gap-3.5">
      {/* Compact Optical Header (Zero duplicate N=4 badge) */}
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 flex-1">
          <h2 className="truncate text-[15px] font-semibold tracking-[-0.015em] text-ink">
            {robot.name}
          </h2>
          <p className="mt-0.5 truncate text-[11.5px] text-muted">
            {robot.manufacturer} · {robot.category.replace(/_/g, ' ')} · {robot.actuators.length} act
          </p>
          {robot.model_asset_source && (
            <a
              href={robot.model_asset_source.url}
              target="_blank"
              rel="noreferrer"
              className="mt-1 inline-block text-[11px] text-accent hover:underline"
            >
              Mesh source{robot.model_asset_source.license !== 'NOASSERTION' && ` · ${robot.model_asset_source.license}`}
            </a>
          )}
        </div>
        <GlassButton
          size="sm"
          material="tinted"
          aria-label="Export URDF"
          onClick={() => triggerFileDownload(api.exportRobotUrdfUrl(), `${robot.id}.urdf`)}
          className="shrink-0 bg-raised text-ink"
          icon={<HugeiconsIcon icon={Download01Icon} />}
          iconPosition="start"
        >
          URDF
        </GlassButton>
      </div>

      {/* 4-Tile Interactive Summary Strip (clicking jumps to section) */}
      <div className="grid grid-cols-4 gap-1.5">
        <MetricTile
          label="Mass"
          value={`${formatNum(totalMass, 2)}kg`}
          onClick={() => setTab('airframe')}
          title={marine ? 'Hull & hydrodynamics' : 'Jump to Airframe & Propulsion'}
        />
        <MetricTile
          label={marine ? surface ? 'Immersed' : 'Rating' : 'TWR'}
          value={marine ? surface ? `${formatNum(100 * totalMass / Math.max(.001, density * robot.buoyancy_volume_m3), 0)}%` : `${robot.structure_profile?.depth_rating_m ?? 100}m` : hoverTwr > 0 ? `${formatNum(hoverTwr, 2)}×` : '—'}
          tone={marine ? 'accent' : hoverTwr >= 1.8 ? 'good' : hoverTwr >= 1.2 ? 'warn' : hoverTwr > 0 ? 'danger' : 'default'}
          onClick={() => setTab('airframe')}
          title={marine ? surface ? 'Static submerged volume fraction' : 'Rated working depth' : 'Thrust-to-weight ratio'}
        />
        <MetricTile
          label={marine ? 'Energy' : 'Power'}
          value={marine ? `${formatNum(robot.battery.nominal_voltage_v * robot.battery.capacity_mah / 1000, 0)}Wh` : endurance > 0 ? `${formatNum(endurance, 0)}m` : `${robot.battery.cells_s}S`}
          onClick={() => setTab('power')}
          title="Jump to Battery Management"
        />
        <MetricTile
          label="NPU"
          value={`${robot.edge_target.tops}T`}
          tone="accent"
          onClick={() => setTab('compute')}
          title={`${robot.edge_target.device_name} — Jump to Compute & Thermal`}
        />
      </div>

      {/* Clean 4-Segment Switcher */}
      <SegmentedBar<DeviceTab>
        ariaLabel="Drone configuration sections"
        value={tab}
        onChange={setTab}
        options={[
          { id: 'fleet', label: 'Warehouse' },
          { id: 'airframe', label: marine ? 'Marine' : 'Airframe' },
          { id: 'power', label: 'Power' },
          { id: 'compute', label: 'Compute' },
        ]}
      />

      <InlineNotice notice={notice} onDismiss={() => setNotice(null)} />

      {/* TAB 1: FLEET CATALOG & CAD IMPORT */}
      {tab === 'fleet' && (
        <div className="flex flex-col gap-3">
          {/* Req #6: Refined Import CAD / Model Card with FileImportIcon + "Import" */}
          <ImportCadCard
            title="Import CAD / Model"
            formatsLabel="URDF, SDF, MJCF, STL, OBJ, GLB, STEP, USD, PX4"
            busy={importingCad}
            onFileSelected={handleCadImport}
          />

          {/* Catalog Picker */}
          <div className="flex flex-col gap-2">
            <SectionLabel title="Robot designs" />

            <div className="relative">
              <HugeiconsIcon
                icon={Search01Icon}
                className="pointer-events-none absolute top-1/2 left-3 size-3.5 -translate-y-1/2 text-faint"
              />
              <input
                type="search"
                aria-label="Search designs"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search by name or maker"
                className="studio-input h-9 w-full pl-9 text-[13px]"
              />
            </div>

            <div role="group" aria-label="Operating environment" className="grid grid-cols-4 gap-1 rounded-xl border border-white/10 bg-white/[0.04] p-1">
              {DOMAIN_FILTERS.map((domain) => (
                <button
                  key={domain}
                  type="button"
                  aria-pressed={domainFilter === domain}
                  onClick={() => {
                    setDomainFilter(domain)
                    setCategoryFilter('all')
                  }}
                  className={`min-h-7 cursor-pointer rounded-lg px-1 text-[12px] font-semibold focus-visible:outline-2 focus-visible:outline-accent ${
                    domainFilter === domain ? 'bg-ink text-canvas' : 'text-muted hover:text-ink'
                  }`}
                >
                  {domain}
                </button>
              ))}
            </div>
            <div className="grid grid-cols-2 gap-2">
              <label className="flex min-w-0 flex-col gap-1 text-[12px] text-muted">
                Vehicle type
                <select
                  className="studio-input min-h-8 w-full text-[13px] text-ink"
                  value={categoryFilter}
                  onChange={(e) => setCategoryFilter(e.target.value as CategoryFilterId)}
                >
                  {CATEGORY_FILTERS.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
                </select>
              </label>
              <label className="flex min-w-0 flex-col gap-1 text-[12px] text-muted">
                Motors / thrusters
                <select
                  className="studio-input min-h-8 w-full text-[13px] text-ink"
                  value={motorCount}
                  onChange={(e) => setMotorCount(e.target.value)}
                >
                  <option value="">Any count</option>
                  {motorCounts.map((count) => <option key={count} value={count}>{count}</option>)}
                </select>
              </label>
            </div>
            <div className="flex min-h-7 items-center justify-between gap-1 text-[12px] text-muted">
              <span role="status">{filteredVariantCount} {filteredVariantCount === 1 ? 'design' : 'designs'} · {filteredFamilies.length} {filteredFamilies.length === 1 ? 'family' : 'families'}</span>
              {filtersActive && (
                <button type="button" onClick={clearFilters} className="min-h-7 rounded px-1 font-semibold text-ink underline decoration-white/40 underline-offset-4 focus-visible:outline-2 focus-visible:outline-accent">
                  Clear filters
                </button>
              )}
            </div>

            <div className="flex max-h-[340px] flex-col gap-1.5 overflow-y-auto pr-0.5">
              {filteredFamilies.map((fam) => {
                const activeVariant = fam.variants.find((v) => v.id === robot.id)
                const preview = activeVariant ?? fam.variants[0]
                const isSelected = Boolean(activeVariant)
                return (
                  <div
                    key={fam.family_id}
                    className={`flex flex-col gap-1.5 rounded-xl border p-2.5 transition-colors ${
                      isSelected
                        ? 'border-accent/65 bg-accent/10'
                        : 'border-white/[0.08] bg-white/[0.02] hover:border-white/18'
                    }`}
                  >
                    <button
                      type="button"
                      aria-label={fam.variants.length === 1 ? `Load ${preview.name}` : `Load ${preview.name} from ${fam.family_name}`}
                      aria-pressed={isSelected}
                      onClick={() => void commitRobot(preview)}
                      className="flex min-h-8 w-full cursor-pointer items-start justify-between gap-2 rounded-md text-left active:opacity-75 focus-visible:outline-2 focus-visible:outline-accent"
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <HugeiconsIcon
                            icon={DroneIcon}
                            className={`size-3.5 shrink-0 ${isSelected ? 'text-accent' : 'text-faint'}`}
                          />
                          <span className="truncate text-[12px] font-semibold text-ink">
                            {fam.variants.length === 1 ? preview.name : fam.family_name}
                          </span>
                        </div>
                        <div className="mt-0.5 truncate text-[10.5px] text-muted">
                          {preview.category === 'usv_surface' ? 'Surface' : preview.category === 'auv_underwater' ? 'Diving' : fam.manufacturer} · {formatNum(preview.mass_kg, 2)} kg ·{' '}
                          {propulsionCount(preview)} drive
                          {preview.model_asset_url ? ' · 3D mesh' : ''}
                        </div>
                      </div>
                      {isSelected && (
                        <HugeiconsIcon
                          icon={CheckmarkCircle02Icon}
                          className="size-4 shrink-0 text-accent"
                        />
                      )}
                    </button>

                    {fam.variants.length > 1 && (
                      <div className="flex flex-wrap gap-1">
                        {fam.variants.map((variant) => {
                          const isVarActive = variant.id === robot.id
                          const pillLabel =
                            variant.size_label || `${Math.round(variant.wheelbase_m * 1000)}mm`
                          return (
                            <button
                              key={variant.id}
                              type="button"
                              aria-label={`Load ${variant.name}`}
                              aria-pressed={isVarActive}
                              title={variant.name}
                              onClick={() => void commitRobot(variant)}
                              className={`min-h-7 cursor-pointer rounded-md border px-2 py-0.5 text-[11px] transition-colors active:opacity-75 focus-visible:outline-2 focus-visible:outline-accent motion-reduce:transition-none ${
                                isVarActive
                                  ? 'border-accent bg-accent text-[#fff]'
                                  : 'border-white/10 bg-white/[0.04] text-muted hover:border-white/25 hover:text-ink'
                              }`}
                            >
                              {pillLabel}
                            </button>
                          )
                        })}
                      </div>
                    )}
                  </div>
                )
              })}
              {filteredFamilies.length === 0 && (
                <div role="status" className="py-5 text-center text-[11.5px] text-muted">
                  No designs match the current filters.
                </div>
              )}
            </div>
          </div>

          {/* Progressive Disclosure: Datasheet / Manual AI Parser */}
          <CollapsibleSection
            title="Datasheet / Manual AI Parse"
            subtitle="Extract specs with citations from PDF, TXT, MD or JSON"
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 text-[11px] text-muted">
                <HugeiconsIcon icon={File02Icon} className="size-3.5 text-cyan-400" />
                <span>Auto-fill mass, motors &amp; battery</span>
              </div>
              <GlassButton
                size="sm"
                material="tinted"
                disabled={parsingManual}
                onClick={() => manualInputRef.current?.click()}
                className="bg-ink text-black"
              >
                {parsingManual ? 'Parsing…' : 'Select File'}
              </GlassButton>
              <input
                ref={manualInputRef}
                type="file"
                className="hidden"
                accept=".pdf,.txt,.md,.json"
                onChange={(e) => {
                  const file = e.target.files?.[0]
                  if (file) void handleManualParse(file)
                  e.target.value = ''
                }}
              />
            </div>
            {manualResult?.citations && Object.keys(manualResult.citations).length > 0 && (
              <div className="flex flex-col gap-1 border-t border-white/[0.08] pt-2">
                {Object.entries(manualResult.citations)
                  .slice(0, 6)
                  .map(([k, v]) => (
                    <div key={k} className="flex items-start justify-between gap-2 text-[10.5px]">
                      <span className="shrink-0 font-mono text-cyan-300">{k}</span>
                      <span className="truncate text-right text-muted">{String(v)}</span>
                    </div>
                  ))}
              </div>
            )}
          </CollapsibleSection>
        </div>
      )}

      {/* TAB 2: CORE AIRFRAME & PROPULSION */}
      {tab === 'airframe' && marine && (
        <MarineControls robot={robot} setRobot={setRobot} density={density} saving={saving}
          onApply={() => void commitRobot(robot, 'Marine settings applied')} />
      )}
      {tab === 'airframe' && !marine && (
        <div className="flex flex-col gap-3">
          {/* Core Mass, Payload & Layout */}
          <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
            <SectionLabel
              title="Airframe & Control"
              badge={
                robot.control_profile?.flight_stack ? (
                  <span className="rounded bg-accent/15 px-1.5 py-0.5 font-mono text-[9.5px] font-semibold text-accent">
                    {robot.control_profile.flight_stack}
                  </span>
                ) : null
              }
            />
            <div className="grid grid-cols-3 gap-1.5">
              <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                Mass (kg)
                <input
                  type="number"
                  step="0.05"
                  value={robot.mass_kg}
                  onChange={(e) => setRobot({ ...robot, mass_kg: Number(e.target.value) || 0.1 })}
                  className="studio-input h-8 font-mono text-[11.5px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                Payload (kg)
                <input
                  type="number"
                  step="0.05"
                  value={robot.payload_kg}
                  onChange={(e) => setRobot({ ...robot, payload_kg: Number(e.target.value) || 0 })}
                  className="studio-input h-8 font-mono text-[11.5px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                Span (m)
                <input
                  type="number"
                  step="0.01"
                  value={robot.wheelbase_m}
                  onChange={(e) =>
                    setRobot({ ...robot, wheelbase_m: Number(e.target.value) || 0.1 })
                  }
                  className="studio-input h-8 font-mono text-[11.5px]"
                />
              </label>
            </div>
            <GlassSelect
              label="Control Allocation"
              className="w-full"
              value={robot.control_mode}
              onValueChange={(val) => {
                if (val) void commitRobot({ ...robot, control_mode: val as ControlMode }, undefined, true)
              }}
              options={CONTROL_MODE_OPTIONS}
            />
          </div>

          {/* Unified Propulsion Quick-Tune (applies across all motors at once) */}
          {leadAct && (
            <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
              <SectionLabel
                title="Propulsion (All Motors)"
                badge={
                  <span className="font-mono text-[10px] font-semibold text-emerald-400">
                    {formatNum(maxThrust, 1)} N max
                  </span>
                }
              />
              <div className="grid grid-cols-2 gap-2">
                <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                  Motor KV (RPM/V)
                  <input
                    type="number"
                    step="50"
                    value={leadAct.kv_rpm_per_v}
                    onChange={(e) =>
                      updateAllActuators({ kv_rpm_per_v: Number(e.target.value) || 100 })
                    }
                    className="studio-input h-8 font-mono text-[11.5px]"
                  />
                </label>
                <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                  Prop Diameter (m)
                  <input
                    type="number"
                    step="0.01"
                    value={leadAct.prop_diameter_m}
                    onChange={(e) =>
                      updateAllActuators({ prop_diameter_m: Number(e.target.value) || 0.05 })
                    }
                    className="studio-input h-8 font-mono text-[11.5px]"
                  />
                </label>
                <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                  Max RPM
                  <input
                    type="number"
                    step="250"
                    value={leadAct.max_rpm}
                    onChange={(e) =>
                      updateAllActuators({ max_rpm: Number(e.target.value) || 1000 })
                    }
                    className="studio-input h-8 font-mono text-[11.5px]"
                  />
                </label>
                <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                  Max Current (A)
                  <input
                    type="number"
                    step="1"
                    value={leadAct.max_current_a}
                    onChange={(e) =>
                      updateAllActuators({ max_current_a: Number(e.target.value) || 5 })
                    }
                    className="studio-input h-8 font-mono text-[11.5px]"
                  />
                </label>
              </div>
            </div>
          )}

          {/* Progressive Disclosure: Sensors Suite */}
          <CollapsibleSection
            title="Sensors & Perception"
            subtitle={`${robot.sensors.lidar_enabled ? `${robot.sensors.lidar_rays}-ray LiDAR` : 'No LiDAR'} · IMU ${robot.sensors.imu_hz} Hz`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <Switch
                size="sm"
                label="LiDAR"
                checked={robot.sensors.lidar_enabled}
                onChange={(lidar_enabled) =>
                  setRobot({ ...robot, sensors: { ...robot.sensors, lidar_enabled } })
                }
              />
              <Switch
                size="sm"
                label="Camera"
                checked={robot.sensors.camera_enabled}
                onChange={(camera_enabled) =>
                  setRobot({ ...robot, sensors: { ...robot.sensors, camera_enabled } })
                }
              />
              <Switch
                size="sm"
                label="Opt Flow"
                checked={robot.sensors.optical_flow}
                onChange={(optical_flow) =>
                  setRobot({ ...robot, sensors: { ...robot.sensors, optical_flow } })
                }
              />
            </div>
            {robot.sensors.lidar_enabled && (
              <div className="grid grid-cols-2 gap-2">
                <RangeSlider
                  label={`Rays (${robot.sensors.lidar_rays})`}
                  size="sm"
                  showValue={false}
                  min={8}
                  max={64}
                  step={4}
                  value={robot.sensors.lidar_rays}
                  onChange={(lidar_rays) =>
                    setRobot({ ...robot, sensors: { ...robot.sensors, lidar_rays } })
                  }
                />
                <RangeSlider
                  label={`Range (${robot.sensors.lidar_max_range_m}m)`}
                  size="sm"
                  showValue={false}
                  min={5}
                  max={80}
                  step={1}
                  value={robot.sensors.lidar_max_range_m}
                  onChange={(lidar_max_range_m) =>
                    setRobot({ ...robot, sensors: { ...robot.sensors, lidar_max_range_m } })
                  }
                />
              </div>
            )}
            <RangeSlider
              label={`IMU Rate (${robot.sensors.imu_hz} Hz)`}
              size="sm"
              showValue={false}
              min={50}
              max={1000}
              step={50}
              value={robot.sensors.imu_hz}
              onChange={(imu_hz) => setRobot({ ...robot, sensors: { ...robot.sensors, imu_hz } })}
            />
          </CollapsibleSection>

          {/* Progressive Disclosure: Advanced Physics (3x3 Inertia, CoM, Dimensions, Individual Actuators) */}
          <CollapsibleSection
            title="Advanced Inertia, CoM & Per-Motor"
            subtitle={`Ixx ${formatNum(robot.inertia_matrix[0]?.[0] ?? 0, 3)} · ${robot.actuators.length} individual actuators`}
          >
            <div className="flex flex-col gap-1.5">
              <span className="text-[10px] font-semibold text-muted uppercase">
                Center of Mass Offset [X, Y, Z] (m)
              </span>
              <div className="grid grid-cols-3 gap-1.5">
                {(['X', 'Y', 'Z'] as const).map((axis, i) => (
                  <input
                    key={axis}
                    type="number"
                    step="0.005"
                    aria-label={`CoM ${axis}`}
                    value={robot.com_offset_m[i]}
                    onChange={(e) => {
                      const next = [...robot.com_offset_m] as [number, number, number]
                      next[i] = Number(e.target.value) || 0
                      setRobot({ ...robot, com_offset_m: next })
                    }}
                    className="studio-input h-8 text-center font-mono text-[11px]"
                  />
                ))}
              </div>
            </div>

            <div className="flex flex-col gap-1.5">
              <span className="text-[10px] font-semibold text-muted uppercase">
                Symmetric 3×3 Inertia Matrix (kg·m²)
              </span>
              <div className="grid grid-cols-3 gap-1.5">
                {(['xx', 'xy', 'xz', 'yx', 'yy', 'yz', 'zx', 'zy', 'zz'] as const).map((lbl, idx) => {
                  const r = Math.floor(idx / 3)
                  const c = idx % 3
                  return (
                    <label key={lbl} className="flex flex-col gap-0.5">
                      <span className="pl-1 font-mono text-[9px] text-faint">I{lbl}</span>
                      <input
                        type="number"
                        step="0.001"
                        value={robot.inertia_matrix[r]?.[c] ?? 0}
                        onChange={(e) => updateInertiaCell(r, c, Number(e.target.value))}
                        className={`studio-input h-7 text-center font-mono text-[11px] ${
                          r === c ? 'border-cyan-500/30 text-cyan-200' : 'text-muted'
                        }`}
                      />
                    </label>
                  )
                })}
              </div>
            </div>

            <div className="flex flex-col gap-1.5 border-t border-white/[0.08] pt-2">
              <span className="text-[10px] font-semibold text-muted uppercase">
                Per-Actuator Overrides ({robot.actuators.length})
              </span>
              <div className="flex max-h-52 flex-col gap-1.5 overflow-y-auto pr-0.5">
                {robot.actuators.map((act, idx) => (
                  <div
                    key={act.id}
                    className="rounded-lg border border-white/[0.07] bg-white/[0.02] p-2"
                  >
                    <div className="mb-1 flex items-center justify-between text-[10.5px]">
                      <span className="font-semibold text-ink">{act.name}</span>
                      <span className="font-mono text-[9.5px] text-cyan-300">
                        {act.spin_direction === 1 ? 'CCW' : act.spin_direction === -1 ? 'CW' : 'VEC'} · {act.esc_protocol}
                      </span>
                    </div>
                    <div className="grid grid-cols-3 gap-1">
                      <label className="flex flex-col text-[9px] text-faint">
                        R (Ω)
                        <input
                          type="number"
                          step="0.01"
                          value={act.winding_resistance_ohm}
                          onChange={(e) =>
                            updateActuator(idx, { winding_resistance_ohm: Number(e.target.value) || 0 })
                          }
                          className="studio-input h-7 px-1.5 font-mono text-[10px]"
                        />
                      </label>
                      <label className="flex flex-col text-[9px] text-faint">
                        Lag τ (s)
                        <input
                          type="number"
                          step="0.005"
                          value={act.motor_time_constant_s}
                          onChange={(e) =>
                            updateActuator(idx, { motor_time_constant_s: Number(e.target.value) || 0.01 })
                          }
                          className="studio-input h-7 px-1.5 font-mono text-[10px]"
                        />
                      </label>
                      <label className="flex flex-col text-[9px] text-faint">
                        KV
                        <input
                          type="number"
                          value={act.kv_rpm_per_v}
                          onChange={(e) =>
                            updateActuator(idx, { kv_rpm_per_v: Number(e.target.value) || 0 })
                          }
                          className="studio-input h-7 px-1.5 font-mono text-[10px]"
                        />
                      </label>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </CollapsibleSection>

          <GlassButton
            size="md"
            material="tinted"
            disabled={saving}
            onClick={() => void commitRobot(robot, 'Airframe & propulsion updated')}
            className="w-full bg-ink text-black"
          >
            {saving ? 'Applying…' : 'Apply Airframe & Recompute TWR'}
          </GlassButton>
        </div>
      )}

      {/* TAB 3: POWER & BATTERY MANAGEMENT (Req #7) */}
      {tab === 'power' && (
        <div className="flex flex-col gap-3">
          <BatterySection
            battery={robot.battery}
            telemetry={simFrame?.battery ?? simFrame?.state?.battery}
            liveVoltageV={simFrame?.state?.battery_voltage_v}
            liveSoc={simFrame?.state?.battery_soc}
            livePowerW={simFrame?.state?.power_w}
            onChange={(battery) => setRobot({ ...robot, battery })}
          />
          <GlassButton
            size="md"
            material="tinted"
            disabled={saving}
            onClick={() => void commitRobot(robot, 'Battery management settings saved')}
            className="w-full bg-ink text-black"
          >
            {saving ? 'Saving…' : 'Apply Battery Configuration'}
          </GlassButton>
        </div>
      )}

      {/* TAB 4: ONBOARD COMPUTE & THERMAL MODEL (Reqs #8 & #9) */}
      {tab === 'compute' && (
        <div className="flex flex-col gap-3">
          <div className="studio-section flex flex-col gap-2 rounded-xl p-3">
            <SectionLabel title="Onboard deployment" />
            <label className="flex flex-col gap-1 text-[12px] text-muted">
              Companion computer
              <select
                className="studio-input min-h-8 w-full text-[13px] text-ink"
                value={robot.edge_target.deployment_platform ?? 'auto'}
                onChange={(e) => setRobot({
                  ...robot,
                  edge_target: {
                    ...robot.edge_target,
                    deployment_platform: e.target.value as NonNullable<RobotSpec['edge_target']['deployment_platform']>,
                  },
                })}
              >
                <option value="auto">Detect from onboard hardware</option>
                <option value="linux-arm64">Linux · ARM64</option>
                <option value="linux-x86_64">Linux · x86-64</option>
                <option value="simulation">Simulation only</option>
              </select>
            </label>
            <label className="flex flex-col gap-1 text-[12px] text-muted">
              Flight stack or controller
              <input
                className="studio-input min-h-8 w-full text-[13px] text-ink"
                value={robot.control_profile?.flight_stack ?? ''}
                placeholder="Custom controller"
                onChange={(e) => setRobot({
                  ...robot,
                  control_profile: { ...robot.control_profile, flight_stack: e.target.value },
                })}
              />
            </label>
          </div>
          <ThermalSection
            edgeTarget={robot.edge_target}
            thermal={robot.thermal}
            computePowerW={robot.battery.compute_power_w}
            telemetry={simFrame?.thermal ?? simFrame?.state?.thermal}
            onChangeEdge={(edge_target, computeTdpW) => {
              const draft = useDroneLabStore.getState().robot
              const next: RobotSpec = {
                ...draft,
                edge_target,
                battery:
                  computeTdpW !== undefined
                    ? { ...draft.battery, compute_power_w: computeTdpW }
                    : draft.battery,
              }
              setRobot(next)
            }}
            onChangeThermal={(thermal) => {
              const draft = useDroneLabStore.getState().robot
              setRobot({
                ...draft,
                thermal,
                battery: { ...draft.battery, compute_power_w: thermal.compute_tdp_w },
              })
            }}
          />
          <GlassButton
            size="md"
            material="tinted"
            disabled={saving}
            onClick={() => void commitRobot(robot, 'Onboard compute & thermal model saved')}
            className="w-full bg-ink text-black"
          >
            {saving ? 'Saving…' : 'Apply Compute & Thermal Profile'}
          </GlassButton>
        </div>
      )}
    </div>
  )
}
