import { useMemo, useRef, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  CheckmarkCircle02Icon,
  Download01Icon,
  DroneIcon,
  File02Icon,
  Search01Icon,
  Upload01Icon,
} from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { GlassSelect } from '@/components/liquid-glass/glass-select'
import { RangeSlider } from '@/components/liquid-glass/controls/RangeSlider'
import { Switch } from '@/components/liquid-glass/controls/Switch'
import { api } from '@/lib/api'
import { formatNum, triggerFileDownload } from '@/lib/utils'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type {
  ActuatorSpec,
  ControlMode,
  ManualExtractionResult,
  PrecisionType,
  RobotCategory,
  RobotFamily,
  RobotSpec,
} from '@/types/dronelab'

type CategoryFilterId = 'all' | 'multirotor' | 'vtol_wing' | 'legged' | 'rover' | 'marine'

const CATEGORY_FILTERS: { id: CategoryFilterId; label: string }[] = [
  { id: 'all', label: 'All' },
  { id: 'multirotor', label: 'Multirotor' },
  { id: 'vtol_wing', label: 'VTOL & Wing' },
  { id: 'legged', label: 'Legged' },
  { id: 'rover', label: 'Rover' },
  { id: 'marine', label: 'Marine' },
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
  return category === 'auv_underwater'
}

const CONTROL_MODE_OPTIONS = [
  { value: 'ctbr', label: 'CTBR (Thrust + Body Rates)' },
  { value: 'direct_motor', label: 'Direct Motor / Rotor' },
  { value: 'attitude', label: 'Attitude + Throttle' },
  { value: 'rover_ackermann', label: 'Rover Ackermann' },
  { value: 'quadruped_vel', label: 'Quadruped Velocity' },
  { value: 'auv_wrench', label: 'AUV 6-DoF Wrench' },
]

const EDGE_TARGETS = [
  { value: 'Jetson Orin Nano', label: 'Jetson Orin Nano (40 TOPS)', tops: 40, vram_mb: 8192 },
  { value: 'Jetson Orin NX', label: 'Jetson Orin NX (100 TOPS)', tops: 100, vram_mb: 16384 },
  { value: 'Jetson AGX Orin', label: 'Jetson AGX Orin (275 TOPS)', tops: 275, vram_mb: 65536 },
  { value: 'Raspberry Pi 5 + Hailo-8', label: 'RPi 5 + Hailo-8 (26 TOPS)', tops: 26, vram_mb: 8192 },
  { value: 'Qualcomm RB5 Flight', label: 'Qualcomm RB5 Flight (15 TOPS)', tops: 15, vram_mb: 8192 },
  { value: 'Intel NUC / Core Ultra', label: 'Intel NUC / Core Ultra (34 TOPS)', tops: 34, vram_mb: 16384 },
  { value: 'STM32H7 Flight MCU', label: 'STM32H7 TinyML MCU (0.05 TOPS)', tops: 0.05, vram_mb: 1 },
]

const PRECISION_OPTIONS = [
  { value: 'fp32', label: 'FP32' },
  { value: 'fp16', label: 'FP16' },
  { value: 'int8', label: 'INT8' },
]

export function DevicePanel() {
  const robot = useDroneLabStore((s) => s.robot)
  const catalog = useDroneLabStore((s) => s.catalog)
  const robotFamilies = useDroneLabStore((s) => s.robotFamilies)
  const saveRobot = useDroneLabStore((s) => s.saveRobot)
  const setRobot = useDroneLabStore((s) => s.setRobot)

  const [query, setQuery] = useState('')
  const [categoryFilter, setCategoryFilter] = useState<CategoryFilterId>('all')
  const [saving, setSaving] = useState(false)
  const [uploadingCad, setUploadingCad] = useState(false)
  const [uploadingManual, setUploadingManual] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const [manualResult, setManualResult] = useState<ManualExtractionResult | null>(null)
  const [activeSubTab, setActiveSubTab] = useState<'catalog' | 'physics' | 'actuators' | 'sensors'>('catalog')
  const [notice, setNotice] = useState<{ kind: 'success' | 'error'; text: string } | null>(null)

  const cadInputRef = useRef<HTMLInputElement>(null)
  const manualInputRef = useRef<HTMLInputElement>(null)

  const filteredFamilies = useMemo<RobotFamily[]>(() => {
    const q = query.trim().toLowerCase()
    const source: RobotFamily[] =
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
              const sorted = [...vars].sort((a, b) => (a.size_rank ?? 0) - (b.size_rank ?? 0) || a.mass_kg - b.mass_kg)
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
          })()

    return source
      .filter((fam) => matchesCategoryFilter(fam.category, categoryFilter))
      .map((fam) => {
        if (!q) return fam
        const famMatch =
          fam.family_name.toLowerCase().includes(q) ||
          fam.manufacturer.toLowerCase().includes(q) ||
          fam.category.toLowerCase().includes(q)
        if (famMatch) return fam
        const matchedVars = fam.variants.filter(
          (v) =>
            v.name.toLowerCase().includes(q) ||
            (v.size_label ?? '').toLowerCase().includes(q) ||
            v.description.toLowerCase().includes(q),
        )
        if (matchedVars.length === 0) return null
        return { ...fam, variants: matchedVars, variant_count: matchedVars.length }
      })
      .filter((fam): fam is RobotFamily => fam !== null)
  }, [catalog, robotFamilies, query, categoryFilter])

  const filteredVariantCount = useMemo(
    () => filteredFamilies.reduce((sum, f) => sum + f.variants.length, 0),
    [filteredFamilies],
  )

  const commitRobot = async (next: RobotSpec, silent = false) => {
    setRobot(next)
    setSaving(true)
    if (!silent) setNotice(null)
    try {
      await saveRobot(next)
      if (!silent) setNotice({ kind: 'success', text: `Robot updated · ${next.name}` })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Failed to save robot: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setSaving(false)
    }
  }

  const updateInertiaCell = (row: number, col: number, val: number) => {
    const mat = robot.inertia_matrix.map((r) => [...r]) as RobotSpec['inertia_matrix']
    mat[row][col] = Number.isFinite(val) ? val : 0
    if (row !== col) mat[col][row] = mat[row][col] // keep symmetric
    setRobot({ ...robot, inertia_matrix: mat })
  }

  const updateActuator = (idx: number, patch: Partial<ActuatorSpec>) => {
    const actuators = robot.actuators.map((a, i) => (i === idx ? { ...a, ...patch } : a))
    setRobot({ ...robot, actuators })
  }

  const handleCadFile = async (file: File) => {
    setUploadingCad(true)
    setNotice(null)
    try {
      const res = await api.uploadRobotCad(file)
      const nextRobot = 'robot' in res ? res.robot : res
      setRobot(nextRobot)
      setNotice({
        kind: 'success',
        text: `CAD / Robotics model imported · ${nextRobot.name || file.name}`,
      })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Import failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setUploadingCad(false)
    }
  }

  const handleManualFile = async (file: File) => {
    setUploadingManual(true)
    setNotice(null)
    try {
      const res = await api.uploadRobotManual(file, true)
      setManualResult(res)
      if (res.robot) setRobot(res.robot)
      setNotice({
        kind: 'success',
        text: `Manual parsed · ${res.applied_fields?.length ?? 0} fields applied with citations`,
      })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Manual parse failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setUploadingManual(false)
    }
  }

  const metrics = robot.derived_metrics
  const numControls = metrics?.num_control_inputs ?? robot.actuators.length
  const hoverTwr = metrics?.hover_twr ?? 0
  const maxThrust = metrics?.max_total_thrust_n ?? 0
  const endurance = metrics?.est_endurance_min ?? 0
  const rank = metrics?.allocation_rank ?? 0

  return (
    <div className="flex flex-col gap-4">
      {/* Header & Live Derived Specs Summary */}
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <h2 className="min-w-0 truncate text-[15px] font-semibold text-white">{robot.name}</h2>
            <span className="inline-flex shrink-0 items-center whitespace-nowrap rounded-full border border-[#D97757]/60/40 bg-[#D97757]/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-cyan-200">
              {`N=${numControls}`}
            </span>
          </div>
          <p className="mt-0.5 truncate text-[12px] text-neutral-400">
            {robot.manufacturer} · {robot.category.replace(/_/g, ' ')}
          </p>
        </div>
        <GlassButton
          size="sm"
          material="tinted"
          aria-label="Export URDF"
          onClick={() => triggerFileDownload(api.exportRobotUrdfUrl(), `${robot.id}.urdf`)}
          className="shrink-0 bg-raised text-white"
          icon={<HugeiconsIcon icon={Download01Icon} />}
          iconPosition="start"
        >
          URDF
        </GlassButton>
      </div>

      {/* Live Derived Electro-Mechanical Metrics Strip */}
      <div className="grid grid-cols-4 gap-1.5">
        <div className="studio-section rounded-xl p-2">
          <div className="text-[10px] text-neutral-500 uppercase">N_u</div>
          <div className="text-[13px] font-semibold tabular-nums text-white">{numControls}</div>
        </div>
        <div className="studio-section rounded-xl p-2">
          <div className="text-[10px] text-neutral-500 uppercase">TWR</div>
          <div
            className={`text-[13px] font-semibold tabular-nums ${
              hoverTwr >= 1.8 ? 'text-emerald-400' : hoverTwr >= 1.2 ? 'text-amber-400' : hoverTwr > 0 ? 'text-rose-400' : 'text-neutral-400'
            }`}
          >
            {hoverTwr > 0 ? `${formatNum(hoverTwr, 2)}x` : 'calc…'}
          </div>
        </div>
        <div className="studio-section rounded-xl p-2">
          <div className="text-[10px] text-neutral-500 uppercase">Rank</div>
          <div className="text-[13px] font-semibold tabular-nums text-cyan-300">
            {rank > 0 ? rank : numControls > 0 ? Math.min(4, numControls) : '—'}
          </div>
        </div>
        <div className="studio-section rounded-xl p-2">
          <div className="text-[10px] text-neutral-500 uppercase">Flight</div>
          <div className="text-[13px] font-semibold tabular-nums text-white">
            {endurance > 0 ? `${formatNum(endurance, 0)}m` : '—'}
          </div>
        </div>
      </div>

      {/* Compact Sub-navigation */}
      <div className="grid grid-cols-4 gap-1 rounded-xl border border-white/10 bg-white/[0.03] p-1">
        {(
          [
            ['catalog', 'Models'],
            ['physics', 'Inertia'],
            ['actuators', 'Motors'],
            ['sensors', 'Sensors'],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setActiveSubTab(id)}
            className={`h-7 cursor-pointer rounded-lg text-[12px] font-medium transition-colors ${
              activeSubTab === id
                ? 'bg-ink text-black'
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

      {/* SUBTAB: CATALOG & IMPORTS */}
      {activeSubTab === 'catalog' && (
        <div className="flex flex-col gap-3">
          {/* CAD / Robotics Import Dropzone */}
          <div
            onDragOver={(e) => {
              e.preventDefault()
              setDragOver(true)
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDragOver(false)
              const file = e.dataTransfer.files?.[0]
              if (file) handleCadFile(file)
            }}
            className={`rounded-xl border border-dashed p-3 transition-colors ${
              dragOver
                ? 'border-[#D97757]/60 bg-[#D97757]/10'
                : 'border-white/15 bg-white/[0.02]'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="text-[12px] font-semibold text-white">Import CAD / Model</div>
                <div className="truncate text-[11px] text-neutral-400">
                  URDF, SDF, MJCF, STL, OBJ, GLB, STEP, USD, PX4
                </div>
              </div>
              <GlassButton
                size="sm"
                material="tinted"
                disabled={uploadingCad}
                onClick={() => cadInputRef.current?.click()}
                className="bg-white/14 text-ink"
                icon={<HugeiconsIcon icon={Upload01Icon} />}
                iconPosition="start"
              >
                {uploadingCad ? 'Importing' : 'Upload'}
              </GlassButton>
              <input
                ref={cadInputRef}
                type="file"
                className="hidden"
                accept=".urdf,.xacro,.sdf,.xml,.stl,.obj,.dae,.gltf,.glb,.ply,.3mf,.step,.stp,.igs,.usd,.usda,.json,.param"
                onChange={(e) => {
                  const file = e.target.files?.[0]
                  if (file) handleCadFile(file)
                  e.target.value = ''
                }}
              />
            </div>
          </div>

          {/* PDF/TXT Manual Parser */}
          <div className="studio-section rounded-xl p-3">
            <div className="flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="flex items-center gap-1.5 text-[12px] font-semibold text-white">
                  <HugeiconsIcon icon={File02Icon} className="size-3.5 text-cyan-400" />
                  Datasheet / Manual AI Parse
                </div>
                <div className="text-[11px] text-neutral-400">
                  PDF, TXT, MD or JSON with field citations
                </div>
              </div>
              <GlassButton
                size="sm"
                material="tinted"
                disabled={uploadingManual}
                onClick={() => manualInputRef.current?.click()}
                className="bg-ink text-black"
              >
                {uploadingManual ? 'Parsing' : 'Parse'}
              </GlassButton>
              <input
                ref={manualInputRef}
                type="file"
                className="hidden"
                accept=".pdf,.txt,.md,.json"
                onChange={(e) => {
                  const file = e.target.files?.[0]
                  if (file) handleManualFile(file)
                  e.target.value = ''
                }}
              />
            </div>
            {manualResult?.citations && Object.keys(manualResult.citations).length > 0 && (
              <div className="mt-2.5 flex flex-col gap-1 border-t border-white/10 pt-2">
                {Object.entries(manualResult.citations).slice(0, 6).map(([k, v]) => (
                  <div key={k} className="flex items-start justify-between gap-2 text-[11px]">
                    <span className="shrink-0 font-mono text-cyan-300">{k}</span>
                    <span className="truncate text-right text-neutral-400">{String(v)}</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Open-Source Robot Families & Multi-Size Catalog */}
          <div className="flex flex-col gap-2">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
                Catalog · {filteredFamilies.length} families ({filteredVariantCount})
              </span>
            </div>
            <div className="flex flex-wrap gap-1">
              {CATEGORY_FILTERS.map((f) => (
                <button
                  key={f.id}
                  type="button"
                  onClick={() => setCategoryFilter(f.id)}
                  className={`cursor-pointer rounded-full border px-2 py-0.5 text-[10.5px] font-medium transition-colors ${
                    categoryFilter === f.id
                      ? 'border-ink bg-ink text-black'
                      : 'border-white/10 bg-white/[0.03] text-muted hover:text-ink'
                  }`}
                >
                  {f.label}
                </button>
              ))}
            </div>
            <div className="relative">
              <HugeiconsIcon
                icon={Search01Icon}
                className="pointer-events-none absolute top-1/2 left-3 size-3.5 -translate-y-1/2 text-neutral-500"
              />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search Crazyflie, X500, Go2, VTOL, Rover..."
                className="studio-input w-full pl-9"
              />
            </div>
            <div className="flex max-h-[360px] flex-col gap-2 overflow-y-auto pr-1">
              {filteredFamilies.map((fam) => {
                const activeVariant = fam.variants.find((v) => v.id === robot.id)
                const preview = activeVariant ?? fam.variants[0]
                const isSelectedFamily = Boolean(activeVariant)
                const singleOnly = fam.variants.length === 1
                return (
                  <div
                    key={fam.family_id}
                    className={`flex flex-col gap-2 rounded-xl border p-2.5 transition-colors ${
                      isSelectedFamily
                        ? 'border-accent/60 bg-accent/10'
                        : 'border-white/8 bg-white/[0.02] hover:border-white/18'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => commitRobot(preview)}
                      className="flex w-full cursor-pointer items-start justify-between gap-2 text-left"
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <HugeiconsIcon
                            icon={DroneIcon}
                            className={`size-3.5 shrink-0 ${isSelectedFamily ? 'text-accent' : 'text-neutral-500'}`}
                          />
                          <span className="truncate text-[12.5px] font-semibold tracking-tight text-ink">
                            {fam.family_name}
                          </span>
                        </div>
                        <div className="mt-0.5 truncate text-[10.5px] text-muted">
                          {fam.manufacturer} · {fam.category.replace(/_/g, ' ')} ·{' '}
                          <span className="tabular-nums">{formatNum(preview.mass_kg, 2)} kg</span> ·{' '}
                          {preview.actuators.length} act
                        </div>
                      </div>
                      {isSelectedFamily && (
                        <HugeiconsIcon
                          icon={CheckmarkCircle02Icon}
                          className="size-4 shrink-0 text-accent"
                        />
                      )}
                    </button>

                    {!singleOnly && (
                      <div className="flex flex-wrap gap-1">
                        {fam.variants.map((variant) => {
                          const isVarActive = variant.id === robot.id
                          const pillLabel = variant.size_label || `${Math.round(variant.wheelbase_m * 1000)}mm`
                          return (
                            <button
                              key={variant.id}
                              type="button"
                              onClick={() => commitRobot(variant)}
                              title={`${variant.name} (${formatNum(variant.mass_kg, 2)} kg)`}
                              className={`cursor-pointer rounded-md border px-2 py-0.5 font-mono text-[10px] font-medium tabular-nums transition-colors ${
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
                <div className="py-6 text-center text-[12px] text-neutral-500">
                  No robot families matched &ldquo;{query}&rdquo;
                </div>
              )}
            </div>
          </div>

          {/* Edge NPU Target Selector */}
          <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
            <GlassSelect
              label="Edge Hardware Target"
              className="w-full"
              value={robot.edge_target.device_name}
              onValueChange={(val) => {
                if (!val) return
                const found = EDGE_TARGETS.find((e) => e.value === val)
                if (found) {
                  commitRobot(
                    {
                      ...robot,
                      edge_target: {
                        ...robot.edge_target,
                        device_name: found.value,
                        tops: found.tops,
                        vram_mb: found.vram_mb,
                      },
                    },
                    true,
                  )
                }
              }}
              options={EDGE_TARGETS.map((e) => ({ value: e.value, label: e.label }))}
            />
            <div className="grid grid-cols-2 gap-2">
              <GlassSelect
                label="Precision"
                className="w-full"
                value={robot.edge_target.precision}
                onValueChange={(val) => {
                  if (!val) return
                  commitRobot(
                    {
                      ...robot,
                      edge_target: { ...robot.edge_target, precision: val as PrecisionType },
                    },
                    true,
                  )
                }}
                options={PRECISION_OPTIONS}
              />
              <div className="flex flex-col justify-end gap-1">
                <label className="text-[12px] font-medium text-neutral-300">Target Hz</label>
                <input
                  type="number"
                  value={robot.edge_target.target_hz}
                  onChange={(e) =>
                    setRobot({
                      ...robot,
                      edge_target: { ...robot.edge_target, target_hz: Number(e.target.value) || 50 },
                    })
                  }
                  className="studio-input h-12 w-full"
                />
              </div>
            </div>
          </div>
        </div>
      )}

      {/* SUBTAB: MASS / GEOMETRY / 3x3 INERTIA */}
      {activeSubTab === 'physics' && (
        <div className="flex flex-col gap-3">
          {/* Structure & Control Profile Badges */}
          {(robot.structure_profile || robot.control_profile) && (
            <div className="studio-section flex flex-col gap-2 rounded-xl p-3">
              <div className="text-[10.5px] font-semibold tracking-wider text-neutral-400 uppercase">
                Structure &amp; Flight Stack Profile
              </div>
              <div className="flex flex-wrap gap-1.5 font-mono text-[10px]">
                {robot.control_profile?.flight_stack && (
                  <span className="rounded-md border border-accent/35 bg-accent/12 px-2 py-0.5 font-semibold text-accent">
                    {robot.control_profile.flight_stack}
                  </span>
                )}
                {robot.structure_profile?.frame_material && (
                  <span className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-0.5 text-ink">
                    {String(robot.structure_profile.frame_material).replace(/_/g, ' ')}
                  </span>
                )}
                {robot.structure_profile?.prop_guard !== undefined && (
                  <span
                    className={`rounded-md border px-2 py-0.5 ${
                      robot.structure_profile.prop_guard
                        ? 'border-cyan-400/35 bg-cyan-500/10 text-cyan-300'
                        : 'border-white/10 bg-white/[0.03] text-faint'
                    }`}
                  >
                    {robot.structure_profile.prop_guard ? 'prop_guard: ON' : 'open_props'}
                  </span>
                )}
                {robot.structure_profile?.coaxial_stack && (
                  <span className="rounded-md border border-amber-400/35 bg-amber-500/10 px-2 py-0.5 text-amber-300">
                    coaxial_stack
                  </span>
                )}
                {robot.control_profile?.airmode_desat !== undefined && (
                  <span
                    className={`rounded-md border px-2 py-0.5 ${
                      robot.control_profile.airmode_desat
                        ? 'border-emerald-400/35 bg-emerald-500/10 text-emerald-400'
                        : 'border-white/10 bg-white/[0.03] text-faint'
                    }`}
                  >
                    {robot.control_profile.airmode_desat ? 'airmode_desat' : 'no airmode'}
                  </span>
                )}
              </div>
              {Array.isArray(robot.control_profile?.rate_kp) && (
                <div className="grid grid-cols-3 gap-1.5 rounded-lg border border-white/8 bg-white/[0.02] p-2 font-mono text-[9.5px] tabular-nums text-muted">
                  <div>
                    <div className="text-faint">Rate Kp</div>
                    <div className="text-ink">
                      {robot.control_profile.rate_kp.map((v) => Number(v).toFixed(1)).join('/')}
                    </div>
                  </div>
                  <div>
                    <div className="text-faint">Rate Ki</div>
                    <div className="text-ink">
                      {(robot.control_profile.rate_ki ?? []).map((v) => Number(v).toFixed(1)).join('/')}
                    </div>
                  </div>
                  <div>
                    <div className="text-faint">Rate Kd</div>
                    <div className="text-ink">
                      {(robot.control_profile.rate_kd ?? []).map((v) => Number(v).toFixed(2)).join('/')}
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          <div className="studio-section flex flex-col gap-2.5 rounded-xl p-3">
            <div className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
              Mass, Payload &amp; Frame
            </div>
            <div className="grid grid-cols-2 gap-2">
              <label className="flex flex-col gap-1 text-[11px] text-neutral-400">
                Mass (kg)
                <input
                  type="number"
                  step="0.05"
                  value={robot.mass_kg}
                  onChange={(e) => setRobot({ ...robot, mass_kg: Number(e.target.value) || 0.1 })}
                  className="studio-input"
                />
              </label>
              <label className="flex flex-col gap-1 text-[11px] text-neutral-400">
                Payload (kg)
                <input
                  type="number"
                  step="0.05"
                  value={robot.payload_kg}
                  onChange={(e) => setRobot({ ...robot, payload_kg: Number(e.target.value) || 0 })}
                  className="studio-input"
                />
              </label>
              <label className="flex flex-col gap-1 text-[11px] text-neutral-400">
                Wheelbase (m)
                <input
                  type="number"
                  step="0.01"
                  value={robot.wheelbase_m}
                  onChange={(e) => setRobot({ ...robot, wheelbase_m: Number(e.target.value) || 0.1 })}
                  className="studio-input"
                />
              </label>
              <label className="flex flex-col gap-1 text-[11px] text-neutral-400">
                Buoyancy (m³)
                <input
                  type="number"
                  step="0.001"
                  value={robot.buoyancy_volume_m3}
                  onChange={(e) =>
                    setRobot({ ...robot, buoyancy_volume_m3: Number(e.target.value) || 0 })
                  }
                  className="studio-input"
                />
              </label>
            </div>

            <div className="text-[11px] text-neutral-400">Dimensions L × W × H (m)</div>
            <div className="grid grid-cols-3 gap-1.5">
              {(['L', 'W', 'H'] as const).map((axis, i) => (
                <input
                  key={axis}
                  type="number"
                  step="0.02"
                  aria-label={`Dimension ${axis}`}
                  value={robot.dimensions_m[i]}
                  onChange={(e) => {
                    const next = [...robot.dimensions_m] as [number, number, number]
                    next[i] = Number(e.target.value) || 0.05
                    setRobot({ ...robot, dimensions_m: next })
                  }}
                  className="studio-input text-center"
                />
              ))}
            </div>

            <div className="text-[11px] text-neutral-400">Center of Mass Offset [x, y, z] (m)</div>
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
                  className="studio-input text-center"
                />
              ))}
            </div>
          </div>

          {/* Full 3x3 Inertia Tensor Matrix */}
          <div className="studio-section flex flex-col gap-2 rounded-xl p-3">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
                3×3 Inertia Matrix I (kg·m²)
              </span>
              <span className="text-[10px] text-cyan-400">symmetric</span>
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              {(['xx', 'xy', 'xz', 'yx', 'yy', 'yz', 'zx', 'zy', 'zz'] as const).map((label, idx) => {
                const r = Math.floor(idx / 3)
                const c = idx % 3
                return (
                  <label key={label} className="flex flex-col gap-0.5">
                    <span className="pl-1 font-mono text-[9px] text-neutral-500">I{label}</span>
                    <input
                      type="number"
                      step="0.001"
                      value={robot.inertia_matrix[r]?.[c] ?? 0}
                      onChange={(e) => updateInertiaCell(r, c, Number(e.target.value))}
                      className={`studio-input h-8 text-center font-mono text-[12px] ${
                        r === c ? 'border-cyan-500/30 text-cyan-200' : 'text-neutral-300'
                      }`}
                    />
                  </label>
                )
              })}
            </div>
          </div>

          <GlassSelect
            label="Control Allocation Mode"
            className="w-full"
            value={robot.control_mode}
            onValueChange={(val) => {
              if (!val) return
              commitRobot({ ...robot, control_mode: val as ControlMode }, true)
            }}
            options={CONTROL_MODE_OPTIONS}
          />

          <GlassButton
            size="md"
            material="tinted"
            disabled={saving}
            onClick={() => commitRobot(robot)}
            className="w-full bg-ink text-black"
          >
            {saving ? 'Applying...' : 'Apply Physics & Recompute Matrix'}
          </GlassButton>
        </div>
      )}

      {/* SUBTAB: ACTUATORS / MOTORS / ESC */}
      {activeSubTab === 'actuators' && (
        <div className="flex flex-col gap-3">
          <div className="studio-section flex flex-col gap-1.5 rounded-xl p-2.5 text-[12px]">
            <div className="flex items-center justify-between">
              <span className="text-neutral-400">Max Total Thrust</span>
              <span className="font-mono font-semibold tabular-nums text-emerald-400">
                {formatNum(maxThrust, 1)} N ({robot.actuators.length} actuators)
              </span>
            </div>
            <div className="flex flex-wrap gap-1 font-mono text-[9.5px]">
              {robot.control_profile?.flight_stack && (
                <span className="rounded bg-accent/15 px-1.5 py-0.5 text-accent">
                  {robot.control_profile.flight_stack}
                </span>
              )}
              {robot.structure_profile?.prop_guard && (
                <span className="rounded bg-cyan-500/12 px-1.5 py-0.5 text-cyan-300">
                  ducted guard
                </span>
              )}
              {robot.structure_profile?.coaxial_stack && (
                <span className="rounded bg-amber-500/12 px-1.5 py-0.5 text-amber-300">
                  coaxial stack
                </span>
              )}
              {robot.control_profile?.airmode_desat && (
                <span className="rounded bg-emerald-500/12 px-1.5 py-0.5 text-emerald-400">
                  airmode desat
                </span>
              )}
              {typeof robot.control_profile?.motor_tau_down_ratio === 'number' && (
                <span className="rounded bg-white/[0.05] px-1.5 py-0.5 text-muted">
                  τ↓/τ↑ {robot.control_profile.motor_tau_down_ratio.toFixed(2)}×
                </span>
              )}
            </div>
          </div>

          <div className="flex flex-col gap-2">
            {robot.actuators.map((act, idx) => (
              <div key={act.id} className="studio-section flex flex-col gap-2 rounded-xl p-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-[12px] font-semibold text-white">
                    {act.name} <span className="font-mono text-[10px] text-neutral-500">({act.id})</span>
                  </span>
                  <span className="rounded-md bg-white/8 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
                    {act.spin_direction === 1 ? 'CCW' : act.spin_direction === -1 ? 'CW' : 'VEC'} · {act.esc_protocol}
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-1.5">
                  <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                    KV
                    <input
                      type="number"
                      value={act.kv_rpm_per_v}
                      onChange={(e) => updateActuator(idx, { kv_rpm_per_v: Number(e.target.value) || 0 })}
                      className="studio-input h-8 text-[11px]"
                    />
                  </label>
                  <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                    Max RPM
                    <input
                      type="number"
                      value={act.max_rpm}
                      onChange={(e) => updateActuator(idx, { max_rpm: Number(e.target.value) || 0 })}
                      className="studio-input h-8 text-[11px]"
                    />
                  </label>
                  <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                    Prop (m)
                    <input
                      type="number"
                      step="0.01"
                      value={act.prop_diameter_m}
                      onChange={(e) =>
                        updateActuator(idx, { prop_diameter_m: Number(e.target.value) || 0 })
                      }
                      className="studio-input h-8 text-[11px]"
                    />
                  </label>
                  <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                    R (Ω)
                    <input
                      type="number"
                      step="0.01"
                      value={act.winding_resistance_ohm}
                      onChange={(e) =>
                        updateActuator(idx, { winding_resistance_ohm: Number(e.target.value) || 0 })
                      }
                      className="studio-input h-8 text-[11px]"
                    />
                  </label>
                  <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                    Lag τ (s)
                    <input
                      type="number"
                      step="0.005"
                      value={act.motor_time_constant_s}
                      onChange={(e) =>
                        updateActuator(idx, { motor_time_constant_s: Number(e.target.value) || 0.01 })
                      }
                      className="studio-input h-8 text-[11px]"
                    />
                  </label>
                  <label className="flex flex-col gap-0.5 text-[10px] text-neutral-400">
                    Max A
                    <input
                      type="number"
                      value={act.max_current_a}
                      onChange={(e) =>
                        updateActuator(idx, { max_current_a: Number(e.target.value) || 0 })
                      }
                      className="studio-input h-8 text-[11px]"
                    />
                  </label>
                </div>
              </div>
            ))}
          </div>

          <GlassButton
            size="md"
            material="tinted"
            disabled={saving}
            onClick={() => commitRobot(robot)}
            className="w-full bg-ink text-black"
          >
            {saving ? 'Saving...' : 'Save Actuators & Recompute TWR'}
          </GlassButton>
        </div>
      )}

      {/* SUBTAB: BATTERY & SENSOR SUITE */}
      {activeSubTab === 'sensors' && (
        <div className="flex flex-col gap-4">
          <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
            <div className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
              Battery ({robot.battery.chemistry} {robot.battery.cells_s}S)
            </div>
            <RangeSlider
              label="Capacity (mAh)"
              size="sm"
              min={250}
              max={30000}
              step={250}
              value={robot.battery.capacity_mah}
              onChange={(v) => setRobot({ ...robot, battery: { ...robot.battery, capacity_mah: v } })}
            />
            <RangeSlider
              label="Cells (S)"
              size="sm"
              min={1}
              max={14}
              step={1}
              value={robot.battery.cells_s}
              onChange={(v) =>
                setRobot({
                  ...robot,
                  battery: {
                    ...robot.battery,
                    cells_s: v,
                    nominal_voltage_v: Number((v * 3.7).toFixed(1)),
                    max_voltage_v: Number((v * 4.2).toFixed(1)),
                    cutoff_voltage_v: Number((v * 3.3).toFixed(1)),
                  },
                })
              }
            />
            <RangeSlider
              label="Compute Power (W)"
              size="sm"
              min={1}
              max={80}
              step={1}
              value={robot.battery.compute_power_w}
              onChange={(v) =>
                setRobot({ ...robot, battery: { ...robot.battery, compute_power_w: v } })
              }
            />
          </div>

          <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
            <div className="text-[11px] font-semibold tracking-wider text-neutral-400 uppercase">
              Sensors &amp; Perception
            </div>
            <div className="flex items-center justify-between">
              <Switch
                size="sm"
                label="3D LiDAR Raycaster"
                checked={robot.sensors.lidar_enabled}
                onChange={(checked) =>
                  setRobot({ ...robot, sensors: { ...robot.sensors, lidar_enabled: checked } })
                }
              />
            </div>
            <RangeSlider
              label="LiDAR Rays"
              size="sm"
              min={8}
              max={64}
              step={4}
              value={robot.sensors.lidar_rays}
              onChange={(v) => setRobot({ ...robot, sensors: { ...robot.sensors, lidar_rays: v } })}
            />
            <RangeSlider
              label="LiDAR Range (m)"
              size="sm"
              min={5}
              max={80}
              step={1}
              value={robot.sensors.lidar_max_range_m}
              onChange={(v) =>
                setRobot({ ...robot, sensors: { ...robot.sensors, lidar_max_range_m: v } })
              }
            />
            <RangeSlider
              label="IMU Rate (Hz)"
              size="sm"
              min={50}
              max={1000}
              step={50}
              value={robot.sensors.imu_hz}
              onChange={(v) => setRobot({ ...robot, sensors: { ...robot.sensors, imu_hz: v } })}
            />
            <div className="flex items-center justify-between gap-4 pt-1">
              <Switch
                size="sm"
                label="Camera"
                checked={robot.sensors.camera_enabled}
                onChange={(checked) =>
                  setRobot({ ...robot, sensors: { ...robot.sensors, camera_enabled: checked } })
                }
              />
              <Switch
                size="sm"
                label="Opt Flow"
                checked={robot.sensors.optical_flow}
                onChange={(checked) =>
                  setRobot({ ...robot, sensors: { ...robot.sensors, optical_flow: checked } })
                }
              />
            </div>
          </div>

          <GlassButton
            size="md"
            material="tinted"
            disabled={saving}
            onClick={() => commitRobot(robot)}
            className="w-full bg-ink text-black"
          >
            {saving ? 'Saving...' : 'Apply Battery & Sensor Suite'}
          </GlassButton>
        </div>
      )}
    </div>
  )
}
