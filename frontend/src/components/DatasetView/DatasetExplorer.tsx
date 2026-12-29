import { type DragEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  CheckmarkCircle02Icon,
  Delete02Icon,
  Download01Icon,
  RefreshIcon,
  Upload01Icon,
} from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { RangeSlider } from '@/components/liquid-glass/controls/RangeSlider'
import { Switch } from '@/components/liquid-glass/controls/Switch'
import { api } from '@/lib/api'
import { formatNum, triggerFileDownload } from '@/lib/utils'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type {
  CheckpointStatus,
  DatasetAnalyticsResponse,
  DatasetChartPoint,
  DatasetFormat,
  DatasetSubTab,
  EpisodeRow,
  TrainingMetricsSnapshot,
  TransitionRow,
  UserDatasetMeta,
  UserDatasetTrainingMode,
} from '@/types/dronelab'

interface LiveScalars {
  mode: string
  step: number
  episode: number
  episodeStep: number
  reward: number
  episodeReward: number
  policyLoss: number
  valueLoss: number
  bcLoss: number
  userDataLoss: number
  userDataSamples: number
  activeUserDatasets: number
  sim2realLatencyMs: number
  totalTransitions: number
  humanTransitions: number
  distGoalM: number
  minLidarM: number
  taskCompleted: boolean
  waypointsCompleted: number
  totalWaypoints: number
  crashed: boolean
}

interface MergedChartPoint {
  key: string
  step: number
  episode: number
  reward: number
  episodeReward: number
  policyLoss: number
  valueLoss: number
  bcLoss: number
  userDataLoss: number
}

const DEFAULT_LIVE_SCALARS: LiveScalars = {
  mode: 'preview',
  step: 0,
  episode: 0,
  episodeStep: 0,
  reward: 0,
  episodeReward: 0,
  policyLoss: 0,
  valueLoss: 0,
  bcLoss: 0,
  userDataLoss: 0,
  userDataSamples: 0,
  activeUserDatasets: 0,
  sim2realLatencyMs: 0,
  totalTransitions: 0,
  humanTransitions: 0,
  distGoalM: 0,
  minLidarM: 0,
  taskCompleted: false,
  waypointsCompleted: 0,
  totalWaypoints: 0,
  crashed: false,
}

const MAX_CHART_POINTS = 240

const SUB_TABS: { id: DatasetSubTab; label: string }[] = [
  { id: 'overview', label: 'Overview & Metrics' },
  { id: 'byod', label: 'Bring Your Own Data' },
  { id: 'transitions', label: 'Transitions & Export' },
]

const EXPORT_FORMATS: { id: DatasetFormat; label: string; primary?: boolean }[] = [
  { id: 'jsonl', label: 'JSONL' },
  { id: 'csv', label: 'CSV' },
  { id: 'parquet', label: 'Parquet' },
  { id: 'npz', label: 'NPZ' },
  { id: 'lerobot_zip', label: 'LeRobot ZIP', primary: true },
]

const SCHEMA_FIELDS = [
  'env_id',
  'sim_time_s',
  'obs',
  'action',
  'reward',
  'next_obs',
  'done',
  'control_source',
  'position',
  'velocity',
  'quaternion',
  'motor_rpms',
  'lidar_ranges',
  'events',
]

const TRAINING_MODES: { id: UserDatasetTrainingMode; label: string; hint: string }[] = [
  { id: 'bc_aux', label: 'BC Aux', hint: 'Behavioral cloning auxiliary loss' },
  { id: 'offline_rl_cql', label: 'Offline CQL', hint: 'Conservative Q-learning offline RL' },
  { id: 'hybrid_bc_rl', label: 'Hybrid BC+RL', hint: 'Combined BC and conservative RL' },
]

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${Math.round(bytes)} B`
}

function readScalarsFromFrame(): LiveScalars {
  const f = useDroneLabStore.getState().simFrame
  if (!f) return DEFAULT_LIVE_SCALARS
  const st = f.state
  return {
    mode: f.mode ?? 'preview',
    step: Number(f.step ?? 0),
    episode: Number(f.episode ?? 0),
    episodeStep: Number(f.episode_step ?? 0),
    reward: Number(f.reward ?? 0),
    episodeReward: Number(f.episode_reward ?? 0),
    policyLoss: Number(f.policy_loss ?? 0),
    valueLoss: Number(f.value_loss ?? 0),
    bcLoss: Number(f.bc_loss ?? 0),
    userDataLoss: Number(f.user_data_loss ?? 0),
    userDataSamples: Number(f.user_data_samples ?? 0),
    activeUserDatasets: Number(f.active_user_datasets ?? 0),
    sim2realLatencyMs: Number(f.sim2real_latency_ms ?? 0),
    totalTransitions: Number(f.total_transitions ?? 0),
    humanTransitions: Number(f.human_transitions ?? 0),
    distGoalM: Number(st?.dist_goal_m ?? 0),
    minLidarM: Number(st?.min_lidar_m ?? 0),
    taskCompleted: Boolean(st?.task_completed),
    waypointsCompleted: Number(st?.waypoints_completed ?? 0),
    totalWaypoints: Number(st?.total_waypoints ?? 0),
    crashed: Boolean(st?.crashed),
  }
}

function liveCompletionPct(sc: LiveScalars, startDist: number | null): number {
  if (sc.taskCompleted) return 100
  const start = startDist && startDist > 1e-3 ? startDist : sc.distGoalM
  const local = start > 1e-3 ? Math.max(0, Math.min(0.99, 1 - sc.distGoalM / start)) : 0
  if (sc.totalWaypoints > 0) {
    return Number((100 * Math.min(1, (sc.waypointsCompleted + local) / sc.totalWaypoints)).toFixed(1))
  }
  return Number((100 * local).toFixed(1))
}

function normalizeChartPoint(pt: DatasetChartPoint): MergedChartPoint {
  const step = Number(pt.step ?? 0)
  const episode = Number(pt.episode ?? 0)
  return {
    key: `${episode}:${step}`,
    step,
    episode,
    reward: Number(Number(pt.reward ?? 0).toFixed(4)),
    episodeReward: Number(Number(pt.episode_reward ?? pt.episodeReward ?? 0).toFixed(3)),
    policyLoss: Number(Number(pt.policy_loss ?? pt.policyLoss ?? 0).toFixed(5)),
    valueLoss: Number(Number(pt.value_loss ?? pt.valueLoss ?? 0).toFixed(5)),
    bcLoss: Number(Number(pt.bc_loss ?? pt.bcLoss ?? 0).toFixed(5)),
    userDataLoss: Number(Number(pt.user_data_loss ?? pt.userDataLoss ?? 0).toFixed(5)),
  }
}

function mergeChartPoints(prev: MergedChartPoint[], incoming: DatasetChartPoint[]): MergedChartPoint[] {
  if (!incoming.length) return prev
  const map = new Map<string, MergedChartPoint>()
  for (const p of prev) map.set(p.key, p)
  for (const raw of incoming) {
    const n = normalizeChartPoint(raw)
    map.set(n.key, n)
  }
  const merged = Array.from(map.values()).sort((a, b) => a.step - b.step || a.episode - b.episode)
  return merged.length > MAX_CHART_POINTS ? merged.slice(-MAX_CHART_POINTS) : merged
}

interface BYODCardProps {
  ds: UserDatasetMeta
  onUpdated: (meta: UserDatasetMeta) => void
  onDeleted: (id: string) => void
  onNotice: (kind: 'success' | 'error', text: string) => void
}

function BYODDatasetCard({ ds, onUpdated, onDeleted, onNotice }: BYODCardProps) {
  const [busy, setBusy] = useState(false)
  const [exporting, setExporting] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [showPreview, setShowPreview] = useState(false)
  const [showMapping, setShowMapping] = useState(false)
  const [samples, setSamples] = useState<Record<string, unknown>[]>(ds.sample_rows ?? [])
  const [loadingSamples, setLoadingSamples] = useState(false)
  const [weight, setWeight] = useState(ds.mix_weight)
  const weightTimerRef = useRef<number | null>(null)

  const [obsKeysText, setObsKeysText] = useState((ds.obs_keys ?? []).join(', '))
  const [actionKeysText, setActionKeysText] = useState((ds.action_keys ?? []).join(', '))
  const [rewardKey, setRewardKey] = useState(ds.reward_key ?? '')
  const [nextObsKey, setNextObsKey] = useState(ds.next_obs_key ?? '')
  const [doneKey, setDoneKey] = useState(ds.done_key ?? '')
  const [episodeKey, setEpisodeKey] = useState(ds.episode_key ?? '')

  useEffect(() => {
    setWeight(ds.mix_weight)
  }, [ds.mix_weight])

  useEffect(() => {
    return () => {
      if (weightTimerRef.current !== null) window.clearTimeout(weightTimerRef.current)
    }
  }, [])

  useEffect(() => {
    setObsKeysText((ds.obs_keys ?? []).join(', '))
    setActionKeysText((ds.action_keys ?? []).join(', '))
    setRewardKey(ds.reward_key ?? '')
    setNextObsKey(ds.next_obs_key ?? '')
    setDoneKey(ds.done_key ?? '')
    setEpisodeKey(ds.episode_key ?? '')
  }, [ds.obs_keys, ds.action_keys, ds.reward_key, ds.next_obs_key, ds.done_key, ds.episode_key])

  const patchConfig = async (patch: Parameters<typeof api.updateUserDatasetConfig>[1], msg?: string) => {
    setBusy(true)
    try {
      const res = await api.updateUserDatasetConfig(ds.id, patch)
      onUpdated(res.dataset)
      if (msg) onNotice('success', msg)
    } catch (err) {
      onNotice('error', `Update failed: ${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setBusy(false)
    }
  }

  const togglePreview = async () => {
    const next = !showPreview
    setShowPreview(next)
    if (next && samples.length === 0) {
      setLoadingSamples(true)
      try {
        const detail = await api.getUserDatasetDetail(ds.id, 5)
        setSamples(detail.sample_rows ?? detail.dataset.sample_rows ?? [])
      } catch {
        // keep cached sample rows
      } finally {
        setLoadingSamples(false)
      }
    }
  }

  const handleSaveMapping = () => {
    const splitKeys = (s: string) =>
      s
        .split(',')
        .map((k) => k.trim())
        .filter(Boolean)
    void patchConfig(
      {
        obs_keys: splitKeys(obsKeysText),
        action_keys: splitKeys(actionKeysText),
        reward_key: rewardKey.trim() || null,
        next_obs_key: nextObsKey.trim() || null,
        done_key: doneKey.trim() || null,
        episode_key: episodeKey.trim() || null,
      },
      `Field mapping updated for ${ds.name}`,
    )
  }

  const handleExportInSchema = async () => {
    setExporting(true)
    try {
      const res = await api.exportSimInUserSchema(ds.id, 1000)
      onNotice('success', `Exported ${res.rows} sim rows in ${ds.name}'s ${res.format.toUpperCase()} schema`)
      if (res.filename) {
        triggerFileDownload(api.downloadDatasetUrl(res.filename), res.filename)
      }
    } catch (err) {
      onNotice('error', `Schema export failed: ${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setExporting(false)
    }
  }

  const handleDelete = async () => {
    setBusy(true)
    try {
      await api.deleteUserDataset(ds.id)
      onDeleted(ds.id)
      onNotice('success', `Deleted dataset ${ds.name}`)
    } catch (err) {
      onNotice('error', `Delete failed: ${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setBusy(false)
      setConfirmDelete(false)
    }
  }

  return (
    <div className="studio-section flex flex-col gap-3 rounded-2xl p-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="truncate text-[14px] font-semibold tracking-tight text-ink">{ds.name}</h3>
            <span className="rounded-full border border-accent/35 bg-accent/12 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase text-accent">
              {ds.source_format}
            </span>
            <span className="rounded-full border border-white/10 bg-white/[0.04] px-2 py-0.5 font-mono text-[10px] tabular-nums text-muted">
              obs {ds.obs_dim} → act {ds.action_dim}
            </span>
            {ds.has_rewards && (
              <span className="rounded-full bg-emerald-500/12 px-2 py-0.5 font-mono text-[9.5px] font-medium text-emerald-400">
                rewards
              </span>
            )}
            {ds.has_next_obs && (
              <span className="rounded-full bg-sky-500/12 px-2 py-0.5 font-mono text-[9.5px] font-medium text-sky-400">
                next_obs
              </span>
            )}
          </div>
          <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[11px] tabular-nums text-muted">
            <span>{ds.row_count.toLocaleString()} rows</span>
            <span>{ds.episode_count} ep{ds.episode_count === 1 ? '' : 's'}</span>
            <span>{formatBytes(ds.size_bytes)}</span>
            <span className="truncate text-faint">{ds.filename}</span>
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          <Switch
            size="sm"
            label="Co-Train"
            checked={ds.active}
            disabled={busy}
            onChange={(active) => void patchConfig({ active })}
          />
        </div>
      </div>

      {/* Preserved Native Schema Columns */}
      {ds.original_columns?.length > 0 && (
        <div className="flex flex-col gap-1">
          <div className="text-[10px] font-medium tracking-[0.06em] uppercase text-faint">
            Native schema fields ({ds.original_columns.length})
          </div>
          <div className="flex flex-wrap gap-1">
            {ds.original_columns.slice(0, 18).map((col) => {
              const isObs = ds.obs_keys?.includes(col)
              const isAct = ds.action_keys?.includes(col)
              return (
                <span
                  key={col}
                  className={`rounded-md border px-2 py-0.5 font-mono text-[10px] ${
                    isObs
                      ? 'border-cyan-400/35 bg-cyan-500/10 text-cyan-300'
                      : isAct
                        ? 'border-accent/40 bg-accent/12 text-accent'
                        : 'border-white/10 bg-white/[0.03] text-muted'
                  }`}
                  title={isObs ? 'Mapped to observation' : isAct ? 'Mapped to action' : 'Preserved native field'}
                >
                  {col}
                </span>
              )
            })}
            {ds.original_columns.length > 18 && (
              <span className="rounded-md border border-white/10 px-2 py-0.5 font-mono text-[10px] text-faint">
                +{ds.original_columns.length - 18} more
              </span>
            )}
          </div>
        </div>
      )}

      {/* Co-Training Controls: Weight + Mode */}
      <div className="grid grid-cols-1 gap-3 border-t border-white/8 pt-3 md:grid-cols-2">
        <div className="flex flex-col gap-1">
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-muted">Mix Weight</span>
            <span className="font-mono font-semibold tabular-nums text-ink">{weight.toFixed(1)}×</span>
          </div>
          <RangeSlider
            size="sm"
            label=""
            showValue={false}
            min={0}
            max={3}
            step={0.1}
            value={weight}
            onChange={(v) => {
              const rounded = Number(v.toFixed(2))
              setWeight(rounded)
              if (weightTimerRef.current !== null) window.clearTimeout(weightTimerRef.current)
              weightTimerRef.current = window.setTimeout(() => {
                void patchConfig({ mix_weight: rounded })
              }, 260)
            }}
          />
        </div>
        <div className="flex flex-col gap-1.5">
          <span className="text-[11px] text-muted">Training Mode</span>
          <div className="grid grid-cols-3 gap-1 rounded-xl border border-white/10 bg-white/[0.03] p-0.5">
            {TRAINING_MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                disabled={busy}
                title={m.hint}
                onClick={() => void patchConfig({ training_mode: m.id })}
                className={`h-7 cursor-pointer rounded-lg text-[10.5px] font-medium transition-colors ${
                  ds.training_mode === m.id
                    ? 'bg-ink text-black shadow-sm'
                    : 'text-muted hover:text-ink'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Expandable Mapping Editor */}
      {showMapping && (
        <div className="grid grid-cols-1 gap-2 rounded-xl border border-white/10 bg-raised/70 p-3 sm:grid-cols-2">
          <label className="flex flex-col gap-1 text-[10.5px] text-muted">
            Observation Keys (comma-separated)
            <input
              type="text"
              value={obsKeysText}
              onChange={(e) => setObsKeysText(e.target.value)}
              className="studio-input h-8 font-mono text-[11px]"
            />
          </label>
          <label className="flex flex-col gap-1 text-[10.5px] text-muted">
            Action Keys (comma-separated)
            <input
              type="text"
              value={actionKeysText}
              onChange={(e) => setActionKeysText(e.target.value)}
              className="studio-input h-8 font-mono text-[11px]"
            />
          </label>
          <label className="flex flex-col gap-1 text-[10.5px] text-muted">
            Reward Key
            <input
              type="text"
              value={rewardKey}
              onChange={(e) => setRewardKey(e.target.value)}
              placeholder="(optional)"
              className="studio-input h-8 font-mono text-[11px]"
            />
          </label>
          <label className="flex flex-col gap-1 text-[10.5px] text-muted">
            Next Obs Key
            <input
              type="text"
              value={nextObsKey}
              onChange={(e) => setNextObsKey(e.target.value)}
              placeholder="(optional)"
              className="studio-input h-8 font-mono text-[11px]"
            />
          </label>
          <label className="flex flex-col gap-1 text-[10.5px] text-muted">
            Done Key
            <input
              type="text"
              value={doneKey}
              onChange={(e) => setDoneKey(e.target.value)}
              placeholder="(optional)"
              className="studio-input h-8 font-mono text-[11px]"
            />
          </label>
          <label className="flex flex-col gap-1 text-[10.5px] text-muted">
            Episode Key
            <input
              type="text"
              value={episodeKey}
              onChange={(e) => setEpisodeKey(e.target.value)}
              placeholder="(optional)"
              className="studio-input h-8 font-mono text-[11px]"
            />
          </label>
          <div className="flex justify-end gap-2 sm:col-span-2">
            <GlassButton size="sm" material="tinted" onClick={() => setShowMapping(false)} className="bg-white/[0.06] text-muted">
              Cancel
            </GlassButton>
            <GlassButton size="sm" material="tinted" disabled={busy} onClick={handleSaveMapping} className="bg-ink text-black">
              Apply Mapping
            </GlassButton>
          </div>
        </div>
      )}

      {/* Expandable Raw Sample Preview in Native Schema */}
      {showPreview && (
        <div className="overflow-x-auto rounded-xl border border-white/10 bg-raised/70 p-3">
          <div className="mb-1.5 text-[10px] font-medium tracking-[0.06em] uppercase text-faint">
            Native Sample Rows ({samples.length})
          </div>
          {loadingSamples ? (
            <div className="py-3 text-[11px] text-muted">Loading native preview…</div>
          ) : samples.length === 0 ? (
            <div className="py-2 text-[11px] text-faint">No sample rows available.</div>
          ) : (
            <pre className="max-h-48 overflow-auto font-mono text-[10.5px] leading-relaxed text-ink">
              {JSON.stringify(samples, null, 2)}
            </pre>
          )}
        </div>
      )}

      {/* Footer Actions */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/8 pt-2.5">
        <div className="flex flex-wrap gap-1.5">
          <button
            type="button"
            onClick={() => void togglePreview()}
            className="cursor-pointer rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1 text-[11px] font-medium text-muted hover:text-ink"
          >
            {showPreview ? 'Hide Preview' : 'Native Preview'}
          </button>
          <button
            type="button"
            onClick={() => setShowMapping((v) => !v)}
            className="cursor-pointer rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1 text-[11px] font-medium text-muted hover:text-ink"
          >
            {showMapping ? 'Close Mapping' : 'Edit Field Mapping'}
          </button>
        </div>
        <div className="flex items-center gap-2">
          <GlassButton
            size="sm"
            material="tinted"
            disabled={exporting}
            onClick={handleExportInSchema}
            className="bg-go text-go-ink"
            icon={<HugeiconsIcon icon={Download01Icon} />}
            iconPosition="start"
          >
            {exporting ? 'Exporting…' : 'Export Sim in This Schema'}
          </GlassButton>
          {confirmDelete ? (
            <div className="flex items-center gap-1">
              <GlassButton
                size="sm"
                material="tinted"
                disabled={busy}
                onClick={() => void handleDelete()}
                className="bg-[#be123c] text-[#fff]"
              >
                Confirm
              </GlassButton>
              <button
                type="button"
                onClick={() => setConfirmDelete(false)}
                className="cursor-pointer px-1.5 py-1 text-[11px] text-muted hover:text-ink"
              >
                Cancel
              </button>
            </div>
          ) : (
            <GlassButton
              size="sm"
              material="tinted"
              aria-label={`Delete ${ds.name}`}
              onClick={() => setConfirmDelete(true)}
              className="bg-white/[0.05] text-rose-400 hover:bg-rose-500/15"
              icon={<HugeiconsIcon icon={Delete02Icon} />}
              iconPosition="start"
            >
              Delete
            </GlassButton>
          )}
        </div>
      </div>
    </div>
  )
}

export function DatasetExplorer() {
  // NO direct subscription to 30Hz simFrame or metricsHistory!
  const datasetIntegrity = useDroneLabStore((s) => s.datasetIntegrity)
  const checkDatasetIntegrity = useDroneLabStore((s) => s.checkDatasetIntegrity)
  const datasetInitialTab = useDroneLabStore((s) => s.datasetInitialTab)
  const setDatasetInitialTab = useDroneLabStore((s) => s.setDatasetInitialTab)
  const setDatasetSummary = useDroneLabStore((s) => s.setDatasetSummary)
  const setHistoryCount = useDroneLabStore((s) => s.setHistoryCount)
  const setUserDatasetsCount = useDroneLabStore((s) => s.setUserDatasetsCount)
  const byodHydratedRef = useRef(false)

  const [subTab, setSubTab] = useState<DatasetSubTab>(datasetInitialTab ?? 'overview')
  const [secondaryChartMode, setSecondaryChartMode] = useState<'losses' | 'episodes'>('losses')
  const [analytics, setAnalytics] = useState<DatasetAnalyticsResponse | null>(null)
  const [chartPoints, setChartPoints] = useState<MergedChartPoint[]>([])
  const [userDatasets, setUserDatasets] = useState<UserDatasetMeta[]>([])
  const [episodes, setEpisodes] = useState<EpisodeRow[]>([])
  const [checkpoint, setCheckpoint] = useState<CheckpointStatus>({ available: false })
  const [live, setLive] = useState<LiveScalars>(() => readScalarsFromFrame())

  // Transitions table state
  const [transitions, setTransitions] = useState<TransitionRow[]>([])
  const [totalRows, setTotalRows] = useState(0)
  const [sourceFilter, setSourceFilter] = useState<'all' | 'ai_policy' | 'human_override'>('all')
  const [episodeFilter, setEpisodeFilter] = useState<string>('')
  const [newestFirst, setNewestFirst] = useState(true)
  const [page, setPage] = useState(0)
  const pageSize = 25

  // Export & BYOD upload state
  const [selectedFields, setSelectedFields] = useState<string[]>([
    'obs',
    'action',
    'reward',
    'done',
    'control_source',
    'position',
    'lidar_ranges',
  ])
  const [includeHumanOnly, setIncludeHumanOnly] = useState(false)
  const [customMapping, setCustomMapping] = useState('')
  const [exporting, setExporting] = useState<string | null>(null)
  const [refreshing, setRefreshing] = useState(false)
  const [checkingIntegrity, setCheckingIntegrity] = useState(false)
  const [confirmClear, setConfirmClear] = useState(false)
  const [uploadingByod, setUploadingByod] = useState(false)
  const [dragActive, setDragActive] = useState(false)
  const [notice, setNotice] = useState<{ kind: 'success' | 'error'; text: string } | null>(null)

  const fileInputRef = useRef<HTMLInputElement>(null)
  const analyticsInFlight = useRef(false)
  const transInFlight = useRef(false)
  const episodeStartDist = useRef<number | null>(null)
  const lastEpisode = useRef<number | null>(null)
  const chartBufRef = useRef<MergedChartPoint[]>([])

  // Honor deep link from RLModelPanel ("Manage Data →")
  useEffect(() => {
    if (datasetInitialTab) {
      setSubTab(datasetInitialTab)
      setDatasetInitialTab(null)
    }
  }, [datasetInitialTab, setDatasetInitialTab])

  const pushNotice = useCallback((kind: 'success' | 'error', text: string) => {
    setNotice({ kind, text })
  }, [])

  // Throttle live scalar reads from 30Hz WebSocket store to ~4 Hz (250ms)
  useEffect(() => {
    let pendingFlush: number | null = null
    let lastFlush = 0

    const flush = () => {
      pendingFlush = null
      lastFlush = performance.now()
      const next = readScalarsFromFrame()
      if (lastEpisode.current !== next.episode) {
        lastEpisode.current = next.episode
        episodeStartDist.current = next.distGoalM
      }
      setLive((prev) => {
        if (
          prev.mode === next.mode &&
          prev.step === next.step &&
          prev.episode === next.episode &&
          prev.episodeStep === next.episodeStep &&
          prev.totalTransitions === next.totalTransitions &&
          prev.userDataSamples === next.userDataSamples &&
          prev.taskCompleted === next.taskCompleted &&
          prev.crashed === next.crashed &&
          Math.abs(prev.episodeReward - next.episodeReward) < 0.01 &&
          Math.abs(prev.distGoalM - next.distGoalM) < 0.05 &&
          Math.abs(prev.minLidarM - next.minLidarM) < 0.05
        ) {
          return prev
        }
        return next
      })
      // Keep chart rolling smoothly between 2s O(1) analytics polls when training live
      if (next.mode === 'training' && next.step > 0) {
        const merged = mergeChartPoints(chartBufRef.current, [
          {
            step: next.step,
            episode: next.episode,
            reward: next.reward,
            episode_reward: next.episodeReward,
            policy_loss: next.policyLoss,
            value_loss: next.valueLoss,
            bc_loss: next.bcLoss,
            user_data_loss: next.userDataLoss,
          },
        ])
        if (merged !== chartBufRef.current) {
          chartBufRef.current = merged
          setChartPoints(merged)
        }
      }
    }

    const unsubscribe = useDroneLabStore.subscribe((state, prev) => {
      if (state.simFrame === prev.simFrame) return
      const now = performance.now()
      const elapsed = now - lastFlush
      if (elapsed >= 250) {
        flush()
      } else if (pendingFlush === null) {
        pendingFlush = window.setTimeout(flush, 250 - elapsed)
      }
    })

    return () => {
      unsubscribe()
      if (pendingFlush !== null) window.clearTimeout(pendingFlush)
    }
  }, [])

  // Poll single O(1) GET /api/dataset/analytics every 2.0s with clean AbortController
  const fetchAnalytics = useCallback(
    async (signal?: AbortSignal) => {
      if (analyticsInFlight.current) return
      analyticsInFlight.current = true
      setRefreshing(true)
      try {
        const data = await api.getDatasetAnalytics(240, signal)
        if (signal?.aborted) return
        setAnalytics(data)
        setDatasetSummary(data.summary)
        setEpisodes(data.episodes ?? [])
        byodHydratedRef.current = true
        setUserDatasets(data.user_datasets ?? [])
        setHistoryCount(Number(data.history_count ?? 0))
        setCheckpoint(data.checkpoint ?? { available: false })
        if (Array.isArray(data.chart_points) && data.chart_points.length > 0) {
          const merged = mergeChartPoints(chartBufRef.current, data.chart_points)
          chartBufRef.current = merged
          setChartPoints(merged)
        } else if ((data.summary?.total_transitions ?? 0) === 0) {
          chartBufRef.current = []
          setChartPoints([])
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return
      } finally {
        analyticsInFlight.current = false
        setRefreshing(false)
      }
    },
    [setDatasetSummary, setHistoryCount],
  )

  useEffect(() => {
    if (!byodHydratedRef.current) return
    setUserDatasetsCount(userDatasets.length)
  }, [userDatasets.length, setUserDatasetsCount])

  useEffect(() => {
    const controller = new AbortController()
    void fetchAnalytics(controller.signal)
    const timer = window.setInterval(() => {
      void fetchAnalytics(controller.signal)
    }, 2000)
    return () => {
      controller.abort()
      window.clearInterval(timer)
    }
  }, [fetchAnalytics])

  // Fetch paginated transitions when on the Transitions & Export tab
  const fetchTransitions = useCallback(
    async (signal?: AbortSignal) => {
      if (transInFlight.current) return
      transInFlight.current = true
      try {
        const epNum = episodeFilter.trim() !== '' ? Number(episodeFilter) : null
        const res = await api.getDatasetTransitions(
          {
            limit: pageSize,
            offset: page * pageSize,
            source: sourceFilter,
            episode: epNum !== null && Number.isFinite(epNum) ? epNum : null,
            tail: newestFirst,
          },
          signal,
        )
        if (signal?.aborted) return
        const list = res.rows ?? res.transitions ?? []
        setTransitions(list)
        setTotalRows(res.total ?? list.length)
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return
      } finally {
        transInFlight.current = false
      }
    },
    [episodeFilter, page, sourceFilter, newestFirst],
  )

  useEffect(() => {
    if (subTab !== 'transitions') return
    const controller = new AbortController()
    void fetchTransitions(controller.signal)
    return () => controller.abort()
  }, [subTab, fetchTransitions, analytics?.summary?.total_transitions])

  const handleUploadFiles = async (files: FileList | File[]) => {
    const file = Array.from(files)[0]
    if (!file) return
    setUploadingByod(true)
    setNotice(null)
    try {
      const res = await api.uploadUserDataset(file)
      byodHydratedRef.current = true
      setUserDatasets((prev) => [res.dataset, ...prev.filter((d) => d.id !== res.dataset.id)])
      pushNotice(
        'success',
        `Imported ${res.dataset.name} · ${res.dataset.row_count.toLocaleString()} rows (${res.dataset.source_format.toUpperCase()}, obs ${res.dataset.obs_dim} → act ${res.dataset.action_dim})`,
      )
    } catch (err) {
      pushNotice('error', `Upload failed: ${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setUploadingByod(false)
    }
  }

  const handleDropByod = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setDragActive(false)
    if (e.dataTransfer.files?.length) {
      void handleUploadFiles(e.dataTransfer.files)
    }
  }

  const handleExport = async (fmt: DatasetFormat) => {
    setExporting(fmt)
    setNotice(null)
    try {
      const epNum = episodeFilter.trim() !== '' ? Number(episodeFilter) : null
      const res = await api.exportDataset({
        format: fmt,
        fields: selectedFields,
        include_lidar: selectedFields.includes('lidar_ranges'),
        include_human_only: includeHumanOnly,
        episode: epNum !== null && Number.isFinite(epNum) ? epNum : null,
        custom_mapping_json: customMapping.trim() || null,
        filename_prefix: 'dronelab_dataset',
      })
      pushNotice(
        'success',
        `Exported ${fmt.toUpperCase()} · ${res.rows ?? 0} rows${res.filename ? ` · ${res.filename}` : ''}`,
      )
      if (res.filename) {
        triggerFileDownload(api.downloadDatasetUrl(res.filename), res.filename)
      }
    } catch (err) {
      pushNotice('error', `Export failed: ${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setExporting(null)
    }
  }

  const summary = analytics?.summary
  const training: TrainingMetricsSnapshot = analytics?.training ?? summary?.training ?? {}
  const canExportModel = Boolean(
    checkpoint.available ||
      summary?.checkpoint?.available ||
      (live.step > 0 && live.mode === 'training'),
  )

  const handleExportEdge = async () => {
    if (!canExportModel) {
      pushNotice('error', 'No trained checkpoint yet. Start training to save a checkpoint first.')
      return
    }
    setExporting('edge')
    setNotice(null)
    try {
      const res = await api.exportEdgeModel('fp32')
      const filename = res.bundle_filename || res.filename
      if (filename) {
        triggerFileDownload(api.downloadModelUrl(filename), filename)
      }
      pushNotice('success', res.bundle_filename ? 'Deployment bundle exported' : `Policy exported. ${res.deployment_issue ?? ''}`)
    } catch (err) {
      pushNotice('error', `Edge export failed: ${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setExporting(null)
    }
  }

  const handleClear = async () => {
    setNotice(null)
    setConfirmClear(false)
    try {
      await api.clearDataset()
      chartBufRef.current = []
      setChartPoints([])
      setTransitions([])
      setTotalRows(0)
      setPage(0)
      pushNotice('success', 'Dataset buffer cleared')
      await fetchAnalytics()
    } catch (err) {
      pushNotice('error', `Clear failed: ${err instanceof Error ? err.message : String(err)}`)
    }
  }

  const handleCheckIntegrity = async () => {
    setCheckingIntegrity(true)
    setNotice(null)
    try {
      const report = await checkDatasetIntegrity()
      if (report.valid) {
        pushNotice(
          'success',
          `Integrity verified · ${report.total_transitions} transitions · ${report.episodes} eps · ${report.env_ids.length} env(s)`,
        )
      } else {
        pushNotice('error', `Integrity errors: ${report.errors[0] || `${report.errors.length} error(s)`}`)
      }
    } catch (err) {
      pushNotice('error', `Integrity check failed: ${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setCheckingIntegrity(false)
    }
  }

  const toggleField = (field: string) => {
    setSelectedFields((prev) =>
      prev.includes(field) ? prev.filter((f) => f !== field) : [...prev, field],
    )
  }

  // Derived KPI scalars
  const totalTrans = summary?.total_transitions ?? live.totalTransitions
  const humanTrans = summary?.human_transitions ?? live.humanTransitions
  const aiTrans = summary?.ai_transitions ?? Math.max(0, totalTrans - humanTrans)
  const externalUserRows = useMemo(
    () =>
      userDatasets
        .filter((d) => d.active)
        .reduce((acc, d) => acc + Number(d.row_count ?? 0), 0),
    [userDatasets],
  )
  const mixTotal = Math.max(1, aiTrans + humanTrans + externalUserRows)

  const livePct = liveCompletionPct(live, episodeStartDist.current)
  const currentCompletion =
    live.mode === 'training' || live.mode === 'paused'
      ? livePct
      : Number(training.completion_pct ?? summary?.current_episode?.completion_pct ?? livePct)
  const trackingError = Number(
    live.distGoalM || training.tracking_error_m || summary?.avg_tracking_error_m || 0,
  )
  const controlEffort = Number(
    training.control_effort ?? summary?.current_episode?.mean_control_effort ?? 0,
  )
  const episodeReturn = Number(
    live.mode === 'training' || live.mode === 'paused'
      ? live.episodeReward
      : training.episode_return ?? live.episodeReward,
  )
  const successRatePct = Number(((summary?.success_rate ?? 0) * 100).toFixed(1))
  const policyLoss = Number(live.policyLoss || training.policy_loss || 0)
  const valueLoss = Number(live.valueLoss || training.value_loss || 0)
  const bcLoss = Number(live.bcLoss || training.bc_loss || 0)
  const userDataLoss = Number(live.userDataLoss || training.user_data_loss || summary?.user_data_loss || 0)
  const violationCount = Number(
    summary?.violation_count ?? summary?.current_episode?.violation_count ?? 0,
  )
  const crashCount = Number(summary?.crash_count ?? 0)
  const minLidar = Number(live.minLidarM || training.min_lidar_m || 0)
  const epLength = Number(live.episodeStep || training.episode_step || summary?.current_episode?.steps || 0)
  const sim2realLatencyMs = Number(live.sim2realLatencyMs || training.sim2real_latency_ms || 0)
  const totalPages = Math.max(1, Math.ceil(totalRows / pageSize))

  const hasLossData = useMemo(
    () =>
      chartPoints.some(
        (p) => p.policyLoss !== 0 || p.valueLoss !== 0 || p.bcLoss !== 0 || p.userDataLoss !== 0,
      ),
    [chartPoints],
  )
  const episodeSeries = useMemo(
    () =>
      episodes.map((ep) => ({
        episode: `#${ep.episode}`,
        totalReturn: Number(Number(ep.total_reward ?? 0).toFixed(2)),
        steps: Number(ep.steps ?? 0),
        humanSteps: Number(ep.human_steps ?? 0),
      })),
    [episodes],
  )

  const effectiveSecondaryMode = secondaryChartMode === 'losses' && !hasLossData && episodeSeries.length > 0
    ? 'episodes'
    : secondaryChartMode

  const integrityValid = datasetIntegrity
    ? datasetIntegrity.valid
    : typeof summary?.integrity_ok === 'boolean'
      ? summary.integrity_ok
      : null

  return (
    <div className="flex h-full min-h-0 flex-col bg-canvas">
      {/* Translucent Sticky Header Chrome */}
      <header
        className="sticky top-0 z-10 flex shrink-0 flex-col gap-2.5 border-b px-4 py-3"
        style={{
          borderColor: 'var(--border-subtle)',
          background: 'color-mix(in srgb, var(--color-panel) 84%, transparent)',
          backdropFilter: 'blur(20px) saturate(160%)',
        }}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2.5">
            <h2 className="font-serif-display text-[19px] leading-tight tracking-tight text-ink">
              Dataset &amp; Analytics
            </h2>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-0.5 text-[10.5px] font-medium text-muted">
              <span
                className={`size-1.5 rounded-full ${
                  live.mode === 'training'
                    ? 'animate-pulse bg-emerald-400'
                    : live.mode === 'paused'
                      ? 'bg-amber-400'
                      : 'bg-neutral-500'
                }`}
              />
              {live.mode === 'training' ? 'Live' : live.mode === 'paused' ? 'Paused' : 'Idle'}
            </span>
            {integrityValid !== null && (
              <button
                type="button"
                onClick={handleCheckIntegrity}
                className={`cursor-pointer rounded-full border px-2 py-0.5 font-mono text-[10px] font-semibold uppercase transition-colors ${
                  integrityValid
                    ? 'border-emerald-400/35 bg-emerald-500/12 text-emerald-400'
                    : 'border-rose-400/40 bg-rose-500/12 text-rose-400'
                }`}
              >
                {integrityValid ? 'Integrity Valid' : 'Integrity Err'}
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <GlassButton
              size="sm"
              material="tinted"
              disabled={refreshing}
              onClick={() => void fetchAnalytics()}
              className="bg-raised text-ink"
              icon={<HugeiconsIcon icon={RefreshIcon} />}
              iconPosition="start"
            >
              Refresh
            </GlassButton>
            <GlassButton
              size="sm"
              material="tinted"
              disabled={exporting === 'edge' || !canExportModel}
              onClick={handleExportEdge}
              className="bg-go text-go-ink"
              icon={<HugeiconsIcon icon={Download01Icon} />}
              iconPosition="start"
            >
              {exporting === 'edge' ? 'Exporting…' : canExportModel ? 'Export Model' : 'No Checkpoint'}
            </GlassButton>
            {confirmClear ? (
              <div className="flex items-center gap-1">
                <GlassButton
                  size="sm"
                  material="tinted"
                  onClick={() => void handleClear()}
                  className="bg-[#be123c] text-[#fff]"
                >
                  Confirm Clear
                </GlassButton>
                <button
                  type="button"
                  onClick={() => setConfirmClear(false)}
                  className="cursor-pointer px-1.5 py-1 text-[11px] text-muted hover:text-ink"
                >
                  Cancel
                </button>
              </div>
            ) : (
              <GlassButton
                size="sm"
                material="tinted"
                onClick={() => setConfirmClear(true)}
                className="bg-white/[0.06] text-rose-400 hover:bg-rose-500/15"
                icon={<HugeiconsIcon icon={Delete02Icon} />}
                iconPosition="start"
              >
                Clear
              </GlassButton>
            )}
          </div>
        </div>

        {/* Segmented Sub-Tabs */}
        <div
          role="tablist"
          aria-label="Dataset workspace tabs"
          className="grid w-full max-w-xl grid-cols-3 gap-1 rounded-xl border border-white/10 bg-white/[0.04] p-1"
        >
          {SUB_TABS.map((tab) => {
            const active = subTab === tab.id
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setSubTab(tab.id)}
                className={`flex h-7 cursor-pointer items-center justify-center gap-1.5 rounded-lg px-2 text-[11.5px] font-medium whitespace-nowrap transition-colors ${
                  active ? 'bg-raised text-ink shadow-sm' : 'text-muted hover:text-ink'
                }`}
              >
                <span className="truncate">{tab.label}</span>
                {tab.id === 'byod' && userDatasets.length > 0 && (
                  <span className="rounded-full bg-accent/20 px-1.5 py-0.2 font-mono text-[9.5px] font-semibold tabular-nums text-accent">
                    {userDatasets.length}
                  </span>
                )}
              </button>
            )
          })}
        </div>
      </header>

      {/* Scrollable Body */}
      <div className="flex min-h-0 flex-1 flex-col gap-3.5 overflow-y-auto p-4">
        {notice && (
          <div
            role={notice.kind === 'error' ? 'alert' : 'status'}
            className={`flex items-start justify-between gap-2 rounded-xl border px-3 py-2 text-[11.5px] leading-snug ${
              notice.kind === 'error'
                ? 'border-rose-500/35 bg-rose-500/10 text-rose-300'
                : 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
            }`}
          >
            <span className="min-w-0 break-words">{notice.text}</span>
            <button
              type="button"
              onClick={() => setNotice(null)}
              aria-label="Dismiss notice"
              className="shrink-0 cursor-pointer text-[11px] opacity-70 hover:opacity-100"
            >
              ✕
            </button>
          </div>
        )}

        {/* ==================== TAB 1: OVERVIEW & METRICS ==================== */}
        {subTab === 'overview' && (
          <>
            {/* Hero Translucent Card */}
            <div
              className="relative overflow-hidden rounded-2xl border p-4"
              style={{
                borderColor: 'var(--border-subtle)',
                background: 'color-mix(in srgb, var(--color-raised) 76%, transparent)',
                backdropFilter: 'blur(18px) saturate(140%)',
              }}
            >
              <div className="flex flex-wrap items-end justify-between gap-4">
                <div>
                  <div className="text-[10.5px] font-medium tracking-[0.07em] uppercase text-faint">
                    Task Completion
                  </div>
                  <div className="mt-1 flex items-baseline gap-2.5">
                    <span className="font-serif-display text-[40px] leading-none tracking-[-0.03em] tabular-nums text-ink">
                      {formatNum(currentCompletion, 1)}%
                    </span>
                    <span className="font-mono text-[11.5px] tabular-nums text-muted">
                      Ep {live.episode || training.episode || summary?.current_episode?.episode || 0}
                      {sim2realLatencyMs > 0 ? ` · ${formatNum(sim2realLatencyMs, 0)} ms delay` : ''}
                    </span>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-x-6 gap-y-2 sm:grid-cols-4">
                  <div>
                    <div className="text-[10px] tracking-[0.06em] uppercase text-faint">Ep Return</div>
                    <div className="font-mono text-[17px] font-semibold tabular-nums text-emerald-400">
                      {formatNum(episodeReturn, 2)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] tracking-[0.06em] uppercase text-faint">Success</div>
                    <div className="font-mono text-[17px] font-semibold tabular-nums text-ink">
                      {formatNum(successRatePct, 1)}%
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] tracking-[0.06em] uppercase text-faint">Track Err</div>
                    <div className="font-mono text-[17px] font-semibold tabular-nums text-ink">
                      {formatNum(trackingError, 2)} m
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] tracking-[0.06em] uppercase text-faint">Effort</div>
                    <div className="font-mono text-[17px] font-semibold tabular-nums text-ink">
                      {formatNum(controlEffort, 3)}
                    </div>
                  </div>
                </div>
              </div>

              <div
                className="mt-3.5 h-2 overflow-hidden rounded-full bg-white/10"
                role="progressbar"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.round(currentCompletion)}
                aria-label="Current episode task completion"
              >
                <div
                  className="h-full rounded-full bg-emerald-400 motion-safe:transition-[width] motion-safe:duration-300"
                  style={{ width: `${Math.max(0, Math.min(100, currentCompletion))}%` }}
                />
              </div>
              <div className="mt-2 flex items-center justify-between text-[11px] text-faint">
                <span>
                  {canExportModel
                    ? `Checkpoint ready${checkpoint.filename ? ` · ${checkpoint.filename}` : ''}`
                    : 'Start training to generate an exportable policy checkpoint'}
                </span>
                <span className="font-mono tabular-nums">
                  {totalTrans.toLocaleString()} sim rows · {userDatasets.filter((d) => d.active).length} active BYOD
                </span>
              </div>
            </div>

            {/* 3 Grouped Metric Cards */}
            <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
              {/* Group 1: RL Optimization */}
              <div className="studio-section flex flex-col gap-2.5 rounded-2xl p-3.5">
                <div className="text-[11px] font-semibold tracking-[0.06em] uppercase text-muted">
                  RL Optimization
                </div>
                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <div className="text-[10px] text-faint">Policy Loss</div>
                    <div className="font-mono text-[15px] font-semibold tabular-nums text-ink">
                      {formatNum(policyLoss, 4)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-faint">Value Loss</div>
                    <div className="font-mono text-[15px] font-semibold tabular-nums text-ink">
                      {formatNum(valueLoss, 4)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-faint">Human BC Loss</div>
                    <div className="font-mono text-[15px] font-semibold tabular-nums text-amber-400">
                      {formatNum(bcLoss, 4)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-faint">User Data Loss</div>
                    <div className="font-mono text-[15px] font-semibold tabular-nums text-accent">
                      {formatNum(userDataLoss, 4)}
                    </div>
                  </div>
                </div>
              </div>

              {/* Group 2: Safety & Flight */}
              <div className="studio-section flex flex-col gap-2.5 rounded-2xl p-3.5">
                <div className="text-[11px] font-semibold tracking-[0.06em] uppercase text-muted">
                  Safety &amp; Flight
                </div>
                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <div className="text-[10px] text-faint">Violations</div>
                    <div className="font-mono text-[15px] font-semibold tabular-nums text-amber-400">
                      {violationCount}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-faint">Crashes</div>
                    <div className="font-mono text-[15px] font-semibold tabular-nums text-rose-400">
                      {crashCount}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-faint">Min LiDAR</div>
                    <div className="font-mono text-[15px] font-semibold tabular-nums text-ink">
                      {minLidar > 0 ? `${formatNum(minLidar, 2)} m` : '—'}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-faint">Ep Length</div>
                    <div className="font-mono text-[15px] font-semibold tabular-nums text-ink">
                      {epLength}
                    </div>
                  </div>
                </div>
              </div>

              {/* Group 3: Data Mix */}
              <div className="studio-section flex flex-col gap-2.5 rounded-2xl p-3.5">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-semibold tracking-[0.06em] uppercase text-muted">
                    Data Mix
                  </span>
                  <button
                    type="button"
                    onClick={() => setSubTab('byod')}
                    className="cursor-pointer text-[10.5px] font-medium text-accent hover:underline"
                  >
                    BYOD →
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <div className="text-[10px] text-faint">Total Rows</div>
                    <div className="font-mono text-[15px] font-semibold tabular-nums text-ink">
                      {(totalTrans + externalUserRows).toLocaleString()}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-faint">Sim AI</div>
                    <div className="font-mono text-[15px] font-semibold tabular-nums text-cyan-400">
                      {aiTrans.toLocaleString()}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-faint">Human BC</div>
                    <div className="font-mono text-[15px] font-semibold tabular-nums text-amber-400">
                      {humanTrans.toLocaleString()}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-faint">External User</div>
                    <div className="font-mono text-[15px] font-semibold tabular-nums text-accent">
                      {externalUserRows.toLocaleString()}
                    </div>
                  </div>
                </div>
                <div className="flex h-1.5 overflow-hidden rounded-full bg-white/10">
                  <div className="bg-cyan-400" style={{ width: `${(aiTrans / mixTotal) * 100}%` }} />
                  <div className="bg-amber-400" style={{ width: `${(humanTrans / mixTotal) * 100}%` }} />
                  <div className="bg-accent" style={{ width: `${(externalUserRows / mixTotal) * 100}%` }} />
                </div>
              </div>
            </div>

            {/* 2 Responsive Recharts Charts */}
            <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
              <div className="studio-section rounded-2xl p-3.5">
                <div className="mb-2 flex items-center justify-between gap-2">
                  <span className="text-[12.5px] font-semibold tracking-tight text-ink">
                    Rolling Step Reward &amp; Episode Return
                  </span>
                  <span className="font-mono text-[10px] tabular-nums text-faint">
                    {chartPoints.length} rolling pts
                  </span>
                </div>
                <div className="h-52 w-full">
                  {chartPoints.length === 0 ? (
                    <div className="flex h-full items-center justify-center rounded-xl border border-dashed border-white/10 text-[12px] text-faint">
                      Start Online RL or preview flight to stream reward curves
                    </div>
                  ) : (
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={chartPoints}>
                        <CartesianGrid stroke="var(--border-subtle)" strokeDasharray="3 3" />
                        <XAxis dataKey="step" stroke="var(--color-faint)" fontSize={10} />
                        <YAxis stroke="var(--color-faint)" fontSize={10} />
                        <Tooltip
                          contentStyle={{
                            background: 'var(--color-raised)',
                            border: '1px solid var(--border-subtle)',
                            borderRadius: 12,
                            color: 'var(--color-ink)',
                            fontSize: 11,
                          }}
                        />
                        <Line
                          type="monotone"
                          dataKey="reward"
                          name="Step Reward"
                          stroke="#3291ff"
                          dot={false}
                          strokeWidth={1.8}
                          isAnimationActive={false}
                        />
                        <Line
                          type="monotone"
                          dataKey="episodeReward"
                          name="Episode Return"
                          stroke="#10b981"
                          dot={false}
                          strokeWidth={2}
                          isAnimationActive={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  )}
                </div>
              </div>

              <div className="studio-section rounded-2xl p-3.5">
                <div className="mb-2 flex items-center justify-between gap-2">
                  <span className="text-[12.5px] font-semibold tracking-tight text-ink">
                    {effectiveSecondaryMode === 'losses'
                      ? 'Loss Curves (Policy / Value / BC / User)'
                      : 'Per-Episode Return & Steps'}
                  </span>
                  <div className="flex rounded-lg border border-white/10 bg-white/[0.03] p-0.5 text-[10px]">
                    <button
                      type="button"
                      onClick={() => setSecondaryChartMode('losses')}
                      className={`cursor-pointer rounded px-2 py-0.5 font-medium ${
                        effectiveSecondaryMode === 'losses' ? 'bg-raised text-ink' : 'text-faint hover:text-ink'
                      }`}
                    >
                      Losses
                    </button>
                    <button
                      type="button"
                      onClick={() => setSecondaryChartMode('episodes')}
                      className={`cursor-pointer rounded px-2 py-0.5 font-medium ${
                        effectiveSecondaryMode === 'episodes' ? 'bg-raised text-ink' : 'text-faint hover:text-ink'
                      }`}
                    >
                      Episodes
                    </button>
                  </div>
                </div>
                <div className="h-52 w-full">
                  {(effectiveSecondaryMode === 'losses' ? chartPoints.length === 0 : episodeSeries.length === 0) ? (
                    <div className="flex h-full items-center justify-center rounded-xl border border-dashed border-white/10 text-[12px] text-faint">
                      {effectiveSecondaryMode === 'losses'
                        ? 'Run PPO / BC / BYOD co-training to stream loss curves'
                        : 'Complete an episode to see per-episode trends'}
                    </div>
                  ) : (
                    <ResponsiveContainer width="100%" height="100%">
                      {effectiveSecondaryMode === 'losses' ? (
                        <LineChart data={chartPoints}>
                          <CartesianGrid stroke="var(--border-subtle)" strokeDasharray="3 3" />
                          <XAxis dataKey="step" stroke="var(--color-faint)" fontSize={10} />
                          <YAxis stroke="var(--color-faint)" fontSize={10} />
                          <Tooltip
                            contentStyle={{
                              background: 'var(--color-raised)',
                              border: '1px solid var(--border-subtle)',
                              borderRadius: 12,
                              color: 'var(--color-ink)',
                              fontSize: 11,
                            }}
                          />
                          <Line type="monotone" dataKey="policyLoss" name="Policy Loss" stroke="#3291ff" dot={false} strokeWidth={1.8} isAnimationActive={false} />
                          <Line type="monotone" dataKey="valueLoss" name="Value Loss" stroke="#a855f7" dot={false} strokeWidth={1.8} isAnimationActive={false} />
                          <Line type="monotone" dataKey="bcLoss" name="Human BC Loss" stroke="#f59e0b" dot={false} strokeWidth={1.8} isAnimationActive={false} />
                          <Line type="monotone" dataKey="userDataLoss" name="User Data Loss" stroke="var(--color-accent)" dot={false} strokeWidth={1.8} isAnimationActive={false} />
                        </LineChart>
                      ) : (
                        <LineChart data={episodeSeries}>
                          <CartesianGrid stroke="var(--border-subtle)" strokeDasharray="3 3" />
                          <XAxis dataKey="episode" stroke="var(--color-faint)" fontSize={10} />
                          <YAxis stroke="var(--color-faint)" fontSize={10} />
                          <Tooltip
                            contentStyle={{
                              background: 'var(--color-raised)',
                              border: '1px solid var(--border-subtle)',
                              borderRadius: 12,
                              color: 'var(--color-ink)',
                              fontSize: 11,
                            }}
                          />
                          <Line type="monotone" dataKey="totalReturn" name="Return" stroke="#10b981" dot={true} strokeWidth={2} isAnimationActive={false} />
                          <Line type="monotone" dataKey="steps" name="Steps" stroke="#3291ff" dot={false} strokeWidth={1.8} isAnimationActive={false} />
                        </LineChart>
                      )}
                    </ResponsiveContainer>
                  )}
                </div>
              </div>
            </div>
          </>
        )}

        {/* ==================== TAB 2: BRING YOUR OWN DATA (BYOD) ==================== */}
        {subTab === 'byod' && (
          <div className="flex flex-col gap-3.5">
            {/* Drag & Drop Upload Zone */}
            <div
              onDragOver={(e) => {
                e.preventDefault()
                setDragActive(true)
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDropByod}
              className={`flex flex-col items-center justify-center gap-2.5 rounded-2xl border-2 border-dashed p-6 text-center transition-colors ${
                dragActive
                  ? 'border-accent bg-accent/10'
                  : 'border-white/15 bg-white/[0.02] hover:border-white/25'
              }`}
            >
              <div className="flex size-10 items-center justify-center rounded-full bg-accent/15 text-accent">
                <HugeiconsIcon icon={Upload01Icon} className="size-5" />
              </div>
              <div>
                <div className="text-[14px] font-semibold tracking-tight text-ink">
                  Drop your flight or robotics dataset
                </div>
                <p className="mt-0.5 text-[12px] text-muted">
                  Native column names &amp; format are preserved for preview, co-training, and round-trip export.
                </p>
              </div>
              <div className="flex flex-wrap justify-center gap-1.5 font-mono text-[10px] text-faint">
                {['.jsonl', '.csv', '.parquet', '.npz', '.zip'].map((ext) => (
                  <span key={ext} className="rounded-md border border-white/10 bg-white/[0.03] px-2 py-0.5">
                    {ext}
                  </span>
                ))}
              </div>
              <GlassButton
                size="md"
                material="tinted"
                disabled={uploadingByod}
                onClick={() => fileInputRef.current?.click()}
                className="mt-1 bg-ink text-black"
                icon={<HugeiconsIcon icon={Upload01Icon} />}
                iconPosition="start"
              >
                {uploadingByod ? 'Parsing & Ingesting…' : 'Choose Dataset File'}
              </GlassButton>
              <input
                ref={fileInputRef}
                type="file"
                className="hidden"
                accept=".jsonl,.json,.csv,.parquet,.npz,.zip"
                onChange={(e) => {
                  if (e.target.files?.length) void handleUploadFiles(e.target.files)
                  e.target.value = ''
                }}
              />
            </div>

            {/* Uploaded Dataset Cards */}
            {userDatasets.length === 0 ? (
              <div className="studio-section rounded-2xl p-6 text-center text-[12.5px] text-faint">
                No external datasets uploaded yet. Upload a file above to co-train alongside simulation rollouts.
              </div>
            ) : (
              <div className="flex flex-col gap-3">
                {userDatasets.map((ds) => (
                  <BYODDatasetCard
                    key={ds.id}
                    ds={ds}
                    onUpdated={(updated) =>
                      setUserDatasets((prev) => prev.map((d) => (d.id === updated.id ? updated : d)))
                    }
                    onDeleted={(id) =>
                      setUserDatasets((prev) => prev.filter((d) => d.id !== id))
                    }
                    onNotice={pushNotice}
                  />
                ))}
              </div>
            )}
          </div>
        )}

        {/* ==================== TAB 3: TRANSITIONS & EXPORT ==================== */}
        {subTab === 'transitions' && (
          <div className="flex flex-col gap-3.5">
            {/* Integrity Details Card */}
            <div className="studio-section flex flex-col gap-2 rounded-2xl p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <HugeiconsIcon
                    icon={CheckmarkCircle02Icon}
                    className={`size-4 ${integrityValid === false ? 'text-rose-400' : 'text-emerald-400'}`}
                  />
                  <span className="text-[12.5px] font-semibold tracking-tight text-ink">
                    Dataset Integrity
                  </span>
                  {datasetIntegrity && (
                    <span className="font-mono text-[10.5px] tabular-nums text-muted">
                      {datasetIntegrity.total_transitions} rows · {datasetIntegrity.episodes} eps · envs [{datasetIntegrity.env_ids.join(', ')}]
                    </span>
                  )}
                </div>
                <GlassButton
                  size="sm"
                  material="tinted"
                  disabled={checkingIntegrity}
                  onClick={handleCheckIntegrity}
                  className="bg-ink text-black"
                >
                  {checkingIntegrity ? 'Checking…' : 'Run Integrity Check'}
                </GlassButton>
              </div>
              {datasetIntegrity && (datasetIntegrity.errors.length > 0 || datasetIntegrity.warnings.length > 0) && (
                <div className="rounded-xl border border-white/10 bg-raised/70 p-2.5 font-mono text-[10.5px]">
                  {datasetIntegrity.errors.slice(0, 5).map((e, i) => (
                    <div key={`e${i}`} className="text-rose-400">• {e}</div>
                  ))}
                  {datasetIntegrity.warnings.slice(0, 5).map((w, i) => (
                    <div key={`w${i}`} className="text-amber-400">• {w}</div>
                  ))}
                </div>
              )}
            </div>

            {/* 5-Format Export Builder */}
            <div className="studio-section flex flex-col gap-3 rounded-2xl p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[12.5px] font-semibold tracking-tight text-ink">
                  Export Dataset (5 Formats)
                </span>
                <label className="flex cursor-pointer items-center gap-2 text-[11px] font-medium text-amber-400">
                  <input
                    type="checkbox"
                    checked={includeHumanOnly}
                    onChange={(e) => setIncludeHumanOnly(e.target.checked)}
                    className="accent-amber-500"
                  />
                  Human Override Only
                </label>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {SCHEMA_FIELDS.map((field) => {
                  const on = selectedFields.includes(field)
                  return (
                    <button
                      key={field}
                      type="button"
                      onClick={() => toggleField(field)}
                      className={`cursor-pointer rounded-full border px-2.5 py-0.5 font-mono text-[10px] transition-colors ${
                        on
                          ? 'border-accent/60 bg-accent/15 text-ink'
                          : 'border-white/10 bg-white/[0.02] text-faint hover:text-ink'
                      }`}
                    >
                      {field}
                    </button>
                  )
                })}
              </div>
              <input
                type="text"
                value={customMapping}
                onChange={(e) => setCustomMapping(e.target.value)}
                placeholder='Optional field rename JSON, e.g. {"obs": "observation.state", "action": "action"}'
                className="studio-input h-9 w-full font-mono text-[11px]"
              />
              <div className="flex flex-wrap gap-2">
                {EXPORT_FORMATS.map((fmt) => (
                  <GlassButton
                    key={fmt.id}
                    size="sm"
                    material="tinted"
                    disabled={exporting !== null}
                    onClick={() => void handleExport(fmt.id)}
                    className={fmt.primary ? 'bg-ink text-black' : 'bg-raised text-ink'}
                    icon={<HugeiconsIcon icon={Download01Icon} />}
                    iconPosition="start"
                  >
                    {exporting === fmt.id ? 'Exporting…' : fmt.label}
                  </GlassButton>
                ))}
              </div>
            </div>

            {/* Paginated Transitions Table (default tail=true newest-first) */}
            <div className="studio-section flex flex-col gap-2.5 rounded-2xl p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-[12.5px] font-semibold tracking-tight text-ink">
                  Transitions ({totalRows.toLocaleString()})
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <div className="grid grid-cols-2 rounded-lg border border-white/10 bg-white/[0.03] p-0.5 text-[10.5px]">
                    <button
                      type="button"
                      onClick={() => {
                        setNewestFirst(true)
                        setPage(0)
                      }}
                      className={`cursor-pointer rounded-md px-2.5 py-1 font-medium ${
                        newestFirst ? 'bg-raised text-ink' : 'text-muted hover:text-ink'
                      }`}
                    >
                      Newest First
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setNewestFirst(false)
                        setPage(0)
                      }}
                      className={`cursor-pointer rounded-md px-2.5 py-1 font-medium ${
                        !newestFirst ? 'bg-raised text-ink' : 'text-muted hover:text-ink'
                      }`}
                    >
                      Oldest First
                    </button>
                  </div>
                  <select
                    value={sourceFilter}
                    onChange={(e) => {
                      setSourceFilter(e.target.value as 'all' | 'ai_policy' | 'human_override')
                      setPage(0)
                    }}
                    className="studio-input h-8 text-[11px]"
                  >
                    <option value="all">All Sources</option>
                    <option value="ai_policy">AI Policy</option>
                    <option value="human_override">Human Override</option>
                  </select>
                  <input
                    type="number"
                    value={episodeFilter}
                    onChange={(e) => {
                      setEpisodeFilter(e.target.value)
                      setPage(0)
                    }}
                    placeholder="Ep #"
                    className="studio-input h-8 w-20 text-[11px]"
                  />
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left font-mono text-[11px] tabular-nums">
                  <thead>
                    <tr className="border-b border-white/10 text-faint">
                      <th className="py-1.5 pr-3">Env</th>
                      <th className="py-1.5 pr-3">Step</th>
                      <th className="py-1.5 pr-3">Ep</th>
                      <th className="py-1.5 pr-3">Time</th>
                      <th className="py-1.5 pr-3">Source</th>
                      <th className="py-1.5 pr-3">Reward</th>
                      <th className="py-1.5 pr-3">Position</th>
                      <th className="py-1.5 pr-3">Action</th>
                      <th className="py-1.5">Flag</th>
                    </tr>
                  </thead>
                  <tbody>
                    {transitions.map((row, idx) => (
                      <tr key={`${row.step ?? idx}_${row.index ?? idx}`} className="border-b border-white/6 text-ink">
                        <td className="py-1.5 pr-3 text-cyan-400">E{row.env_id ?? 0}</td>
                        <td className="py-1.5 pr-3">{row.step ?? row.index ?? idx}</td>
                        <td className="py-1.5 pr-3">{row.episode ?? 0}</td>
                        <td className="py-1.5 pr-3 text-muted">
                          {typeof row.sim_time_s === 'number' ? `${row.sim_time_s.toFixed(2)}s` : '—'}
                        </td>
                        <td className="py-1.5 pr-3">
                          <span
                            className={`rounded px-1.5 py-0.5 text-[9.5px] font-semibold uppercase ${
                              row.control_source === 'human_override'
                                ? 'bg-amber-500/18 text-amber-400'
                                : 'bg-accent/18 text-accent'
                            }`}
                          >
                            {row.control_source === 'human_override' ? 'HUMAN' : 'AI'}
                          </span>
                        </td>
                        <td className="py-1.5 pr-3">{formatNum(Number(row.reward ?? 0), 3)}</td>
                        <td className="py-1.5 pr-3 text-muted">
                          {Array.isArray(row.position)
                            ? row.position.map((v) => Number(v).toFixed(1)).join(', ')
                            : '—'}
                        </td>
                        <td className="py-1.5 pr-3 text-muted">
                          {Array.isArray(row.action)
                            ? row.action
                                .slice(0, 4)
                                .map((v) => Number(v).toFixed(2))
                                .join(', ')
                            : '—'}
                        </td>
                        <td className="py-1.5">
                          {row.crashed ? (
                            <span className="text-rose-400">CRASH</span>
                          ) : row.in_water ? (
                            <span className="text-cyan-400">WATER</span>
                          ) : (
                            <span className="text-emerald-400">OK</span>
                          )}
                        </td>
                      </tr>
                    ))}
                    {transitions.length === 0 && (
                      <tr>
                        <td colSpan={9} className="py-6 text-center font-sans text-[12px] text-faint">
                          No transitions recorded yet. Start Online RL or fly manually to collect data.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>

              <div className="flex items-center justify-between pt-1 text-[11px] text-muted">
                <span className="font-mono tabular-nums">
                  Page {page + 1} / {totalPages}
                </span>
                <div className="flex gap-2">
                  <GlassButton
                    size="sm"
                    material="tinted"
                    disabled={page <= 0}
                    onClick={() => setPage((p) => Math.max(0, p - 1))}
                    className="bg-raised text-ink"
                  >
                    Prev
                  </GlassButton>
                  <GlassButton
                    size="sm"
                    material="tinted"
                    disabled={page + 1 >= totalPages}
                    onClick={() => setPage((p) => p + 1)}
                    className="bg-raised text-ink"
                  >
                    Next
                  </GlassButton>
                </div>
              </div>
            </div>

            {/* Episode Summary Table */}
            {episodes.length > 0 && (
              <div className="studio-section rounded-2xl p-3.5">
                <div className="mb-2 text-[12.5px] font-semibold tracking-tight text-ink">
                  Episode Summary ({episodes.length})
                </div>
                <div className="max-h-56 overflow-auto">
                  <table className="w-full text-left font-mono text-[11px] tabular-nums">
                    <thead>
                      <tr className="border-b border-white/10 text-faint">
                        <th className="py-1 pr-3">Env</th>
                        <th className="py-1 pr-3">Ep</th>
                        <th className="py-1 pr-3">Complete</th>
                        <th className="py-1 pr-3">Steps</th>
                        <th className="py-1 pr-3">Return</th>
                        <th className="py-1 pr-3">Track Err</th>
                        <th className="py-1 pr-3">Effort</th>
                        <th className="py-1 pr-3">Viol</th>
                        <th className="py-1 pr-3">Human</th>
                        <th className="py-1">Outcome</th>
                      </tr>
                    </thead>
                    <tbody>
                      {episodes.map((ep, idx) => (
                        <tr key={`${ep.env_id ?? 0}_${ep.episode}_${idx}`} className="border-b border-white/6 text-ink">
                          <td className="py-1 pr-3 text-cyan-400">E{ep.env_id ?? 0}</td>
                          <td className="py-1 pr-3">#{ep.episode}</td>
                          <td className="py-1 pr-3">{formatNum(Number(ep.completion_pct ?? 0), 1)}%</td>
                          <td className="py-1 pr-3">{ep.steps}</td>
                          <td className="py-1 pr-3 text-emerald-400">
                            {formatNum(Number(ep.total_reward ?? 0), 2)}
                          </td>
                          <td className="py-1 pr-3">{formatNum(Number(ep.mean_tracking_error_m ?? 0), 2)}</td>
                          <td className="py-1 pr-3">{formatNum(Number(ep.mean_control_effort ?? 0), 3)}</td>
                          <td className="py-1 pr-3 text-amber-400">{ep.violation_count ?? 0}</td>
                          <td className="py-1 pr-3 text-amber-400">{ep.human_steps ?? 0}</td>
                          <td className="py-1">
                            {ep.success || ep.task_completed ? (
                              <span className="text-emerald-400">Success</span>
                            ) : ep.crashed ? (
                              <span className="text-rose-400">{ep.crash_reason || 'Crashed'}</span>
                            ) : (
                              <span className="text-muted">Active / Done</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
