import { useCallback, useEffect, useState } from 'react'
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
  Delete02Icon,
  Download01Icon,
  RefreshIcon,
} from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { api } from '@/lib/api'
import { formatNum, triggerFileDownload } from '@/lib/utils'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type { DatasetFormat, EpisodeRow, TransitionRow } from '@/types/dronelab'

const EXPORT_FORMATS: { id: DatasetFormat; label: string; bg: string }[] = [
  { id: 'jsonl', label: 'JSONL', bg: 'bg-raised text-white' },
  { id: 'csv', label: 'CSV', bg: 'bg-raised text-white' },
  { id: 'parquet', label: 'Parquet', bg: 'bg-raised text-white' },
  { id: 'npz', label: 'NPZ', bg: 'bg-raised text-white' },
  { id: 'lerobot_zip', label: 'LeRobot ZIP', bg: 'bg-white/14 text-ink' },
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

export function DatasetExplorer() {
  const metricsHistory = useDroneLabStore((s) => s.metricsHistory)
  const datasetSummary = useDroneLabStore((s) => s.datasetSummary)
  const refreshDatasetSummary = useDroneLabStore((s) => s.refreshDatasetSummary)
  const datasetIntegrity = useDroneLabStore((s) => s.datasetIntegrity)
  const checkDatasetIntegrity = useDroneLabStore((s) => s.checkDatasetIntegrity)
  const simFrame = useDroneLabStore((s) => s.simFrame)

  const [episodes, setEpisodes] = useState<EpisodeRow[]>([])
  const [transitions, setTransitions] = useState<TransitionRow[]>([])
  const [chartRows, setChartRows] = useState<TransitionRow[]>([])
  const [totalRows, setTotalRows] = useState(0)
  const [sourceFilter, setSourceFilter] = useState<'all' | 'ai_policy' | 'human_override'>('all')
  const [episodeFilter, setEpisodeFilter] = useState<string>('')
  const [page, setPage] = useState(0)
  const pageSize = 25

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
  const [notice, setNotice] = useState<{ kind: 'success' | 'error'; text: string } | null>(null)

  const loadData = useCallback(async () => {
    setRefreshing(true)
    try {
      await refreshDatasetSummary()
      const epNum = episodeFilter.trim() !== '' ? Number(episodeFilter) : null
      const emptyTrans: { rows?: TransitionRow[]; transitions?: TransitionRow[]; total?: number } = {
        rows: [],
        transitions: [],
        total: 0,
      }
      const [eps, trans, sample] = await Promise.all([
        api.getDatasetEpisodes().catch(() => [] as EpisodeRow[]),
        api
          .getDatasetTransitions({
            limit: pageSize,
            offset: page * pageSize,
            source: sourceFilter,
            episode: epNum !== null && Number.isFinite(epNum) ? epNum : null,
          })
          .catch(() => emptyTrans),
        api
          .getDatasetTransitions({ limit: 240, offset: 0, source: 'all' })
          .catch(() => emptyTrans),
      ])
      setEpisodes(eps)
      const list = trans.rows ?? trans.transitions ?? []
      setTransitions(list)
      setChartRows(sample.rows ?? sample.transitions ?? [])
      setTotalRows(trans.total ?? list.length)
    } finally {
      setRefreshing(false)
    }
  }, [refreshDatasetSummary, sourceFilter, episodeFilter, page])

  useEffect(() => {
    loadData()
    const timer = window.setInterval(() => {
      if (simFrame?.mode === 'training') loadData()
    }, 3000)
    return () => window.clearInterval(timer)
  }, [loadData, simFrame?.mode])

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
      setNotice({
        kind: 'success',
        text: `Exported ${fmt.toUpperCase()} · ${res.rows ?? 0} rows${res.filename ? ` · ${res.filename}` : ''}`,
      })
      if (res.filename) {
        triggerFileDownload(api.downloadDatasetUrl(res.filename), res.filename)
      }
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Export failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setExporting(null)
    }
  }

  const handleExportEdge = async () => {
    setExporting('edge')
    setNotice(null)
    try {
      const res = await api.exportEdgeModel('fp32')
      setNotice({
        kind: 'success',
        text: `Edge ONNX / TorchScript exported · ${res.filename || res.format}`,
      })
      if (res.filename) {
        triggerFileDownload(api.downloadModelUrl(res.filename), res.filename)
      }
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Edge export failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setExporting(null)
    }
  }

  const handleClear = async () => {
    setNotice(null)
    try {
      await api.clearDataset()
      setNotice({ kind: 'success', text: 'Dataset cleared' })
      setPage(0)
      await loadData()
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Clear failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    }
  }

  const handleCheckIntegrity = async () => {
    setCheckingIntegrity(true)
    setNotice(null)
    try {
      const report = await checkDatasetIntegrity()
      if (report.valid) {
        setNotice({
          kind: 'success',
          text: `Dataset integrity verified · ${report.total_transitions} transitions · ${report.episodes} eps · ${report.env_ids.length} env(s)`,
        })
      } else {
        setNotice({
          kind: 'error',
          text: `Dataset integrity errors: ${report.errors[0] || `${report.errors.length} error(s)`}`,
        })
      }
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Integrity check failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setCheckingIntegrity(false)
    }
  }

  const toggleField = (field: string) => {
    setSelectedFields((prev) =>
      prev.includes(field) ? prev.filter((f) => f !== field) : [...prev, field],
    )
  }

  const totalTrans = datasetSummary?.total_transitions ?? simFrame?.total_transitions ?? 0
  const humanTrans = datasetSummary?.human_transitions ?? simFrame?.human_transitions ?? 0
  const aiTrans = datasetSummary?.ai_transitions ?? Math.max(0, totalTrans - humanTrans)
  const totalPages = Math.max(1, Math.ceil(totalRows / pageSize))

  // Build rich chart series from real recorded transitions/episodes (falling back to live training metricsHistory)
  const hasNonZeroLiveMetrics = metricsHistory.some(
    (m) => m.reward !== 0 || m.episodeReward !== 0 || m.policyLoss !== 0 || m.valueLoss !== 0 || m.bcLoss !== 0,
  )
  const rewardSeries =
    chartRows.length > 0
      ? (() => {
          let running = 0
          let lastEp: number | undefined
          return chartRows.map((row, idx) => {
            const ep = Number(row.episode ?? 0)
            if (lastEp !== ep) {
              running = 0
              lastEp = ep
            }
            const r = Number(row.reward ?? 0)
            running += r
            return {
              step: Number(row.step ?? row.index ?? idx),
              reward: Number(r.toFixed(3)),
              episodeReward: Number(running.toFixed(2)),
            }
          })
        })()
      : hasNonZeroLiveMetrics
        ? metricsHistory
        : []

  const hasLossData = metricsHistory.some(
    (m) => m.policyLoss !== 0 || m.valueLoss !== 0 || m.bcLoss !== 0,
  )
  const secondaryChartData = hasLossData
    ? metricsHistory
    : episodes.map((ep) => ({
        episode: `#${ep.episode}`,
        totalReturn: Number(Number(ep.total_reward ?? 0).toFixed(2)),
        steps: Number(ep.steps ?? 0),
        humanSteps: Number(ep.human_steps ?? 0),
      }))

  return (
    <div className="flex h-full min-h-0 flex-col gap-3 overflow-y-auto bg-canvas p-4">
      {/* Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-[16px] font-semibold text-white">Live Dataset &amp; RL Analytics</h2>
          <p className="text-[12px] text-neutral-400">
            Queryable in real time while training runs or paused · Stop &amp; export anytime
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {datasetIntegrity ? (
            <span
              className={`rounded-full border px-2.5 py-1 font-mono text-[10px] font-semibold uppercase ${
                datasetIntegrity.valid
                  ? 'border-emerald-400/50 bg-emerald-500/15 text-emerald-300'
                  : 'border-rose-400/50 bg-rose-500/15 text-rose-300'
              }`}
              title={
                datasetIntegrity.errors?.length
                  ? datasetIntegrity.errors.join('; ')
                  : `${datasetIntegrity.total_transitions} transitions across ${datasetIntegrity.env_ids.length} env(s)`
              }
            >
              {datasetIntegrity.valid ? 'INTEGRITY: VALID' : `INTEGRITY: ${datasetIntegrity.errors.length} ERR`}
            </span>
          ) : typeof datasetSummary?.integrity_ok === 'boolean' ? (
            <span
              className={`rounded-full border px-2.5 py-1 font-mono text-[10px] font-semibold uppercase ${
                datasetSummary.integrity_ok
                  ? 'border-emerald-400/40 bg-emerald-500/10 text-emerald-300'
                  : 'border-rose-400/40 bg-rose-500/10 text-rose-300'
              }`}
            >
              {datasetSummary.integrity_ok ? 'INTEGRITY OK' : 'INTEGRITY ERR'}
            </span>
          ) : null}
          <GlassButton
            size="sm"
            material="tinted"
            disabled={checkingIntegrity}
            onClick={handleCheckIntegrity}
            className="bg-ink text-black"
          >
            {checkingIntegrity ? 'Checking…' : 'Run Integrity Check'}
          </GlassButton>
          <GlassButton
            size="sm"
            material="tinted"
            aria-label="Refresh dataset"
            disabled={refreshing}
            onClick={loadData}
            className="bg-raised text-white"
            icon={<HugeiconsIcon icon={RefreshIcon} />}
            iconPosition="start"
          >
            Refresh
          </GlassButton>
          <GlassButton
            size="sm"
            material="tinted"
            disabled={exporting === 'edge'}
            onClick={handleExportEdge}
            className="bg-go text-go-ink"
            icon={<HugeiconsIcon icon={Download01Icon} />}
            iconPosition="start"
          >
            Export ONNX
          </GlassButton>
          <GlassButton
            size="sm"
            material="tinted"
            onClick={handleClear}
            className="bg-[#be123c] text-[#fff]"
            icon={<HugeiconsIcon icon={Delete02Icon} />}
            iconPosition="start"
          >
            Clear
          </GlassButton>
        </div>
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

      {/* Integrity Report Details (if errors/warnings or just checked) */}
      {datasetIntegrity && (datasetIntegrity.errors.length > 0 || datasetIntegrity.warnings.length > 0) && (
        <div
          className={`rounded-xl border p-3 font-mono text-[11px] ${
            datasetIntegrity.valid
              ? 'border-amber-400/35 bg-amber-950/25 text-amber-200'
              : 'border-rose-400/40 bg-rose-950/30 text-rose-200'
          }`}
        >
          <div className="font-semibold">
            Integrity Report · {datasetIntegrity.total_transitions} rows · {datasetIntegrity.episodes} episodes · envs [{datasetIntegrity.env_ids.join(', ')}]
          </div>
          {datasetIntegrity.errors.slice(0, 5).map((e, i) => (
            <div key={i} className="mt-1 text-[10px] text-rose-300">
              • {e}
            </div>
          ))}
          {datasetIntegrity.warnings.slice(0, 5).map((w, i) => (
            <div key={i} className="mt-1 text-[10px] text-amber-300">
              • {w}
            </div>
          ))}
        </div>
      )}

      {/* KPI Cards */}
      <div className="grid grid-cols-3 gap-2">
        <div className="studio-section min-w-0 rounded-xl p-3">
          <div className="text-[10px] text-neutral-500 uppercase">Total Rows</div>
          <div className="mt-0.5 text-[18px] font-semibold tabular-nums text-white">{totalTrans}</div>
        </div>
        <div className="studio-section min-w-0 rounded-xl p-3">
          <div className="text-[10px] text-neutral-500 uppercase">AI Policy</div>
          <div className="mt-0.5 text-[18px] font-semibold tabular-nums text-[#D97757]">{aiTrans}</div>
        </div>
        <div className="studio-section min-w-0 rounded-xl p-3">
          <div className="text-[10px] text-neutral-500 uppercase">Human BC</div>
          <div className="mt-0.5 text-[18px] font-semibold tabular-nums text-amber-400">{humanTrans}</div>
        </div>
        <div className="studio-section min-w-0 rounded-xl p-3">
          <div className="text-[10px] text-neutral-500 uppercase">Episodes</div>
          <div className="mt-0.5 text-[18px] font-semibold tabular-nums text-white">
            {datasetSummary?.episodes ?? episodes.length}
          </div>
        </div>
        <div className="studio-section min-w-0 rounded-xl p-3">
          <div className="text-[10px] text-neutral-500 uppercase">Avg Return</div>
          <div className="mt-0.5 text-[18px] font-semibold tabular-nums whitespace-nowrap text-emerald-400">
            {formatNum(datasetSummary?.avg_episode_reward ?? datasetSummary?.avg_reward ?? 0, 2)}
          </div>
        </div>
        <div className="studio-section min-w-0 rounded-xl p-3">
          <div className="text-[10px] text-neutral-500 uppercase">Crashes</div>
          <div className="mt-0.5 text-[18px] font-semibold tabular-nums text-rose-400">
            {datasetSummary?.crash_count ?? 0}
          </div>
        </div>
      </div>

      {/* Live Recharts Curves */}
      <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
        <div className="studio-section rounded-2xl p-3">
          <div className="mb-2 flex items-center justify-between text-[12px] font-semibold text-neutral-200">
            <span>Step Reward &amp; Episode Return</span>
            <span className="text-[10px] font-normal text-neutral-500">
              {rewardSeries.length} pts
            </span>
          </div>
          <div className="h-44 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rewardSeries}>
                <CartesianGrid stroke="var(--border-subtle)" strokeDasharray="3 3" />
                <XAxis dataKey="step" stroke="var(--color-faint)" fontSize={10} />
                <YAxis stroke="var(--color-faint)" fontSize={10} />
                <Tooltip
                  contentStyle={{
                    background: 'var(--color-raised)',
                    border: '1px solid var(--border-subtle)',
                    borderRadius: 10,
                    fontSize: 11,
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="reward"
                  name="Step Reward"
                  stroke="#3291ff"
                  dot={false}
                  strokeWidth={2}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="episodeReward"
                  name="Ep Return"
                  stroke="#10b981"
                  dot={false}
                  strokeWidth={2}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="studio-section rounded-2xl p-3">
          <div className="mb-2 flex items-center justify-between text-[12px] font-semibold text-neutral-200">
            <span>{hasLossData ? 'Policy, Value & Human BC Loss' : 'Episode Return & Steps'}</span>
            <span className="text-[10px] font-normal text-neutral-500">
              {secondaryChartData.length} {hasLossData ? 'pts' : 'eps'}
            </span>
          </div>
          <div className="h-44 w-full">
            {secondaryChartData.length === 0 ? (
              <div className="flex h-full items-center justify-center rounded-xl border border-dashed border-white/10 text-center text-[12px] text-neutral-500">
                Start Online RL to stream live PPO/BC loss
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={secondaryChartData}>
                  <CartesianGrid stroke="var(--border-subtle)" strokeDasharray="3 3" />
                  <XAxis dataKey={hasLossData ? 'step' : 'episode'} stroke="var(--color-faint)" fontSize={10} />
                  <YAxis stroke="var(--color-faint)" fontSize={10} />
                  <Tooltip
                    contentStyle={{
                      background: 'var(--color-raised)',
                      border: '1px solid var(--border-subtle)',
                      borderRadius: 10,
                      fontSize: 11,
                    }}
                  />
                  {hasLossData ? (
                    <>
                      <Line
                        type="monotone"
                        dataKey="policyLoss"
                        name="Policy Loss"
                        stroke="#3291ff"
                        dot={false}
                        strokeWidth={1.8}
                        isAnimationActive={false}
                      />
                      <Line
                        type="monotone"
                        dataKey="valueLoss"
                        name="Value Loss"
                        stroke="#a855f7"
                        dot={false}
                        strokeWidth={1.8}
                        isAnimationActive={false}
                      />
                      <Line
                        type="monotone"
                        dataKey="bcLoss"
                        name="BC Loss"
                        stroke="#f59e0b"
                        dot={false}
                        strokeWidth={1.8}
                        isAnimationActive={false}
                      />
                    </>
                  ) : (
                    <>
                      <Line
                        type="monotone"
                        dataKey="totalReturn"
                        name="Episode Return"
                        stroke="#10b981"
                        dot={true}
                        strokeWidth={2}
                        isAnimationActive={false}
                      />
                      <Line
                        type="monotone"
                        dataKey="steps"
                        name="Steps"
                        stroke="#3291ff"
                        dot={false}
                        strokeWidth={1.8}
                        isAnimationActive={false}
                      />
                      <Line
                        type="monotone"
                        dataKey="humanSteps"
                        name="Human Steps"
                        stroke="#f59e0b"
                        dot={false}
                        strokeWidth={1.8}
                        isAnimationActive={false}
                      />
                    </>
                  )}
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
      </div>

      {/* Export Builder & Custom Schema Mapping */}
      <div className="studio-section flex flex-col gap-3 rounded-2xl p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-[12px] font-semibold text-white">
            Export Dataset Schema (5 Formats)
          </div>
          <label className="flex cursor-pointer items-center gap-2 text-[11px] text-amber-300">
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
                className={`cursor-pointer rounded-full border px-2.5 py-1 font-mono text-[10px] transition-colors ${
                  on
                    ? 'border-[#D97757]/60 bg-[#D97757]/18 text-white'
                    : 'border-white/10 bg-white/[0.02] text-neutral-500 hover:text-neutral-200'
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
          placeholder='Optional custom rename JSON, e.g. {"obs": "observation.state", "action": "action"}'
          className="studio-input h-9 w-full font-mono text-[11px]"
        />

        <div className="flex flex-wrap gap-2">
          {EXPORT_FORMATS.map((fmt) => (
            <GlassButton
              key={fmt.id}
              size="sm"
              material="tinted"
              disabled={exporting !== null}
              onClick={() => handleExport(fmt.id)}
              className={fmt.bg}
              icon={<HugeiconsIcon icon={Download01Icon} />}
              iconPosition="start"
            >
              {exporting === fmt.id ? 'Exporting' : fmt.label}
            </GlassButton>
          ))}
        </div>
      </div>

      {/* Live Paginated Transitions Table */}
      <div className="studio-section flex flex-col gap-2 rounded-2xl p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-[12px] font-semibold text-white">
            Transitions ({totalRows})
          </div>
          <div className="flex items-center gap-2">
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
          <table className="w-full text-left font-mono text-[11px]">
            <thead>
              <tr className="border-b border-white/10 text-neutral-400">
                <th className="py-1.5 pr-3">Env</th>
                <th className="py-1.5 pr-3">Step</th>
                <th className="py-1.5 pr-3">Ep</th>
                <th className="py-1.5 pr-3">SimTime</th>
                <th className="py-1.5 pr-3">Source</th>
                <th className="py-1.5 pr-3">Reward</th>
                <th className="py-1.5 pr-3">Position</th>
                <th className="py-1.5 pr-3">Action</th>
                <th className="py-1.5">Flag</th>
              </tr>
            </thead>
            <tbody>
              {transitions.map((row, idx) => (
                <tr key={idx} className="border-b border-white/5 text-neutral-200">
                  <td className="py-1.5 pr-3 text-cyan-300">E{row.env_id ?? 0}</td>
                  <td className="py-1.5 pr-3">{row.step ?? row.index ?? idx}</td>
                  <td className="py-1.5 pr-3">{row.episode ?? 0}</td>
                  <td className="py-1.5 pr-3 text-neutral-400">
                    {typeof row.sim_time_s === 'number' ? `${row.sim_time_s.toFixed(2)}s` : '—'}
                  </td>
                  <td className="py-1.5 pr-3">
                    <span
                      className={`rounded px-1.5 py-0.5 text-[9px] font-semibold uppercase ${
                        row.control_source === 'human_override'
                          ? 'bg-amber-500/20 text-amber-300'
                          : 'bg-[#D97757]/18 text-cyan-300'
                      }`}
                    >
                      {row.control_source === 'human_override' ? 'HUMAN' : 'AI'}
                    </span>
                  </td>
                  <td className="py-1.5 pr-3">{formatNum(Number(row.reward ?? 0), 3)}</td>
                  <td className="py-1.5 pr-3 text-neutral-400">
                    {Array.isArray(row.position)
                      ? row.position.map((v) => Number(v).toFixed(1)).join(', ')
                      : '—'}
                  </td>
                  <td className="py-1.5 pr-3 text-neutral-400">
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
                  <td colSpan={9} className="py-6 text-center font-sans text-[12px] text-neutral-500">
                    No transitions recorded yet. Click Start Online RL or fly manually to collect data.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        <div className="flex items-center justify-between pt-1 text-[11px] text-neutral-400">
          <span>
            Page {page + 1} / {totalPages}
          </span>
          <div className="flex gap-2">
            <GlassButton
              size="sm"
              material="tinted"
              disabled={page <= 0}
              onClick={() => setPage((p) => Math.max(0, p - 1))}
              className="bg-raised text-white"
            >
              Prev
            </GlassButton>
            <GlassButton
              size="sm"
              material="tinted"
              disabled={page + 1 >= totalPages}
              onClick={() => setPage((p) => p + 1)}
              className="bg-raised text-white"
            >
              Next
            </GlassButton>
          </div>
        </div>
      </div>

      {/* Episode Summary Table */}
      {episodes.length > 0 && (
        <div className="studio-section rounded-2xl p-3.5">
          <div className="mb-2 text-[12px] font-semibold text-white">
            Episode Summary ({episodes.length})
          </div>
          <div className="max-h-48 overflow-y-auto">
            <table className="w-full text-left font-mono text-[11px]">
              <thead>
                <tr className="border-b border-white/10 text-neutral-400">
                  <th className="py-1 pr-3">Env</th>
                  <th className="py-1 pr-3">Ep</th>
                  <th className="py-1 pr-3">Steps</th>
                  <th className="py-1 pr-3">Return</th>
                  <th className="py-1 pr-3">Human Steps</th>
                  <th className="py-1">Outcome</th>
                </tr>
              </thead>
              <tbody>
                {episodes.map((ep, idx) => (
                  <tr key={`${ep.env_id ?? 0}_${ep.episode}_${idx}`} className="border-b border-white/5 text-neutral-200">
                    <td className="py-1 pr-3 text-cyan-300">E{ep.env_id ?? 0}</td>
                    <td className="py-1 pr-3">#{ep.episode}</td>
                    <td className="py-1 pr-3">{ep.steps}</td>
                    <td className="py-1 pr-3 text-emerald-400">
                      {formatNum(Number(ep.total_reward ?? 0), 2)}
                    </td>
                    <td className="py-1 pr-3 text-amber-300">{ep.human_steps ?? 0}</td>
                    <td className="py-1">
                      {ep.crashed ? (
                        <span className="text-rose-400">{ep.crash_reason || 'Crashed'}</span>
                      ) : (
                        <span className="text-emerald-400">Active / Done</span>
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
  )
}
