import { useEffect, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  Delete02Icon,
  Download01Icon,
  Folder01Icon,
  Link01Icon,
  RefreshIcon,
  Search01Icon,
} from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { GlassSelect } from '@/components/liquid-glass/glass-select'
import { CollapsibleSection } from './PanelPrimitives'
import { api } from '@/lib/api'
import { formatNum, triggerFileDownload } from '@/lib/utils'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type {
  DatasetFormat,
  HFDownloadJob,
  HFModelItem,
  HistoryEntry,
  LocalModelItem,
  PrecisionType,
  SysIDFitResponse,
  UserDatasetMeta,
} from '@/types/dronelab'

const FORMAT_OPTIONS = [
  { value: 'jsonl', label: 'JSONL (Streaming)' },
  { value: 'parquet', label: 'Parquet (PyArrow)' },
  { value: 'csv', label: 'CSV (Spreadsheet)' },
  { value: 'npz', label: 'NPZ (NumPy Arrays)' },
  { value: 'lerobot_zip', label: 'LeRobot ZIP Bundle' },
]

const PRECISION_OPTIONS = [
  { value: 'fp32', label: 'FP32' },
  { value: 'fp16', label: 'FP16' },
  { value: 'int8', label: 'INT8' },
]

function formatRelativeTime(tsSeconds: number): string {
  if (!Number.isFinite(tsSeconds) || tsSeconds <= 0) return '—'
  const delta = Math.max(0, Date.now() / 1000 - tsSeconds)
  if (delta < 60) return `${Math.floor(delta)}s ago`
  if (delta < 3600) return `${Math.floor(delta / 60)}m ago`
  if (delta < 86400) return `${Math.floor(delta / 3600)}h ago`
  return new Date(tsSeconds * 1000).toLocaleDateString()
}

export interface RunsAndHubTabProps {
  onNotice: (notice: { kind: 'success' | 'error'; text: string }) => void
}

export function RunsAndHubTab({ onNotice }: RunsAndHubTabProps) {
  const setRobot = useDroneLabStore((s) => s.setRobot)
  const setEnv = useDroneLabStore((s) => s.setEnv)
  const setEvalPolicy = useDroneLabStore((s) => s.setEvalPolicy)
  const setActiveStage = useDroneLabStore((s) => s.setActiveStage)
  const setHistoryCount = useDroneLabStore((s) => s.setHistoryCount)
  const setUserDatasetsCount = useDroneLabStore((s) => s.setUserDatasetsCount)
  const restoreHistoryRun = useDroneLabStore((s) => s.restoreHistoryRun)
  const refreshControlStatus = useDroneLabStore((s) => s.refreshControlStatus)

  const [historyEntries, setHistoryEntries] = useState<HistoryEntry[]>([])
  const [historyMax, setHistoryMax] = useState(5)
  const [historyLoading, setHistoryLoading] = useState(false)
  const [busyId, setBusyId] = useState<string | null>(null)

  const [modelsDir, setModelsDir] = useState('~/DroneLab_Workspace/models')
  const [localModels, setLocalModels] = useState<LocalModelItem[]>([])
  const [connectedFolders, setConnectedFolders] = useState<string[]>([])
  const [customFolder, setCustomFolder] = useState('')

  const [hfQuery, setHfQuery] = useState('robotics policy')
  const [hfResults, setHfResults] = useState<HFModelItem[]>([])
  const [hfSearching, setHfSearching] = useState(false)
  const [dlJob, setDlJob] = useState<HFDownloadJob | null>(null)

  const [exportFmt, setExportFmt] = useState<DatasetFormat>('jsonl')
  const [edgePrecision, setEdgePrecision] = useState<PrecisionType>('fp16')
  const [checkpointAvailable, setCheckpointAvailable] = useState(false)
  const [exportingEdge, setExportingEdge] = useState(false)

  const [userDatasets, setUserDatasets] = useState<UserDatasetMeta[]>([])
  const [sysidDatasetId, setSysidDatasetId] = useState('')
  const [sysidBusy, setSysidBusy] = useState(false)
  const [sysidResult, setSysidResult] = useState<SysIDFitResponse | null>(null)
  const validation = sysidResult?.validation

  const loadAll = async () => {
    setHistoryLoading(true)
    try {
      const [hist, local, ckpt, uds] = await Promise.allSettled([
        api.listHistory(),
        api.getLocalModels(),
        api.getCheckpointStatus(),
        api.listUserDatasets(),
      ])
      if (hist.status === 'fulfilled') {
        setHistoryEntries(hist.value.entries ?? [])
        setHistoryMax(hist.value.max_entries ?? 5)
        setHistoryCount(hist.value.count ?? hist.value.entries.length)
      }
      if (local.status === 'fulfilled') {
        if (local.value.models_dir) setModelsDir(local.value.models_dir)
        if (local.value.connected_folders) setConnectedFolders(local.value.connected_folders)
        setLocalModels(local.value.models ?? local.value.items ?? [])
      }
      if (ckpt.status === 'fulfilled') setCheckpointAvailable(Boolean(ckpt.value.available))
      if (uds.status === 'fulfilled') {
        setUserDatasets(uds.value.datasets ?? [])
        setUserDatasetsCount(uds.value.count ?? uds.value.datasets.length)
      }
    } finally {
      setHistoryLoading(false)
    }
  }

  useEffect(() => {
    void loadAll()
  }, [])

  useEffect(() => {
    if (!dlJob || dlJob.status === 'completed' || dlJob.status === 'failed' || dlJob.status === 'done') {
      return
    }
    const timer = window.setInterval(async () => {
      try {
        const next = await api.getHFDownloadStatus(dlJob.job_id)
        setDlJob(next)
        if (next.status === 'completed' || next.status === 'done') {
          onNotice({ kind: 'success', text: `Downloaded ${next.repo_id}` })
          void loadAll()
        } else if (next.status === 'failed') {
          onNotice({ kind: 'error', text: next.error || 'Download failed' })
        }
      } catch {
        // ignore transient poll failure
      }
    }, 1200)
    return () => window.clearInterval(timer)
  }, [dlJob, onNotice])

  const handleLoadIn3D = async (path: string) => {
    try {
      const res = await api.loadPolicyForEval({ artifact_path: path, start_eval_preview: true })
      setEvalPolicy({
        active: res.eval_policy_active,
        artifact_path: res.artifact_path,
        policy_type: res.policy_type,
        obs_dim: res.obs_dim,
        action_dim: res.action_dim,
      })
      setActiveStage('train')
      onNotice({ kind: 'success', text: `Loaded policy in 3D preview · ${res.policy_type}` })
    } catch (err) {
      onNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) })
    }
  }

  const handleRunSysID = async (applyToRobot: boolean) => {
    setSysidBusy(true)
    try {
      const res = await api.fitSysID({
        dataset_id: sysidDatasetId || null,
        apply_to_robot: applyToRobot,
      })
      setSysidResult(res)
      if (res.applied_to_robot) {
        const patched = res.applied_robot ?? res.robot ?? res.patched_robot
        if (patched) setRobot(patched)
        if (res.applied_environment) setEnv(res.applied_environment)
        refreshControlStatus().catch(() => {})
        onNotice({ kind: 'success', text: 'Calibration applied to the simulator' })
      } else {
        onNotice({ kind: 'success', text: 'Calibration analysis complete' })
      }
    } catch (err) {
      onNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) })
    } finally {
      setSysidBusy(false)
    }
  }

  return (
    <div className="flex flex-col gap-3">
      {/* 5-Slot Archived Runs */}
      <CollapsibleSection
        title={`Run History (${historyEntries.length}/${historyMax})`}
        subtitle="Restore checkpoints & configs from recent runs"
        defaultOpen
      >
        <div className="flex justify-end">
          <GlassButton
            size="sm"
            material="tinted"
            disabled={historyLoading}
            onClick={() => void loadAll()}
            className="h-7 bg-raised text-ink"
            icon={<HugeiconsIcon icon={RefreshIcon} />}
            iconPosition="start"
          >
            Refresh
          </GlassButton>
        </div>

        {historyEntries.length === 0 ? (
          <div className="py-3 text-center text-[11px] text-faint">
            No archived runs yet. Runs archive automatically on New Sim.
          </div>
        ) : (
          <div className="flex flex-col gap-2">
            {historyEntries.map((entry) => {
              const busy = busyId === entry.run_id
              return (
                <div
                  key={entry.run_id}
                  className="flex flex-col gap-1.5 rounded-xl border border-white/[0.08] bg-white/[0.02] p-2.5"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="truncate text-[12px] font-semibold text-ink">{entry.label}</div>
                      <div className="truncate text-[10px] text-muted">
                        {entry.robot_name} · {entry.env_name}
                      </div>
                    </div>
                    <span className="shrink-0 font-mono text-[9.5px] text-faint">
                      {formatRelativeTime(entry.created_at)}
                    </span>
                  </div>
                  <div className="flex items-center justify-between font-mono text-[10px] text-muted">
                    <span>{entry.steps.toLocaleString()} steps · {entry.episodes} eps</span>
                    <span className="text-emerald-400">avg {formatNum(entry.avg_reward, 2)}</span>
                  </div>
                  <div className="flex gap-1.5 pt-0.5">
                    <GlassButton
                      size="sm"
                      material="tinted"
                      disabled={busy}
                      onClick={async () => {
                        setBusyId(entry.run_id)
                        try {
                          await restoreHistoryRun(entry.run_id)
                          await loadAll()
                          onNotice({ kind: 'success', text: `Restored · ${entry.label}` })
                        } catch (err) {
                          onNotice({
                            kind: 'error',
                            text: err instanceof Error ? err.message : String(err),
                          })
                        } finally {
                          setBusyId(null)
                        }
                      }}
                      className="flex-1 bg-ink text-black"
                    >
                      {busy ? 'Restoring…' : 'Restore'}
                    </GlassButton>
                    <GlassButton
                      size="sm"
                      material="tinted"
                      disabled={!entry.has_checkpoint}
                      onClick={() =>
                        triggerFileDownload(
                          api.historyCheckpointUrl(entry.run_id),
                          `${entry.run_id}_checkpoint.pt`,
                        )
                      }
                      className="bg-raised text-ink"
                      icon={<HugeiconsIcon icon={Download01Icon} />}
                      iconPosition="start"
                    >
                      Ckpt
                    </GlassButton>
                    <GlassButton
                      size="sm"
                      material="tinted"
                      aria-label={`Delete ${entry.label}`}
                      disabled={busy}
                      onClick={async () => {
                        setBusyId(entry.run_id)
                        try {
                          await api.deleteHistory(entry.run_id)
                          await loadAll()
                          onNotice({ kind: 'success', text: 'History entry deleted' })
                        } finally {
                          setBusyId(null)
                        }
                      }}
                      className="w-8 !px-0 bg-white/[0.06] text-rose-400"
                    >
                      <HugeiconsIcon icon={Delete02Icon} />
                    </GlassButton>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </CollapsibleSection>

      {/* Edge Policy & Dataset Export */}
      <CollapsibleSection
        title="Export Policy & Dataset"
        subtitle={checkpointAvailable ? 'Trained checkpoint ready for ONNX export' : 'Export simulation dataset'}
      >
        <div className="flex items-end gap-2">
          <GlassSelect
            label="Edge Export"
            className="flex-1"
            value={edgePrecision}
            onValueChange={(v) => v && setEdgePrecision(v as PrecisionType)}
            options={PRECISION_OPTIONS}
          />
          <GlassButton
            size="md"
            material="tinted"
            disabled={exportingEdge || !checkpointAvailable}
            onClick={async () => {
              setExportingEdge(true)
              try {
                const res = await api.exportEdgeModel(edgePrecision)
                if (res.filename) triggerFileDownload(api.downloadModelUrl(res.filename), res.filename)
                onNotice({ kind: 'success', text: `Exported ${res.filename || 'edge policy'}` })
              } catch (err) {
                onNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) })
              } finally {
                setExportingEdge(false)
              }
            }}
            className="h-9 bg-go text-go-ink"
            icon={<HugeiconsIcon icon={Download01Icon} />}
            iconPosition="start"
          >
            {checkpointAvailable ? 'ONNX' : 'No Ckpt'}
          </GlassButton>
        </div>

        <div className="flex items-end gap-2">
          <GlassSelect
            label="Dataset Format"
            className="flex-1"
            value={exportFmt}
            onValueChange={(v) => v && setExportFmt(v as DatasetFormat)}
            options={FORMAT_OPTIONS}
          />
          <GlassButton
            size="md"
            material="tinted"
            onClick={async () => {
              try {
                const res = await api.exportDataset({
                  format: exportFmt,
                  include_lidar: true,
                  include_human_only: false,
                  filename_prefix: 'dronelab_dataset',
                })
                if (res.filename) triggerFileDownload(api.downloadDatasetUrl(res.filename), res.filename)
                onNotice({ kind: 'success', text: `Exported ${res.rows ?? 0} rows (${exportFmt.toUpperCase()})` })
              } catch (err) {
                onNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) })
              }
            }}
            className="h-9 bg-raised text-ink"
          >
            Export
          </GlassButton>
        </div>
      </CollapsibleSection>

      {/* Local Models & Hugging Face Hub */}
      <CollapsibleSection
        title="Local Checkpoints & HF Hub"
        subtitle={`${localModels.length} local artifacts · download from Hugging Face`}
      >
        <div className="flex items-center gap-1.5 truncate rounded-lg bg-black/40 px-2.5 py-1.5 font-mono text-[10px] text-muted">
          <HugeiconsIcon icon={Folder01Icon} className="size-3.5 shrink-0 text-emerald-400" />
          <span className="truncate">{modelsDir}</span>
        </div>

        {connectedFolders.map((f) => (
          <div key={f} className="flex items-center gap-1.5 truncate font-mono text-[10px] text-cyan-300">
            <HugeiconsIcon icon={Link01Icon} className="size-3 shrink-0" />
            <span className="truncate">{f}</span>
          </div>
        ))}

        <div className="flex gap-1.5">
          <input
            type="text"
            value={customFolder}
            onChange={(e) => setCustomFolder(e.target.value)}
            placeholder="Connect local model folder…"
            className="studio-input h-8 flex-1 text-[11px]"
          />
          <GlassButton
            size="sm"
            material="tinted"
            onClick={async () => {
              if (!customFolder.trim()) return
              try {
                await api.connectModelFolder(customFolder.trim())
                setCustomFolder('')
                await loadAll()
                onNotice({ kind: 'success', text: 'Model folder connected' })
              } catch (err) {
                onNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) })
              }
            }}
            className="bg-raised text-ink"
          >
            Connect
          </GlassButton>
        </div>

        {localModels.length > 0 && (
          <div className="flex max-h-28 flex-col gap-1 overflow-y-auto border-t border-white/[0.08] pt-2">
            {localModels.map((m) => (
              <div key={m.path} className="flex items-center justify-between gap-2 text-[11px]">
                <span className="min-w-0 truncate text-ink" title={m.path}>
                  {m.name}
                </span>
                <button
                  type="button"
                  onClick={() => void handleLoadIn3D(m.path)}
                  className="shrink-0 cursor-pointer rounded bg-accent/15 px-1.5 py-0.5 text-[9.5px] font-semibold text-accent hover:bg-accent/25"
                >
                  Load 3D
                </button>
              </div>
            ))}
          </div>
        )}

        <div className="flex gap-1.5 border-t border-white/[0.08] pt-2.5">
          <div className="relative flex-1">
            <HugeiconsIcon
              icon={Search01Icon}
              className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-faint"
            />
            <input
              type="text"
              value={hfQuery}
              onChange={(e) => setHfQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  setHfSearching(true)
                  api
                    .searchHFModels(hfQuery)
                    .then(setHfResults)
                    .finally(() => setHfSearching(false))
                }
              }}
              placeholder="Search Hugging Face Hub…"
              className="studio-input h-8 w-full pl-8 text-[11px]"
            />
          </div>
          <GlassButton
            size="sm"
            material="tinted"
            disabled={hfSearching}
            onClick={async () => {
              setHfSearching(true)
              try {
                setHfResults(await api.searchHFModels(hfQuery))
              } catch (err) {
                onNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) })
              } finally {
                setHfSearching(false)
              }
            }}
            className="bg-amber-600 text-[#fff]"
          >
            {hfSearching ? '…' : 'Search'}
          </GlassButton>
        </div>

        {dlJob && (
          <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-2 font-mono text-[10px] text-amber-200">
            {dlJob.repo_id} · {dlJob.status} ({Math.round(dlJob.progress_pct ?? 0)}%)
          </div>
        )}

        {hfResults.length > 0 && (
          <div className="flex max-h-40 flex-col gap-1 overflow-y-auto">
            {hfResults.map((item) => {
              const repo = item.repo_id || item.id
              return (
                <div
                  key={repo}
                  className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.07] bg-white/[0.02] px-2 py-1.5"
                >
                  <div className="min-w-0">
                    <div className="truncate text-[11px] font-medium text-ink">{repo}</div>
                    <div className="text-[9.5px] text-faint">
                      ↓ {item.downloads ?? 0} · ♥ {item.likes ?? 0}
                    </div>
                  </div>
                  <GlassButton
                    size="sm"
                    material="tinted"
                    onClick={async () => {
                      try {
                        setDlJob(await api.downloadHFModel(repo))
                      } catch (err) {
                        onNotice({
                          kind: 'error',
                          text: err instanceof Error ? err.message : String(err),
                        })
                      }
                    }}
                    className="h-7 bg-raised text-ink"
                  >
                    Get
                  </GlassButton>
                </div>
              )
            })}
          </div>
        )}
      </CollapsibleSection>

      {/* Sim2Real System Identification */}
      <CollapsibleSection
        title="Sim2Real System Identification"
        subtitle="Fit simulator parameters and check error on held-out telemetry"
      >
        <select
          value={sysidDatasetId}
          disabled={sysidBusy}
          onChange={(e) => {
            setSysidDatasetId(e.target.value)
            setSysidResult(null)
          }}
          aria-label="System ID data source"
          className="studio-input h-8 text-[11px]"
        >
          <option value="">Active Simulation Buffer</option>
          {userDatasets.map((d) => (
            <option key={d.id} value={d.id}>
              BYOD: {d.name} ({d.row_count} rows)
            </option>
          ))}
        </select>
        <div className="flex gap-1.5">
          <GlassButton
            size="sm"
            material="tinted"
            disabled={sysidBusy}
            onClick={() => void handleRunSysID(false)}
            className="flex-1 bg-ink text-black"
          >
            {sysidBusy ? 'Fitting…' : 'Run SysID'}
          </GlassButton>
          {validation?.status === 'improved' && !sysidResult?.applied_to_robot && (
            <GlassButton
              size="sm"
              material="tinted"
              disabled={sysidBusy}
              onClick={() => void handleRunSysID(true)}
              className="flex-1 bg-go text-go-ink"
            >
              Apply Patch
            </GlassButton>
          )}
        </div>
        {sysidResult && (
          <div className="space-y-1 rounded-lg border border-white/[0.08] bg-white/[0.02] p-2 text-[10.5px] text-muted">
            {validation?.baseline_rmse_vel !== undefined && validation.fitted_rmse_vel !== undefined ? (
              <>
                <div>
                  Held-out velocity RMSE ({validation.sample_count} samples)
                </div>
                <div className={validation.status === 'improved' ? 'font-mono text-emerald-400' : 'font-mono'}>
                  {formatNum(validation.baseline_rmse_vel, 4)} → {formatNum(validation.fitted_rmse_vel, 4)} m/s
                </div>
                {validation.status === 'no_improvement' && <div>Held-out error did not improve.</div>}
              </>
            ) : (
              <div>More contiguous telemetry is needed for a held-out check.</div>
            )}
            {(sysidResult.fit_sample_count ?? 0) >= 2 && (
              <div>Estimated action delay {formatNum(sysidResult.estimated_delay_ms, 0)} ms</div>
            )}
          </div>
        )}
      </CollapsibleSection>
    </div>
  )
}
