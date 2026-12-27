import { type DragEvent, useEffect, useRef, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  Add01Icon,
  ArrowTurnBackwardIcon,
  ArrowUp02Icon,
  Attachment01Icon,
  Cancel01Icon,
  CheckmarkCircle02Icon,
  Loading03Icon,
  Settings02Icon,
  StopIcon,
  TaskDaily01Icon,
} from '@hugeicons/core-free-icons'
import { DroneLabMark } from '@/components/DroneLabMark'
import { apiUrl } from '@/lib/runtimeConfig'
import { EFFORT_OPTIONS, MODE_OPTIONS, type LuciaEffort, type LuciaMode, type LuciaStatus } from '@/lib/lucia'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import { useLuciaStore, type TimelineItem, type Turn } from '@/store/useLuciaStore'
import { ConnectionSettings } from './ConnectionSettings'
import { Markdown } from './Markdown'

const SUGGESTIONS = [
  'Design a light 5-inch racing quad with a 4S pack',
  'Build a slalom course with 20 obstacles',
  'Make it foggy with 8 m/s wind',
  'Tune the reward for safer flying',
]

const ACCEPTED = '.urdf,.xml,.mjcf,.sdf,.step,.stp,.stl,.obj,.glb,.gltf,.ply,.3mf,.dae,.json,.pdf,.txt,.md,.csv,.yaml,.yml'

function connectionLabel(status: LuciaStatus | null): string {
  if (!status) return 'Connecting…'
  const models = status.active_models?.length ? status.active_models : status.models
  if (status.reachable === false) {
    if (status.builtin_ready === false) return 'Backend unreachable'
    if (status.connection === 'triad') return 'Built-in assistant · keys offline'
    if (status.connection === 'lucagate') return 'LucaGate unreachable · Local'
    return 'Built-in assistant · Local'
  }
  if (status.connection === 'local') {
    return models[0] ? `Local LLM · ${models[0]}` : `Local · ${status.provider}`
  }
  if (status.connection === 'lucagate' || status.connection === 'relay') {
    return models[0] ? `Free · LucaGate (${models[0]})` : 'Free · LucaGate'
  }
  if (status.connection === 'triad') {
    if (status.public_mode) return models[0] ? `Free · ${models[0]}` : 'Free · hosted'
    return models.length ? models.slice(0, 2).join(' · ') : 'Configured API keys'
  }
  if (status.connection === 'offline') return 'Built-in assistant · Local'
  return `Your key · ${models[0] ?? status.provider}`
}

const describeArgs = (args: Record<string, unknown>) =>
  Object.entries(args)
    .map(([key, value]) => `${key}: ${typeof value === 'string' ? value : JSON.stringify(value)}`)
    .join(' · ')

function ToolRow({ turnId, item }: { turnId: string; item: Extract<TimelineItem, { kind: 'tool' }> }) {
  const approve = useLuciaStore((s) => s.approve)
  const tone = item.state === 'ok' ? 'text-emerald-400' : item.state === 'failed' ? 'text-rose-400' : 'text-neutral-400'
  const icon =
    item.state === 'ok' ? CheckmarkCircle02Icon : item.state === 'failed' ? Cancel01Icon : item.state === 'planned' ? TaskDaily01Icon : Loading03Icon
  return (
    <div className={`rounded-lg border px-2.5 py-1.5 ${item.state === 'approval' ? 'border-amber-500/50 bg-amber-500/10' : 'border-white/8 bg-white/[0.02]'}`}>
      <div className="flex items-center gap-2" title={describeArgs(item.args)}>
        <HugeiconsIcon icon={icon} className={`size-3.5 shrink-0 ${tone} ${item.state === 'running' ? 'animate-spin' : ''}`} />
        <span className="min-w-0 truncate text-[11.5px] font-medium text-white">{item.label}</span>
        {item.state === 'planned' && <span className="ml-auto shrink-0 text-[10px] text-neutral-500">planned</span>}
      </div>
      {item.summary && item.state !== 'planned' && (
        <div className="mt-0.5 pl-[22px] text-[11px] leading-snug break-words text-neutral-400">{item.summary}</div>
      )}
      {item.download && item.state === 'ok' && (
        <a href={apiUrl(item.download)} className="mt-0.5 ml-[22px] inline-block text-[11px] text-accent underline" download>
          Download
        </a>
      )}
      {item.state === 'approval' && item.approvalId && (
        <div className="mt-1.5 flex flex-col gap-1.5 pl-[22px]">
          {describeArgs(item.args) && <div className="font-mono text-[10px] break-words text-neutral-400">{describeArgs(item.args)}</div>}
          {item.risk === 'danger' && <div className="text-[10.5px] text-amber-300">This cannot be undone.</div>}
          <div className="flex gap-2">
            <button
              type="button"
              onClick={() => approve(turnId, item.approvalId!, true)}
              className="h-6 cursor-pointer rounded-md bg-ink px-3 text-[11px] font-semibold text-black"
            >
              Allow
            </button>
            <button
              type="button"
              onClick={() => approve(turnId, item.approvalId!, false)}
              className="h-6 cursor-pointer rounded-md bg-white/10 px-3 text-[11px] font-medium text-white"
            >
              Don’t allow
            </button>
          </div>
        </div>
      )}
    </div>
  )
}

function Timeline({ turn }: { turn: Turn }) {
  const advisors = turn.items.filter((i) => i.kind === 'advisor')
  return (
    <>
      {advisors.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {advisors.map((a) => (
            <span
              key={a.key}
              title={a.text}
              className="inline-flex max-w-full items-center gap-1.5 rounded-full border border-white/10 px-2 py-0.5 text-[10px] text-neutral-400"
            >
              <span
                className={`size-1.5 shrink-0 rounded-full ${
                  a.status === 'done' ? 'bg-emerald-400' : a.status === 'failed' ? 'bg-rose-400' : 'animate-pulse bg-amber-400'
                }`}
              />
              <span className="truncate">{a.model}</span>
            </span>
          ))}
        </div>
      )}
      {turn.items.map((item) => {
        if (item.kind === 'tool') return <ToolRow key={item.key} turnId={turn.id} item={item} />
        if (item.kind === 'advisor') return null
        return (
          <div key={item.key} className={`text-[11px] leading-snug ${item.kind === 'notice' ? 'text-amber-300' : 'text-neutral-500 italic'}`}>
            {item.text}
          </div>
        )
      })}
    </>
  )
}

function LuciaTurn({ turn }: { turn: Turn }) {
  const runPlan = useLuciaStore((s) => s.runPlan)
  const undo = useLuciaStore((s) => s.undo)
  const busy = useLuciaStore((s) => s.busy)
  return (
    <div className="flex w-full flex-col gap-1.5">
      <Timeline turn={turn} />
      {turn.text && (
        <div className="font-serif text-[13.5px] leading-relaxed text-ink">
          <Markdown text={turn.text} />
        </div>
      )}
      {turn.plan && (
        <div className="studio-section rounded-xl p-2.5">
          <div className="text-[11px] font-semibold text-white">Plan</div>
          <ol className="mt-1 flex list-decimal flex-col gap-0.5 pl-4 text-[11px] text-neutral-300">
            {turn.plan.steps.map((step, i) => (
              <li key={i}>
                <span className="font-medium">{step.label}</span>
                <span className="break-words text-neutral-500"> {describeArgs(step.args)}</span>
              </li>
            ))}
          </ol>
          <button
            type="button"
            disabled={busy || turn.plan.started}
            onClick={() => runPlan(turn.id)}
            className="mt-2 h-7 w-full cursor-pointer rounded-lg bg-ink text-[11.5px] font-semibold text-black disabled:cursor-default disabled:opacity-40"
          >
            {turn.plan.started ? 'Plan started' : 'Run plan'}
          </button>
        </div>
      )}
      {turn.error && <div role="alert" className="rounded-lg bg-rose-500/10 px-2.5 py-1.5 text-[11px] text-rose-200">{turn.error}</div>}
      {turn.running && (
        <div role="status" className="flex items-center gap-2 text-[11px] text-neutral-400">
          <span className="size-1.5 animate-pulse rounded-full bg-accent" />
          {turn.status}
        </div>
      )}
      {!turn.running && (turn.canUndo || turn.undone) && (
        <button
          type="button"
          disabled={!turn.canUndo || busy}
          onClick={() => undo(turn.id)}
          className="flex w-fit cursor-pointer items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] text-neutral-400 hover:bg-white/8 hover:text-white disabled:cursor-default disabled:opacity-50"
        >
          <HugeiconsIcon icon={ArrowTurnBackwardIcon} className="size-3" />
          {turn.undone ? 'Changes undone' : 'Undo changes'}
        </button>
      )}
    </div>
  )
}

const pickerClass =
  'h-6 min-w-0 cursor-pointer rounded-md border border-white/10 bg-panel px-1.5 text-[11px] text-neutral-300 outline-none focus-visible:border-accent'

export function LuciaPanel() {
  const { turns, files, uploading, busy, mode, effort, status, notice } = useLuciaStore()
  const { setMode, setEffort, setNotice, addFiles, removeFile, send, stop, reset, refreshStatus } = useLuciaStore.getState()
  const refreshAIStatus = useDroneLabStore((s) => s.refreshAIStatus)

  const [draft, setDraft] = useState('')
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [bannerDismissed, setBannerDismissed] = useState(false)
  const [dragging, setDragging] = useState(false)
  const scrollRef = useRef<HTMLDivElement>(null)
  const fileInput = useRef<HTMLInputElement>(null)

  useEffect(() => {
    refreshAIStatus()
    refreshStatus()
  }, [refreshAIStatus, refreshStatus])

  // Auto-retry connection after 3s and every 15s while disconnected.
  useEffect(() => {
    if (status?.reachable !== false) return
    const first = window.setTimeout(() => {
      void refreshStatus(true)
    }, 3000)
    const interval = window.setInterval(() => {
      void refreshStatus(true)
    }, 15000)
    return () => {
      window.clearTimeout(first)
      window.clearInterval(interval)
    }
  }, [status?.reachable, refreshStatus])

  useEffect(() => {
    const el = scrollRef.current
    el?.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })
  }, [turns])

  const submit = () => {
    if (busy || uploading || (!draft.trim() && files.length === 0)) return
    send(draft)
    setDraft('')
  }

  const onDrop = (event: DragEvent) => {
    event.preventDefault()
    setDragging(false)
    if (event.dataTransfer.files.length) addFiles(event.dataTransfer.files)
  }

  return (
    <div
      className="relative flex h-full min-h-0 flex-col"
      onDragOver={(e) => {
        if (!e.dataTransfer.types.includes('Files')) return
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node)) setDragging(false)
      }}
      onDrop={onDrop}
    >
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-white/10 px-3 py-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <span className="flex size-7 shrink-0 items-center justify-center rounded-full bg-accent text-[#fff]">
            <DroneLabMark className="size-5" />
          </span>
          <div className="min-w-0">
            <div className="flex items-center gap-1.5">
              <h2 className="text-[16px] leading-tight text-ink">Lucia</h2>
              <span
                aria-label={
                  !status
                    ? 'Connecting'
                    : status.reachable === false
                      ? status.builtin_ready === false
                        ? 'Disconnected'
                        : 'Built-in local assistant'
                      : 'Connected'
                }
                title={status?.detail || connectionLabel(status)}
                className={`size-1.5 shrink-0 rounded-full ${
                  !status
                    ? 'bg-neutral-500'
                    : status.reachable === false
                      ? status.builtin_ready === false
                        ? 'bg-amber-400'
                        : 'bg-sky-400'
                      : 'bg-emerald-400'
                }`}
              />
            </div>
            <p className="truncate text-[10.5px] text-neutral-500" title={status?.detail || connectionLabel(status)}>
              {connectionLabel(status)}
            </p>
          </div>
        </div>
        <div className="flex shrink-0 gap-1">
          <button
            type="button"
            aria-label="New conversation"
            title="New conversation"
            onClick={reset}
            className="flex size-7 cursor-pointer items-center justify-center rounded-md text-neutral-400 hover:bg-white/8 hover:text-white"
          >
            <HugeiconsIcon icon={Add01Icon} className="size-4" />
          </button>
          <button
            type="button"
            aria-label="Lucia connection settings"
            aria-expanded={settingsOpen}
            title="Connection settings"
            onClick={() => setSettingsOpen((v) => !v)}
            className={`flex size-7 cursor-pointer items-center justify-center rounded-md hover:bg-white/8 hover:text-white ${
              settingsOpen ? 'bg-white/10 text-white' : 'text-neutral-400'
            }`}
          >
            <HugeiconsIcon icon={Settings02Icon} className="size-4" />
          </button>
        </div>
      </div>

      {settingsOpen && <ConnectionSettings />}

      {status?.reachable === false && !settingsOpen && !bannerDismissed && (
        <div
          role="status"
          className="mx-3 mt-2 flex shrink-0 items-center justify-between gap-2 rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1.5 text-[10.5px] leading-snug text-neutral-300"
        >
          <span className="min-w-0 truncate">
            {status.builtin_ready === false
              ? 'Backend unreachable — start the engine to chat.'
              : 'Local assistant active · Reconnect LucaGate or add a BYOK key'}
          </span>
          <div className="flex shrink-0 items-center gap-1.5">
            {status.builtin_ready !== false && (
              <>
                <button
                  type="button"
                  onClick={() => void refreshStatus(true)}
                  className="cursor-pointer font-medium text-emerald-400 hover:underline"
                >
                  Reconnect
                </button>
                <button
                  type="button"
                  onClick={() => setSettingsOpen(true)}
                  className="cursor-pointer font-medium text-accent hover:underline"
                >
                  Settings
                </button>
              </>
            )}
            <button
              type="button"
              aria-label="Dismiss status notice"
              onClick={() => setBannerDismissed(true)}
              className="cursor-pointer text-neutral-500 hover:text-neutral-300"
            >
              ✕
            </button>
          </div>
        </div>
      )}

      {notice && (
        <div role="status" className="mx-3 mt-2 flex shrink-0 items-start justify-between gap-2 rounded-lg bg-white/[0.06] px-2.5 py-1.5 text-[11px] text-neutral-200">
          <span className="min-w-0 break-words">{notice}</span>
          <button type="button" aria-label="Dismiss" onClick={() => setNotice('')} className="cursor-pointer text-neutral-500">
            ✕
          </button>
        </div>
      )}

      <div ref={scrollRef} className="min-h-[100px] flex-1 overflow-y-auto p-3">
        {turns.length === 0 ? (
          <div className="flex min-h-full flex-col justify-end gap-3">
            <div>
              <div className="font-serif-display text-[20px] leading-snug text-ink">What should we build?</div>
              <p className="mt-1 text-[12px] leading-relaxed text-neutral-400">
                Lucia edits your robot, world, control settings and datasets. Drop a CAD file here to import it.
              </p>
            </div>
            <div className="flex flex-col gap-1.5">
              {SUGGESTIONS.map((text) => (
                <button
                  key={text}
                  type="button"
                  disabled={busy}
                  onClick={() => send(text)}
                  className="cursor-pointer rounded-xl border border-white/10 px-3 py-2 text-left text-[12px] text-neutral-300 transition-colors hover:bg-white/[0.06] hover:text-white"
                >
                  {text}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="flex flex-col gap-3">
            {turns.map((turn) =>
              turn.from === 'user' ? (
                <div key={turn.id} className="flex flex-col items-end gap-1">
                  {turn.files.map((name) => (
                    <span key={name} className="max-w-[90%] truncate rounded-md bg-white/[0.06] px-2 py-0.5 text-[10.5px] text-neutral-400">
                      {name}
                    </span>
                  ))}
                  {turn.text && (
                    <div className="max-w-[90%] rounded-2xl rounded-br-md bg-raised px-3 py-2 text-[12.5px] break-words whitespace-pre-wrap text-ink">
                      {turn.text}
                    </div>
                  )}
                </div>
              ) : (
                <LuciaTurn key={turn.id} turn={turn} />
              ),
            )}
          </div>
        )}
      </div>

      <div className="shrink-0 p-2">
        <div className="rounded-2xl border border-white/12 bg-white/[0.04] p-1.5 focus-within:border-accent/70">
          {(files.length > 0 || uploading > 0) && (
            <div className="flex flex-wrap gap-1 px-1 pt-0.5 pb-1">
              {files.map((file) => (
                <span key={file.id} className="inline-flex max-w-full items-center gap-1 rounded-md bg-white/8 py-0.5 pr-1 pl-2 text-[10.5px] text-neutral-200">
                  <span className="truncate">{file.name}</span>
                  <button type="button" aria-label={`Remove ${file.name}`} onClick={() => removeFile(file.id)} className="cursor-pointer text-neutral-500">
                    ✕
                  </button>
                </span>
              ))}
              {uploading > 0 && <span className="text-[10.5px] text-neutral-500">Uploading…</span>}
            </div>
          )}
          <textarea
            rows={2}
            value={draft}
            aria-label="Message Lucia"
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault()
                submit()
              }
            }}
            placeholder="Ask Lucia to design, import, or tune…"
            className="block w-full resize-none bg-transparent px-1.5 py-1 text-[12.5px] text-ink outline-none placeholder:text-neutral-500"
          />
          <div className="flex items-center gap-1">
            <input
              ref={fileInput}
              type="file"
              multiple
              hidden
              accept={ACCEPTED}
              onChange={(e) => {
                if (e.target.files?.length) addFiles(e.target.files)
                e.target.value = ''
              }}
            />
            <button
              type="button"
              aria-label="Attach CAD file or datasheet"
              title="Attach CAD file or datasheet"
              onClick={() => fileInput.current?.click()}
              className="flex size-6 shrink-0 cursor-pointer items-center justify-center rounded-md text-neutral-400 hover:bg-white/8 hover:text-white"
            >
              <HugeiconsIcon icon={Attachment01Icon} className="size-3.5" />
            </button>
            <select
              aria-label="Permission mode"
              title={MODE_OPTIONS.find((o) => o.value === mode)?.hint}
              value={mode}
              onChange={(e) => setMode(e.target.value as LuciaMode)}
              className={`${pickerClass} ${mode === 'bypass' ? '!text-amber-300' : ''}`}
            >
              {MODE_OPTIONS.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label}
                </option>
              ))}
            </select>
            <select aria-label="Reasoning effort" title="Reasoning effort" value={effort} onChange={(e) => setEffort(e.target.value as LuciaEffort)} className={pickerClass}>
              {EFFORT_OPTIONS.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label}
                </option>
              ))}
            </select>
            <button
              type="button"
              aria-label={busy ? 'Stop Lucia' : 'Send to Lucia'}
              disabled={!busy && (uploading > 0 || (!draft.trim() && files.length === 0))}
              onClick={busy ? stop : submit}
              className="ml-auto flex size-7 shrink-0 cursor-pointer items-center justify-center rounded-full bg-ink text-black disabled:cursor-default disabled:opacity-30"
            >
              <HugeiconsIcon icon={busy ? StopIcon : ArrowUp02Icon} className="size-3.5" />
            </button>
          </div>
        </div>
      </div>

      {dragging && (
        <div className="pointer-events-none absolute inset-1 flex items-center justify-center rounded-2xl border-2 border-dashed border-accent bg-panel/95 text-[13px] text-ink">
          Drop CAD files or datasheets
        </div>
      )}
    </div>
  )
}
