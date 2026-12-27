import { create } from 'zustand'
import {
  luciaApi,
  type LuciaAttachment,
  type LuciaEffort,
  type LuciaEvent,
  type LuciaMode,
  type LuciaStatus,
  type PlanStep,
} from '@/lib/lucia'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type { EnvironmentSpec, RLConfig, RobotSpec } from '@/types/dronelab'

export type ToolState = 'running' | 'approval' | 'ok' | 'failed' | 'planned'

export type TimelineItem =
  | { kind: 'advisor'; key: string; role: string; model: string; status: string; text: string }
  | { kind: 'thought'; key: string; text: string }
  | { kind: 'notice'; key: string; text: string }
  | {
      kind: 'tool'
      key: string
      label: string
      args: Record<string, unknown>
      state: ToolState
      summary: string
      approvalId?: string
      risk?: string
      download?: string
    }

export interface Turn {
  id: string
  from: 'user' | 'lucia'
  text: string
  files: string[]
  items: TimelineItem[]
  running: boolean
  status: string
  runId?: string
  canUndo?: boolean
  undone?: boolean
  offline?: boolean
  error?: string
  plan?: { id: string; steps: PlanStep[]; started: boolean }
}

interface LuciaState {
  sessionId: string
  mode: LuciaMode
  effort: LuciaEffort
  turns: Turn[]
  files: LuciaAttachment[]
  uploading: number
  busy: boolean
  status: LuciaStatus | null
  notice: string
  setMode: (mode: LuciaMode) => void
  setEffort: (effort: LuciaEffort) => void
  setNotice: (notice: string) => void
  refreshStatus: (refresh?: boolean) => Promise<void>
  addFiles: (files: FileList | File[]) => Promise<void>
  removeFile: (id: string) => void
  send: (message: string) => Promise<void>
  runPlan: (turnId: string) => Promise<void>
  approve: (turnId: string, approvalId: string, allow: boolean) => Promise<void>
  undo: (turnId: string) => Promise<void>
  stop: () => void
  reset: () => void
}

let controller: AbortController | null = null

function load<T extends string>(key: string, allowed: readonly T[], fallback: T): T {
  try {
    const value = window.localStorage.getItem(key) as T | null
    return value && allowed.includes(value) ? value : fallback
  } catch {
    return fallback
  }
}

function save(key: string, value: string) {
  try {
    window.localStorage.setItem(key, value)
  } catch {
    // The choice still applies for this session.
  }
}

const newId = () => Math.random().toString(36).slice(2, 12)

const STAGE_FOR_TOOL: Record<string, 'device' | 'world'> = {
  import_cad: 'device',
  load_catalog_robot: 'device',
  design_robot: 'device',
  layout_rotors: 'device',
  import_world: 'world',
  load_environment_preset: 'world',
  build_course: 'world',
  design_environment: 'world',
  fetch_real_world: 'world',
}

/** Mirror what Lucia changed on the engine into the open UI. */
function applyChanges(changes: Record<string, unknown> | undefined) {
  if (!changes) return
  const store = useDroneLabStore.getState()
  const reset = { metricsHistory: [], evalPolicy: { active: false, artifact_path: null, policy_type: null } }
  if (changes.robot) {
    useDroneLabStore.setState({ robot: changes.robot as RobotSpec, ...reset })
  }
  if (changes.environment) {
    const env = changes.environment as EnvironmentSpec
    useDroneLabStore.setState({ env, ...reset })
    const sceneId = env.source === 'real_world_map' ? env.real_world_scene_id : null
    if (!sceneId) store.clearRealWorldScene()
    else if (sceneId !== store.realWorldScene?.id) store.loadRealWorldScene(sceneId).catch(() => {})
  }
  if (changes.rl_config) store.setRLConfig(changes.rl_config as RLConfig)
  if (changes.dataset) store.refreshDatasetSummary().catch(() => {})
  if (changes.robot || changes.environment || changes.control) store.refreshControlStatus().catch(() => {})
}

export const useLuciaStore = create<LuciaState>((set, get) => {
  const patchTurn = (turnId: string, patch: (turn: Turn) => Turn) =>
    set((s) => ({ turns: s.turns.map((t) => (t.id === turnId ? patch(t) : t)) }))

  const upsert = (items: TimelineItem[], item: TimelineItem) => {
    const index = items.findIndex((i) => i.key === item.key)
    if (index === -1) return [...items, item]
    const next = items.slice()
    next[index] = item
    return next
  }

  const handle = (turnId: string) => {
    const tools = new Map<string, string>()
    return (event: LuciaEvent) => {
      const hud = useDroneLabStore.getState().setAIProgress
      switch (event.type) {
        case 'run':
          patchTurn(turnId, (t) => ({ ...t, runId: event.run_id }))
          break
        case 'status':
          patchTurn(turnId, (t) => ({ ...t, status: event.text ?? '' }))
          hud({ active: true, done: false, stage: 'Lucia', thought: event.text ?? '', progress_pct: Math.min(90, (event.step ?? 1) * 15) })
          break
        case 'advisor':
          patchTurn(turnId, (t) => ({
            ...t,
            status: 'Consulting the team',
            items: upsert(t.items, {
              kind: 'advisor',
              key: `advisor-${event.role}`,
              role: event.role ?? '',
              model: event.model ?? '',
              status: event.status ?? '',
              text: event.text ?? '',
            }),
          }))
          break
        case 'thought':
        case 'notice':
          patchTurn(turnId, (t) => ({
            ...t,
            items: [...t.items, { kind: event.type as 'thought' | 'notice', key: newId(), text: event.text ?? '' }],
          }))
          break
        case 'tool_call':
          tools.set(event.call_id!, event.tool ?? '')
          hud({ active: true, done: false, stage: event.label ?? 'Lucia', thought: '' })
          patchTurn(turnId, (t) => ({
            ...t,
            status: event.label ?? '',
            items: upsert(t.items, {
              kind: 'tool',
              key: event.call_id!,
              label: event.label ?? event.tool ?? '',
              args: event.args ?? {},
              state: 'running',
              summary: '',
              risk: event.risk,
            }),
          }))
          break
        case 'approval_required':
          patchTurn(turnId, (t) => ({
            ...t,
            status: 'Waiting for your approval',
            items: t.items.map((i) =>
              i.kind === 'tool' && i.key === event.call_id
                ? { ...i, state: 'approval', summary: event.summary ?? '', approvalId: event.approval_id }
                : i,
            ),
          }))
          break
        case 'tool_result': {
          patchTurn(turnId, (t) => ({
            ...t,
            items: t.items.map((i) =>
              i.kind === 'tool' && i.key === event.call_id
                ? {
                    ...i,
                    state: event.planned ? 'planned' : event.ok ? 'ok' : 'failed',
                    summary: event.summary ?? '',
                    approvalId: undefined,
                    download: event.ok && !event.planned ? event.download : undefined,
                  }
                : i,
            ),
          }))
          applyChanges(event.changes)
          const stage = STAGE_FOR_TOOL[tools.get(event.call_id!) ?? '']
          const ui = useDroneLabStore.getState()
          if (stage && event.ok && !event.planned && !ui.mapPickerOpen) ui.setActiveStage(stage)
          break
        }
        case 'plan':
          patchTurn(turnId, (t) => ({
            ...t,
            plan: { id: event.plan_id!, steps: event.steps ?? [], started: false },
          }))
          break
        case 'message':
          patchTurn(turnId, (t) => ({ ...t, text: event.text ?? '' }))
          break
        case 'error':
          patchTurn(turnId, (t) => ({ ...t, error: event.text ?? 'Something went wrong.' }))
          break
        case 'done':
          patchTurn(turnId, (t) => ({
            ...t,
            running: false,
            canUndo: Boolean(event.can_undo),
            offline: Boolean(event.offline),
          }))
          if (Boolean(event.offline) && get().status?.reachable !== false) {
            get().refreshStatus().catch(() => {})
          }
          break
      }
    }
  }

  const run = async (turnId: string, start: (signal: AbortSignal) => Promise<void>) => {
    controller = new AbortController()
    set({ busy: true })
    try {
      await start(controller.signal)
    } catch (err) {
      const stopped = err instanceof DOMException && err.name === 'AbortError'
      patchTurn(turnId, (t) => ({
        ...t,
        error: stopped ? 'Stopped.' : err instanceof Error ? err.message : String(err),
      }))
    } finally {
      controller = null
      patchTurn(turnId, (t) => ({
        ...t,
        running: false,
        items: t.items.map((i) =>
          i.kind === 'tool' && (i.state === 'running' || i.state === 'approval')
            ? { ...i, state: 'failed', approvalId: undefined, summary: i.summary || 'Stopped' }
            : i,
        ),
      }))
      set({ busy: false })
      useDroneLabStore.getState().setAIProgress({ active: false, done: true, progress_pct: 100 })
    }
  }

  const reply = (): Turn => ({ id: newId(), from: 'lucia', text: '', files: [], items: [], running: true, status: 'Thinking' })

  return {
    sessionId: newId() + newId(),
    mode: load<LuciaMode>('lucia.mode', ['plan', 'auto', 'bypass'], 'auto'),
    effort: load<LuciaEffort>('lucia.effort', ['medium', 'high', 'xhigh', 'max'], 'high'),
    turns: [],
    files: [],
    uploading: 0,
    busy: false,
    status: null,
    notice: '',

    setMode: (mode) => {
      save('lucia.mode', mode)
      set({ mode })
    },
    setEffort: (effort) => {
      save('lucia.effort', effort)
      set({ effort })
    },
    setNotice: (notice) => set({ notice }),

    refreshStatus: async (refresh = false) => {
      try {
        set({ status: await luciaApi.status(refresh) })
      } catch {
        set({
          status: {
            connection: 'offline',
            provider: 'none',
            models: [],
            active_models: [],
            reachable: false,
            builtin_ready: false,
            detail: 'Backend unreachable.',
            public_mode: false,
          },
        })
      }
    },

    addFiles: async (files) => {
      const errors: string[] = []
      set({ notice: '' })
      for (const file of Array.from(files)) {
        set((s) => ({ uploading: s.uploading + 1 }))
        try {
          const attachment = await luciaApi.upload(file)
          set((s) => ({ files: [...s.files, attachment] }))
        } catch (err) {
          errors.push(`${file.name}: ${err instanceof Error ? err.message : String(err)}`)
        } finally {
          set((s) => ({ uploading: s.uploading - 1 }))
        }
      }
      if (errors.length) set({ notice: errors.join(' ') })
    },
    removeFile: (id) => set((s) => ({ files: s.files.filter((f) => f.id !== id) })),

    send: async (message) => {
      const { busy, files, mode, effort, sessionId } = get()
      const text = message.trim()
      if (busy || (!text && files.length === 0)) return
      const turn = reply()
      set((s) => ({
        files: [],
        notice: '',
        turns: [
          ...s.turns,
          { id: newId(), from: 'user', text, files: files.map((f) => f.name), items: [], running: false, status: '' },
          turn,
        ],
      }))
      await run(turn.id, (signal) =>
        luciaApi.chat(
          { session_id: sessionId, message: text, mode, effort, attachments: files.map((f) => f.id) },
          handle(turn.id),
          signal,
        ),
      )
    },

    runPlan: async (turnId) => {
      const { busy, turns, effort, sessionId } = get()
      const plan = turns.find((t) => t.id === turnId)?.plan
      if (busy || !plan || plan.started) return
      patchTurn(turnId, (t) => ({ ...t, plan: { ...plan, started: true } }))
      const turn = reply()
      set((s) => ({ turns: [...s.turns, turn] }))
      await run(turn.id, (signal) =>
        luciaApi.executePlan({ session_id: sessionId, plan_id: plan.id, effort }, handle(turn.id), signal),
      )
    },

    approve: async (turnId, approvalId, allow) => {
      patchTurn(turnId, (t) => ({
        ...t,
        items: t.items.map((i) =>
          i.kind === 'tool' && i.approvalId === approvalId ? { ...i, state: 'running', approvalId: undefined } : i,
        ),
      }))
      try {
        await luciaApi.approve(approvalId, allow)
      } catch (err) {
        set({ notice: err instanceof Error ? err.message : String(err) })
      }
    },

    undo: async (turnId) => {
      const turn = get().turns.find((t) => t.id === turnId)
      if (!turn?.runId || get().busy) return
      try {
        const res = await luciaApi.undo(get().sessionId, turn.runId)
        applyChanges(res.changes)
        patchTurn(turnId, (t) => ({ ...t, canUndo: false, undone: true }))
      } catch (err) {
        set({ notice: err instanceof Error ? err.message : String(err) })
      }
    },

    stop: () => controller?.abort(),

    reset: () => {
      controller?.abort()
      luciaApi.reset(get().sessionId).catch(() => {})
      set({ turns: [], files: [], notice: '', sessionId: newId() + newId() })
    },
  }
})
