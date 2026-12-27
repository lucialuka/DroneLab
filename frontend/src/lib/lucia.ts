import { apiUrl } from '@/lib/runtimeConfig'

export type LuciaMode = 'plan' | 'auto' | 'bypass'
export type LuciaEffort = 'medium' | 'high' | 'xhigh' | 'max'

export const MODE_OPTIONS: { value: LuciaMode; label: string; hint: string }[] = [
  { value: 'plan', label: 'Plan', hint: 'Lucia proposes steps and changes nothing until you run them.' },
  { value: 'auto', label: 'Auto', hint: 'Lucia makes edits, and asks before training or deleting data.' },
  { value: 'bypass', label: 'Without permission', hint: 'Lucia runs every action without asking.' },
]

export const EFFORT_OPTIONS: { value: LuciaEffort; label: string }[] = [
  { value: 'medium', label: 'Medium' },
  { value: 'high', label: 'High' },
  { value: 'xhigh', label: 'Extra high' },
  { value: 'max', label: 'Max' },
]

export interface LuciaStatus {
  name?: string
  connection: 'triad' | 'byok' | 'local' | 'relay' | 'lucagate' | 'offline'
  provider: string
  models: string[]
  active_models?: string[]
  reachable?: boolean
  builtin_ready?: boolean
  local_llm_detected?: boolean
  detail?: string
  public_mode: boolean
}

export interface LuciaAttachment {
  id: string
  name: string
  kind: string
  size: number
}

export interface PlanStep {
  tool: string
  args: Record<string, unknown>
  label: string
  risk: string
}

export interface LuciaEvent {
  type: string
  run_id?: string
  connection?: string
  text?: string
  step?: number
  role?: string
  model?: string
  status?: string
  call_id?: string
  approval_id?: string
  plan_id?: string
  steps?: PlanStep[]
  tool?: string
  label?: string
  args?: Record<string, unknown>
  risk?: string
  summary?: string
  ok?: boolean
  planned?: boolean
  download?: string
  changes?: Record<string, unknown>
  changed?: string[]
  can_undo?: boolean
  offline?: boolean
}

async function fail(res: Response): Promise<never> {
  let detail = `${res.status} ${res.statusText}`
  try {
    const data = await res.json()
    detail = data.detail || data.error || detail
  } catch {
    // Not JSON; keep the status line.
  }
  throw new Error(String(detail))
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(apiUrl(path), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) await fail(res)
  return (await res.json()) as T
}

async function stream(path: string, body: unknown, onEvent: (event: LuciaEvent) => void, signal: AbortSignal) {
  const res = await fetch(apiUrl(path), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!res.ok || !res.body) await fail(res)
  const reader = res.body!.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const frames = buffer.split('\n\n')
    buffer = frames.pop() ?? ''
    for (const frame of frames) {
      if (!frame.startsWith('data: ')) continue
      onEvent(JSON.parse(frame.slice(6)) as LuciaEvent)
    }
  }
}

export const luciaApi = {
  status: async (refresh = false): Promise<LuciaStatus> => {
    const res = await fetch(apiUrl(refresh ? '/api/lucia/status?refresh=1' : '/api/lucia/status'))
    if (!res.ok) await fail(res)
    return (await res.json()) as LuciaStatus
  },
  chat: (
    body: { session_id: string; message: string; mode: LuciaMode; effort: LuciaEffort; attachments: string[] },
    onEvent: (event: LuciaEvent) => void,
    signal: AbortSignal,
  ) => stream('/api/lucia/chat', body, onEvent, signal),
  executePlan: (
    body: { session_id: string; plan_id: string; effort: LuciaEffort },
    onEvent: (event: LuciaEvent) => void,
    signal: AbortSignal,
  ) => stream('/api/lucia/plan/execute', body, onEvent, signal),
  approve: (approval_id: string, allow: boolean) => post('/api/lucia/approve', { approval_id, allow }),
  undo: (session_id: string, run_id: string) =>
    post<{ changes: Record<string, unknown> }>('/api/lucia/undo', { session_id, run_id }),
  reset: (session_id: string) => post('/api/lucia/reset', { session_id }),
  upload: async (file: File): Promise<LuciaAttachment> => {
    const form = new FormData()
    form.append('file', file)
    const res = await fetch(apiUrl('/api/lucia/attachments'), { method: 'POST', body: form })
    if (!res.ok) await fail(res)
    return (await res.json()) as LuciaAttachment
  },
}
