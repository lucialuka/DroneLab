import { useEffect, useRef, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  CheckmarkCircle02Icon,
  Key01Icon,
  Logout01Icon,
  SentIcon,
  Settings02Icon,
  SparklesIcon,
} from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { GlassSelect } from '@/components/liquid-glass/glass-select'
import { api } from '@/lib/api'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type { AIChatMessage, EnvironmentSpec, RLConfig, RobotSpec } from '@/types/dronelab'

const BYOK_PROVIDERS = [
  { value: 'anthropic', label: 'Anthropic Claude' },
  { value: 'gemini', label: 'Google Gemini' },
  { value: 'openai', label: 'OpenAI' },
  { value: 'deepseek', label: 'DeepSeek' },
  { value: 'qwen', label: 'Qwen (DashScope)' },
  { value: 'nvidia', label: 'NVIDIA NIM' },
  { value: 'openrouter', label: 'OpenRouter' },
  { value: 'ollama', label: 'Ollama / Custom' },
]

const QUICK_CHIPS = [
  { task: 'design_robot', label: 'Design Drone', prompt: 'Design a nimble carbon-fiber 5-inch autonomous obstacle-avoidance quadrotor with high TWR and 32-ray LiDAR.' },
  { task: 'design_environment', label: 'Build World', prompt: 'Build a challenging urban canyon environment with wind shear and tall towers.' },
  { task: 'design_incidents', label: 'Add Incidents', prompt: 'Add realistic bird strike, dropped bottle, projectile, and sudden crosswind gust incidents.' },
  { task: 'design_reward', label: 'Tune Reward', prompt: 'Tune the reward function for aggressive yet smooth high-clearance obstacle avoidance.' },
]

export function AIConnectionPanel() {
  const aiStatus = useDroneLabStore((s) => s.aiStatus)
  const aiMessages = useDroneLabStore((s) => s.aiMessages)
  const aiProgress = useDroneLabStore((s) => s.aiProgress)
  const robot = useDroneLabStore((s) => s.robot)
  const env = useDroneLabStore((s) => s.env)
  const rlConfig = useDroneLabStore((s) => s.rlConfig)
  const setRobot = useDroneLabStore((s) => s.setRobot)
  const setEnv = useDroneLabStore((s) => s.setEnv)
  const setRLConfig = useDroneLabStore((s) => s.setRLConfig)
  const refreshAIStatus = useDroneLabStore((s) => s.refreshAIStatus)
  const setAIProgress = useDroneLabStore((s) => s.setAIProgress)
  const addAIMessage = useDroneLabStore((s) => s.addAIMessage)
  const updateAIMessage = useDroneLabStore((s) => s.updateAIMessage)

  const [connOpen, setConnOpen] = useState(false)
  const [connTab, setConnTab] = useState<'triad' | 'byok' | 'oauth'>('triad')
  const [byokProvider, setByokProvider] = useState('anthropic')
  const [byokKey, setByokKey] = useState('')
  const [byokModel, setByokModel] = useState('')
  const [byokBaseUrl, setByokBaseUrl] = useState('')
  const [savingProvider, setSavingProvider] = useState(false)

  // OAuth PKCE state
  const [oauthAuthUrl, setOauthAuthUrl] = useState<Record<string, string>>({})
  const [oauthPaste, setOauthPaste] = useState<Record<string, string>>({})

  // Chat state
  const [prompt, setPrompt] = useState('')
  const [streaming, setStreaming] = useState(false)
  const [notice, setNotice] = useState<{ kind: 'success' | 'error'; text: string } | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const scrollRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    refreshAIStatus()
  }, [refreshAIStatus])

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' })
  }, [aiMessages, aiProgress])

  const applyPatch = (patchType?: string | null, patch?: Record<string, unknown> | null) => {
    if (!patchType || !patch) return
    if (patchType === 'robot') {
      setRobot({ ...robot, ...(patch as Partial<RobotSpec>) })
      setNotice({ kind: 'success', text: 'AI updated robot specs' })
    } else if (patchType === 'environment') {
      setEnv({ ...env, ...(patch as Partial<EnvironmentSpec>) })
      setNotice({ kind: 'success', text: 'AI updated 3D world' })
    } else if (patchType === 'incidents') {
      const incidents = Array.isArray(patch.incidents)
        ? patch.incidents
        : Array.isArray(patch)
          ? patch
          : [patch]
      setEnv({ ...env, incidents: incidents as EnvironmentSpec['incidents'] })
      setNotice({ kind: 'success', text: 'AI added dynamic incidents' })
    } else if (patchType === 'reward') {
      setRLConfig({
        ...rlConfig,
        reward: { ...rlConfig.reward, ...(patch as Partial<RLConfig['reward']>) },
      })
      setNotice({ kind: 'success', text: 'AI tuned reward function' })
    }
  }

  const runAssist = async (task: string, text: string) => {
    const clean = text.trim()
    if (!clean || streaming) return
    setPrompt('')
    setStreaming(true)

    const userMsg: AIChatMessage = {
      id: `u_${Date.now()}`,
      role: 'user',
      content: clean,
      timestamp: Date.now(),
      task,
    }
    const assistantId = `a_${Date.now() + 1}`
    const assistantMsg: AIChatMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      timestamp: Date.now(),
      task,
      steps: [],
      streaming: true,
    }
    addAIMessage(userMsg)
    addAIMessage(assistantMsg)

    setAIProgress({
      active: true,
      stage: 'initializing',
      model: aiStatus.mode === 'triad' ? 'Collaborative Triad' : aiStatus.active_provider,
      status: 'running',
      progress_pct: 5,
      thought: 'Analyzing workspace state...',
      done: false,
      task,
    })

    const controller = new AbortController()
    abortRef.current = controller

    try {
      await api.streamAIAssist(
        {
          task,
          prompt: clean,
          robot,
          environment: env,
          rl_config: rlConfig,
        },
        (evt) => {
          const stage = String(evt.stage ?? 'thinking')
          const model = String(evt.model ?? aiStatus.active_provider)
          const status = String(evt.status ?? 'running')
          const progressPct = Number(evt.progress_pct ?? 50)
          const thought = String(evt.thought ?? '')
          const patchType = (evt.patch_type as string | null | undefined) ?? null
          const patch = (evt.patch as Record<string, unknown> | null | undefined) ?? null
          const fallbackMode = Boolean(evt.fallback_mode)
          const done = Boolean(evt.done)

          setAIProgress({
            active: !done,
            stage,
            model,
            status,
            progress_pct: done ? 100 : progressPct,
            thought,
            patch_type: patchType,
            fallback_mode: fallbackMode,
            done,
            task,
          })

          if (patchType && patch) {
            applyPatch(patchType, patch)
          }

          updateAIMessage(assistantId, (prev) => {
            const steps = [...(prev.steps ?? [])]
            if (thought) {
              steps.push({
                stage,
                model,
                status,
                thought,
                progress_pct: progressPct,
                fallback_mode: fallbackMode,
                patch_type: patchType,
              })
            }
            return {
              ...prev,
              steps,
              content: done && thought ? thought : prev.content || thought,
              patchType: patchType ?? prev.patchType,
              fallbackMode: fallbackMode || prev.fallbackMode,
              streaming: !done,
            }
          })
        },
        controller.signal,
      )
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      updateAIMessage(assistantId, (prev) => ({
        ...prev,
        content: `Error: ${msg}`,
        streaming: false,
      }))
      setNotice({ kind: 'error', text: `AI Copilot error: ${msg}` })
    } finally {
      setStreaming(false)
      setAIProgress({ active: false, done: true, progress_pct: 100 })
      abortRef.current = null
    }
  }

  const handleSaveBYOK = async () => {
    setSavingProvider(true)
    setNotice(null)
    try {
      await api.updateAIConfig({
        mode: 'byok',
        provider: byokProvider,
        active_provider: byokProvider,
        api_key: byokKey.trim() || undefined,
        model: byokModel.trim() || undefined,
        base_url: byokBaseUrl.trim() || undefined,
      })
      setByokKey('') // clear key immediately from React memory
      await refreshAIStatus()
      setNotice({ kind: 'success', text: 'AI provider saved securely' })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Save failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setSavingProvider(false)
    }
  }

  const handleTestProvider = async (provider?: string) => {
    setNotice(null)
    try {
      const res = await api.testAI({ provider })
      const detail = res.fallback_mode
        ? 'Smart offline fallback active (add API key in .env or BYOK to upgrade)'
        : res.message || res.error || `${res.model ?? provider} (${res.latency_ms ?? 0}ms)`
      setNotice({
        kind: res.ok ? 'success' : 'error',
        text: `${res.ok ? 'Connection verified' : 'Test finished'} · ${detail}`,
      })
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `Test failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    }
  }

  const handleOAuthStart = async (provider: 'openai_codex' | 'google_gemini') => {
    setNotice(null)
    try {
      const res = await api.oauthStart(provider)
      const url = res.authorize_url || res.auth_url || ''
      if (url) {
        setOauthAuthUrl((prev) => ({ ...prev, [provider]: url }))
        window.open(url, '_blank', 'noopener,noreferrer')
        setNotice({
          kind: 'success',
          text: res.loopback_active
            ? 'OAuth PKCE browser flow started · Complete sign-in in the opened tab'
            : 'OAuth PKCE flow started · Paste the callback URL or code below',
        })
      } else {
        setNotice({ kind: 'error', text: res.error || 'Could not generate OAuth URL' })
      }
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `OAuth start failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    }
  }

  const handleOAuthComplete = async (
    provider: 'openai_codex' | 'google_gemini',
    opts: { import_local?: boolean },
  ) => {
    setNotice(null)
    try {
      const paste = oauthPaste[provider]?.trim() ?? ''
      const res = await api.oauthComplete(provider, {
        callback_url: opts.import_local ? undefined : paste.startsWith('http') ? paste : undefined,
        code: opts.import_local ? undefined : paste && !paste.startsWith('http') ? paste : undefined,
        import_local: opts.import_local,
      })
      if (res.ok || res.connected) {
        setNotice({
          kind: 'success',
          text: `Subscription OAuth connected · ${res.email || res.message || provider}`,
        })
        setOauthPaste((prev) => ({ ...prev, [provider]: '' }))
        await refreshAIStatus()
      } else {
        setNotice({
          kind: 'error',
          text: `OAuth failed: ${res.error || res.message || 'Unknown error'}`,
        })
      }
    } catch (err) {
      setNotice({
        kind: 'error',
        text: `OAuth error: ${err instanceof Error ? err.message : String(err)}`,
      })
    }
  }

  const triadEntries = [
    { key: 'nemotron_ultra', title: 'Nemotron Ultra', role: 'Physics & Math' },
    { key: 'muse_ember', title: 'Meta Muse Ember 1.1', role: '3D World & Hazards' },
    { key: 'deepseek_flash', title: 'DeepSeek-V4.1-Flash', role: 'Specs & Analysis' },
  ]

  return (
    <div className="flex h-full min-h-0 flex-col">
      {/* Header */}
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-white/10 p-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <HugeiconsIcon icon={SparklesIcon} className="size-4 text-[#D97757]" />
            <h2 className="truncate text-[14px] font-semibold text-white">AI Service</h2>
            <span className="inline-flex shrink-0 items-center whitespace-nowrap rounded-full border border-[#D97757]/60/40 bg-[#D97757]/15 px-2 py-0.5 text-[10px] font-semibold tracking-wide text-cyan-200">
              {aiStatus.mode === 'triad' ? 'Triad' : aiStatus.mode === 'oauth' ? 'OAuth' : 'BYOK'}
            </span>
          </div>
          <p className="mt-0.5 truncate text-[11px] text-neutral-400">
            {aiStatus.public_mode
              ? 'Free Hosted Triad · Rate-limited'
              : 'Free Collaborative Triad · BYOK · OAuth'}
          </p>
        </div>
        <GlassButton
          size="sm"
          material="tinted"
          aria-label="Configure AI connections"
          onClick={() => setConnOpen((v) => !v)}
          className={`w-8 !px-0 ${connOpen ? 'bg-[#F5F4F0] text-black' : 'bg-[#1f1f1f] text-neutral-200'}`}
        >
          <HugeiconsIcon icon={Settings02Icon} />
        </GlassButton>
      </div>

      {/* Compact Triad Status Strip (always visible at top) */}
      <div className="flex shrink-0 flex-col gap-1 border-b border-white/10 px-3 py-2">
        {triadEntries.map(({ key, title, role }) => {
          const info = aiStatus.triad?.[key]
          const ok = Boolean(info?.configured)
          return (
            <div
              key={key}
              className="flex items-center justify-between gap-2 rounded-lg border border-white/10 bg-white/[0.02] px-2.5 py-1"
            >
              <div className="flex min-w-0 items-center gap-2">
                <span
                  className={`size-1.5 shrink-0 rounded-full ${
                    ok ? 'bg-emerald-400' : 'bg-amber-400/80'
                  }`}
                />
                <span className="truncate text-[11px] font-medium text-white">{title}</span>
                <span className="truncate text-[10px] text-neutral-500">· {role}</span>
              </div>
              <span
                className={`shrink-0 font-mono text-[10px] font-medium ${
                  ok ? 'text-emerald-400' : 'text-amber-300'
                }`}
              >
                {ok ? 'ENV OK' : 'Auto'}
              </span>
            </div>
          )
        })}
      </div>

      {notice && (
        <div
          role={notice.kind === 'error' ? 'alert' : 'status'}
          className={`mx-3 mt-2 flex shrink-0 items-start justify-between gap-2 rounded-xl border px-3 py-2 text-[11px] leading-snug ${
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

      {/* Expandable Connection Drawer (Triad / BYOK / OAuth PKCE) */}
      {connOpen && (
        <div className="max-h-[42%] shrink-0 overflow-y-auto border-b border-white/[0.08] bg-[#0a0a0a] p-3">
          {!aiStatus.public_mode ? (
            <div className="mb-2.5 grid grid-cols-3 gap-1 rounded-xl border border-white/10 bg-black/40 p-1">
              {(
                [
                  ['triad', 'Free Triad'],
                  ['byok', 'BYOK'],
                  ['oauth', 'OAuth'],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setConnTab(id)}
                  className={`h-7 cursor-pointer rounded-lg text-[11px] font-medium ${
                    connTab === id ? 'bg-[#F5F4F0] text-black' : 'text-neutral-400 hover:text-white'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          ) : (
            <div className="mb-2.5 rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-2 text-[11px] leading-snug text-neutral-300">
              Free hosted access to the collaborative triad (Nemotron Ultra, Meta Muse Ember 1.1, DeepSeek-V4.1-Flash). Server keys are managed securely by DroneLab and never exposed to browsers.
            </div>
          )}

          {(aiStatus.public_mode || connTab === 'triad') && (
            <div className="flex flex-col gap-2 text-[11px]">
              <p className="text-neutral-400">
                Uses <span className="font-mono text-neutral-200">NVIDIA_API_KEY</span> and{' '}
                <span className="font-mono text-neutral-200">OPENROUTER_API_KEY</span> strictly on the backend{' '}
                <span className="font-mono">.env</span>. Keys are never sent to the browser.
              </p>
              <div className="flex gap-2">
                <GlassButton
                  size="sm"
                  material="tinted"
                  onClick={async () => {
                    try {
                      await api.updateAIConfig({ mode: 'triad', active_provider: 'triad' })
                      await refreshAIStatus()
                      setNotice({ kind: 'success', text: 'Switched to Free Collaborative Triad' })
                    } catch (err) {
                      setNotice({
                        kind: 'error',
                        text: `Switch failed: ${err instanceof Error ? err.message : String(err)}`,
                      })
                    }
                  }}
                  className="flex-1 bg-[#F5F4F0] text-black"
                >
                  Use Triad
                </GlassButton>
                <GlassButton
                  size="sm"
                  material="tinted"
                  onClick={() => handleTestProvider('triad')}
                  className="bg-[#1f1f1f] text-white"
                >
                  Test
                </GlassButton>
              </div>
            </div>
          )}

          {!aiStatus.public_mode && connTab === 'byok' && (
            <div className="flex flex-col gap-2.5">
              <GlassSelect
                label="Provider"
                className="w-full"
                value={byokProvider}
                onValueChange={(v) => v && setByokProvider(v)}
                options={BYOK_PROVIDERS}
              />
              {aiStatus.providers?.[byokProvider]?.configured && (
                <div className="flex items-center gap-1.5 text-[11px] text-emerald-400">
                  <HugeiconsIcon icon={Key01Icon} className="size-3.5" />
                  <span>
                    Saved: {aiStatus.providers[byokProvider].masked || 'configured'}
                  </span>
                </div>
              )}
              <input
                type="password"
                value={byokKey}
                onChange={(e) => setByokKey(e.target.value)}
                placeholder="Paste API key (stored 0600 on backend)"
                className="studio-input h-9 w-full"
              />
              <input
                type="text"
                value={byokModel}
                onChange={(e) => setByokModel(e.target.value)}
                placeholder="Model override (optional)"
                className="studio-input h-9 w-full"
              />
              {byokProvider === 'ollama' && (
                <input
                  type="text"
                  value={byokBaseUrl}
                  onChange={(e) => setByokBaseUrl(e.target.value)}
                  placeholder="http://127.0.0.1:11434/v1"
                  className="studio-input h-9 w-full font-mono text-[11px]"
                />
              )}
              <div className="flex gap-2">
                <GlassButton
                  size="sm"
                  material="tinted"
                  disabled={savingProvider}
                  onClick={handleSaveBYOK}
                  className="flex-1 bg-[#F5F4F0] text-black"
                >
                  Save &amp; Use
                </GlassButton>
                <GlassButton
                  size="sm"
                  material="tinted"
                  onClick={() => handleTestProvider(byokProvider)}
                  className="bg-[#1f1f1f] text-white"
                >
                  Test
                </GlassButton>
              </div>
            </div>
          )}

          {!aiStatus.public_mode && connTab === 'oauth' && (
            <div className="flex flex-col gap-3">
              {(
                [
                  {
                    id: 'openai_codex' as const,
                    title: 'OpenAI ChatGPT / Codex',
                    importHint: '~/.codex/auth.json',
                  },
                  {
                    id: 'google_gemini' as const,
                    title: 'Google Gemini CLI',
                    importHint: '~/.gemini/oauth_creds.json',
                  },
                ] as const
              ).map((p) => {
                const status = aiStatus.oauth?.[p.id]
                const connected = Boolean(status?.connected)
                return (
                  <div key={p.id} className="studio-section flex flex-col gap-2 rounded-xl p-2.5">
                    <div className="flex items-center justify-between">
                      <span className="text-[12px] font-medium text-white">{p.title}</span>
                      {connected ? (
                        <span className="flex items-center gap-1 text-[10px] text-emerald-400">
                          <HugeiconsIcon icon={CheckmarkCircle02Icon} className="size-3" />
                          Connected
                        </span>
                      ) : (
                        <span className="text-[10px] text-neutral-500">PKCE S256</span>
                      )}
                    </div>
                    <div className="flex gap-2">
                      <GlassButton
                        size="sm"
                        material="tinted"
                        onClick={() => handleOAuthStart(p.id)}
                        className="flex-1 bg-[#F5F4F0] text-black"
                      >
                        Sign In
                      </GlassButton>
                      <GlassButton
                        size="sm"
                        material="tinted"
                        onClick={() => handleOAuthComplete(p.id, { import_local: true })}
                        className="bg-[#1f1f1f] text-white"
                        title={`Import ${p.importHint}`}
                      >
                        Import
                      </GlassButton>
                      {connected && (
                        <GlassButton
                          size="sm"
                          material="tinted"
                          aria-label={`Disconnect ${p.title}`}
                          onClick={async () => {
                            try {
                              await api.oauthDisconnect(p.id)
                              await refreshAIStatus()
                              setNotice({ kind: 'success', text: `Disconnected ${p.title}` })
                            } catch (err) {
                              setNotice({
                                kind: 'error',
                                text: `Disconnect failed: ${err instanceof Error ? err.message : String(err)}`,
                              })
                            }
                          }}
                          className="w-8 !px-0 bg-[#be123c] text-white"
                        >
                          <HugeiconsIcon icon={Logout01Icon} />
                        </GlassButton>
                      )}
                    </div>
                    {oauthAuthUrl[p.id] && (
                      <div className="flex gap-1.5">
                        <input
                          type="text"
                          value={oauthPaste[p.id] ?? ''}
                          onChange={(e) =>
                            setOauthPaste((prev) => ({ ...prev, [p.id]: e.target.value }))
                          }
                          placeholder="Paste callback URL or code"
                          className="studio-input h-8 flex-1 text-[11px]"
                        />
                        <GlassButton
                          size="sm"
                          material="tinted"
                          onClick={() => handleOAuthComplete(p.id, { import_local: false })}
                          className="bg-emerald-600 text-white"
                        >
                          Verify
                        </GlassButton>
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}

      {/* Quick Action Chips */}
      <div className="flex shrink-0 flex-wrap gap-1.5 border-b border-white/10 px-3 py-2">
        {QUICK_CHIPS.map((chip) => (
          <button
            key={chip.task}
            type="button"
            disabled={streaming}
            onClick={() => runAssist(chip.task, chip.prompt)}
            className="cursor-pointer rounded-full border border-white/12 bg-white/[0.05] px-2.5 py-1 text-[11px] font-medium text-neutral-200 transition-colors hover:border-[#D97757]/60/60 hover:bg-[#D97757]/15 hover:text-white disabled:cursor-not-allowed disabled:opacity-40"
          >
            {chip.label}
          </button>
        ))}
      </div>

      {/* Chat & Cline-style Step Progress Stream */}
      <div ref={scrollRef} className="min-h-[120px] flex-1 overflow-y-auto p-3">
        <div className="flex flex-col gap-3">
          {aiMessages.length === 0 && (
            <div className="studio-section rounded-xl p-3.5 text-[12px] text-neutral-400">
              <div className="mb-1 font-semibold text-white">Cline-style Robotics Copilot</div>
              <p className="leading-relaxed">
                Ask the collaborative AI Triad to design robots, compute inertia tensors, generate
                real-world worlds, inject hazards, or tune RL rewards — with live progress mirrored
                on the 3D viewport.
              </p>
            </div>
          )}

          {aiMessages.map((m) => (
            <div
              key={m.id}
              className={`flex flex-col gap-1.5 ${m.role === 'user' ? 'items-end' : 'items-start'}`}
            >
              {m.role === 'user' ? (
                <div className="max-w-[90%] rounded-2xl rounded-br-md bg-[#D97757] px-3 py-2 text-[12px] text-white">
                  {m.content}
                </div>
              ) : (
                <div className="w-full rounded-2xl rounded-bl-md border border-white/10 bg-white/[0.03] p-2.5 text-[12px]">
                  {m.steps && m.steps.length > 0 && (
                    <div className="flex flex-col gap-1.5">
                      {m.steps.map((st, idx) => (
                        <div
                          key={idx}
                          className="rounded-lg border border-white/8 bg-black/40 p-2"
                        >
                          <div className="flex items-center justify-between gap-2 text-[10px]">
                            <span className="font-mono font-semibold text-cyan-300 uppercase">
                              {st.stage}
                            </span>
                            <span className="truncate text-neutral-400">{st.model}</span>
                          </div>
                          <div className="mt-1 text-[11px] leading-snug text-neutral-200">
                            {st.thought}
                          </div>
                          {st.patch_type && (
                            <div className="mt-1 text-[10px] font-medium text-emerald-400">
                              ✓ Applied {st.patch_type} patch
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                  {(!m.steps || m.steps.length === 0) && m.content && (
                    <div className="text-[12px] text-neutral-200">{m.content}</div>
                  )}
                  {m.streaming && (
                    <div className="mt-2 h-1 overflow-hidden rounded-full bg-white/10">
                      <div
                        className="h-full bg-[#D97757] transition-all duration-300"
                        style={{ width: `${aiProgress.progress_pct}%` }}
                      />
                    </div>
                  )}
                  {m.fallbackMode && !m.streaming && (
                    <div className="mt-1.5 text-[10px] text-amber-300">
                      {m.steps?.some((st) => !st.fallback_mode && st.stage !== 'complete')
                        ? 'Schema auto-completed via local validator.'
                        : 'Generated via local fallback — configure keys in .env or BYOK for live LLM reasoning.'}
                    </div>
                  )}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Composer */}
      <div className="shrink-0 border-t border-white/10 p-3">
        <div className="flex items-end gap-2">
          <textarea
            rows={2}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                runAssist('chat', prompt)
              }
            }}
            placeholder="Ask AI to design robot, world, incidents, or reward..."
            className="studio-textarea min-h-[40px] flex-1 text-[12px]"
          />
          <GlassButton
            size="md"
            material="tinted"
            aria-label="Send prompt to AI Copilot"
            disabled={streaming || !prompt.trim()}
            onClick={() => runAssist('chat', prompt)}
            className="w-10 !px-0 bg-[#F5F4F0] text-black"
          >
            <HugeiconsIcon icon={SentIcon} />
          </GlassButton>
        </div>
      </div>
    </div>
  )
}
