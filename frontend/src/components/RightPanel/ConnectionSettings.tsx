import { useCallback, useEffect, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import { CheckmarkCircle02Icon, Key01Icon, Logout01Icon } from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { GlassSelect } from '@/components/liquid-glass/glass-select'
import { api } from '@/lib/api'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import { useLuciaStore } from '@/store/useLuciaStore'
import type { AIOAuthStatus } from '@/types/dronelab'

const BYOK_PROVIDERS = [
  { value: 'anthropic', label: 'Anthropic Claude' },
  { value: 'gemini', label: 'Google Gemini' },
  { value: 'openai', label: 'OpenAI' },
  { value: 'deepseek', label: 'DeepSeek' },
  { value: 'qwen', label: 'Qwen (DashScope)' },
  { value: 'nvidia', label: 'NVIDIA NIM' },
  { value: 'openrouter', label: 'OpenRouter' },
  { value: 'lucagate', label: 'LucaGate' },
  { value: 'ollama', label: 'Ollama / Custom' },
]

type OAuthProviderId = 'openai_codex' | 'google_gemini'

const OAUTH_PROVIDERS: {
  id: OAuthProviderId
  title: string
  importLabel: string
  importHint: string
}[] = [
  {
    id: 'openai_codex',
    title: 'ChatGPT / Codex',
    importLabel: 'Import Codex',
    importHint: 'Import ~/.codex/auth.json',
  },
  {
    id: 'google_gemini',
    title: 'Google Gemini CLI',
    importLabel: 'Import Gemini / ADC',
    importHint: 'Import ~/.gemini/oauth_creds.json or gcloud ADC',
  },
]

type Tab = 'free' | 'byok' | 'oauth'

const message = (err: unknown) => (err instanceof Error ? err.message : String(err))

export function ConnectionSettings() {
  const aiStatus = useDroneLabStore((s) => s.aiStatus)
  const refreshAIStatus = useDroneLabStore((s) => s.refreshAIStatus)
  const luciaStatus = useLuciaStore((s) => s.status)
  const refreshLucia = useLuciaStore((s) => s.refreshStatus)
  const setNotice = useLuciaStore((s) => s.setNotice)

  const [tab, setTab] = useState<Tab>(
    aiStatus.mode === 'byok' ? 'byok' : aiStatus.mode === 'oauth' ? 'oauth' : 'free',
  )
  const [provider, setProvider] = useState(() =>
    BYOK_PROVIDERS.some(({ value }) => value === aiStatus.active_provider)
      ? aiStatus.active_provider
      : 'anthropic',
  )
  const [key, setKey] = useState('')
  const [model, setModel] = useState('')
  const [baseUrl, setBaseUrl] = useState('')
  const [saving, setSaving] = useState(false)
  const providerStatus = aiStatus.providers?.[provider]

  const selectProvider = (value: string | null) => {
    if (!value || value === provider) return
    setProvider(value)
    setKey('')
    setModel('')
    setBaseUrl('')
  }

  const [oauthDetail, setOauthDetail] = useState<Partial<Record<OAuthProviderId, AIOAuthStatus>>>({})
  const [authUrl, setAuthUrl] = useState<Partial<Record<OAuthProviderId, string>>>({})
  const [paste, setPaste] = useState<Partial<Record<OAuthProviderId, string>>>({})
  const [pendingLocal, setPendingLocal] = useState<Partial<Record<OAuthProviderId, boolean>>>({})

  // Optional custom Google OAuth client config (never reads or echoes secrets)
  const [googleClientOpen, setGoogleClientOpen] = useState(false)
  const [googleClientId, setGoogleClientId] = useState('')
  const [googleClientSecret, setGoogleClientSecret] = useState('')
  const [googleProjectId, setGoogleProjectId] = useState('')
  const [savingGoogleClient, setSavingGoogleClient] = useState(false)

  const refresh = useCallback(async () => {
    await refreshAIStatus()
    await refreshLucia()
  }, [refreshAIStatus, refreshLucia])

  const fetchOAuthStatuses = useCallback(async (signal?: AbortSignal) => {
    const entries = await Promise.allSettled([
      api.oauthStatus('openai_codex', signal),
      api.oauthStatus('google_gemini', signal),
    ])
    setOauthDetail((prev) => {
      const next = { ...prev }
      if (entries[0].status === 'fulfilled') next.openai_codex = entries[0].value
      if (entries[1].status === 'fulfilled') next.google_gemini = entries[1].value
      return next
    })
    return {
      openai_codex: entries[0].status === 'fulfilled' ? entries[0].value : undefined,
      google_gemini: entries[1].status === 'fulfilled' ? entries[1].value : undefined,
    }
  }, [])

  // Fetch per-provider OAuth status when OAuth tab opens
  useEffect(() => {
    if (aiStatus.public_mode || tab !== 'oauth') return
    const controller = new AbortController()
    void fetchOAuthStatuses(controller.signal)
    return () => controller.abort()
  }, [aiStatus.public_mode, tab, fetchOAuthStatuses])

  // Poll GET /api/ai/oauth/{provider}/status every 1.5s while any sign-in is pending
  const anyPending = Boolean(
    pendingLocal.openai_codex ||
      pendingLocal.google_gemini ||
      oauthDetail.openai_codex?.pending ||
      oauthDetail.google_gemini?.pending,
  )

  useEffect(() => {
    if (aiStatus.public_mode || tab !== 'oauth' || !anyPending) return
    let alive = true
    const controller = new AbortController()
    const timer = window.setInterval(async () => {
      if (!alive) return
      const statuses = await fetchOAuthStatuses(controller.signal)
      if (!alive) return
      for (const id of ['openai_codex', 'google_gemini'] as const) {
        const st = statuses[id]
        if (!st) continue
        if (st.connected && !st.pending) {
          setPendingLocal((prev) => ({ ...prev, [id]: false }))
          setAuthUrl((prev) => {
            if (!prev[id]) return prev
            const next = { ...prev }
            delete next[id]
            return next
          })
          setPaste((prev) => ({ ...prev, [id]: '' }))
          await refresh()
          setNotice(
            `Connected ${id === 'openai_codex' ? 'ChatGPT / Codex' : 'Google Gemini CLI'}${
              st.email ? ` as ${st.email}` : ''
            }.`,
          )
        } else if (!st.pending && st.last_error) {
          setPendingLocal((prev) => ({ ...prev, [id]: false }))
        }
      }
    }, 1500)
    return () => {
      alive = false
      controller.abort()
      window.clearInterval(timer)
    }
  }, [aiStatus.public_mode, tab, anyPending, fetchOAuthStatuses, refresh, setNotice])

  const attempt = async (action: () => Promise<string>) => {
    setNotice('')
    try {
      setNotice(await action())
    } catch (err) {
      setNotice(message(err))
    }
  }

  const useFree = () =>
    attempt(async () => {
      await api.updateAIConfig({ mode: 'triad', active_provider: 'triad' })
      await refresh()
      return 'Switched to DroneLab default routing.'
    })

  const saveKey = async () => {
    setSaving(true)
    await attempt(async () => {
      await api.updateAIConfig({
        mode: 'byok',
        provider,
        active_provider: provider,
        api_key: key.trim() || undefined,
        model: model.trim() || undefined,
        base_url: baseUrl.trim() || undefined,
      })
      setKey('')
      await refresh()
      return 'Key saved. Lucia now uses your provider.'
    })
    setSaving(false)
  }

  const test = () =>
    attempt(async () => {
      const res = await api.testAI({ provider })
      if (res.fallback_mode) return 'No reachable key for this provider yet.'
      return res.ok ? `Connection works (${res.model ?? provider}).` : res.error || res.message || 'Test failed.'
    })

  const startOAuth = (id: OAuthProviderId) =>
    attempt(async () => {
      const res = await api.oauthStart(id)
      const url = res.authorize_url || res.auth_url
      if (!url) return res.error || 'Could not start sign-in.'
      setAuthUrl((prev) => ({ ...prev, [id]: url }))
      setPendingLocal((prev) => ({ ...prev, [id]: true }))
      window.open(url, '_blank', 'noopener,noreferrer')
      return res.loopback_active
        ? 'Finish signing in in your browser — this panel updates automatically.'
        : 'Sign in in your browser, then paste the callback URL or code below.'
    })

  const completeOAuth = (id: OAuthProviderId, importLocal: boolean) =>
    attempt(async () => {
      const value = paste[id]?.trim() ?? ''
      const res = await api.oauthComplete(id, {
        callback_url: !importLocal && value.startsWith('http') ? value : undefined,
        code: !importLocal && value && !value.startsWith('http') ? value : undefined,
        import_local: importLocal,
      })
      if (!res.ok && !res.connected) return res.error || res.message || 'Sign-in failed.'
      setPaste((prev) => ({ ...prev, [id]: '' }))
      setAuthUrl((prev) => {
        const next = { ...prev }
        delete next[id]
        return next
      })
      setPendingLocal((prev) => ({ ...prev, [id]: false }))
      await fetchOAuthStatuses()
      await refresh()
      return `Signed in${res.email ? ` as ${res.email}` : ''}.`
    })

  const activateOAuth = (id: OAuthProviderId, title: string) =>
    attempt(async () => {
      await api.updateAIConfig({ mode: 'oauth', active_provider: id })
      await fetchOAuthStatuses()
      await refresh()
      return `Lucia is now using ${title}.`
    })

  const saveGoogleClient = async () => {
    setSavingGoogleClient(true)
    await attempt(async () => {
      await api.setGoogleOAuthClient({
        client_id: googleClientId.trim() || undefined,
        client_secret: googleClientSecret.trim() || undefined,
        project_id: googleProjectId.trim() || undefined,
      })
      setGoogleClientSecret('')
      await fetchOAuthStatuses()
      return 'Custom Google OAuth client saved locally (secret hidden).'
    })
    setSavingGoogleClient(false)
  }

  const freeNote = aiStatus.public_mode
    ? 'Free hosted Lucia routes through LucaGate. OpenRouter free models are tried first, then other free-tier providers. Limit: 1,000,000 tokens per minute. Keys stay on the gateway.'
    : 'Default free Lucia routes through LucaGate with OpenRouter free models first. Bring-your-own-key and sign-in stay optional. Rate limit: 1,000,000 tokens per minute.'

  return (
    <div className="max-h-[60%] shrink-0 overflow-y-auto border-b border-white/10 bg-panel p-3 text-[12px]">
      {!aiStatus.public_mode && (
        <div className="mb-2.5 grid grid-cols-3 gap-0.5 rounded-lg bg-white/[0.06] p-0.5" role="tablist">
          {(
            [
              ['free', 'Default'],
              ['byok', 'My key'],
              ['oauth', 'Sign in'],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={tab === id}
              onClick={() => setTab(id)}
              className={`h-7 cursor-pointer rounded-md text-[11px] font-medium transition-colors ${
                tab === id ? 'bg-raised text-ink shadow-sm' : 'text-neutral-400 hover:text-ink'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      )}

      {(aiStatus.public_mode || tab === 'free') && (
        <div className="flex flex-col gap-2">
          {luciaStatus && (
            <div className="rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-2 text-[11px]">
              <div className="flex items-center gap-1.5 font-medium text-ink">
                <span
                  className={`size-1.5 shrink-0 rounded-full ${
                    luciaStatus.reachable ? 'bg-emerald-400' : 'bg-sky-400'
                  }`}
                />
                <span>
                  {luciaStatus.reachable
                    ? luciaStatus.connection === 'local'
                      ? `Local LLM (${luciaStatus.active_models?.[0] ?? luciaStatus.provider})`
                      : `Connected (${luciaStatus.connection})`
                    : 'Built-in local assistant active'}
                </span>
              </div>
              {luciaStatus.detail && (
                <p className="mt-1 leading-snug text-neutral-400">{luciaStatus.detail}</p>
              )}
            </div>
          )}
          <p className="leading-relaxed text-neutral-400">{freeNote}</p>
          {!aiStatus.public_mode && (
            <GlassButton size="sm" material="tinted" onClick={useFree} className="bg-ink text-black">
              Use default routing
            </GlassButton>
          )}
        </div>
      )}

      {!aiStatus.public_mode && tab === 'byok' && (
        <div className="flex flex-col gap-2.5">
          <GlassSelect
            label="Provider"
            className="w-full"
            value={provider}
            onValueChange={selectProvider}
            options={BYOK_PROVIDERS}
          />
          {providerStatus?.configured && (
            <div className="flex items-center gap-1.5 text-[11px] text-emerald-400">
              <HugeiconsIcon icon={Key01Icon} className="size-3.5" />
              <span>Saved: {providerStatus.masked || 'configured'}</span>
            </div>
          )}
          <input
            type="password"
            value={key}
            onChange={(e) => setKey(e.target.value)}
            placeholder={provider === 'lucagate' ? 'LucaGate API key' : 'Paste API key (stays on this Mac)'}
            className="studio-input h-9 w-full"
          />
          <input
            type="text"
            value={model}
            onChange={(e) => setModel(e.target.value)}
            placeholder={provider === 'lucagate' ? providerStatus?.model || 'lucia' : 'Model (optional)'}
            className="studio-input h-9 w-full"
          />
          {(provider === 'ollama' || provider === 'lucagate') && (
            <>
              <input
                type="text"
                aria-label="API base URL"
                value={baseUrl}
                onChange={(e) => setBaseUrl(e.target.value)}
                placeholder={providerStatus?.base_url || (provider === 'lucagate'
                  ? 'https://lucialuka-lucagate.hf.space/v1'
                  : 'http://127.0.0.1:11434/v1')}
                className="studio-input h-9 w-full font-mono text-[11px]"
              />
              {provider === 'ollama' && (
                <p className="text-[10.5px] leading-snug text-neutral-500">
                  Works with Ollama (127.0.0.1:11434/v1) or LM Studio (127.0.0.1:1234/v1) — no API key required.
                </p>
              )}
            </>
          )}
          <div className="flex gap-2">
            <GlassButton
              size="sm"
              material="tinted"
              disabled={saving || (provider === 'lucagate' && !key.trim() && !providerStatus?.configured)}
              onClick={saveKey}
              className="flex-1 bg-ink text-black"
            >
              Save and use
            </GlassButton>
            <GlassButton size="sm" material="tinted" onClick={test} className="bg-raised text-white">
              Test
            </GlassButton>
          </div>
        </div>
      )}

      {!aiStatus.public_mode && tab === 'oauth' && (
        <div className="flex flex-col gap-2.5">
          {OAUTH_PROVIDERS.map((p) => {
            const st = oauthDetail[p.id] ?? aiStatus.oauth?.[p.id]
            const connected = Boolean(st?.connected)
            const active = Boolean(
              st?.active ?? (connected && aiStatus.mode === 'oauth' && aiStatus.active_provider === p.id),
            )
            const isPending = Boolean(pendingLocal[p.id] || st?.pending)
            const statusLabel = connected
              ? active
                ? 'Connected · Active'
                : 'Connected'
              : isPending
                ? 'Waiting for browser…'
                : null

            return (
              <div key={p.id} className="studio-section flex flex-col gap-2 rounded-xl p-2.5">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="font-medium text-ink">{p.title}</div>
                    {(st?.email || st?.account_label) && (
                      <div className="truncate text-[10px] text-neutral-400">
                        {st.email || st.account_label}
                      </div>
                    )}
                    <div className="text-[10px] text-neutral-500">{p.importHint}</div>
                  </div>
                  {statusLabel && (
                    <span
                      className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium whitespace-nowrap ${
                        connected
                          ? active
                            ? 'bg-emerald-500/15 text-emerald-400'
                            : 'bg-white/10 text-neutral-200'
                          : 'bg-amber-500/15 text-amber-300'
                      }`}
                    >
                      {connected ? (
                        <HugeiconsIcon icon={CheckmarkCircle02Icon} className="size-3" />
                      ) : (
                        <span className="size-1.5 animate-pulse rounded-full bg-amber-400" />
                      )}
                      {statusLabel}
                    </span>
                  )}
                </div>

                {st?.last_error && (
                  <div className="rounded-md border border-rose-500/25 bg-rose-500/10 px-2 py-1 text-[10.5px] text-rose-300">
                    {st.last_error}
                  </div>
                )}

                <div className="flex flex-wrap gap-1.5">
                  <GlassButton
                    size="sm"
                    material="tinted"
                    onClick={() => startOAuth(p.id)}
                    className="flex-1 bg-ink text-black"
                  >
                    {isPending ? 'Retry sign-in' : connected ? 'Re-auth' : 'Sign in'}
                  </GlassButton>
                  {connected && !active && (
                    <GlassButton
                      size="sm"
                      material="tinted"
                      onClick={() => activateOAuth(p.id, p.title)}
                      className="bg-go text-go-ink"
                    >
                      Use
                    </GlassButton>
                  )}
                  <GlassButton
                    size="sm"
                    material="tinted"
                    onClick={() => completeOAuth(p.id, true)}
                    className="bg-raised text-ink"
                    title={p.importHint}
                  >
                    {p.importLabel}
                  </GlassButton>
                  {connected && (
                    <GlassButton
                      size="sm"
                      material="tinted"
                      aria-label={`Disconnect ${p.title}`}
                      onClick={() =>
                        attempt(async () => {
                          await api.oauthDisconnect(p.id)
                          setPendingLocal((prev) => ({ ...prev, [p.id]: false }))
                          await fetchOAuthStatuses()
                          await refresh()
                          return `Disconnected ${p.title}.`
                        })
                      }
                      className="w-8 !px-0 bg-rose-600 text-[#fff]"
                    >
                      <HugeiconsIcon icon={Logout01Icon} />
                    </GlassButton>
                  )}
                </div>

                {authUrl[p.id] && !connected && (
                  <div className="flex gap-1.5">
                    <input
                      type="text"
                      value={paste[p.id] ?? ''}
                      onChange={(e) => setPaste((prev) => ({ ...prev, [p.id]: e.target.value }))}
                      placeholder="Paste callback URL or code"
                      className="studio-input h-8 flex-1 text-[11px]"
                    />
                    <GlassButton
                      size="sm"
                      material="tinted"
                      onClick={() => completeOAuth(p.id, false)}
                      className="bg-emerald-600 text-[#fff]"
                    >
                      Verify
                    </GlassButton>
                  </div>
                )}

                {p.id === 'google_gemini' && (
                  <div className="border-t border-white/8 pt-1.5">
                    <button
                      type="button"
                      onClick={() => setGoogleClientOpen((v) => !v)}
                      aria-expanded={googleClientOpen}
                      className="flex w-full cursor-pointer items-center justify-between text-[10.5px] font-medium text-neutral-400 hover:text-ink"
                    >
                      <span>Custom Google Client ID / Secret</span>
                      <span className="font-mono text-[10px]">
                        {oauthDetail.google_gemini?.has_client_secret ? 'Secret set · ' : ''}
                        {googleClientOpen ? 'Hide' : 'Edit'}
                      </span>
                    </button>
                    {googleClientOpen && (
                      <div className="mt-2 flex flex-col gap-1.5">
                        <input
                          type="text"
                          value={googleClientId}
                          onChange={(e) => setGoogleClientId(e.target.value)}
                          placeholder="Google OAuth Client ID"
                          autoComplete="off"
                          className="studio-input h-8 w-full font-mono text-[10.5px]"
                        />
                        <input
                          type="password"
                          value={googleClientSecret}
                          onChange={(e) => setGoogleClientSecret(e.target.value)}
                          placeholder={
                            oauthDetail.google_gemini?.has_client_secret
                              ? 'Secret saved (leave blank to keep)'
                              : 'Google OAuth Client Secret'
                          }
                          autoComplete="off"
                          className="studio-input h-8 w-full font-mono text-[10.5px]"
                        />
                        <input
                          type="text"
                          value={googleProjectId}
                          onChange={(e) => setGoogleProjectId(e.target.value)}
                          placeholder="GCP Project ID (optional)"
                          autoComplete="off"
                          className="studio-input h-8 w-full font-mono text-[10.5px]"
                        />
                        <GlassButton
                          size="sm"
                          material="tinted"
                          disabled={savingGoogleClient}
                          onClick={saveGoogleClient}
                          className="bg-raised text-ink"
                        >
                          {savingGoogleClient ? 'Saving…' : 'Save Google Client'}
                        </GlassButton>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
