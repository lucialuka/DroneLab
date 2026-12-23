import { useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import { CheckmarkCircle02Icon, Key01Icon, Logout01Icon } from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { GlassSelect } from '@/components/liquid-glass/glass-select'
import { api } from '@/lib/api'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import { useLuciaStore } from '@/store/useLuciaStore'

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

const OAUTH_PROVIDERS = [
  { id: 'openai_codex' as const, title: 'ChatGPT / Codex', importHint: '~/.codex/auth.json' },
  { id: 'google_gemini' as const, title: 'Google Gemini CLI', importHint: '~/.gemini/oauth_creds.json' },
]

type Tab = 'free' | 'byok' | 'oauth'

const message = (err: unknown) => (err instanceof Error ? err.message : String(err))

export function ConnectionSettings() {
  const aiStatus = useDroneLabStore((s) => s.aiStatus)
  const refreshAIStatus = useDroneLabStore((s) => s.refreshAIStatus)
  const refreshLucia = useLuciaStore((s) => s.refreshStatus)
  const setNotice = useLuciaStore((s) => s.setNotice)

  const [tab, setTab] = useState<Tab>(aiStatus.mode === 'byok' ? 'byok' : aiStatus.mode === 'oauth' ? 'oauth' : 'free')
  const [provider, setProvider] = useState('anthropic')
  const [key, setKey] = useState('')
  const [model, setModel] = useState('')
  const [baseUrl, setBaseUrl] = useState('')
  const [saving, setSaving] = useState(false)
  const [authUrl, setAuthUrl] = useState<Record<string, string>>({})
  const [paste, setPaste] = useState<Record<string, string>>({})

  const refresh = async () => {
    await refreshAIStatus()
    await refreshLucia()
  }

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
      return 'Using free Lucia.'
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
      if (res.fallback_mode) return 'No key for this provider yet.'
      return res.ok ? `Connection works (${res.model ?? provider}).` : res.error || res.message || 'Test failed.'
    })

  const startOAuth = (id: (typeof OAUTH_PROVIDERS)[number]['id']) =>
    attempt(async () => {
      const res = await api.oauthStart(id)
      const url = res.authorize_url || res.auth_url
      if (!url) return res.error || 'Could not start sign-in.'
      setAuthUrl((prev) => ({ ...prev, [id]: url }))
      window.open(url, '_blank', 'noopener,noreferrer')
      return res.loopback_active ? 'Finish signing in in your browser.' : 'Sign in, then paste the callback URL below.'
    })

  const completeOAuth = (id: (typeof OAUTH_PROVIDERS)[number]['id'], importLocal: boolean) =>
    attempt(async () => {
      const value = paste[id]?.trim() ?? ''
      const res = await api.oauthComplete(id, {
        callback_url: !importLocal && value.startsWith('http') ? value : undefined,
        code: !importLocal && value && !value.startsWith('http') ? value : undefined,
        import_local: importLocal,
      })
      if (!res.ok && !res.connected) return res.error || res.message || 'Sign-in failed.'
      setPaste((prev) => ({ ...prev, [id]: '' }))
      await refresh()
      return `Signed in${res.email ? ` as ${res.email}` : ''}.`
    })

  const freeNote = aiStatus.public_mode
    ? 'Free hosted Lucia combines Nemotron Ultra, Muse Ember and DeepSeek. It is rate limited, and keys stay on the server.'
    : 'Lucia is free without any key. Your messages and workspace details are sent through the DroneLab service to the model providers.'

  return (
    <div className="max-h-[55%] shrink-0 overflow-y-auto border-b border-white/10 bg-panel p-3 text-[12px]">
      {!aiStatus.public_mode && (
        <div className="mb-2.5 grid grid-cols-3 gap-0.5 rounded-lg bg-white/[0.06] p-0.5" role="tablist">
          {(
            [
              ['free', 'Free'],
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
              className={`h-7 cursor-pointer rounded-md text-[11px] font-medium ${
                tab === id ? 'bg-raised text-ink shadow-sm' : 'text-neutral-400'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      )}

      {(aiStatus.public_mode || tab === 'free') && (
        <div className="flex flex-col gap-2">
          <p className="leading-relaxed text-neutral-400">{freeNote}</p>
          {!aiStatus.public_mode && (
            <GlassButton size="sm" material="tinted" onClick={useFree} className="bg-ink text-black">
              Use free Lucia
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
            onValueChange={(v) => v && setProvider(v)}
            options={BYOK_PROVIDERS}
          />
          {aiStatus.providers?.[provider]?.configured && (
            <div className="flex items-center gap-1.5 text-[11px] text-emerald-400">
              <HugeiconsIcon icon={Key01Icon} className="size-3.5" />
              <span>Saved: {aiStatus.providers[provider].masked || 'configured'}</span>
            </div>
          )}
          <input
            type="password"
            value={key}
            onChange={(e) => setKey(e.target.value)}
            placeholder="Paste API key (stays on this Mac)"
            className="studio-input h-9 w-full"
          />
          <input
            type="text"
            value={model}
            onChange={(e) => setModel(e.target.value)}
            placeholder="Model (optional)"
            className="studio-input h-9 w-full"
          />
          {provider === 'ollama' && (
            <input
              type="text"
              value={baseUrl}
              onChange={(e) => setBaseUrl(e.target.value)}
              placeholder="http://127.0.0.1:11434/v1"
              className="studio-input h-9 w-full font-mono text-[11px]"
            />
          )}
          <div className="flex gap-2">
            <GlassButton size="sm" material="tinted" disabled={saving} onClick={saveKey} className="flex-1 bg-ink text-black">
              Save and use
            </GlassButton>
            <GlassButton size="sm" material="tinted" onClick={test} className="bg-raised text-white">
              Test
            </GlassButton>
          </div>
        </div>
      )}

      {!aiStatus.public_mode && tab === 'oauth' && (
        <div className="flex flex-col gap-2">
          {OAUTH_PROVIDERS.map((p) => {
            const connected = Boolean(aiStatus.oauth?.[p.id]?.connected)
            return (
              <div key={p.id} className="studio-section flex flex-col gap-2 rounded-xl p-2.5">
                <div className="flex items-center justify-between">
                  <span className="font-medium text-white">{p.title}</span>
                  {connected && (
                    <span className="flex items-center gap-1 text-[10px] text-emerald-400">
                      <HugeiconsIcon icon={CheckmarkCircle02Icon} className="size-3" />
                      Connected
                    </span>
                  )}
                </div>
                <div className="flex gap-2">
                  <GlassButton size="sm" material="tinted" onClick={() => startOAuth(p.id)} className="flex-1 bg-ink text-black">
                    Sign in
                  </GlassButton>
                  <GlassButton
                    size="sm"
                    material="tinted"
                    onClick={() => completeOAuth(p.id, true)}
                    className="bg-raised text-white"
                    title={`Import ${p.importHint}`}
                  >
                    Import
                  </GlassButton>
                  {connected && (
                    <GlassButton
                      size="sm"
                      material="tinted"
                      aria-label={`Disconnect ${p.title}`}
                      onClick={() =>
                        attempt(async () => {
                          await api.oauthDisconnect(p.id)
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
                {authUrl[p.id] && (
                  <div className="flex gap-1.5">
                    <input
                      type="text"
                      value={paste[p.id] ?? ''}
                      onChange={(e) => setPaste((prev) => ({ ...prev, [p.id]: e.target.value }))}
                      placeholder="Paste callback URL or code"
                      className="studio-input h-8 flex-1 text-[11px]"
                    />
                    <GlassButton size="sm" material="tinted" onClick={() => completeOAuth(p.id, false)} className="bg-emerald-600 text-[#fff]">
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
  )
}
