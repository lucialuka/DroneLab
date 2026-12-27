import { useCallback, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import { Key01Icon } from '@hugeicons/core-free-icons'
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
  { value: 'lucagate', label: 'LucaGate' },
  { value: 'ollama', label: 'Ollama / Custom' },
]

type Tab = 'free' | 'byok'

const message = (err: unknown) => (err instanceof Error ? err.message : String(err))

export function ConnectionSettings() {
  const aiStatus = useDroneLabStore((s) => s.aiStatus)
  const refreshAIStatus = useDroneLabStore((s) => s.refreshAIStatus)
  const luciaStatus = useLuciaStore((s) => s.status)
  const refreshLucia = useLuciaStore((s) => s.refreshStatus)
  const setNotice = useLuciaStore((s) => s.setNotice)

  const currentMode = aiStatus.mode as 'lucagate' | 'byok' | 'triad'
  const [tab, setTab] = useState<Tab>(currentMode === 'byok' ? 'byok' : 'free')
  const [provider, setProvider] = useState(() =>
    BYOK_PROVIDERS.some(({ value }) => value === aiStatus.active_provider)
      ? aiStatus.active_provider
      : 'anthropic',
  )
  const [key, setKey] = useState('')
  const [model, setModel] = useState('')
  const [baseUrl, setBaseUrl] = useState('')
  const [saving, setSaving] = useState(false)
  const [reconnecting, setReconnecting] = useState(false)
  const providerStatus = aiStatus.providers?.[provider]

  const selectProvider = (value: string | null) => {
    if (!value || value === provider) return
    setProvider(value)
    setKey('')
    setModel('')
    setBaseUrl('')
  }

  const refresh = useCallback(
    async (force = false) => {
      await refreshAIStatus()
      await refreshLucia(force)
    },
    [refreshAIStatus, refreshLucia],
  )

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
      await api.updateAIConfig({
        mode: 'lucagate',
        active_provider: 'lucagate',
      } as Parameters<typeof api.updateAIConfig>[0])
      await refresh(true)
      const st = useLuciaStore.getState().status
      return st?.reachable
        ? 'Connected to Default (LucaGate).'
        : `Switched to Default (LucaGate). ${st?.detail || 'Currently unreachable.'}`
    })

  const reconnectLucaGate = async () => {
    setReconnecting(true)
    await attempt(async () => {
      await refreshLucia(true)
      const st = useLuciaStore.getState().status
      if (st?.reachable) {
        const models = st.active_models?.length ? st.active_models.slice(0, 3).join(', ') : 'lucia'
        return `LucaGate connected (${models}).`
      }
      return st?.detail || 'LucaGate is still unreachable.'
    })
    setReconnecting(false)
  }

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
      await refresh(true)
      return 'Key saved. Lucia now uses your provider.'
    })
    setSaving(false)
  }

  const test = () =>
    attempt(async () => {
      const res = await api.testAI({ provider })
      if (res.fallback_mode) return res.error || 'No reachable key for this provider yet.'
      return res.ok ? `Connection works (${res.model ?? provider}).` : res.error || res.message || 'Test failed.'
    })

  const activeModels = luciaStatus?.active_models?.length ? luciaStatus.active_models : luciaStatus?.models ?? []

  const freeNote = aiStatus.public_mode
    ? 'Free hosted Lucia routes through LucaGate with no API key required. Limit: 1,000,000 tokens per minute.'
    : 'Default Lucia routes through LucaGate with no API key required. Bring-your-own-key (BYOK) and local Ollama stay optional.'

  return (
    <div className="max-h-[60%] shrink-0 overflow-y-auto border-b border-white/10 bg-panel p-3 text-[12px]">
      {!aiStatus.public_mode && (
        <div className="mb-2.5 grid grid-cols-2 gap-0.5 rounded-lg bg-white/[0.06] p-0.5" role="tablist">
          {(
            [
              ['free', 'Default (LucaGate)'],
              ['byok', 'BYOK (My key)'],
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
                    luciaStatus.reachable ? 'bg-emerald-400' : 'bg-amber-400'
                  }`}
                />
                <span>
                  {luciaStatus.reachable
                    ? luciaStatus.connection === 'local'
                      ? `Local LLM (${luciaStatus.active_models?.[0] ?? luciaStatus.provider})`
                      : `Connected (${luciaStatus.connection})`
                    : 'Offline — built-in local assistant active'}
                </span>
              </div>
              {luciaStatus.reachable && activeModels.length > 0 && (
                <div className="mt-1.5 flex flex-wrap gap-1">
                  {activeModels.slice(0, 4).map((m) => (
                    <span
                      key={m}
                      className="rounded-md bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-neutral-300"
                    >
                      {m}
                    </span>
                  ))}
                </div>
              )}
              {luciaStatus.detail && (
                <p className="mt-1 leading-snug text-neutral-400">{luciaStatus.detail}</p>
              )}
            </div>
          )}
          <p className="leading-relaxed text-neutral-400">{freeNote}</p>
          <div className="flex gap-2">
            {!aiStatus.public_mode && (
              <GlassButton size="sm" material="tinted" onClick={useFree} className="flex-1 bg-ink text-black">
                Use Default (LucaGate)
              </GlassButton>
            )}
            <GlassButton
              size="sm"
              material="tinted"
              disabled={reconnecting}
              onClick={reconnectLucaGate}
              className={`${aiStatus.public_mode ? 'w-full' : ''} bg-raised text-white`}
            >
              {reconnecting ? 'Checking…' : 'Test / Reconnect'}
            </GlassButton>
          </div>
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
                placeholder={
                  providerStatus?.base_url ||
                  (provider === 'lucagate'
                    ? 'https://lucialuka-lucagate.hf.space/v1'
                    : 'http://127.0.0.1:11434/v1')
                }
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
    </div>
  )
}
