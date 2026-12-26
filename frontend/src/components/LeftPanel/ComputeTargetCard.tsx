import { useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  CheckmarkCircle02Icon,
  CpuIcon,
  Download01Icon,
  ServerStack01Icon,
  StopIcon,
} from '@hugeicons/core-free-icons'
import { GlassButton } from '@/components/liquid-glass'
import { CollapsibleSection, StepHeader } from './PanelPrimitives'
import type {
  ComputeExecutionTarget,
  HealthResponse,
  SSHConfig,
  SSHRemoteStatus,
} from '@/types/dronelab'

export interface ComputeTargetCardProps {
  target: ComputeExecutionTarget
  onTargetChange: (next: ComputeExecutionTarget) => void
  health: HealthResponse | null
  sshConfig: SSHConfig
  onSshConfigChange: (next: SSHConfig) => void
  sshStatus: SSHRemoteStatus
  sshBusy: boolean
  onTestConnect: () => Promise<void>
  onPullData: () => Promise<void>
  onStopRemote: () => Promise<void>
}

export function ComputeTargetCard({
  target,
  onTargetChange,
  health,
  sshConfig,
  onSshConfigChange,
  sshStatus,
  sshBusy,
  onTestConnect,
  onPullData,
  onStopRemote,
}: ComputeTargetCardProps) {
  const [showKeyPath, setShowKeyPath] = useState(false)
  const [configOpen, setConfigOpen] = useState(!sshStatus.connected)

  const localAccelLabel = health?.mps_available
    ? 'Apple Metal (MPS)'
    : health?.cuda_available
      ? 'NVIDIA CUDA'
      : 'Local CPU'

  return (
    <div className="studio-section flex flex-col gap-3 rounded-xl p-3">
      <StepHeader
        step={1}
        title="Compute Execution"
        badge={
          target === 'remote_ssh' ? (
            <span
              className={`rounded-full border px-2 py-0.5 font-mono text-[9.5px] font-semibold ${
                sshStatus.connected
                  ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                  : 'border-amber-500/35 bg-amber-500/12 text-amber-200'
              }`}
            >
              {sshStatus.connected ? '0% LOCAL' : 'REMOTE'}
            </span>
          ) : (
            <span className="rounded-full border border-white/12 bg-white/[0.05] px-2 py-0.5 font-mono text-[9.5px] text-muted">
              {health?.mps_available ? 'MPS' : health?.cuda_available ? 'CUDA' : 'CPU'}
            </span>
          )
        }
      />

      {/* Target Segmented Selector */}
      <div className="grid grid-cols-2 gap-1 rounded-xl border border-white/[0.09] bg-white/[0.03] p-1">
        <button
          type="button"
          onClick={() => onTargetChange('local')}
          className={`flex h-8 cursor-pointer items-center justify-center gap-1.5 rounded-lg text-[11.5px] font-medium transition-all ${
            target === 'local'
              ? 'bg-ink text-black shadow-xs'
              : 'text-muted hover:bg-white/[0.05] hover:text-ink'
          }`}
        >
          <HugeiconsIcon icon={CpuIcon} className="size-3.5" />
          Local Machine
        </button>
        <button
          type="button"
          onClick={() => onTargetChange('remote_ssh')}
          className={`flex h-8 cursor-pointer items-center justify-center gap-1.5 rounded-lg text-[11.5px] font-medium transition-all ${
            target === 'remote_ssh'
              ? 'bg-ink text-black shadow-xs'
              : 'text-muted hover:bg-white/[0.05] hover:text-ink'
          }`}
        >
          <HugeiconsIcon icon={ServerStack01Icon} className="size-3.5" />
          Remote SSH
        </button>
      </div>

      {target === 'local' ? (
        <div className="flex items-start gap-2 rounded-lg border border-white/[0.07] bg-white/[0.02] px-2.5 py-2 text-[11px] leading-snug text-muted">
          <HugeiconsIcon
            icon={CheckmarkCircle02Icon}
            className="mt-0.5 size-3.5 shrink-0 text-emerald-400"
          />
          <span>
            Running locally on <strong className="text-ink">{localAccelLabel}</strong>. Each task is
            capped to your drone&apos;s onboard NPU/GPU compute budget.
          </span>
        </div>
      ) : (
        <div className="flex flex-col gap-2.5">
          {/* Pure Remote Execution Guarantee Banner (Req #3) */}
          <div
            className={`rounded-lg border px-2.5 py-2 text-[11px] leading-snug ${
              sshStatus.connected
                ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-200'
                : 'border-cyan-500/30 bg-cyan-500/10 text-cyan-200'
            }`}
          >
            <div className="flex items-center justify-between gap-2 font-semibold">
              <span>
                {sshStatus.connected
                  ? `Connected · ${sshStatus.remote_gpu || sshConfig.host || 'Remote Host'}`
                  : 'Pure Remote SSH Mode'}
              </span>
              <span className="font-mono text-[9.5px] opacity-85">Zero local compute</span>
            </div>
            <p className="mt-1 text-[10.5px] opacity-90">
              100% of simulation &amp; RL training executes on the remote SSH machine. Telemetry,
              rollouts, and checkpoints stream back automatically.
            </p>
            {sshStatus.connected && (
              <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[9.5px] opacity-85">
                <span>Step {sshStatus.remote_step ?? 0}</span>
                <span>Frames {sshStatus.streamed_frames ?? 0}</span>
                <span>Imported {sshStatus.imported_transitions ?? 0} rows</span>
              </div>
            )}
          </div>

          {/* Connection Configuration (auto-collapses once connected to keep sidebar tidy) */}
          <CollapsibleSection
            title={sshConfig.host ? `${sshConfig.username || 'user'}@${sshConfig.host}` : 'SSH Host Credentials'}
            subtitle={sshStatus.connected ? 'Edit connection or GPU target' : 'Required to connect'}
            open={configOpen}
            onOpenChange={setConfigOpen}
          >
            <div className="grid grid-cols-3 gap-1.5">
              <label className="col-span-2 flex flex-col gap-0.5 text-[10px] text-muted">
                Host / IP
                <input
                  type="text"
                  value={sshConfig.host}
                  onChange={(e) => onSshConfigChange({ ...sshConfig, host: e.target.value })}
                  placeholder="gpu.example.com"
                  className="studio-input h-8 text-[11.5px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                Port
                <input
                  type="number"
                  value={sshConfig.port}
                  onChange={(e) =>
                    onSshConfigChange({ ...sshConfig, port: Number(e.target.value) || 22 })
                  }
                  className="studio-input h-8 font-mono text-[11.5px]"
                />
              </label>
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                Username
                <input
                  type="text"
                  value={sshConfig.username}
                  onChange={(e) => onSshConfigChange({ ...sshConfig, username: e.target.value })}
                  placeholder="ubuntu"
                  className="studio-input h-8 text-[11.5px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                Auth
                <select
                  value={sshConfig.auth_type ?? 'key'}
                  onChange={(e) =>
                    onSshConfigChange({
                      ...sshConfig,
                      auth_type: e.target.value as 'key' | 'password',
                    })
                  }
                  className="studio-input h-8 text-[11.5px]"
                >
                  <option value="key">Private Key</option>
                  <option value="password">Password</option>
                </select>
              </label>
            </div>

            {(sshConfig.auth_type ?? 'key') === 'key' ? (
              <div className="flex flex-col gap-1.5">
                <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                  Private Key (session-only, never logged)
                  <textarea
                    value={sshConfig.private_key ?? ''}
                    onChange={(e) =>
                      onSshConfigChange({ ...sshConfig, private_key: e.target.value })
                    }
                    placeholder="-----BEGIN OPENSSH PRIVATE KEY-----"
                    autoComplete="off"
                    spellCheck={false}
                    rows={3}
                    className="studio-textarea min-h-[72px] font-mono text-[10.5px]"
                  />
                </label>
                <button
                  type="button"
                  onClick={() => setShowKeyPath((v) => !v)}
                  className="self-start cursor-pointer text-[10px] text-faint underline-offset-2 hover:text-ink hover:underline"
                >
                  {showKeyPath ? 'Hide key file path' : 'Or specify key file path'}
                </button>
                {showKeyPath && (
                  <input
                    type="text"
                    value={sshConfig.key_path ?? ''}
                    onChange={(e) => onSshConfigChange({ ...sshConfig, key_path: e.target.value })}
                    placeholder="~/.ssh/id_ed25519"
                    className="studio-input h-8 font-mono text-[11px]"
                  />
                )}
              </div>
            ) : (
              <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                Password
                <input
                  type="password"
                  value={sshConfig.password ?? ''}
                  onChange={(e) => onSshConfigChange({ ...sshConfig, password: e.target.value })}
                  className="studio-input h-8 text-[11.5px]"
                />
              </label>
            )}

            <div className="grid grid-cols-3 gap-1.5">
              <label className="col-span-2 flex flex-col gap-0.5 text-[10px] text-muted">
                Remote Workspace
                <input
                  type="text"
                  value={sshConfig.remote_dir}
                  onChange={(e) => onSshConfigChange({ ...sshConfig, remote_dir: e.target.value })}
                  className="studio-input h-8 font-mono text-[10.5px]"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-[10px] text-muted">
                GPU IDs
                <input
                  type="text"
                  value={sshConfig.gpu_ids}
                  onChange={(e) => onSshConfigChange({ ...sshConfig, gpu_ids: e.target.value })}
                  placeholder="0"
                  className="studio-input h-8 font-mono text-[10.5px]"
                />
              </label>
            </div>
          </CollapsibleSection>

          {/* SSH Actions */}
          <div className="flex gap-1.5">
            <GlassButton
              size="sm"
              material="tinted"
              disabled={sshBusy || !sshConfig.host.trim()}
              onClick={() => void onTestConnect()}
              className="flex-1 bg-raised text-ink"
            >
              {sshBusy ? 'Probing…' : sshStatus.connected ? 'Re-Probe GPU' : 'Connect & Probe'}
            </GlassButton>
            <GlassButton
              size="sm"
              material="tinted"
              disabled={sshBusy || !sshStatus.connected}
              onClick={() => void onPullData()}
              className="bg-go text-go-ink"
              icon={<HugeiconsIcon icon={Download01Icon} />}
              iconPosition="start"
              title="Import latest simulation datasets & checkpoints from remote SSH machine"
            >
              Import Data
            </GlassButton>
            {sshStatus.running && (
              <GlassButton
                size="sm"
                material="tinted"
                disabled={sshBusy}
                aria-label="Stop remote SSH training"
                onClick={() => void onStopRemote()}
                className="w-8 !px-0 bg-[#FF453A] text-[#fff]"
              >
                <HugeiconsIcon icon={StopIcon} />
              </GlassButton>
            )}
          </div>

          {sshStatus.message && (
            <div className="rounded-lg bg-white/[0.03] px-2.5 py-1.5 font-mono text-[10px] text-muted">
              {sshStatus.message}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
