import React, { useState } from 'react';
import {
  RotateCcw,
  Copy,
  Check,
  Cpu,
  ArrowRight,
  Folder,
  ShieldCheck,
} from 'lucide-react';
import {
  DEFAULT_BUILD_CONFIG,
  DesktopBuildConfig,
  MacArch,
  SigningMode,
  UpdateChannel,
  ValidationErrors,
  buildLocalCommands,
  getMacArtifactFilenames,
  renderElectronBuilderYaml,
} from '../lib/desktopConfig';

interface BuildConfigViewProps {
  config: DesktopBuildConfig;
  errors: ValidationErrors;
  onChangeConfig: (patch: Partial<DesktopBuildConfig>) => void;
  downloadError: string | null;
}

const ARCH_OPTIONS: { id: MacArch; label: string; detail: string }[] = [
  { id: 'arm64', label: 'Apple Silicon (arm64)', detail: 'Native M1, M2, M3, M4 Macs' },
  { id: 'x64', label: 'Mac Intel (x64)', detail: 'Native Intel Core x86_64 Macs' },
  { id: 'universal', label: 'Universal Binary', detail: 'Combined fat .dmg (larger size)' },
];

export function BuildConfigView({
  config,
  errors,
  onChangeConfig,
  downloadError,
}: BuildConfigViewProps) {
  const [copiedYaml, setCopiedYaml] = useState(false);
  const [copiedBuildCmd, setCopiedBuildCmd] = useState(false);

  const artifacts = getMacArtifactFilenames(config);
  const yamlPreview = renderElectronBuilderYaml(config);
  const commands = buildLocalCommands(config);

  const toggleArch = (arch: MacArch) => {
    const exists = config.architectures.includes(arch);
    const next = exists
      ? config.architectures.filter((a) => a !== arch)
      : [...config.architectures, arch];
    onChangeConfig({ architectures: next });
  };

  const copyText = async (text: string, setter: (v: boolean) => void) => {
    try {
      await navigator.clipboard.writeText(text);
      setter(true);
      setTimeout(() => setter(false), 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-5 border-b border-white/[0.08]">
        <div className="space-y-1.5 max-w-2xl">
          <h1 className="text-2xl font-semibold tracking-tight text-white">
            macOS Installer Builds (.dmg)
          </h1>
          <p className="text-sm text-slate-400 leading-relaxed">
            Configure release version, target CPU architectures for Apple Silicon and Intel Macs,
            code signing, and auto-update channels. Use the header button to export the customized
            Electron project archive.
          </p>
        </div>

        <button
          type="button"
          onClick={() => onChangeConfig({ ...DEFAULT_BUILD_CONFIG })}
          className="inline-flex items-center justify-center gap-2 px-3.5 py-2 rounded-lg text-xs font-medium bg-[#14171F] hover:bg-[#1C202B] text-slate-200 border border-white/[0.1] transition-colors whitespace-nowrap shrink-0"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          <span>Reset Defaults</span>
        </button>
      </div>

      {downloadError && (
        <div
          role="alert"
          className="p-3.5 rounded-lg bg-red-950/40 border border-red-500/30 text-xs text-red-300"
        >
          {downloadError}
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left: Release Configuration Form */}
        <section
          aria-label="macOS build configuration"
          className="xl:col-span-7 rounded-xl bg-[#111318] border border-white/[0.08] p-6 space-y-6"
        >
          {/* Architecture Selection */}
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-white">Target macOS Architectures</h2>
              <span className="text-xs text-slate-500">macOS {config.minMacOS}+</span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              {ARCH_OPTIONS.map((opt) => {
                const checked = config.architectures.includes(opt.id);
                return (
                  <button
                    key={opt.id}
                    type="button"
                    role="checkbox"
                    aria-checked={checked}
                    onClick={() => toggleArch(opt.id)}
                    className={`p-3.5 rounded-lg border text-left transition-colors ${
                      checked
                        ? 'bg-blue-600/12 border-blue-500/40 text-white'
                        : 'bg-[#0C0E13] border-white/[0.08] text-slate-400 hover:border-white/[0.16]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <Cpu
                        className={`h-4 w-4 shrink-0 ${checked ? 'text-blue-400' : 'text-slate-600'}`}
                      />
                      <span className="text-[11px] font-mono">
                        {checked ? 'Selected' : 'Excluded'}
                      </span>
                    </div>
                    <div className="text-[13px] font-medium mt-2.5 text-slate-100">{opt.label}</div>
                    <div className="text-xs text-slate-500 mt-0.5">{opt.detail}</div>
                  </button>
                );
              })}
            </div>
            {errors.architectures && (
              <p role="alert" className="text-xs text-red-400">
                {errors.architectures}
              </p>
            )}
          </div>

          {/* Identity & Version Fields */}
          <div className="pt-5 border-t border-white/[0.08] grid grid-cols-1 sm:grid-cols-2 gap-4">
            <label className="space-y-1.5 text-xs text-slate-400">
              <span>Release Version (SemVer)</span>
              <input
                type="text"
                value={config.version}
                onChange={(e) => onChangeConfig({ version: e.target.value })}
                placeholder="1.2.1"
                className="w-full px-3 py-2 rounded-lg bg-[#090A0D] border border-white/[0.1] text-slate-100 font-mono text-xs tabular-nums focus:outline-none focus:border-blue-500"
              />
              {errors.version && <span className="block text-red-400">{errors.version}</span>}
            </label>

            <label className="space-y-1.5 text-xs text-slate-400">
              <span>Application Name</span>
              <input
                type="text"
                value={config.productName}
                onChange={(e) => onChangeConfig({ productName: e.target.value })}
                placeholder="DroneLab"
                className="w-full px-3 py-2 rounded-lg bg-[#090A0D] border border-white/[0.1] text-slate-100 text-xs focus:outline-none focus:border-blue-500"
              />
              {errors.productName && (
                <span className="block text-red-400">{errors.productName}</span>
              )}
            </label>

            <label className="space-y-1.5 text-xs text-slate-400">
              <span>macOS Bundle Identifier</span>
              <input
                type="text"
                value={config.appId}
                onChange={(e) => onChangeConfig({ appId: e.target.value })}
                placeholder="com.lucialuka.dronelab.desktop"
                className="w-full px-3 py-2 rounded-lg bg-[#090A0D] border border-white/[0.1] text-slate-100 font-mono text-xs focus:outline-none focus:border-blue-500"
              />
              {errors.appId && <span className="block text-red-400">{errors.appId}</span>}
            </label>

            <label className="space-y-1.5 text-xs text-slate-400">
              <span>Upstream Git Branch</span>
              <input
                type="text"
                value={config.repoBranch}
                onChange={(e) => onChangeConfig({ repoBranch: e.target.value })}
                placeholder="main"
                className="w-full px-3 py-2 rounded-lg bg-[#090A0D] border border-white/[0.1] text-slate-100 font-mono text-xs focus:outline-none focus:border-blue-500"
              />
              {errors.repoBranch && (
                <span className="block text-red-400">{errors.repoBranch}</span>
              )}
            </label>
          </div>

          {/* Signing & Update Channel */}
          <div className="pt-5 border-t border-white/[0.08] grid grid-cols-1 sm:grid-cols-2 gap-5">
            <div className="space-y-2">
              <span className="block text-xs text-slate-400">Release Channel</span>
              <div
                role="group"
                aria-label="Release channel"
                className="grid grid-cols-2 gap-1 p-1 rounded-lg bg-[#090A0D] border border-white/[0.08]"
              >
                {(['stable', 'beta'] as UpdateChannel[]).map((ch) => (
                  <button
                    key={ch}
                    type="button"
                    onClick={() => onChangeConfig({ updateChannel: ch })}
                    className={`py-1.5 px-3 rounded-md text-xs font-medium capitalize transition-colors ${
                      config.updateChannel === ch
                        ? 'bg-[#1D2230] text-white'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {ch}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-2">
              <span className="block text-xs text-slate-400">macOS Code Signing</span>
              <div
                role="group"
                aria-label="Code signing mode"
                className="grid grid-cols-2 gap-1 p-1 rounded-lg bg-[#090A0D] border border-white/[0.08]"
              >
                {(
                  [
                    { id: 'adhoc', label: 'Ad-Hoc Local' },
                    { id: 'developer-id', label: 'Developer ID' },
                  ] as { id: SigningMode; label: string }[]
                ).map((mode) => (
                  <button
                    key={mode.id}
                    type="button"
                    onClick={() => onChangeConfig({ signingMode: mode.id })}
                    className={`py-1.5 px-3 rounded-md text-xs font-medium transition-colors whitespace-nowrap ${
                      config.signingMode === mode.id
                        ? 'bg-[#1D2230] text-white'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {mode.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <label className="flex items-center justify-between gap-4 pt-4 border-t border-white/[0.08] cursor-pointer">
            <div>
              <div className="text-xs font-medium text-slate-200">
                Include macOS .zip update archives alongside .dmg
              </div>
              <div className="text-xs text-slate-500 mt-0.5">
                Required by electron-updater to deliver silent background updates from GitHub
                Releases.
              </div>
            </div>
            <input
              type="checkbox"
              checked={config.includeAutoUpdateZip}
              onChange={(e) => onChangeConfig({ includeAutoUpdateZip: e.target.checked })}
              className="h-4 w-4 rounded border-white/20 bg-[#090A0D] accent-blue-600 shrink-0"
            />
          </label>
        </section>

        {/* Right: Authentic DMG Installer Preview & Artifact Manifest */}
        <div className="xl:col-span-5 space-y-6">
          {/* DMG Installer Window Mockup */}
          <section
            aria-label="macOS DMG installer layout preview"
            className="rounded-xl bg-[#111318] border border-white/[0.08] overflow-hidden"
          >
            <div className="h-9 px-3.5 bg-[#161922] border-b border-white/[0.08] flex items-center justify-between">
              <div className="flex items-center gap-1.5" aria-hidden="true">
                <span className="h-2.5 w-2.5 rounded-full bg-[#FF5F57]/80" />
                <span className="h-2.5 w-2.5 rounded-full bg-[#FEBC2E]/80" />
                <span className="h-2.5 w-2.5 rounded-full bg-[#28C840]/80" />
              </div>
              <span className="text-[11px] font-medium text-slate-300 truncate">
                {config.productName || 'DroneLab'} {config.version}
              </span>
              <span className="w-8" aria-hidden="true" />
            </div>

            <div className="p-8 bg-[#0C0E13] flex items-center justify-center gap-8 sm:gap-12">
              <div className="flex flex-col items-center gap-2.5">
                <img
                  src="/src/assets/images/dronelab_mac_icon_1797944273981.jpg"
                  alt="DroneLab.app bundle icon"
                  referrerPolicy="no-referrer"
                  className="h-20 w-20 rounded-[18px] object-cover border border-white/15 shadow-lg"
                />
                <span className="text-xs font-medium text-slate-200">
                  {config.productName || 'DroneLab'}.app
                </span>
              </div>

              <ArrowRight className="h-6 w-6 text-slate-500 shrink-0" aria-hidden="true" />

              <div className="flex flex-col items-center gap-2.5">
                <div className="h-20 w-20 rounded-[18px] bg-[#161A24] border border-white/[0.1] flex items-center justify-center">
                  <Folder className="h-10 w-10 text-blue-400" />
                </div>
                <span className="text-xs font-medium text-slate-200">Applications</span>
              </div>
            </div>
          </section>

          {/* Artifact Output Table */}
          <section className="rounded-xl bg-[#111318] border border-white/[0.08] p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-white">Generated Output Artifacts</h2>
              <span className="text-xs font-mono text-slate-500 tabular-nums">
                {artifacts.length} target{artifacts.length === 1 ? '' : 's'}
              </span>
            </div>

            {artifacts.length === 0 ? (
              <p className="text-xs text-amber-400 py-3">
                Select at least one macOS architecture above to generate installers.
              </p>
            ) : (
              <div className="divide-y divide-white/[0.07] border-t border-white/[0.07]">
                {artifacts.map((art) => (
                  <div key={art.arch} className="py-3 space-y-1">
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="font-medium text-slate-200">{art.archLabel}</span>
                      <span className="font-mono text-slate-500">{art.arch}</span>
                    </div>
                    <div className="font-mono text-xs text-blue-300 truncate">{art.dmg}</div>
                    {art.zip && (
                      <div className="font-mono text-[11px] text-slate-500 truncate">
                        {art.zip} (auto-updater)
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}

            <div className="pt-3 border-t border-white/[0.07] flex items-center gap-2 text-xs text-slate-400">
              <ShieldCheck className="h-4 w-4 text-slate-500 shrink-0" />
              <span>
                {config.signingMode === 'developer-id'
                  ? 'Hardened Runtime enabled with build/entitlements.mac.plist for Apple Notarization.'
                  : 'Ad-hoc signing configured for immediate local macOS testing without Apple Developer fees.'}
              </span>
            </div>
          </section>
        </div>
      </div>

      {/* Generated electron-builder.yml & Local Build Command */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <section className="rounded-xl bg-[#111318] border border-white/[0.08] overflow-hidden">
          <div className="px-4 py-3 border-b border-white/[0.08] flex items-center justify-between">
            <span className="text-xs font-mono text-slate-300">desktop/electron-builder.yml</span>
            <button
              type="button"
              onClick={() => void copyText(yamlPreview, setCopiedYaml)}
              className="inline-flex items-center gap-1.5 text-xs text-slate-400 hover:text-white transition-colors"
            >
              {copiedYaml ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-400" />
                  <span className="text-emerald-400">Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  <span>Copy YAML</span>
                </>
              )}
            </button>
          </div>
          <pre className="p-4 text-xs font-mono text-slate-300 overflow-x-auto max-h-72 leading-relaxed">
            {yamlPreview}
          </pre>
        </section>

        <section className="rounded-xl bg-[#111318] border border-white/[0.08] p-5 flex flex-col justify-between gap-4">
          <div className="space-y-3">
            <h2 className="text-sm font-semibold text-white">One-Command macOS Build</h2>
            <p className="text-xs text-slate-400 leading-relaxed">
              Unzip the downloaded project on macOS and run the build script. It automatically
              generates <span className="font-mono text-slate-300">build/icon.icns</span> using
              macOS <span className="font-mono text-slate-300">sips</span> and{' '}
              <span className="font-mono text-slate-300">iconutil</span>, compiles TypeScript, and
              outputs both Apple Silicon and Intel <span className="font-mono text-slate-300">.dmg</span>{' '}
              installers into <span className="font-mono text-slate-300">release/</span>.
            </p>
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>macOS Terminal</span>
                <button
                  type="button"
                  onClick={() => void copyText(commands.buildSelected, setCopiedBuildCmd)}
                  className="inline-flex items-center gap-1.5 text-slate-400 hover:text-white transition-colors"
                >
                  {copiedBuildCmd ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-emerald-400" />
                      <span className="text-emerald-400">Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" />
                      <span>Copy</span>
                    </>
                  )}
                </button>
              </div>
              <pre className="p-3.5 rounded-lg bg-[#060709] border border-white/[0.08] font-mono text-xs text-slate-200 overflow-x-auto">
                {commands.buildSelected}
              </pre>
            </div>
          </div>

          <div className="pt-3 border-t border-white/[0.07] text-xs text-slate-500">
            Building without an Intel Mac? Push a git tag like{' '}
            <span className="font-mono text-slate-300">v{config.version}</span> to trigger the
            bundled GitHub Actions workflow on <span className="font-mono text-slate-300">macos-14</span>{' '}
            and <span className="font-mono text-slate-300">macos-13</span> runners.
          </div>
        </section>
      </div>
    </div>
  );
}
