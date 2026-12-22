import React, { useState } from 'react';
import { Copy, Check } from 'lucide-react';
import { DesktopBuildConfig, buildLocalCommands } from '../lib/desktopConfig';

interface PackagingGuideViewProps {
  config: DesktopBuildConfig;
}

export function PackagingGuideView({ config }: PackagingGuideViewProps) {
  const [copiedStep, setCopiedStep] = useState<string | null>(null);
  const commands = buildLocalCommands(config);

  const copyCommand = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedStep(id);
      setTimeout(() => setCopiedStep(null), 1800);
    } catch {
      // ignore
    }
  };

  const steps = [
    {
      id: 'step-1',
      title: '01. Run DroneLab Local Services on macOS',
      detail:
        'DroneLab Desktop connects directly to your local Vite panel (port 5173) and FastAPI physics backend (port 8420). Clone github.com/lucialuka/DroneLab once and verify ./start.sh runs.',
      command: commands.startRepo,
    },
    {
      id: 'step-2',
      title: '02. Build Apple Silicon (arm64) & Mac Intel (x64) .dmg Installers',
      detail:
        'Unzip the exported DroneLab Desktop project on macOS (Node.js 20+) and run scripts/build-dmg.sh. Both native arm64 and x64 .dmg installers plus .zip update bundles are generated in release/.',
      command: commands.buildSelected,
    },
    {
      id: 'step-3',
      title: '03. First-Launch Gatekeeper Clear (Unsigned / Ad-Hoc Local Builds)',
      detail:
        'If you build without an Apple Developer ID certificate, clear macOS quarantine once after dragging DroneLab.app to /Applications, or supply MAC_CERTS + APPLE_ID secrets in GitHub Actions for automatic notarization.',
      command: `xattr -cr "/Applications/${config.productName}.app"`,
    },
    {
      id: 'step-4',
      title: '04. Ship Future DroneLab Releases Automatically',
      detail:
        'Commit the desktop/ folder and .github/workflows/release-macos-dmg.yml into github.com/lucialuka/DroneLab. Pushing any v* tag builds signed arm64 + x64 .dmg installers in parallel on macOS runners.',
      command: commands.releaseTag,
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-5 border-b border-white/[0.08]">
        <div className="space-y-1.5 max-w-2xl">
          <h1 className="text-2xl font-semibold tracking-tight text-white">
            macOS Packaging & Deployment Guide
          </h1>
          <p className="text-sm text-slate-400 leading-relaxed">
            End-to-end instructions for compiling, installing, notarizing, and updating DroneLab
            Desktop v{config.version} across Apple Silicon and Mac Intel hardware.
          </p>
        </div>

        <div className="text-xs font-mono text-slate-400 tabular-nums shrink-0">
          macOS {config.minMacOS}+ · {config.architectures.join(' / ')}
        </div>
      </div>

      <div className="divide-y divide-white/[0.08] border-y border-white/[0.08]">
        {steps.map((step) => (
          <article key={step.id} className="py-6 grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            <div className="lg:col-span-5 space-y-1.5">
              <h2 className="text-sm font-semibold text-white">{step.title}</h2>
              <p className="text-xs text-slate-400 leading-relaxed">{step.detail}</p>
            </div>

            <div className="lg:col-span-7 space-y-2">
              <div className="flex items-center justify-between text-xs text-slate-500">
                <span>macOS Shell</span>
                <button
                  type="button"
                  onClick={() => void copyCommand(step.id, step.command)}
                  className="inline-flex items-center gap-1.5 text-slate-400 hover:text-white transition-colors"
                >
                  {copiedStep === step.id ? (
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
                {step.command}
              </pre>
            </div>
          </article>
        ))}
      </div>

      {/* Hardware Compatibility Matrix */}
      <section className="rounded-xl bg-[#111318] border border-white/[0.08] p-5 space-y-3">
        <h2 className="text-sm font-semibold text-white">macOS Architecture Support Matrix</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-white/[0.08] text-slate-400">
                <th className="py-2 pr-4 font-medium">Mac Hardware</th>
                <th className="py-2 pr-4 font-medium">Installer Artifact</th>
                <th className="py-2 pr-4 font-medium">PyTorch Acceleration</th>
                <th className="py-2 font-medium">CI Runner</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.07] text-slate-300">
              <tr>
                <td className="py-3 pr-4 font-medium text-white">Apple Silicon (M1–M4)</td>
                <td className="py-3 pr-4 font-mono text-blue-300">
                  {config.productName}-{config.version}-arm64.dmg
                </td>
                <td className="py-3 pr-4">Apple Metal (MPS) + WebGL2</td>
                <td className="py-3 font-mono text-slate-400">macos-14</td>
              </tr>
              <tr>
                <td className="py-3 pr-4 font-medium text-white">Mac Intel (x86_64)</td>
                <td className="py-3 pr-4 font-mono text-blue-300">
                  {config.productName}-{config.version}-x64.dmg
                </td>
                <td className="py-3 pr-4">CPU PyTorch + Hardware WebGL2</td>
                <td className="py-3 font-mono text-slate-400">macos-13</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
