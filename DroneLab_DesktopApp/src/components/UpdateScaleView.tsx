import React, { useEffect, useState, useCallback } from 'react';
import { RefreshCw, ExternalLink, Copy, Check, GitBranch, Layers } from 'lucide-react';
import { DesktopBuildConfig, buildLocalCommands } from '../lib/desktopConfig';

interface GitHubStatus {
  repoFullName: string;
  htmlUrl: string;
  description: string;
  defaultBranch: string;
  stars: number;
  openIssues: number;
  latestCommit: {
    sha: string;
    message: string;
    date: string;
    author: string;
  } | null;
  latestRelease: {
    tagName: string;
    name: string;
    publishedAt: string;
    assetsCount: number;
  } | null;
  fetchedAt: string;
  source: 'live' | 'cached' | 'fallback';
}

interface UpdateScaleViewProps {
  config: DesktopBuildConfig;
}

export function UpdateScaleView({ config }: UpdateScaleViewProps) {
  const [status, setStatus] = useState<GitHubStatus | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const loadStatus = useCallback(async (refresh = false) => {
    setLoading(true);
    try {
      const res = await fetch(`/api/github/status${refresh ? '?refresh=1' : ''}`);
      if (res.ok) {
        const data = (await res.json()) as GitHubStatus;
        setStatus(data);
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStatus(false);
  }, [loadStatus]);

  const commands = buildLocalCommands(config);

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1800);
    } catch {
      // ignore
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-5 border-b border-white/[0.08]">
        <div className="space-y-1.5 max-w-2xl">
          <h1 className="text-2xl font-semibold tracking-tight text-white">
            Scalable Updates & Release Lifecycle
          </h1>
          <p className="text-sm text-slate-400 leading-relaxed">
            Built for DroneLab v1.2.0 and every future release: decouples the rapidly evolving GitHub
            web panel and physics backend from the native macOS desktop shell.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => void loadStatus(true)}
            disabled={loading}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-medium bg-[#14171F] hover:bg-[#1C202B] text-slate-200 border border-white/[0.1] transition-colors whitespace-nowrap"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>Refresh GitHub Status</span>
          </button>
          <a
            href="https://github.com/lucialuka/DroneLab"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium bg-[#14171F] hover:bg-[#1C202B] text-slate-200 border border-white/[0.1] transition-colors whitespace-nowrap"
          >
            <span>Open Repo</span>
            <ExternalLink className="h-3.5 w-3.5" />
          </a>
        </div>
      </div>

      {/* Live Upstream Repository Summary */}
      <section className="rounded-xl bg-[#111318] border border-white/[0.08] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <GitBranch className="h-4 w-4 text-blue-400" />
            <span>Upstream Repository: {status?.repoFullName || 'lucialuka/DroneLab'}</span>
          </div>
          <span className="text-xs text-slate-500 font-mono">
            {loading
              ? 'Querying GitHub API…'
              : `Branch: ${status?.defaultBranch || 'main'} · Source: ${status?.source || 'live'}`}
          </span>
        </div>

        <p className="text-xs text-slate-400 leading-relaxed max-w-3xl">
          {status?.description ||
            'Open source 3D physics real world simulation and online Reinforcement Learning (RL) platform for training autonomous edge-AI models for drones and robotics.'}
        </p>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-4 border-t border-white/[0.07]">
          <div className="space-y-1">
            <div className="text-xs text-slate-500">Latest Upstream Commit</div>
            <div className="text-sm font-mono text-slate-100 tabular-nums">
              {status?.latestCommit ? status.latestCommit.sha : 'Synced on clone'}
            </div>
            <div className="text-xs text-slate-400 truncate">
              {status?.latestCommit?.message || 'Ready for git pull --ff-only'}
            </div>
          </div>

          <div className="space-y-1">
            <div className="text-xs text-slate-500">Published GitHub Release</div>
            <div className="text-sm font-mono text-slate-100 tabular-nums">
              {status?.latestRelease ? status.latestRelease.tagName : 'None yet (v1.2.0 ready)'}
            </div>
            <div className="text-xs text-slate-400">
              {status?.latestRelease
                ? `${status.latestRelease.assetsCount} release assets`
                : 'Push tag v1.2.0 to publish .dmg + .zip'}
            </div>
          </div>

          <div className="space-y-1">
            <div className="text-xs text-slate-500">Desktop Update Channel</div>
            <div className="text-sm font-mono text-slate-100">
              <span className="capitalize">{config.updateChannel}</span> · schema v
              {config.schemaVersion}
            </div>
            <div className="text-xs text-slate-400">
              Targets: {config.architectures.join(', ')}
            </div>
          </div>
        </div>
      </section>

      {/* Two-Layer Decoupled Update Strategy */}
      <section className="rounded-xl bg-[#111318] border border-white/[0.08] p-6 space-y-5">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-blue-400" />
          <h2 className="text-sm font-semibold text-white">Two-Layer Future-Proof Architecture</h2>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-white/[0.08] text-slate-400">
                <th className="py-2.5 pr-4 font-medium">Layer</th>
                <th className="py-2.5 pr-4 font-medium">What Changes in Future Versions</th>
                <th className="py-2.5 pr-4 font-medium">Update Mechanism</th>
                <th className="py-2.5 font-medium">Rebuild .dmg Required?</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.07] text-slate-300">
              <tr>
                <td className="py-3.5 pr-4 font-medium text-white whitespace-nowrap">
                  1. DroneLab Web & Physics
                </td>
                <td className="py-3.5 pr-4 text-slate-400">
                  New robots, 3D shaders, GIS terrain loaders, PyTorch RL algorithms, AI copilot
                  routes
                </td>
                <td className="py-3.5 pr-4 font-mono text-slate-200">
                  Launcher “Pull GitHub Updates” (git pull)
                </td>
                <td className="py-3.5 text-emerald-400 font-medium whitespace-nowrap">
                  No — instant reload
                </td>
              </tr>
              <tr>
                <td className="py-3.5 pr-4 font-medium text-white whitespace-nowrap">
                  2. macOS Desktop Shell
                </td>
                <td className="py-3.5 pr-4 text-slate-400">
                  Electron runtime upgrades, new macOS menus, IPC capabilities, Apple Silicon /
                  Intel entitlements
                </td>
                <td className="py-3.5 pr-4 font-mono text-slate-200">
                  electron-updater + GitHub Releases (.zip)
                </td>
                <td className="py-3.5 text-slate-300 whitespace-nowrap">
                  Automated via CI tag (v*)
                </td>
              </tr>
              <tr>
                <td className="py-3.5 pr-4 font-medium text-white whitespace-nowrap">
                  3. User Config & Profiles
                </td>
                <td className="py-3.5 pr-4 text-slate-400">
                  New ports, SSH remote hosts, multi-window layouts, custom Python venv paths
                </td>
                <td className="py-3.5 pr-4 font-mono text-slate-200">
                  migrateConfig() (schemaVersion: 1 → N)
                </td>
                <td className="py-3.5 text-emerald-400 font-medium whitespace-nowrap">
                  Zero breaking resets
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      {/* Release & Sync Commands */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="rounded-xl bg-[#111318] border border-white/[0.08] p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">Sync Local DroneLab Checkout</h3>
            <button
              type="button"
              onClick={() => void handleCopy('sync', commands.syncRepo)}
              className="inline-flex items-center gap-1.5 text-xs text-slate-400 hover:text-white transition-colors"
            >
              {copiedId === 'sync' ? (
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
          <p className="text-xs text-slate-400">
            Pulls the latest commits from <span className="font-mono">lucialuka/DroneLab</span>{' '}
            and refreshes frontend dependencies whenever <span className="font-mono">package.json</span>{' '}
            changes.
          </p>
          <pre className="p-3 rounded-lg bg-[#060709] border border-white/[0.08] font-mono text-xs text-slate-200 overflow-x-auto">
            {commands.syncRepo}
          </pre>
        </section>

        <section className="rounded-xl bg-[#111318] border border-white/[0.08] p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">Trigger Automated macOS .dmg Release</h3>
            <button
              type="button"
              onClick={() => void handleCopy('tag', commands.releaseTag)}
              className="inline-flex items-center gap-1.5 text-xs text-slate-400 hover:text-white transition-colors"
            >
              {copiedId === 'tag' ? (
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
          <p className="text-xs text-slate-400">
            Runs the bundled GitHub Actions matrix on Apple Silicon (<span className="font-mono">macos-14</span>)
            and Mac Intel (<span className="font-mono">macos-13</span>) runners and publishes both{' '}
            <span className="font-mono">.dmg</span> installers plus auto-update metadata.
          </p>
          <pre className="p-3 rounded-lg bg-[#060709] border border-white/[0.08] font-mono text-xs text-slate-200 overflow-x-auto">
            {commands.releaseTag}
          </pre>
        </section>
      </div>
    </div>
  );
}
