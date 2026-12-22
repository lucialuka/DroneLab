import React, { useEffect, useMemo, useState } from 'react';
import { Download, Menu } from 'lucide-react';
import {
  DEFAULT_BUILD_CONFIG,
  DesktopBuildConfig,
  hasValidationErrors,
  migrateStudioConfig,
  validateBuildConfig,
} from './lib/desktopConfig';
import { NavTab, Sidebar } from './components/Sidebar';
import { DesktopPanelView } from './components/DesktopPanelView';
import { BuildConfigView } from './components/BuildConfigView';
import { UpdateScaleView } from './components/UpdateScaleView';
import { SourceExplorerView } from './components/SourceExplorerView';
import { PackagingGuideView } from './components/PackagingGuideView';

const STORAGE_KEY = 'dronelab_desktop_studio_config_v1';

const TAB_TITLES: Record<NavTab, string> = {
  panel: 'Desktop Panel',
  builds: 'macOS Builds (.dmg)',
  updates: 'Update & Scale',
  source: 'Source Explorer',
  guide: 'Packaging Guide',
};

function loadPersistedConfig(): DesktopBuildConfig {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_BUILD_CONFIG;
    return migrateStudioConfig(JSON.parse(raw));
  } catch {
    return DEFAULT_BUILD_CONFIG;
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('panel');
  const [config, setConfig] = useState<DesktopBuildConfig>(loadPersistedConfig);
  const [mobileMenuOpen, setMobileMenuOpen] = useState<boolean>(false);
  const [downloading, setDownloading] = useState<boolean>(false);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(config));
    } catch {
      // Ignore storage quota errors
    }
  }, [config]);

  const errors = useMemo(() => validateBuildConfig(config), [config]);

  const handleUpdateConfig = (patch: Partial<DesktopBuildConfig>) => {
    setDownloadError(null);
    setConfig((prev) => ({ ...prev, ...patch }));
  };

  const handleUpdatePorts = (
    uiHost: string,
    uiPort: number,
    apiHost: string,
    apiPort: number
  ) => {
    handleUpdateConfig({ uiHost, uiPort, apiHost, apiPort });
  };

  const handleDownloadZip = async () => {
    if (hasValidationErrors(errors)) {
      setActiveTab('builds');
      setDownloadError('Resolve configuration errors before exporting the macOS project archive.');
      return;
    }
    setDownloading(true);
    setDownloadError(null);
    try {
      const res = await fetch('/api/bundle.zip', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      });
      if (!res.ok) {
        const body = (await res.json().catch(() => null)) as { error?: string } | null;
        throw new Error(body?.error || 'Failed to package macOS project archive.');
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = `DroneLab-Desktop-v${config.version}-macOS-project.zip`;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setDownloadError(err instanceof Error ? err.message : 'Download failed.');
    } finally {
      setDownloading(false);
    }
  };

  const archSummary = config.architectures.length > 0 ? config.architectures.join(' / ') : 'none';

  return (
    <div className="min-h-screen bg-[#090A0D] text-[#F1F3F5] flex">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        version={config.version}
        archSummary={archSummary}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Bar Contract: Breadcrumb on left, 1 primary CTA on right */}
        <header className="sticky top-0 z-30 h-16 px-4 sm:px-5 lg:px-8 bg-[#090A0D]/95 backdrop-blur border-b border-white/[0.08] flex items-center justify-between gap-3 sm:gap-6">
          <div className="flex items-center gap-2.5 sm:gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation menu"
              className="lg:hidden p-2 -ml-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-white/[0.06] transition-colors shrink-0"
            >
              <Menu className="h-5 w-5" />
            </button>

            <nav aria-label="Breadcrumb" className="flex items-center gap-2 text-sm min-w-0">
              <span className="hidden sm:inline text-slate-400 whitespace-nowrap shrink-0">
                DroneLab Desktop
              </span>
              <span className="hidden sm:inline text-slate-600" aria-hidden="true">
                /
              </span>
              <span className="font-medium text-white truncate">{TAB_TITLES[activeTab]}</span>
            </nav>
          </div>

          <button
            type="button"
            onClick={() => void handleDownloadZip()}
            disabled={downloading}
            className="inline-flex items-center gap-2 px-3.5 sm:px-4 py-2 rounded-lg text-xs font-medium bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white transition-colors whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-400"
          >
            <Download className="h-3.5 w-3.5 shrink-0" />
            <span className="sm:hidden">{downloading ? 'Packing…' : 'Download'}</span>
            <span className="hidden sm:inline">
              {downloading ? 'Packaging…' : 'Download macOS Project'}
            </span>
          </button>
        </header>

        <main className="flex-1 w-full max-w-[1320px] mx-auto px-5 lg:px-8 py-7">
          {activeTab === 'panel' && (
            <DesktopPanelView
              config={config}
              onUpdatePorts={handleUpdatePorts}
              onGoToBuilds={() => setActiveTab('builds')}
            />
          )}

          {activeTab === 'builds' && (
            <BuildConfigView
              config={config}
              errors={errors}
              onChangeConfig={handleUpdateConfig}
              downloadError={downloadError}
            />
          )}

          {activeTab === 'updates' && <UpdateScaleView config={config} />}

          {activeTab === 'source' && <SourceExplorerView />}

          {activeTab === 'guide' && <PackagingGuideView config={config} />}
        </main>
      </div>
    </div>
  );
}
