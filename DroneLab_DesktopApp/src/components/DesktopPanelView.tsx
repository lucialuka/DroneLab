import React, { useState, useEffect, useCallback } from 'react';
import {
  RotateCw,
  ExternalLink,
  Terminal,
  Copy,
  Check,
  SlidersHorizontal,
  Play,
} from 'lucide-react';
import {
  DEFAULT_LOCAL_PROFILES,
  DesktopBuildConfig,
  LocalProfile,
  isValidPort,
} from '../lib/desktopConfig';

interface DesktopPanelViewProps {
  config: DesktopBuildConfig;
  onUpdatePorts: (uiHost: string, uiPort: number, apiHost: string, apiPort: number) => void;
  onGoToBuilds: () => void;
}

type ProbeState = 'checking' | 'online' | 'offline';

export function DesktopPanelView({
  config,
  onUpdatePorts,
  onGoToBuilds,
}: DesktopPanelViewProps) {
  const [selectedProfileId, setSelectedProfileId] = useState<string>('local-default');
  const [uiHostInput, setUiHostInput] = useState<string>(config.uiHost);
  const [uiPortInput, setUiPortInput] = useState<string>(String(config.uiPort));
  const [apiHostInput, setApiHostInput] = useState<string>(config.apiHost);
  const [apiPortInput, setApiPortInput] = useState<string>(String(config.apiPort));
  const [portError, setPortError] = useState<string | null>(null);
  const [portSavedNotice, setPortSavedNotice] = useState<boolean>(false);

  const [uiProbe, setUiProbe] = useState<ProbeState>('checking');
  const [apiProbe, setApiProbe] = useState<ProbeState>('checking');
  const [viewMode, setViewMode] = useState<'auto' | 'iframe' | 'launcher'>('auto');
  const [iframeKey, setIframeKey] = useState<number>(0);
  const [copiedCmd, setCopiedCmd] = useState<boolean>(false);

  useEffect(() => {
    setUiHostInput(config.uiHost);
    setUiPortInput(String(config.uiPort));
    setApiHostInput(config.apiHost);
    setApiPortInput(String(config.apiPort));
  }, [config.uiHost, config.uiPort, config.apiHost, config.apiPort]);

  const panelUrl = `http://${config.uiHost}:${config.uiPort}`;
  const healthUrl = `http://${config.apiHost}:${config.apiPort}/api/health`;

  const probeLocalServices = useCallback(async () => {
    setUiProbe('checking');
    setApiProbe('checking');

    const checkUrl = async (url: string): Promise<ProbeState> => {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 1400);
      try {
        await fetch(url, { mode: 'no-cors', signal: controller.signal });
        return 'online';
      } catch {
        return 'offline';
      } finally {
        clearTimeout(timeout);
      }
    };

    const [uiRes, apiRes] = await Promise.all([checkUrl(panelUrl), checkUrl(healthUrl)]);
    setUiProbe(uiRes);
    setApiProbe(apiRes);
  }, [panelUrl, healthUrl]);

  useEffect(() => {
    void probeLocalServices();
  }, [probeLocalServices]);

  const handleSelectProfile = (profile: LocalProfile) => {
    setSelectedProfileId(profile.id);
    setPortError(null);
    setPortSavedNotice(false);
    onUpdatePorts(profile.uiHost, profile.uiPort, profile.apiHost, profile.apiPort);
  };

  const handleSaveCustomPorts = (e: React.FormEvent) => {
    e.preventDefault();
    const uiPortNum = Number(uiPortInput);
    const apiPortNum = Number(apiPortInput);
    const cleanUiHost = uiHostInput.trim() || '127.0.0.1';
    const cleanApiHost = apiHostInput.trim() || '127.0.0.1';

    if (!isValidPort(uiPortNum)) {
      setPortError('Studio UI port must be an integer between 1024 and 65535.');
      return;
    }
    if (!isValidPort(apiPortNum)) {
      setPortError('Backend API port must be an integer between 1024 and 65535.');
      return;
    }
    if (uiPortNum === apiPortNum) {
      setPortError('Studio UI port and Backend API port must be different.');
      return;
    }

    setPortError(null);
    setSelectedProfileId('custom');
    onUpdatePorts(cleanUiHost, uiPortNum, cleanApiHost, apiPortNum);
    setPortSavedNotice(true);
    setTimeout(() => setPortSavedNotice(false), 2500);
  };

  const handleCopyStartCmd = async () => {
    const cmd = 'git clone https://github.com/lucialuka/DroneLab.git && cd DroneLab && ./start.sh';
    try {
      await navigator.clipboard.writeText(cmd);
      setCopiedCmd(true);
      setTimeout(() => setCopiedCmd(false), 2000);
    } catch {
      // Clipboard blocked in non-HTTPS contexts
    }
  };

  const showLiveIframe = viewMode === 'iframe' || (viewMode === 'auto' && uiProbe === 'online');

  const statusText = (state: ProbeState) => {
    if (state === 'online') return { label: 'Reachable', cls: 'text-emerald-400' };
    if (state === 'checking') return { label: 'Probing…', cls: 'text-slate-400' };
    return { label: 'Not Running', cls: 'text-amber-400' };
  };

  const uiStatusInfo = statusText(uiProbe);
  const apiStatusInfo = statusText(apiProbe);

  return (
    <div className="space-y-6">
      {/* Intro & Live Port Summary Row */}
      <div className="flex flex-col xl:flex-row xl:items-end justify-between gap-4 pb-5 border-b border-white/[0.08]">
        <div className="space-y-1.5 max-w-2xl">
          <h1 className="text-2xl font-semibold tracking-tight text-white">
            Local Port Web Panel Shell
          </h1>
          <p className="text-sm text-slate-400 leading-relaxed">
            Wraps the local DroneLab Studio interface directly inside a native macOS window for
            Apple Silicon and Intel Macs, keeping physics, RL training, and future GitHub updates
            decoupled from the desktop installer.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <div
            role="group"
            aria-label="Shell preview mode"
            className="inline-flex items-center p-1 rounded-lg bg-[#111318] border border-white/[0.08]"
          >
            <button
              type="button"
              onClick={() => setViewMode('auto')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                viewMode === 'auto'
                  ? 'bg-[#1F2430] text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Auto Detect
            </button>
            <button
              type="button"
              onClick={() => setViewMode('iframe')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                viewMode === 'iframe'
                  ? 'bg-[#1F2430] text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Attach Live Port
            </button>
            <button
              type="button"
              onClick={() => setViewMode('launcher')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                viewMode === 'launcher'
                  ? 'bg-[#1F2430] text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Launcher View
            </button>
          </div>

          <button
            type="button"
            onClick={() => {
              void probeLocalServices();
              setIframeKey((k) => k + 1);
            }}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-medium bg-[#14171F] hover:bg-[#1C202B] text-slate-200 border border-white/[0.1] transition-colors whitespace-nowrap shrink-0"
          >
            <RotateCw className="h-3.5 w-3.5" />
            <span>Re-probe Ports</span>
          </button>
        </div>
      </div>

      {/* Main Split: macOS Desktop Window Frame + Port/Profile Inspector */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Authentic macOS Desktop Window Frame */}
        <section
          aria-label="macOS Desktop Window Preview"
          className="xl:col-span-8 rounded-xl bg-[#111318] border border-white/[0.09] overflow-hidden"
        >
          {/* macOS Title Bar (hiddenInset style) */}
          <div className="h-11 px-4 bg-[#14171F] border-b border-white/[0.08] flex items-center justify-between gap-4">
            <div className="flex items-center gap-2 shrink-0" aria-hidden="true">
              <span className="h-3 w-3 rounded-full bg-[#FF5F57]/90" />
              <span className="h-3 w-3 rounded-full bg-[#FEBC2E]/90" />
              <span className="h-3 w-3 rounded-full bg-[#28C840]/90" />
            </div>

            <div className="flex items-center gap-2 min-w-0 px-3 py-1 rounded-md bg-[#090A0D] border border-white/[0.08] text-xs font-mono text-slate-300 truncate">
              <span className="text-slate-500 shrink-0">Panel:</span>
              <span className="truncate" data-testid="active-panel-url">
                {panelUrl}
              </span>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => setIframeKey((k) => k + 1)}
                aria-label="Reload desktop panel frame"
                className="p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-white/[0.06] transition-colors"
              >
                <RotateCw className="h-3.5 w-3.5" />
              </button>
              <a
                href={panelUrl}
                target="_blank"
                rel="noreferrer"
                aria-label="Open local DroneLab URL in browser tab"
                className="p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-white/[0.06] transition-colors"
              >
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
            </div>
          </div>

          {/* Window Viewport Content */}
          {showLiveIframe ? (
            <div className="relative bg-[#060709] h-[540px]">
              <iframe
                key={`${panelUrl}-${iframeKey}`}
                src={panelUrl}
                title="DroneLab Local Web Panel"
                className="w-full h-full border-0 bg-[#060709]"
                sandbox="allow-same-origin allow-scripts allow-forms allow-downloads allow-modals"
              />
            </div>
          ) : (
            <div className="p-6 md:p-8 bg-[#090A0D] min-h-[540px] flex flex-col justify-between gap-6">
              <div className="space-y-6">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-5 border-b border-white/[0.08]">
                  <div className="flex items-center gap-4">
                    <img
                      src="/src/assets/images/dronelab_mac_icon_1797944273981.jpg"
                      alt="DroneLab Desktop Icon"
                      referrerPolicy="no-referrer"
                      className="h-12 w-12 rounded-xl object-cover border border-white/15 shrink-0"
                    />
                    <div>
                      <h2 className="text-lg font-semibold text-white">DroneLab Desktop Launcher</h2>
                      <p className="text-xs text-slate-400 mt-0.5">
                        v{config.version} · Waiting for local web panel on{' '}
                        <span className="font-mono text-slate-300">
                          {config.uiHost}:{config.uiPort}
                        </span>
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setViewMode('iframe')}
                    className="inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg text-xs font-medium bg-blue-600 hover:bg-blue-500 text-white transition-colors whitespace-nowrap shrink-0"
                  >
                    <Play className="h-3.5 w-3.5" />
                    <span>Attach Local Panel</span>
                  </button>
                </div>

                {/* Port Diagnostics Table (clean tabular rows, zero nested card sandwiches) */}
                <div className="divide-y divide-white/[0.07] border-y border-white/[0.07]">
                  <div className="py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-1.5 sm:gap-4 text-sm">
                    <div>
                      <div className="font-medium text-slate-200">Studio UI Web Panel</div>
                      <div className="text-xs text-slate-500">
                        Vite + React 19 + Three.js 3D viewport & keyboard override
                      </div>
                    </div>
                    <div className="text-left sm:text-right font-mono text-xs tabular-nums">
                      <div className="text-slate-200">{panelUrl}</div>
                      <div className={uiStatusInfo.cls}>{uiStatusInfo.label}</div>
                    </div>
                  </div>

                  <div className="py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-1.5 sm:gap-4 text-sm">
                    <div>
                      <div className="font-medium text-slate-200">Physics & RL FastAPI Engine</div>
                      <div className="text-xs text-slate-500">
                        6-DoF RK4 engine, PyTorch MPS/CPU online RL, WebSocket /ws/sim
                      </div>
                    </div>
                    <div className="text-left sm:text-right font-mono text-xs tabular-nums">
                      <div className="text-slate-200">{healthUrl}</div>
                      <div className={apiStatusInfo.cls}>{apiStatusInfo.label}</div>
                    </div>
                  </div>

                  <div className="py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-1.5 sm:gap-4 text-sm">
                    <div>
                      <div className="font-medium text-slate-200">Native macOS Binary Targets</div>
                      <div className="text-xs text-slate-500">
                        Electron shell packaged as signed or ad-hoc .dmg installers
                      </div>
                    </div>
                    <div className="text-left sm:text-right font-mono text-xs text-slate-300">
                      {config.architectures.join(' · ')}
                    </div>
                  </div>
                </div>

                {/* Quick Local Start Command */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs text-slate-400">
                    <span className="inline-flex items-center gap-1.5 font-medium text-slate-300">
                      <Terminal className="h-3.5 w-3.5 text-slate-500" />
                      Start DroneLab locally on macOS
                    </span>
                    <button
                      type="button"
                      onClick={handleCopyStartCmd}
                      className="inline-flex items-center gap-1.5 text-slate-400 hover:text-white transition-colors"
                    >
                      {copiedCmd ? (
                        <>
                          <Check className="h-3.5 w-3.5 text-emerald-400" />
                          <span className="text-emerald-400">Copied</span>
                        </>
                      ) : (
                        <>
                          <Copy className="h-3.5 w-3.5" />
                          <span>Copy command</span>
                        </>
                      )}
                    </button>
                  </div>
                  <pre className="p-3.5 rounded-lg bg-[#060709] border border-white/[0.08] font-mono text-xs text-slate-200 overflow-x-auto">
                    git clone https://github.com/lucialuka/DroneLab.git &amp;&amp; cd DroneLab
                    &amp;&amp; ./start.sh
                  </pre>
                </div>
              </div>

              <div className="pt-4 border-t border-white/[0.07] flex flex-wrap items-center justify-between gap-3 text-xs text-slate-400">
                <span>
                  Inside the compiled macOS .dmg app, selecting your DroneLab folder launches both
                  ports automatically.
                </span>
                <button
                  type="button"
                  onClick={onGoToBuilds}
                  className="text-blue-400 hover:text-blue-300 font-medium whitespace-nowrap"
                >
                  Configure .dmg Installer →
                </button>
              </div>
            </div>
          )}
        </section>

        {/* Right Column: Port Profiles & Custom Endpoint Configuration */}
        <aside className="xl:col-span-4 rounded-xl bg-[#111318] border border-white/[0.08] p-5 space-y-6">
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-white">Local Port Profiles</h2>
              <span className="text-xs font-mono text-slate-500">v1 schema</span>
            </div>

            <div className="space-y-2">
              {DEFAULT_LOCAL_PROFILES.map((profile) => {
                const isSelected =
                  selectedProfileId === profile.id ||
                  (config.uiPort === profile.uiPort && config.apiPort === profile.apiPort);
                return (
                  <button
                    key={profile.id}
                    type="button"
                    onClick={() => handleSelectProfile(profile)}
                    className={`w-full text-left p-3 rounded-lg border transition-colors ${
                      isSelected
                        ? 'bg-blue-600/12 border-blue-500/35 text-white'
                        : 'bg-[#0C0E13] border-white/[0.07] text-slate-300 hover:border-white/[0.16]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[13px] font-medium truncate">{profile.name}</span>
                      <span className="font-mono text-[11px] text-slate-400 shrink-0 tabular-nums">
                        :{profile.uiPort} / :{profile.apiPort}
                      </span>
                    </div>
                    <p className="text-xs text-slate-500 mt-1 leading-snug">
                      {profile.description}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          <form
            onSubmit={handleSaveCustomPorts}
            className="pt-5 border-t border-white/[0.08] space-y-4"
          >
            <div className="flex items-center gap-2 text-sm font-semibold text-white">
              <SlidersHorizontal className="h-4 w-4 text-slate-400" />
              <span>Custom Local Endpoint</span>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <label className="space-y-1.5 text-xs text-slate-400">
                <span>UI Host</span>
                <input
                  type="text"
                  value={uiHostInput}
                  onChange={(e) => setUiHostInput(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-[#090A0D] border border-white/[0.1] text-slate-100 font-mono text-xs focus:outline-none focus:border-blue-500"
                />
              </label>

              <label className="space-y-1.5 text-xs text-slate-400">
                <span>UI Port</span>
                <input
                  type="number"
                  min={1024}
                  max={65535}
                  value={uiPortInput}
                  onChange={(e) => setUiPortInput(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-[#090A0D] border border-white/[0.1] text-slate-100 font-mono text-xs tabular-nums focus:outline-none focus:border-blue-500"
                />
              </label>

              <label className="space-y-1.5 text-xs text-slate-400">
                <span>API Host</span>
                <input
                  type="text"
                  value={apiHostInput}
                  onChange={(e) => setApiHostInput(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-[#090A0D] border border-white/[0.1] text-slate-100 font-mono text-xs focus:outline-none focus:border-blue-500"
                />
              </label>

              <label className="space-y-1.5 text-xs text-slate-400">
                <span>API Port</span>
                <input
                  type="number"
                  min={1024}
                  max={65535}
                  value={apiPortInput}
                  onChange={(e) => setApiPortInput(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-[#090A0D] border border-white/[0.1] text-slate-100 font-mono text-xs tabular-nums focus:outline-none focus:border-blue-500"
                />
              </label>
            </div>

            {portError && (
              <p role="alert" className="text-xs text-red-400">
                {portError}
              </p>
            )}

            {portSavedNotice && (
              <p role="status" className="text-xs text-emerald-400">
                Saved local endpoint configuration.
              </p>
            )}

            <button
              type="submit"
              className="w-full py-2 px-4 rounded-lg text-xs font-medium bg-[#1C212E] hover:bg-[#252B3B] text-white border border-white/[0.1] transition-colors"
            >
              Save Local Ports
            </button>
          </form>
        </aside>
      </div>
    </div>
  );
}
