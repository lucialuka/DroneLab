import {
  Menu,
  MenuItemConstructorOptions,
  nativeImage,
  NativeImage,
  shell,
  Tray,
} from 'electron';
import fs from 'fs';
import path from 'path';
import { EngineStatus, SimStatusSnapshot, StageId, ThemeName, UpdateState } from '../shared/types';
import { RELEASES_BASE_URL } from './services/update-release';

export interface TrayViewState {
  version: string;
  arch: string;
  theme: ThemeName;
  engine: EngineStatus;
  sim: SimStatusSnapshot | null;
  update: Pick<UpdateState, 'status' | 'availableVersion' | 'progressPercent'>;
  windowVisible: boolean;
  windowFocused: boolean;
}

export interface TrayActions {
  onShowWindow: () => void;
  onHideWindow: () => void;
  onReloadWindow: () => void;
  onNavigateStage: (stage: StageId) => void;
  onStartRL: () => void;
  onPauseRL: () => void;
  onResumeRL: () => void;
  onStopRL: () => void;
  onPreviewSim: () => void;
  onTriggerIncident: () => void;
  onSetTheme: (theme: ThemeName) => void;
  onRestartEngine: () => void;
  onOpenData: () => void;
  onOpenLogs: () => void;
  onCheckUpdates: () => void;
  onInstallUpdate: () => void;
  onQuit: () => void;
}

const STAGE_ITEMS: Array<{ id: StageId; label: string }> = [
  { id: 'device', label: 'Device' },
  { id: 'world', label: 'World' },
  { id: 'train', label: 'Model' },
  { id: 'dataset', label: 'Dataset' },
];

const GITHUB_URL = 'https://github.com/lucialuka/DroneLab';
const SIM_POLL_INTERVAL_MS = 3000;

export function formatArchLabel(arch: string): string {
  if (arch === 'arm64') return 'Apple Silicon';
  if (arch === 'x64') return 'Intel';
  return arch;
}

export function formatTrayStatusLabel(engine: EngineStatus, sim: SimStatusSnapshot | null): string {
  switch (engine.state) {
    case 'starting':
      return 'Starting engine…';
    case 'restarting':
      return 'Restarting engine…';
    case 'failed':
      return 'Engine unavailable';
    case 'stopped':
      return 'Engine stopped';
    case 'ready': {
      const mode = sim?.mode ?? 'idle';
      if (mode === 'training') {
        return typeof sim?.episode === 'number' && sim.episode > 0
          ? `Engine ready · Training (Ep ${sim.episode})`
          : 'Engine ready · Training';
      }
      if (mode === 'paused') return 'Engine ready · Paused';
      if (mode === 'preview') return 'Engine ready · Preview';
      return 'Engine ready · Idle';
    }
  }
}

export function formatTrayTooltip(
  version: string,
  arch: string,
  engine: EngineStatus,
  sim: SimStatusSnapshot | null
): string {
  return `DroneLab ${version} (${formatArchLabel(arch)}) — ${formatTrayStatusLabel(engine, sim)}`;
}

/** Stable key so the context menu is rebuilt only when visible state changes. */
export function trayMenuSignature(state: TrayViewState): string {
  return JSON.stringify({
    v: state.version,
    a: state.arch,
    t: state.theme,
    es: state.engine.state,
    sm: state.sim?.mode ?? null,
    se: state.sim?.episode ?? null,
    us: state.update.status,
    uv: state.update.availableVersion ?? null,
    up: state.update.progressPercent ?? null,
    wv: state.windowVisible,
    wf: state.windowFocused,
  });
}

function updateMenuItem(state: TrayViewState, actions: TrayActions): MenuItemConstructorOptions {
  const { status, availableVersion, progressPercent } = state.update;
  if (status === 'checking') {
    return { label: 'Checking for Updates…', enabled: false };
  }
  if (status === 'downloading') {
    return { label: `Downloading Update (${progressPercent ?? 0}%)…`, enabled: false };
  }
  if (status === 'verifying') {
    return { label: 'Verifying Update…', enabled: false };
  }
  if (status === 'waiting') {
    return { label: 'Waiting to Save Training Progress…', enabled: false };
  }
  if (status === 'installing') {
    return { label: 'Installing Update…', enabled: false };
  }
  if (status === 'available' && availableVersion) {
    return { label: `Update to v${availableVersion}`, click: actions.onInstallUpdate };
  }
  return { label: 'Check for Updates…', click: actions.onCheckUpdates };
}

export function buildTrayMenuTemplate(
  state: TrayViewState,
  actions: TrayActions
): MenuItemConstructorOptions[] {
  const ready = state.engine.state === 'ready';
  const failed = state.engine.state === 'failed';
  const simMode = state.sim?.mode ?? 'idle';
  const isTraining = ready && simMode === 'training';
  const isPaused = ready && simMode === 'paused';
  const canStop = isTraining || isPaused;

  const primarySimItem: MenuItemConstructorOptions = isTraining
    ? { label: 'Pause Training', click: actions.onPauseRL }
    : isPaused
      ? { label: 'Resume Training', click: actions.onResumeRL }
      : { label: 'Start Online RL', enabled: ready, click: actions.onStartRL };

  const statusDot = ready ? '●' : failed ? '○' : '◐';

  const template: MenuItemConstructorOptions[] = [
    {
      label: `DroneLab v${state.version} · ${formatArchLabel(state.arch)}`,
      enabled: false,
    },
    {
      label: `${statusDot} ${formatTrayStatusLabel(state.engine, state.sim)}`,
      enabled: false,
    },
    { type: 'separator' },
    state.windowVisible && state.windowFocused
      ? { label: 'Hide DroneLab', click: actions.onHideWindow }
      : { label: 'Show DroneLab', click: actions.onShowWindow },
    {
      label: 'Stage',
      submenu: STAGE_ITEMS.map((item) => ({
        label: item.label,
        enabled: ready,
        click: () => actions.onNavigateStage(item.id),
      })),
    },
    { type: 'separator' },
    ...(failed
      ? [
          { label: 'Retry Engine', click: actions.onRestartEngine },
          { type: 'separator' as const },
        ]
      : [
          primarySimItem,
          { label: 'Stop Training', enabled: canStop, click: actions.onStopRL },
          {
            label: 'Physics Preview',
            enabled: ready && !isTraining && simMode !== 'preview',
            click: actions.onPreviewSim,
          },
          { label: 'Trigger Incident', enabled: ready, click: actions.onTriggerIncident },
          { type: 'separator' as const },
        ]),
    {
      label: 'Appearance',
      submenu: [
        {
          label: 'Dark',
          type: 'radio',
          checked: state.theme === 'dark',
          click: () => actions.onSetTheme('dark'),
        },
        {
          label: 'Light',
          type: 'radio',
          checked: state.theme === 'light',
          click: () => actions.onSetTheme('light'),
        },
      ],
    },
    { type: 'separator' },
    { label: 'Reload Window', enabled: state.windowVisible, click: actions.onReloadWindow },
    { label: 'Restart Engine', click: actions.onRestartEngine },
    { label: 'Open Data Folder', click: actions.onOpenData },
    { label: 'Open Logs Folder', click: actions.onOpenLogs },
    { type: 'separator' },
    updateMenuItem(state, actions),
    {
      label: 'Download Page',
      click: () => void shell.openExternal(RELEASES_BASE_URL),
    },
    {
      label: 'DroneLab on GitHub',
      click: () => void shell.openExternal(GITHUB_URL),
    },
    { type: 'separator' },
    { label: 'Quit DroneLab', accelerator: 'CmdOrCtrl+Q', click: actions.onQuit },
  ];

  return template;
}

/**
 * Loads 1x (18x18) and 2x (36x36) PNG buffers explicitly via addRepresentation
 * so Retina displays and packaged app.asar archives both render crisply.
 * macOS tints the template to match the effective menu bar appearance.
 */
export function loadTrayImage(assetsDir: string): NativeImage {
  const image = nativeImage.createEmpty();
  const file1x = path.join(assetsDir, 'trayTemplate.png');
  const file2x = path.join(assetsDir, 'trayTemplate@2x.png');
  if (fs.existsSync(file1x)) {
    image.addRepresentation({
      scaleFactor: 1,
      width: 18,
      height: 18,
      buffer: fs.readFileSync(file1x),
    });
  }
  if (fs.existsSync(file2x)) {
    image.addRepresentation({
      scaleFactor: 2,
      width: 36,
      height: 36,
      buffer: fs.readFileSync(file2x),
    });
  }
  image.setTemplateImage(true);
  return image;
}

export interface DroneLabTrayOptions {
  assetsDir: string;
  getState: () => Omit<TrayViewState, 'sim'>;
  pollSimStatus: () => Promise<SimStatusSnapshot | null>;
  actions: TrayActions;
}

export class DroneLabTray {
  private tray: Tray | null = null;
  private sim: SimStatusSnapshot | null = null;
  private lastSignature = '';
  private lastTooltip = '';
  private pollTimer: NodeJS.Timeout | null = null;
  private polling = false;
  private repollRequested = false;
  private destroyed = false;

  constructor(private readonly opts: DroneLabTrayOptions) {
    if (process.platform !== 'darwin') return;

    this.tray = new Tray(loadTrayImage(opts.assetsDir));

    this.refresh();
    this.syncPolling();
  }

  refresh(): void {
    if (this.destroyed || !this.tray) return;
    const base = this.opts.getState();
    if (base.engine.state !== 'ready') this.sim = null;
    const state: TrayViewState = { ...base, sim: this.sim };

    const tooltip = formatTrayTooltip(state.version, state.arch, state.engine, state.sim);
    if (tooltip !== this.lastTooltip) {
      this.lastTooltip = tooltip;
      this.tray.setToolTip(tooltip);
    }

    const signature = trayMenuSignature(state);
    if (signature !== this.lastSignature) {
      this.lastSignature = signature;
      const menu = Menu.buildFromTemplate(buildTrayMenuTemplate(state, this.opts.actions));
      this.tray.setContextMenu(menu);
    }

    this.syncPolling();
  }

  async refreshSimNow(): Promise<void> {
    if (this.destroyed || !this.tray) return;
    if (this.polling) {
      this.repollRequested = true;
      return;
    }
    if (this.opts.getState().engine.state !== 'ready') {
      if (this.sim !== null) {
        this.sim = null;
        this.refresh();
      }
      return;
    }
    this.polling = true;
    try {
      const next = await this.opts.pollSimStatus();
      if (!this.destroyed && this.opts.getState().engine.state === 'ready') {
        this.sim = next;
        this.refresh();
      }
    } finally {
      this.polling = false;
      if (this.repollRequested && !this.destroyed) {
        this.repollRequested = false;
        void this.refreshSimNow();
      }
    }
  }

  private syncPolling(): void {
    const shouldPoll = !this.destroyed && this.opts.getState().engine.state === 'ready';
    if (shouldPoll && !this.pollTimer) {
      void this.refreshSimNow();
      this.pollTimer = setInterval(() => void this.refreshSimNow(), SIM_POLL_INTERVAL_MS);
    } else if (!shouldPoll && this.pollTimer) {
      clearInterval(this.pollTimer);
      this.pollTimer = null;
    }
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    if (this.pollTimer) {
      clearInterval(this.pollTimer);
      this.pollTimer = null;
    }
    this.tray?.destroy();
    this.tray = null;
  }
}
