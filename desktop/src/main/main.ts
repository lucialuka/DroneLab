import {
  app,
  BrowserWindow,
  dialog,
  ipcMain,
  IpcMainInvokeEvent,
  Menu,
  session,
  shell,
} from 'electron';
import os from 'os';
import path from 'path';
import { setTimeout as delay } from 'node:timers/promises';
import { pathToFileURL } from 'url';
import { IPC_CHANNELS } from '../shared/ipc-channels';
import { DesktopInfo, SimStatusSnapshot, StageId, ThemeName } from '../shared/types';
import { buildApplicationMenu } from './menu';
import { Engine } from './services/engine';
import { resolveEngineLayout } from './services/engine-paths';
import { RollingFileLogger } from './services/logger';
import { isAppUrl, isExternalUrl } from './services/navigation';
import { DesktopUpdater } from './services/updater';
import { SettingsStore } from './settings';
import { DroneLabTray } from './tray';

const SPLASH_FILE = path.join(__dirname, '..', 'renderer', 'splash.html');
const SPLASH_URL = pathToFileURL(SPLASH_FILE).toString();
const TRAY_ASSETS_DIR = path.join(__dirname, '..', 'assets', 'tray');
const BACKGROUND: Record<ThemeName, string> = { dark: '#000000', light: '#f3eee3' };
const PREPARE_UPDATE = '/api/rl/prepare-desktop-update';

let mainWindow: BrowserWindow | null = null;
let engine: Engine;
let settings: SettingsStore;
let logger: RollingFileLogger;
let updater: DesktopUpdater;
let tray: DroneLabTray | null = null;
let pendingStage: StageId | null = null;
let quitting = false;
let updatePromptOpen = false;
const smokeTest = process.env.DRONELAB_SMOKE_TEST === '1';

function log(level: 'info' | 'warn' | 'error', message: string, source: 'app' | 'updater' = 'app'): void {
  logger.write({ timestamp: new Date().toISOString(), source, level, message });
}

function dataDir(): string {
  const home = process.env.DRONELAB_HOME;
  if (!home) return path.join(os.homedir(), 'DroneLab_Workspace');
  if (home === '~' || home.startsWith('~/')) return path.resolve(os.homedir(), home.slice(2));
  return path.resolve(app.getPath('userData'), 'engine', home);
}

function applyTheme(theme: ThemeName): void {
  settings.update({ theme });
  mainWindow?.setBackgroundColor(BACKGROUND[theme]);
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send(IPC_CHANNELS.THEME_CHANGED_EVENT, theme);
  }
  tray?.refresh();
}

function withStageQuery(url: string, stage: StageId | null): string {
  if (!stage) return url;
  const target = new URL(url);
  target.searchParams.set('stage', stage);
  return target.toString();
}

async function showContent(): Promise<void> {
  const win = mainWindow;
  if (!win || win.isDestroyed()) return;
  const status = engine.getStatus();
  const current = win.webContents.getURL();
  try {
    if (status.state === 'ready' && status.url) {
      if (!current.startsWith(status.url)) {
        const stage = pendingStage;
        pendingStage = null;
        await win.loadURL(withStageQuery(status.url, stage));
      }
    } else if (!current.startsWith(SPLASH_URL)) {
      await win.loadURL(`${SPLASH_URL}?theme=${settings.get().theme}`);
    }
  } catch (err) {
    log('warn', `Window load interrupted: ${(err as Error).message}`);
  }
}

/** CI check for a packaged build: engine up, UI rendered, authenticated API reachable. */
async function runSmokeTest(): Promise<void> {
  const fail = (reason: string) => {
    console.error(`DRONELAB_SMOKE_FAILED ${reason}`);
    app.exit(1);
  };
  const deadline = setTimeout(() => fail('timed out'), 300_000);
  engine.onStatus((status) => {
    if (status.state === 'failed') fail(status.message ?? 'engine failed');
  });
  const probe = `(async () => {
    if (!document.getElementById('root')?.childElementCount) return 'no-ui';
    const res = await fetch('/api/lucia/status');
    return res.ok ? 'ok' : 'api-' + res.status;
  })()`;
  let last = 'engine not ready';
  for (let attempt = 0; attempt < 600; attempt++) {
    await new Promise((resolve) => setTimeout(resolve, 500));
    const { state, url } = engine.getStatus();
    const contents = mainWindow?.webContents;
    if (state !== 'ready' || !url || !contents?.getURL().startsWith(url) || contents.isLoading()) continue;
    last = await contents.executeJavaScript(probe).catch((err: Error) => err.message);
    if (last === 'ok') {
      // Give late render errors a moment to surface before declaring success.
      await new Promise((resolve) => setTimeout(resolve, 3000));
      last = await contents.executeJavaScript(probe);
      if (last !== 'ok') break;
      clearTimeout(deadline);
      console.log(`DRONELAB_SMOKE_OK ${url}`);
      app.quit();
      return;
    }
  }
  fail(last);
}

function createWindow(): void {
  const { windowBounds, theme } = settings.get();
  const win = new BrowserWindow({
    ...windowBounds,
    minWidth: 960,
    minHeight: 620,
    show: false,
    title: 'DroneLab',
    backgroundColor: BACKGROUND[theme],
    ...(process.platform === 'darwin'
      ? { titleBarStyle: 'hiddenInset' as const, trafficLightPosition: { x: 16, y: 18 } }
      : {}),
    webPreferences: {
      preload: path.join(__dirname, '..', 'preload', 'preload.js'),
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
      spellcheck: false,
    },
  });
  mainWindow = win;

  win.webContents.setWindowOpenHandler(({ url }) => {
    if (isExternalUrl(url)) void shell.openExternal(url);
    return { action: 'deny' };
  });
  win.webContents.on('will-navigate', (event, url) => {
    if (isAppUrl(url, engine.getStatus().url, SPLASH_URL)) return;
    event.preventDefault();
    if (isExternalUrl(url)) void shell.openExternal(url);
  });
  win.webContents.on('did-finish-load', () => {
    const { state, url } = engine.getStatus();
    if (pendingStage && state === 'ready' && url && win.webContents.getURL().startsWith(url)) {
      const stage = pendingStage;
      pendingStage = null;
      win.webContents.send(IPC_CHANNELS.NAVIGATE_STAGE_EVENT, stage);
    }
  });
  win.once('ready-to-show', () => win.show());
  win.on('show', () => tray?.refresh());
  win.on('hide', () => tray?.refresh());
  win.on('focus', () => tray?.refresh());
  win.on('blur', () => tray?.refresh());
  win.on('minimize', () => tray?.refresh());
  win.on('restore', () => tray?.refresh());
  win.on('enter-full-screen', () => win.webContents.send(IPC_CHANNELS.FULLSCREEN_EVENT, true));
  win.on('leave-full-screen', () => win.webContents.send(IPC_CHANNELS.FULLSCREEN_EVENT, false));
  win.on('close', () => {
    if (!win.isFullScreen() && !win.isMinimized()) settings.update({ windowBounds: win.getBounds() });
  });
  win.on('closed', () => {
    if (mainWindow === win) mainWindow = null;
    tray?.refresh();
  });
  void showContent();
}

function focusWindow(): void {
  if (process.platform === 'darwin' && app.isHidden()) app.show();
  if (!mainWindow) {
    createWindow();
    return;
  }
  if (mainWindow.isMinimized()) mainWindow.restore();
  mainWindow.show();
  mainWindow.focus();
  tray?.refresh();
}

function navigateStage(stage: StageId): void {
  const { state, url } = engine.getStatus();
  const win = mainWindow;
  if (win && !win.isDestroyed() && state === 'ready' && url && win.webContents.getURL().startsWith(url) && !win.webContents.isLoading()) {
    focusWindow();
    win.webContents.send(IPC_CHANNELS.NAVIGATE_STAGE_EVENT, stage);
    pendingStage = null;
    return;
  }
  pendingStage = stage;
  focusWindow();
}

async function runTrayEngineAction(label: string, fn: () => Promise<unknown>): Promise<void> {
  try {
    await fn();
    await tray?.refreshSimNow();
  } catch (err) {
    const message = (err as Error).message;
    log('error', `Menu bar action "${label}" failed: ${message}`);
    await dialog.showMessageBox({
      type: 'warning',
      message: `${label} failed`,
      detail: message,
    });
  }
}

function handle<T extends unknown[]>(
  channel: string,
  fn: (...args: T) => unknown
): void {
  ipcMain.handle(channel, (event: IpcMainInvokeEvent, ...args) => {
    const url = event.senderFrame?.url ?? '';
    if (!isAppUrl(url, engine.getStatus().url, SPLASH_URL)) {
      throw new Error('Untrusted sender');
    }
    return fn(...(args as T));
  });
}

function registerIpc(): void {
  handle(IPC_CHANNELS.APP_INFO, (): DesktopInfo => ({
    version: app.getVersion(),
    platform: process.platform,
    arch: process.arch,
    theme: settings.get().theme,
    fullscreen: mainWindow?.isFullScreen() ?? false,
  }));
  handle(IPC_CHANNELS.APP_SET_THEME, (theme: ThemeName) => applyTheme(theme === 'light' ? 'light' : 'dark'));
  handle(IPC_CHANNELS.APP_OPEN_LOGS, () => shell.openPath(logger.getLogsDir()).then(() => undefined));
  handle(IPC_CHANNELS.ENGINE_STATUS, () => engine.getStatus());
  handle(IPC_CHANNELS.ENGINE_RETRY, restartEngine);
}

function restartEngine(): void {
  const { status } = updater.getState();
  if (!quitting && status !== 'waiting' && status !== 'installing') void engine.restart();
}

async function checkForUpdates(interactive: boolean): Promise<void> {
  if (quitting || updatePromptOpen) return;
  const state = await updater.checkForUpdates();
  if (quitting) return;
  if (state.status === 'available') {
    updatePromptOpen = true;
    try {
      const { response } = await dialog.showMessageBox({
        type: 'info',
        message: `DroneLab ${state.availableVersion} is available`,
        detail: 'DroneLab will download the update, save your training progress, and restart.',
        buttons: ['Update and Restart', 'Later'],
        defaultId: 0,
        cancelId: 1,
      });
      if (response === 0) await installUpdate();
    } finally {
      updatePromptOpen = false;
    }
  } else if (interactive && state.status === 'up-to-date') {
    await dialog.showMessageBox({ type: 'info', message: 'DroneLab is up to date', detail: `Version ${state.shellVersion}` });
  } else if (interactive && state.status === 'error') {
    await dialog.showMessageBox({ type: 'warning', message: 'Could not check for updates', detail: state.errorMessage });
  }
}

async function installUpdate(): Promise<void> {
  while (!quitting && updater.getState().availableVersion) {
    let prepared = false;
    await updater.installUpdate(dataDir(), path.join(logger.getLogsDir(), 'dronelab-update.log'), async signal => {
      await session.defaultSession.cookies.flushStore();
      for (;;) {
        signal.throwIfAborted();
        const { state } = engine.getStatus();
        if (state === 'stopped' || state === 'failed') break;
        if (state === 'ready') {
          const { ready } = await engine.request<{ ready: boolean }>(PREPARE_UPDATE, {
            method: 'POST', timeoutMs: 120_000, signal,
          });
          if (ready) {
            prepared = true;
            break;
          }
        }
        await delay(3000, undefined, { signal });
      }
      session.defaultSession.flushStorageData();
    });
    const state = updater.getState();
    if (quitting || state.status !== 'error') return;
    if (prepared) {
      await engine.request(PREPARE_UPDATE, { method: 'DELETE' }).catch((err: Error) => log('warn', err.message, 'updater'));
    }
    const { response } = await dialog.showMessageBox({
      type: 'warning',
      message: 'Could not install the update',
      detail: state.errorMessage,
      buttons: ['Try Again', 'Later'],
      defaultId: 0,
      cancelId: 1,
    });
    if (response !== 0) return;
  }
}

function setupSessionSecurity(): void {
  const allowed = new Set(['clipboard-sanitized-write', 'fullscreen', 'pointerLock']);
  session.defaultSession.setPermissionRequestHandler((_wc, permission, callback) => callback(allowed.has(permission)));
}

async function bootstrap(): Promise<void> {
  logger = new RollingFileLogger({ logsDir: path.join(app.getPath('userData'), 'logs') });
  settings = new SettingsStore(path.join(app.getPath('userData'), 'settings.json'));

  engine = new Engine({
    layout: () =>
      resolveEngineLayout({
        packaged: app.isPackaged,
        resourcesPath: process.resourcesPath,
        desktopDir: path.resolve(__dirname, '..', '..'),
        envEngineDir: process.env.DRONELAB_ENGINE_DIR,
      }),
    workDir: path.join(app.getPath('userData'), 'engine'),
    preferredPort: () => settings.get().enginePort,
    log: (entry) => logger.write(entry),
    onToken: async (url, token) => {
      await session.defaultSession.cookies.set({
        url,
        name: 'dronelab_token',
        value: token,
        httpOnly: true,
        sameSite: 'strict',
      });
    },
  });
  engine.onStatus((status) => {
    if (status.state === 'ready' && status.url) {
      const enginePort = Number(new URL(status.url).port);
      if (enginePort !== settings.get().enginePort) settings.update({ enginePort });
    }
    log(status.state === 'failed' ? 'error' : 'info', `Engine ${status.state}${status.url ? ` at ${status.url}` : ''}`);
    mainWindow?.webContents.send(IPC_CHANNELS.ENGINE_STATUS_EVENT, status);
    tray?.refresh();
    void showContent();
  });

  updater = new DesktopUpdater(settings.get().updateChannel);
  updater.subscribe(state => {
    if (state.status === 'checking') settings.update({ lastCheckedAt: new Date().toISOString() });
    if (state.status === 'error') log('warn', state.errorMessage ?? 'Update failed', 'updater');
    mainWindow?.setProgressBar(state.status === 'downloading' ? (state.progressPercent ?? 0) / 100 : -1);
    tray?.refresh();
  });

  setupSessionSecurity();
  registerIpc();
  Menu.setApplicationMenu(
    buildApplicationMenu({
      onReload: () => mainWindow?.webContents.reload(),
      onRestartEngine: restartEngine,
      onCheckUpdates: () => void checkForUpdates(true),
      onOpenLogs: () => void shell.openPath(logger.getLogsDir()),
      onOpenData: () => void shell.openPath(dataDir()),
      getMainWindow: () => mainWindow,
    })
  );

  tray = new DroneLabTray({
    assetsDir: TRAY_ASSETS_DIR,
    getState: () => ({
      version: app.getVersion(),
      arch: process.arch,
      theme: settings.get().theme,
      engine: engine.getStatus(),
      update: {
        status: updater.getState().status,
        availableVersion: updater.getState().availableVersion,
        progressPercent: updater.getState().progressPercent,
      },
      windowVisible: Boolean(mainWindow && !mainWindow.isDestroyed() && mainWindow.isVisible() && !mainWindow.isMinimized()),
      windowFocused: Boolean(mainWindow && !mainWindow.isDestroyed() && mainWindow.isFocused()),
    }),
    pollSimStatus: async (): Promise<SimStatusSnapshot | null> => {
      try {
        const res = await engine.request<{ mode?: unknown; episode?: unknown; step?: unknown }>(
          '/api/rl/status',
          { timeoutMs: 2500 }
        );
        return {
          mode: typeof res.mode === 'string' ? res.mode : 'idle',
          episode: typeof res.episode === 'number' ? res.episode : undefined,
          step: typeof res.step === 'number' ? res.step : undefined,
        };
      } catch {
        return null;
      }
    },
    actions: {
      onShowWindow: focusWindow,
      onHideWindow: () => {
        if (mainWindow && !mainWindow.isDestroyed()) {
          if (process.platform === 'darwin' && mainWindow.isFullScreen()) app.hide();
          else mainWindow.hide();
        }
        tray?.refresh();
      },
      onReloadWindow: () => mainWindow?.webContents.reload(),
      onNavigateStage: navigateStage,
      onStartRL: () =>
        void runTrayEngineAction('Start Online RL', () =>
          engine.request('/api/rl/start', { method: 'POST', body: {}, timeoutMs: 20_000 })
        ),
      onPauseRL: () =>
        void runTrayEngineAction('Pause Training', () =>
          engine.request('/api/rl/pause', { method: 'POST' })
        ),
      onResumeRL: () =>
        void runTrayEngineAction('Resume Training', () =>
          engine.request('/api/rl/resume', { method: 'POST' })
        ),
      onStopRL: () =>
        void runTrayEngineAction('Stop Training', () =>
          engine.request('/api/rl/stop', { method: 'POST', timeoutMs: 12_000 })
        ),
      onPreviewSim: () =>
        void runTrayEngineAction('Physics Preview', () =>
          engine.request('/api/rl/sim/preview', { method: 'POST' })
        ),
      onTriggerIncident: () =>
        void runTrayEngineAction('Trigger Incident', () =>
          engine.request('/api/environments/incidents/trigger', { method: 'POST', body: {} })
        ),
      onSetTheme: applyTheme,
      onRestartEngine: restartEngine,
      onOpenData: () => void shell.openPath(dataDir()),
      onOpenLogs: () => void shell.openPath(logger.getLogsDir()),
      onCheckUpdates: () => void checkForUpdates(true),
      onInstallUpdate: () => void installUpdate(),
      onQuit: () => app.quit(),
    },
  });

  createWindow();
  log('info', `DroneLab ${app.getVersion()} (${process.platform}/${process.arch}) starting`);
  if (smokeTest) void runSmokeTest();
  void engine.start();
  if (process.argv.includes('--dronelab-update-failed')) {
    void dialog.showMessageBox({
      type: 'warning',
      message: 'Could not install the update',
      detail: 'The previous version is running. See dronelab-update.log in the logs folder for details.',
    });
  }
  if (app.isPackaged && !smokeTest) {
    setTimeout(() => void checkForUpdates(false), 15_000);
  }
}

if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on('second-instance', focusWindow);
  app.whenReady().then(bootstrap).catch((err) => {
    dialog.showErrorBox('DroneLab failed to start', String(err?.stack ?? err));
    app.exit(1);
  });
  app.on('activate', () => {
    if (app.isReady() && engine) focusWindow();
  });
  // Like other Mac apps, closing the window keeps DroneLab (and its engine) running until Quit.
  app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') app.quit();
  });
  app.on('before-quit', (event) => {
    if (quitting || !engine) return;
    event.preventDefault();
    quitting = true;
    tray?.destroy();
    tray = null;
    void (async () => {
      await updater?.cancelPendingInstall();
      await engine.stop();
    })().finally(() => app.quit());
  });
  for (const signal of ['SIGINT', 'SIGTERM'] as const) {
    process.on(signal, () => app.quit());
  }
}
