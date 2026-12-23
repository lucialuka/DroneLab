import {
  app,
  BrowserWindow,
  dialog,
  ipcMain,
  IpcMainInvokeEvent,
  Menu,
  nativeTheme,
  session,
  shell,
} from 'electron';
import os from 'os';
import path from 'path';
import { pathToFileURL } from 'url';
import { IPC_CHANNELS } from '../shared/ipc-channels';
import { DesktopInfo, ThemeName } from '../shared/types';
import { buildApplicationMenu } from './menu';
import { Engine } from './services/engine';
import { resolveEngineLayout } from './services/engine-paths';
import { RollingFileLogger } from './services/logger';
import { isAppUrl, isExternalUrl } from './services/navigation';
import { DesktopUpdater } from './services/updater';
import { SettingsStore } from './settings';

const SPLASH_FILE = path.join(__dirname, '..', 'renderer', 'splash.html');
const SPLASH_URL = pathToFileURL(SPLASH_FILE).toString();
const BACKGROUND: Record<ThemeName, string> = { dark: '#000000', light: '#f3eee3' };

let mainWindow: BrowserWindow | null = null;
let engine: Engine;
let settings: SettingsStore;
let logger: RollingFileLogger;
let updater: DesktopUpdater;
let quitting = false;
const smokeTest = process.env.DRONELAB_SMOKE_TEST === '1';

function log(level: 'info' | 'warn' | 'error', message: string, source: 'app' | 'updater' = 'app'): void {
  logger.write({ timestamp: new Date().toISOString(), source, level, message });
}

function dataDir(): string {
  return process.env.DRONELAB_HOME || path.join(os.homedir(), 'DroneLab_Workspace');
}

function applyTheme(theme: ThemeName): void {
  settings.update({ theme });
  nativeTheme.themeSource = theme;
  mainWindow?.setBackgroundColor(BACKGROUND[theme]);
}

async function showContent(): Promise<void> {
  const win = mainWindow;
  if (!win || win.isDestroyed()) return;
  const status = engine.getStatus();
  const current = win.webContents.getURL();
  try {
    if (status.state === 'ready' && status.url) {
      if (!current.startsWith(status.url)) await win.loadURL(status.url);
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
  win.once('ready-to-show', () => win.show());
  win.on('enter-full-screen', () => win.webContents.send(IPC_CHANNELS.FULLSCREEN_EVENT, true));
  win.on('leave-full-screen', () => win.webContents.send(IPC_CHANNELS.FULLSCREEN_EVENT, false));
  win.on('close', () => {
    if (!win.isFullScreen() && !win.isMinimized()) settings.update({ windowBounds: win.getBounds() });
  });
  win.on('closed', () => {
    if (mainWindow === win) mainWindow = null;
  });
  void showContent();
}

function focusWindow(): void {
  if (!mainWindow) {
    createWindow();
    return;
  }
  if (mainWindow.isMinimized()) mainWindow.restore();
  mainWindow.show();
  mainWindow.focus();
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
  handle(IPC_CHANNELS.ENGINE_RETRY, () => {
    void engine.restart();
  });
}

async function checkForUpdates(interactive: boolean): Promise<void> {
  const state = await updater.checkForUpdates();
  if (state.status === 'available' || state.status === 'downloaded') {
    const choice = await dialog.showMessageBox({
      type: 'info',
      message: `DroneLab ${state.availableVersion ?? ''} is available`,
      detail: `You have ${state.shellVersion}.`,
      buttons: [state.status === 'downloaded' ? 'Restart and Install' : 'Download', 'Later'],
      defaultId: 0,
      cancelId: 1,
    });
    if (choice.response !== 0) return;
    if (state.status === 'downloaded') {
      updater.installDownloadedUpdate(mainWindow);
    } else {
      await updater.downloadShellUpdate();
      if (updater.getState().status === 'downloaded') await checkForUpdates(true);
    }
  } else if (interactive) {
    await dialog.showMessageBox({ type: 'info', message: 'DroneLab is up to date', detail: `Version ${state.shellVersion}` });
  }
}

function setupSessionSecurity(): void {
  const allowed = new Set(['clipboard-sanitized-write', 'fullscreen', 'pointerLock']);
  session.defaultSession.setPermissionRequestHandler((_wc, permission, callback) => callback(allowed.has(permission)));
}

async function bootstrap(): Promise<void> {
  logger = new RollingFileLogger({ logsDir: path.join(app.getPath('userData'), 'logs') });
  settings = new SettingsStore(path.join(app.getPath('userData'), 'settings.json'));
  nativeTheme.themeSource = settings.get().theme;

  engine = new Engine({
    layout: () =>
      resolveEngineLayout({
        packaged: app.isPackaged,
        resourcesPath: process.resourcesPath,
        desktopDir: path.resolve(__dirname, '..', '..'),
        envEngineDir: process.env.DRONELAB_ENGINE_DIR,
      }),
    workDir: path.join(app.getPath('userData'), 'engine'),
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
    log(status.state === 'failed' ? 'error' : 'info', `Engine ${status.state}${status.url ? ` at ${status.url}` : ''}`);
    mainWindow?.webContents.send(IPC_CHANNELS.ENGINE_STATUS_EVENT, status);
    void showContent();
  });

  updater = new DesktopUpdater(settings.get().updateChannel, settings.get().lastCheckedAt);
  updater.setOnCheckRecorded((iso) => settings.update({ lastCheckedAt: iso }));

  setupSessionSecurity();
  registerIpc();
  Menu.setApplicationMenu(
    buildApplicationMenu({
      onReload: () => mainWindow?.webContents.reload(),
      onRestartEngine: () => void engine.restart(),
      onCheckUpdates: () => void checkForUpdates(true),
      onOpenLogs: () => void shell.openPath(logger.getLogsDir()),
      onOpenData: () => void shell.openPath(dataDir()),
      getMainWindow: () => mainWindow,
    })
  );

  createWindow();
  log('info', `DroneLab ${app.getVersion()} (${process.platform}/${process.arch}) starting`);
  if (smokeTest) void runSmokeTest();
  void engine.start();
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
    void engine.stop().finally(() => app.quit());
  });
  for (const signal of ['SIGINT', 'SIGTERM'] as const) {
    process.on(signal, () => app.quit());
  }
}
