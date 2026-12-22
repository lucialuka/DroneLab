import path from 'path';
import { app, BrowserWindow, dialog, ipcMain, Menu, shell } from 'electron';
import { ConfigStore, DesktopConfig } from './config-store';
import { ProcessManager } from './process-manager';
import { DesktopUpdater } from './updater';
import { buildMacMenu } from './menu';

let mainWindow: BrowserWindow | null = null;
let configStore: ConfigStore;
let processManager: ProcessManager;
let updater: DesktopUpdater;

const ALLOWED_LOCAL_HOSTS = new Set(['127.0.0.1', 'localhost', '::1']);

function isAllowedPanelUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl);
    return (
      (parsed.protocol === 'http:' || parsed.protocol === 'https:') &&
      ALLOWED_LOCAL_HOSTS.has(parsed.hostname)
    );
  } catch {
    return false;
  }
}

function getLauncherHtmlPath(): string {
  return path.join(__dirname, '..', 'renderer', 'launcher.html');
}

async function loadPanelOrLauncher(): Promise<void> {
  if (!mainWindow) return;
  const panelUrl = configStore.getPanelUrl();
  const reachable = await processManager.probeHttp(panelUrl, 1200);
  if (reachable) {
    await mainWindow.loadURL(panelUrl);
  } else {
    await mainWindow.loadFile(getLauncherHtmlPath());
  }
}

async function createMainWindow(): Promise<void> {
  const cfg = configStore.get();

  mainWindow = new BrowserWindow({
    width: cfg.windowBounds.width,
    height: cfg.windowBounds.height,
    minWidth: 1024,
    minHeight: 680,
    backgroundColor: '#090A0D',
    titleBarStyle: process.platform === 'darwin' ? 'hiddenInset' : 'default',
    trafficLightPosition: { x: 16, y: 16 },
    show: false,
    webPreferences: {
      preload: path.join(__dirname, '..', 'preload', 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webgl: true,
      backgroundThrottling: false,
    },
  });

  mainWindow.once('ready-to-show', () => {
    mainWindow?.show();
  });

  mainWindow.on('resize', () => {
    if (!mainWindow) return;
    const [width, height] = mainWindow.getSize();
    configStore.update({ windowBounds: { width, height } });
  });

  // Open non-localhost links in the user's default macOS browser
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (!isAllowedPanelUrl(url)) {
      void shell.openExternal(url);
      return { action: 'deny' };
    }
    return { action: 'allow' };
  });

  // If the local Vite server goes down while viewing the panel, gracefully return to Launcher
  mainWindow.webContents.on('did-fail-load', (_event, errorCode, _desc, validatedURL) => {
    if (errorCode === -3) return; // Ignore aborted reloads
    if (validatedURL && isAllowedPanelUrl(validatedURL)) {
      void mainWindow?.loadFile(getLauncherHtmlPath());
    }
  });

  await loadPanelOrLauncher();
}

function registerIpcHandlers(): void {
  ipcMain.handle('config:get', () => configStore.get());

  ipcMain.handle('config:update', (_event, patch: Partial<DesktopConfig>) => {
    const next = configStore.update(patch);
    updater.setChannel(next.updateChannel);
    return next;
  });

  ipcMain.handle('repo:choose-folder', async () => {
    if (!mainWindow) return null;
    const res = await dialog.showOpenDialog(mainWindow, {
      title: 'Select Local DroneLab Repository Folder',
      properties: ['openDirectory'],
    });
    if (res.canceled || res.filePaths.length === 0) return null;
    const repoPath = res.filePaths[0];
    configStore.update({ repoPath });
    return repoPath;
  });

  ipcMain.handle('runtime:status', async () => {
    return processManager.getStatus(configStore.get().repoPath, configStore.getActiveProfile());
  });

  ipcMain.handle('runtime:logs', () => processManager.getLogs());

  ipcMain.handle('runtime:start', async () => {
    return processManager.startLocalStack(
      configStore.get().repoPath,
      configStore.getActiveProfile()
    );
  });

  ipcMain.handle('runtime:stop', async () => {
    await processManager.stopLocalStack();
    return { ok: true };
  });

  ipcMain.handle('runtime:sync-repo', async () => {
    const cfg = configStore.get();
    return processManager.syncRepository(cfg.repoPath, cfg.repoBranch);
  });

  ipcMain.handle('window:open-panel', async () => {
    if (!mainWindow) return false;
    const panelUrl = configStore.getPanelUrl();
    const reachable = await processManager.probeHttp(panelUrl, 1800);
    if (!reachable) return false;
    await mainWindow.loadURL(panelUrl);
    return true;
  });

  ipcMain.handle('window:open-launcher', async () => {
    await mainWindow?.loadFile(getLauncherHtmlPath());
    return true;
  });

  ipcMain.handle('updater:state', () => updater.getState());
  ipcMain.handle('updater:check', () => updater.checkForUpdates());
  ipcMain.handle('updater:download', () => updater.downloadShellUpdate());
  ipcMain.handle('updater:install', () => updater.installDownloadedUpdate(mainWindow));
}

app.whenReady().then(async () => {
  configStore = new ConfigStore();
  processManager = new ProcessManager();
  updater = new DesktopUpdater(configStore.get().updateChannel);

  processManager.setLogListener((entry) => {
    mainWindow?.webContents.send('runtime:log', entry);
  });

  updater.subscribe((state) => {
    mainWindow?.webContents.send('updater:changed', state);
  });

  registerIpcHandlers();

  const menu = buildMacMenu({
    openPanel: () => void loadPanelOrLauncher(),
    openLauncher: () => void mainWindow?.loadFile(getLauncherHtmlPath()),
    reloadPanel: () => mainWindow?.webContents.reload(),
    startLocalStack: () =>
      void processManager.startLocalStack(
        configStore.get().repoPath,
        configStore.getActiveProfile()
      ),
    stopLocalStack: () => void processManager.stopLocalStack(),
    checkUpdates: () => void updater.checkForUpdates(),
  });
  Menu.setApplicationMenu(menu);

  await createMainWindow();

  if (configStore.get().autoCheckUpdates) {
    void updater.checkForUpdates();
  }

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      void createMainWindow();
    }
  });
});

app.on('before-quit', async () => {
  await processManager.stopLocalStack();
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});
