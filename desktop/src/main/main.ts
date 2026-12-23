import { app, BrowserWindow, Menu, nativeTheme, screen, shell, WebContentsView } from 'electron';
import path from 'path';
import { IPC_CHANNELS } from '../shared/ipc-channels';
import {
  DesktopConfig,
  ShellViewMode,
  StackStatus,
  WindowBounds,
  WindowLayoutState,
} from '../shared/types';
import { readCompatFile } from './compat';
import { ConfigStore, isAllowedPanelUrl } from './config-store';
import { registerAllIpcHandlers } from './ipc/register-all';
import { buildApplicationMenu } from './menu';
import { RollingFileLogger } from './services/logger';
import { ProcessManager } from './services/process-manager';
import { DesktopUpdater } from './services/updater';
import { WorkspaceSetupService } from './services/workspace-setup';

const POLL_INTERVAL_MS = 2000;
const TOOLBAR_HEIGHT = 42;
const COMPACT_TOOLBAR_HEIGHT = 30;
const RETRY_DELAYS_MS = [1000, 2500, 5000];
const PURE_BLACK = '#000000';

let mainWindow: BrowserWindow | null = null;
let panelView: WebContentsView | null = null;
let panelAttached = false;

let configStore: ConfigStore;
let processManager: ProcessManager;
let updater: DesktopUpdater;
let workspaceSetup: WorkspaceSetupService;
let logger: RollingFileLogger;

let pollTimer: NodeJS.Timeout | null = null;
let boundsSaveTimer: NodeJS.Timeout | null = null;
let retryTimer: NodeJS.Timeout | null = null;

let currentViewMode: ShellViewMode = 'launcher';
let panelLoaded = false;
let panelFailureReason: string | null = null;
let loadedPanelUrl: string | null = null;
let retryAttempt = 0;
let consecutiveOfflinePolls = 0;
let autoFallbackTriggered = false;
let userRequestedNonPanel = false;
let lastReachable: boolean | null = null;
let isQuitting = false;
let isPolling = false;

function getDefaultWorkspaceDir(): string {
  return path.join(app.getPath('userData'), 'workspace', 'DroneLab');
}

function getActiveToolbarHeight(): number {
  const cfg = configStore.get();
  return cfg.sidebarCollapsed && currentViewMode === 'panel'
    ? COMPACT_TOOLBAR_HEIGHT
    : TOOLBAR_HEIGHT;
}

function sanitizeBoundsForDisplays(bounds: WindowBounds): Electron.Rectangle {
  const width = Math.max(980, Math.min(3840, Math.round(bounds.width || 1440)));
  const height = Math.max(660, Math.min(2400, Math.round(bounds.height || 920)));
  const displays = screen.getAllDisplays();
  const primary = screen.getPrimaryDisplay().workArea;

  if (typeof bounds.x === 'number' && typeof bounds.y === 'number') {
    const intersects = displays.some((d) => {
      const wa = d.workArea;
      const overlapX = Math.min(bounds.x! + width, wa.x + wa.width) - Math.max(bounds.x!, wa.x);
      const overlapY = Math.min(bounds.y! + height, wa.y + wa.height) - Math.max(bounds.y!, wa.y);
      return overlapX >= 120 && overlapY >= 120;
    });
    if (intersects) {
      return { x: Math.round(bounds.x), y: Math.round(bounds.y), width, height };
    }
  }

  const clampedW = Math.min(width, primary.width);
  const clampedH = Math.min(height, primary.height);
  return {
    x: Math.round(primary.x + (primary.width - clampedW) / 2),
    y: Math.round(primary.y + (primary.height - clampedH) / 2),
    width: clampedW,
    height: clampedH,
  };
}

function sendToShell(channel: string, payload: unknown): void {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send(channel, payload);
  }
}

function getLayoutState(): WindowLayoutState {
  const cfg = configStore.get();
  return {
    viewMode: currentViewMode,
    sidebarCollapsed: cfg.sidebarCollapsed,
    sidebarWidth: 0,
    panelLoaded,
    panelFailureReason,
  };
}

function emitLayoutState(): void {
  sendToShell(IPC_CHANNELS.WINDOW_LAYOUT_CHANGED, getLayoutState());
}

function clearRetryTimer(): void {
  if (retryTimer) {
    clearTimeout(retryTimer);
    retryTimer = null;
  }
}

function attachPanelViewIfNeeded(): void {
  if (!mainWindow || mainWindow.isDestroyed() || !panelView) return;
  if (!panelAttached) {
    mainWindow.contentView.addChildView(panelView);
    panelAttached = true;
  }
}

function detachPanelViewIfNeeded(): void {
  if (!mainWindow || mainWindow.isDestroyed() || !panelView) return;
  if (panelAttached) {
    try {
      mainWindow.contentView.removeChildView(panelView);
    } catch {
      // already detached
    }
    panelAttached = false;
  }
}

function layoutPanelView(): void {
  if (!mainWindow || mainWindow.isDestroyed() || !panelView) return;
  if (currentViewMode !== 'panel') {
    detachPanelViewIfNeeded();
    return;
  }
  attachPanelViewIfNeeded();
  const topOffset = getActiveToolbarHeight();
  const [contentW, contentH] = mainWindow.getContentSize();
  panelView.setBounds({
    x: 0,
    y: topOffset,
    width: Math.max(0, contentW),
    height: Math.max(0, contentH - topOffset),
  });
}

function setViewMode(mode: ShellViewMode, explicitUserAction = true): WindowLayoutState {
  currentViewMode = mode;
  if (explicitUserAction) {
    userRequestedNonPanel = mode !== 'panel';
    if (mode === 'panel') {
      autoFallbackTriggered = false;
      panelFailureReason = null;
    }
  }
  layoutPanelView();
  emitLayoutState();
  return getLayoutState();
}

function toggleCompactToolbar(collapsed?: boolean): WindowLayoutState {
  const cfg = configStore.get();
  const nextCollapsed = typeof collapsed === 'boolean' ? collapsed : !cfg.sidebarCollapsed;
  configStore.update({ sidebarCollapsed: nextCollapsed });
  layoutPanelView();
  emitLayoutState();
  return getLayoutState();
}

function createPanelView(): WebContentsView {
  const view = new WebContentsView({
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  view.setBackgroundColor(PURE_BLACK);

  view.webContents.setWindowOpenHandler(({ url }) => {
    if (isAllowedPanelUrl(url, configStore.get().profiles)) {
      void view.webContents.loadURL(url);
      return { action: 'deny' };
    }
    void shell.openExternal(url);
    return { action: 'deny' };
  });

  view.webContents.on('will-navigate', (event, url) => {
    if (!isAllowedPanelUrl(url, configStore.get().profiles)) {
      event.preventDefault();
      void shell.openExternal(url);
    }
  });

  view.webContents.on('did-finish-load', () => {
    clearRetryTimer();
    retryAttempt = 0;
    panelLoaded = true;
    panelFailureReason = null;
    layoutPanelView();
    emitLayoutState();
  });

  view.webContents.on(
    'did-fail-load',
    (_event, errorCode, errorDescription, validatedURL, isMainFrame) => {
      if (!isMainFrame || errorCode === -3) {
        return;
      }
      panelLoaded = false;
      const targetUrl = validatedURL || configStore.getPanelUrl();

      // Never interrupt the user if they switched to wizard or settings
      if (currentViewMode !== 'panel') {
        emitLayoutState();
        return;
      }

      if (retryAttempt < RETRY_DELAYS_MS.length) {
        const delay = RETRY_DELAYS_MS[retryAttempt];
        retryAttempt += 1;
        processManager.pushLog(
          'system',
          'warn',
          `Panel load failed (${errorDescription}). Retrying (${retryAttempt}/${RETRY_DELAYS_MS.length}) in ${delay}ms...`
        );
        clearRetryTimer();
        retryTimer = setTimeout(() => {
          if (panelView && !panelView.webContents.isDestroyed() && currentViewMode === 'panel') {
            void panelView.webContents.loadURL(targetUrl).catch(() => undefined);
          }
        }, delay);
        emitLayoutState();
        return;
      }

      retryAttempt = 0;
      panelFailureReason = `Could not load ${targetUrl} (${errorDescription || `code ${errorCode}`}).`;
      autoFallbackTriggered = true;
      setViewMode('launcher', false);
    }
  );

  return view;
}

async function openPanel(forceReload = false): Promise<boolean> {
  if (!mainWindow || mainWindow.isDestroyed()) return false;
  if (!panelView) {
    panelView = createPanelView();
  }

  const targetUrl = configStore.getPanelUrl();
  if (!isAllowedPanelUrl(targetUrl, configStore.get().profiles)) {
    panelFailureReason = `Blocked navigation to untrusted URL: ${targetUrl}`;
    setViewMode('launcher', false);
    return false;
  }

  clearRetryTimer();
  retryAttempt = 0;
  panelFailureReason = null;
  autoFallbackTriggered = false;
  userRequestedNonPanel = false;

  const needsLoad = forceReload || loadedPanelUrl !== targetUrl || !panelLoaded;
  setViewMode('panel', true);

  if (needsLoad) {
    loadedPanelUrl = targetUrl;
    panelLoaded = false;
    emitLayoutState();
    try {
      await panelView.webContents.loadURL(targetUrl);
    } catch {
      // Handled by did-fail-load listener
    }
  }
  return true;
}

async function openLauncher(): Promise<boolean> {
  clearRetryTimer();
  setViewMode('launcher', true);
  return true;
}

async function reloadPanel(): Promise<boolean> {
  if (!panelView || panelView.webContents.isDestroyed()) {
    return openPanel(true);
  }
  if (currentViewMode !== 'panel') {
    return openPanel(true);
  }
  panelView.webContents.reloadIgnoringCache();
  return true;
}

async function refreshStatusNow(): Promise<StackStatus> {
  const cfg = configStore.get();
  const profile = configStore.getActiveProfile();
  const { spec } = readCompatFile(cfg.repoPath);
  const status = await processManager.getStatus(cfg.repoPath, profile, spec.apiHealthPath);

  sendToShell(IPC_CHANNELS.RUNTIME_STATUS_EVENT, status);

  if (status.uiReachable) {
    consecutiveOfflinePolls = 0;
    const justCameOnline = lastReachable === false || lastReachable === null;

    // Only auto-open the studio from launcher (never yank user out of setup wizard or settings)
    if (
      currentViewMode === 'launcher' &&
      ((justCameOnline && !userRequestedNonPanel) || autoFallbackTriggered)
    ) {
      autoFallbackTriggered = false;
      void openPanel(loadedPanelUrl !== status.uiUrl || !panelLoaded);
    }
  } else {
    consecutiveOfflinePolls += 1;
    if (currentViewMode === 'panel' && consecutiveOfflinePolls >= 2) {
      panelLoaded = false;
      panelFailureReason =
        status.mode === 'cloud'
          ? `DroneLab Cloud (${status.uiUrl}) is currently unreachable. Check your internet connection.`
          : `Local DroneLab UI (${status.uiUrl}) stopped responding. Waiting for service recovery…`;
      autoFallbackTriggered = true;
      setViewMode('launcher', false);
    }
  }

  lastReachable = status.uiReachable;
  return status;
}

function startStatusPolling(): void {
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(() => {
    if (isPolling) return;
    isPolling = true;
    void refreshStatusNow().finally(() => {
      isPolling = false;
    });
  }, POLL_INTERVAL_MS);
}

function scheduleBoundsSave(): void {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  if (boundsSaveTimer) clearTimeout(boundsSaveTimer);
  boundsSaveTimer = setTimeout(() => {
    if (!mainWindow || mainWindow.isDestroyed()) return;
    if (mainWindow.isMinimized() || mainWindow.isFullScreen()) return;
    const b = mainWindow.getBounds();
    configStore.update({
      windowBounds: { x: b.x, y: b.y, width: b.width, height: b.height },
    });
  }, 350);
}

function refreshMenu(): void {
  const menu = buildApplicationMenu({
    getProfiles: () => configStore.get().profiles,
    getActiveProfileId: () => configStore.get().activeProfileId,
    onOpenPanel: () => void openPanel(false),
    onOpenLauncher: () => void openLauncher(),
    onOpenWizard: () => {
      setViewMode('wizard', true);
      sendToShell(IPC_CHANNELS.WINDOW_NAVIGATE_VIEW, 'wizard');
    },
    onOpenSettings: () => {
      setViewMode('settings', true);
      sendToShell(IPC_CHANNELS.WINDOW_NAVIGATE_VIEW, 'settings');
    },
    onStartLocalStack: () => {
      const cfg = configStore.get();
      void processManager
        .startLocalStack(cfg.repoPath, configStore.getActiveProfile())
        .then(() => refreshStatusNow());
    },
    onStopLocalStack: () => {
      void processManager.stopLocalStack().then(() => refreshStatusNow());
    },
    onReloadPanel: () => void reloadPanel(),
    onSyncRepo: () => {
      const cfg = configStore.get();
      void processManager
        .syncRepository(cfg.repoPath, cfg.repoBranch)
        .then(() => refreshStatusNow());
    },
    onToggleSidebar: () => {
      toggleCompactToolbar();
    },
    onSwitchProfile: (profileId) => {
      const updated = configStore.switchProfile(profileId);
      loadedPanelUrl = null;
      panelLoaded = false;
      autoFallbackTriggered = false;
      userRequestedNonPanel = false;
      refreshMenu();
      sendToShell(IPC_CHANNELS.WINDOW_LAYOUT_CHANGED, getLayoutState());
      sendToShell(IPC_CHANNELS.WINDOW_NAVIGATE_VIEW, currentViewMode);
      void refreshStatusNow();
      void updated;
    },
    onCheckUpdates: () => void updater.checkForUpdates(),
    onOpenLogsFolder: () => void shell.openPath(logger.getLogsDir()),
    onTogglePanelDevTools: () => panelView?.webContents.toggleDevTools(),
    getMainWindow: () => mainWindow,
  });
  Menu.setApplicationMenu(menu);
}

function createMainWindow(): BrowserWindow {
  const cfg = configStore.get();
  const safeBounds = sanitizeBoundsForDisplays(cfg.windowBounds);

  const win = new BrowserWindow({
    x: safeBounds.x,
    y: safeBounds.y,
    width: safeBounds.width,
    height: safeBounds.height,
    minWidth: 980,
    minHeight: 660,
    title: 'DroneLab',
    backgroundColor: PURE_BLACK,
    titleBarStyle: 'hiddenInset',
    trafficLightPosition: { x: 16, y: 13 },
    webPreferences: {
      preload: path.join(__dirname, '../preload/preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  mainWindow = win;
  panelView = createPanelView();
  panelAttached = false;

  win.webContents.setWindowOpenHandler(({ url }) => {
    void shell.openExternal(url);
    return { action: 'deny' };
  });

  const syncLayout = () => layoutPanelView();
  win.on('resize', () => {
    syncLayout();
    scheduleBoundsSave();
  });
  win.on('enter-full-screen', syncLayout);
  win.on('leave-full-screen', syncLayout);
  win.on('maximize', syncLayout);
  win.on('unmaximize', syncLayout);
  win.on('restore', syncLayout);

  win.on('move', () => {
    scheduleBoundsSave();
  });

  win.on('closed', () => {
    clearRetryTimer();
    panelAttached = false;
    panelView = null;
    mainWindow = null;
  });

  const shellHtml = path.join(__dirname, '../renderer/shell.html');
  void win.loadFile(shellHtml);

  win.webContents.once('did-finish-load', () => {
    emitLayoutState();
    sendToShell(IPC_CHANNELS.UPDATER_CHANGED, updater.getState());
    void refreshStatusNow();
  });

  return win;
}

const gotSingleInstanceLock = app.requestSingleInstanceLock();
if (!gotSingleInstanceLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    } else {
      createMainWindow();
    }
  });

  void app.whenReady().then(async () => {
    nativeTheme.themeSource = 'dark';

    logger = new RollingFileLogger({ logsDir: app.getPath('logs') });
    configStore = new ConfigStore(path.join(app.getPath('userData'), 'config.json'));
    processManager = new ProcessManager();
    workspaceSetup = new WorkspaceSetupService();
    updater = new DesktopUpdater(
      configStore.get().updateChannel,
      configStore.get().lastUpdateCheckAt
    );

    processManager.setLogListener((entry) => {
      logger.write(entry);
      sendToShell(IPC_CHANNELS.RUNTIME_LOG_EVENT, entry);
    });

    updater.subscribe((state) => {
      sendToShell(IPC_CHANNELS.UPDATER_CHANGED, state);
    });
    updater.setOnCheckRecorded((isoTimestamp) => {
      configStore.update({ lastUpdateCheckAt: isoTimestamp });
    });

    registerAllIpcHandlers({
      configStore,
      processManager,
      updater,
      workspaceSetup,
      logger,
      getMainWindow: () => mainWindow,
      getDefaultWorkspaceDir,
      openPanel: () => openPanel(false),
      openLauncher,
      reloadPanel,
      toggleSidebar: toggleCompactToolbar,
      setViewMode: (mode) => setViewMode(mode, true),
      refreshStatusNow,
      onConfigChanged: (cfg: DesktopConfig) => {
        refreshMenu();
        layoutPanelView();
        if (loadedPanelUrl && loadedPanelUrl !== configStore.getPanelUrl()) {
          loadedPanelUrl = null;
          panelLoaded = false;
        }
        void cfg;
      },
      sendToShell,
    });

    refreshMenu();
    createMainWindow();
    startStatusPolling();

    const cfg = configStore.get();
    const activeProfile = configStore.getActiveProfile();
    const initialStatus = await refreshStatusNow();

    if (
      activeProfile.mode === 'managed' &&
      cfg.autoStartLocalStack &&
      !initialStatus.uiReachable &&
      initialStatus.repoValid
    ) {
      processManager.pushLog('system', 'info', 'Auto-starting managed local DroneLab stack…');
      await processManager.startLocalStack(cfg.repoPath, activeProfile);
    }

    if (cfg.autoCheckUpdates) {
      setTimeout(() => void updater.checkForUpdates(), 3500);
    }

    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) {
        createMainWindow();
      } else {
        mainWindow?.show();
      }
    });
  });

  app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') {
      app.quit();
    }
  });

  app.on('before-quit', (event) => {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
    clearRetryTimer();
    if (boundsSaveTimer) {
      clearTimeout(boundsSaveTimer);
      boundsSaveTimer = null;
    }

    if (processManager && processManager.isManagingProcesses() && !isQuitting) {
      event.preventDefault();
      isQuitting = true;
      void processManager.stopLocalStack().finally(() => {
        app.quit();
      });
    }
  });
}
