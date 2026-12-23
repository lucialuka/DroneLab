import { contextBridge, ipcRenderer, IpcRendererEvent } from 'electron';
import type {
  CompatReport,
  DependencyCheckResult,
  DesktopConfig,
  DroneLabDesktopBridge,
  RuntimeLogEntry,
  ShellViewMode,
  StackStatus,
  SyncRepoResult,
  UpdateState,
  WindowLayoutState,
  WorkspaceSetupProgress,
} from '../shared/types';

/**
 * IMPORTANT: Electron sandboxed preload scripts (`sandbox: true`) cannot
 * `require()` relative local modules at runtime. Keep channel strings inlined
 * here so the compiled `dist/preload/preload.js` only imports `electron`.
 *
 * Parity with `src/shared/ipc-channels.ts` is enforced by `test/desktop.test.ts`.
 */
const IPC_CHANNELS = {
  CONFIG_GET: 'config:get',
  CONFIG_UPDATE: 'config:update',
  PROFILE_SWITCH: 'profile:switch',
  REPO_CHOOSE_FOLDER: 'repo:choose-folder',

  RUNTIME_STATUS: 'runtime:status',
  RUNTIME_LOGS: 'runtime:logs',
  RUNTIME_START: 'runtime:start',
  RUNTIME_STOP: 'runtime:stop',
  RUNTIME_SYNC_REPO: 'runtime:sync-repo',
  RUNTIME_LOG_EVENT: 'runtime:log',
  RUNTIME_STATUS_EVENT: 'runtime:status-changed',

  WORKSPACE_CHECK_DEPS: 'workspace:check-deps',
  WORKSPACE_SETUP_START: 'workspace:setup-start',
  WORKSPACE_SETUP_CANCEL: 'workspace:setup-cancel',
  WORKSPACE_SETUP_PROGRESS: 'workspace:setup-progress',

  WINDOW_OPEN_PANEL: 'window:open-panel',
  WINDOW_OPEN_LAUNCHER: 'window:open-launcher',
  WINDOW_RELOAD_PANEL: 'window:reload-panel',
  WINDOW_TOGGLE_SIDEBAR: 'window:toggle-sidebar',
  WINDOW_SET_VIEW_MODE: 'window:set-view-mode',
  WINDOW_OPEN_LOGS_FOLDER: 'window:open-logs-folder',
  WINDOW_OPEN_EXTERNAL: 'window:open-external',
  WINDOW_LAYOUT_CHANGED: 'window:layout-changed',
  WINDOW_NAVIGATE_VIEW: 'window:navigate-view',

  UPDATER_STATE: 'updater:state',
  UPDATER_CHECK: 'updater:check',
  UPDATER_DOWNLOAD: 'updater:download',
  UPDATER_INSTALL: 'updater:install',
  UPDATER_OPEN_RELEASES: 'updater:open-releases',
  UPDATER_CHANGED: 'updater:changed',
  COMPAT_CHECK: 'compat:check',
} as const;

function subscribe<T>(channel: string, handler: (payload: T) => void): () => void {
  const listener = (_evt: IpcRendererEvent, payload: T) => handler(payload);
  ipcRenderer.on(channel, listener);
  return () => ipcRenderer.removeListener(channel, listener);
}

const bridge: DroneLabDesktopBridge = {
  getConfig: () => ipcRenderer.invoke(IPC_CHANNELS.CONFIG_GET) as Promise<DesktopConfig>,
  updateConfig: (patch) =>
    ipcRenderer.invoke(IPC_CHANNELS.CONFIG_UPDATE, patch) as Promise<DesktopConfig>,
  switchProfile: (profileId) =>
    ipcRenderer.invoke(IPC_CHANNELS.PROFILE_SWITCH, profileId) as Promise<DesktopConfig>,
  chooseRepoFolder: () =>
    ipcRenderer.invoke(IPC_CHANNELS.REPO_CHOOSE_FOLDER) as Promise<string | null>,

  getRuntimeStatus: () => ipcRenderer.invoke(IPC_CHANNELS.RUNTIME_STATUS) as Promise<StackStatus>,
  getRuntimeLogs: () => ipcRenderer.invoke(IPC_CHANNELS.RUNTIME_LOGS) as Promise<RuntimeLogEntry[]>,
  startLocalStack: () =>
    ipcRenderer.invoke(IPC_CHANNELS.RUNTIME_START) as Promise<{ ok: boolean; error?: string }>,
  stopLocalStack: () =>
    ipcRenderer.invoke(IPC_CHANNELS.RUNTIME_STOP) as Promise<{ ok: boolean }>,
  syncRepository: () =>
    ipcRenderer.invoke(IPC_CHANNELS.RUNTIME_SYNC_REPO) as Promise<SyncRepoResult>,

  checkDependencies: () =>
    ipcRenderer.invoke(IPC_CHANNELS.WORKSPACE_CHECK_DEPS) as Promise<DependencyCheckResult>,
  startWorkspaceSetup: (targetDir) =>
    ipcRenderer.invoke(
      IPC_CHANNELS.WORKSPACE_SETUP_START,
      targetDir
    ) as Promise<WorkspaceSetupProgress>,
  cancelWorkspaceSetup: () =>
    ipcRenderer.invoke(IPC_CHANNELS.WORKSPACE_SETUP_CANCEL) as Promise<{ ok: boolean }>,

  openPanel: () => ipcRenderer.invoke(IPC_CHANNELS.WINDOW_OPEN_PANEL) as Promise<boolean>,
  openLauncher: () => ipcRenderer.invoke(IPC_CHANNELS.WINDOW_OPEN_LAUNCHER) as Promise<boolean>,
  reloadPanel: () => ipcRenderer.invoke(IPC_CHANNELS.WINDOW_RELOAD_PANEL) as Promise<boolean>,
  toggleSidebar: (collapsed) =>
    ipcRenderer.invoke(IPC_CHANNELS.WINDOW_TOGGLE_SIDEBAR, collapsed) as Promise<WindowLayoutState>,
  setViewMode: (mode: ShellViewMode) =>
    ipcRenderer.invoke(IPC_CHANNELS.WINDOW_SET_VIEW_MODE, mode) as Promise<WindowLayoutState>,
  openLogsFolder: () =>
    ipcRenderer.invoke(IPC_CHANNELS.WINDOW_OPEN_LOGS_FOLDER) as Promise<boolean>,
  openExternal: (url) =>
    ipcRenderer.invoke(IPC_CHANNELS.WINDOW_OPEN_EXTERNAL, url) as Promise<boolean>,

  getUpdaterState: () => ipcRenderer.invoke(IPC_CHANNELS.UPDATER_STATE) as Promise<UpdateState>,
  checkForUpdates: () => ipcRenderer.invoke(IPC_CHANNELS.UPDATER_CHECK) as Promise<UpdateState>,
  downloadShellUpdate: () => ipcRenderer.invoke(IPC_CHANNELS.UPDATER_DOWNLOAD) as Promise<void>,
  installShellUpdate: () => ipcRenderer.invoke(IPC_CHANNELS.UPDATER_INSTALL) as Promise<void>,
  openReleasesPage: (url) =>
    ipcRenderer.invoke(IPC_CHANNELS.UPDATER_OPEN_RELEASES, url) as Promise<boolean>,

  checkCompat: () => ipcRenderer.invoke(IPC_CHANNELS.COMPAT_CHECK) as Promise<CompatReport>,

  onRuntimeLog: (handler) => subscribe<RuntimeLogEntry>(IPC_CHANNELS.RUNTIME_LOG_EVENT, handler),
  onRuntimeStatus: (handler) => subscribe<StackStatus>(IPC_CHANNELS.RUNTIME_STATUS_EVENT, handler),
  onUpdaterChanged: (handler) => subscribe<UpdateState>(IPC_CHANNELS.UPDATER_CHANGED, handler),
  onSetupProgress: (handler) =>
    subscribe<WorkspaceSetupProgress>(IPC_CHANNELS.WORKSPACE_SETUP_PROGRESS, handler),
  onLayoutChanged: (handler) =>
    subscribe<WindowLayoutState>(IPC_CHANNELS.WINDOW_LAYOUT_CHANGED, handler),
  onNavigateView: (handler) => subscribe<ShellViewMode>(IPC_CHANNELS.WINDOW_NAVIGATE_VIEW, handler),
};

contextBridge.exposeInMainWorld('dronelabDesktop', bridge);
