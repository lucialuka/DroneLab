export const IPC_CHANNELS = {
  // Config & profiles
  CONFIG_GET: 'config:get',
  CONFIG_UPDATE: 'config:update',
  PROFILE_SWITCH: 'profile:switch',
  REPO_CHOOSE_FOLDER: 'repo:choose-folder',

  // Runtime & process manager
  RUNTIME_STATUS: 'runtime:status',
  RUNTIME_LOGS: 'runtime:logs',
  RUNTIME_START: 'runtime:start',
  RUNTIME_STOP: 'runtime:stop',
  RUNTIME_SYNC_REPO: 'runtime:sync-repo',
  RUNTIME_LOG_EVENT: 'runtime:log',
  RUNTIME_STATUS_EVENT: 'runtime:status-changed',

  // First-run workspace setup wizard
  WORKSPACE_CHECK_DEPS: 'workspace:check-deps',
  WORKSPACE_SETUP_START: 'workspace:setup-start',
  WORKSPACE_SETUP_CANCEL: 'workspace:setup-cancel',
  WORKSPACE_SETUP_PROGRESS: 'workspace:setup-progress',

  // Window & layout control
  WINDOW_OPEN_PANEL: 'window:open-panel',
  WINDOW_OPEN_LAUNCHER: 'window:open-launcher',
  WINDOW_RELOAD_PANEL: 'window:reload-panel',
  WINDOW_TOGGLE_SIDEBAR: 'window:toggle-sidebar',
  WINDOW_SET_VIEW_MODE: 'window:set-view-mode',
  WINDOW_OPEN_LOGS_FOLDER: 'window:open-logs-folder',
  WINDOW_OPEN_EXTERNAL: 'window:open-external',
  WINDOW_LAYOUT_CHANGED: 'window:layout-changed',
  WINDOW_NAVIGATE_VIEW: 'window:navigate-view',

  // Updater & compatibility
  UPDATER_STATE: 'updater:state',
  UPDATER_CHECK: 'updater:check',
  UPDATER_DOWNLOAD: 'updater:download',
  UPDATER_INSTALL: 'updater:install',
  UPDATER_OPEN_RELEASES: 'updater:open-releases',
  UPDATER_CHANGED: 'updater:changed',
  COMPAT_CHECK: 'compat:check',
} as const;

export type IpcChannel = (typeof IPC_CHANNELS)[keyof typeof IPC_CHANNELS];
