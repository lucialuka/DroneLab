export const IPC_CHANNELS = {
  APP_INFO: 'app:info',
  APP_SET_THEME: 'app:set-theme',
  APP_OPEN_LOGS: 'app:open-logs',
  THEME_CHANGED_EVENT: 'app:theme-changed',
  NAVIGATE_STAGE_EVENT: 'app:navigate-stage',
  ENGINE_STATUS: 'engine:status',
  ENGINE_RETRY: 'engine:retry',
  ENGINE_STATUS_EVENT: 'engine:status-changed',
  FULLSCREEN_EVENT: 'window:fullscreen',
} as const;

export type IpcChannel = (typeof IPC_CHANNELS)[keyof typeof IPC_CHANNELS];
