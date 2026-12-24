import { contextBridge, ipcRenderer, IpcRendererEvent } from 'electron';
import type { DesktopInfo, DroneLabDesktopBridge, EngineStatus, StageId, ThemeName } from '../shared/types';

/**
 * IMPORTANT: Electron sandboxed preload scripts (`sandbox: true`) cannot
 * `require()` relative local modules at runtime. Keep channel strings inlined
 * here so the compiled `dist/preload/preload.js` only imports `electron`.
 *
 * Parity with `src/shared/ipc-channels.ts` is enforced by `test/desktop.test.ts`.
 */
const IPC_CHANNELS = {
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

function subscribe<T>(channel: string, handler: (payload: T) => void): () => void {
  const listener = (_evt: IpcRendererEvent, payload: T) => handler(payload);
  ipcRenderer.on(channel, listener);
  return () => ipcRenderer.removeListener(channel, listener);
}

const bridge: DroneLabDesktopBridge = {
  getInfo: () => ipcRenderer.invoke(IPC_CHANNELS.APP_INFO) as Promise<DesktopInfo>,
  setTheme: (theme: ThemeName) => ipcRenderer.invoke(IPC_CHANNELS.APP_SET_THEME, theme) as Promise<void>,
  getEngineStatus: () => ipcRenderer.invoke(IPC_CHANNELS.ENGINE_STATUS) as Promise<EngineStatus>,
  retryEngine: () => ipcRenderer.invoke(IPC_CHANNELS.ENGINE_RETRY) as Promise<void>,
  openLogsFolder: () => ipcRenderer.invoke(IPC_CHANNELS.APP_OPEN_LOGS) as Promise<void>,
  onEngineStatus: (handler) => subscribe<EngineStatus>(IPC_CHANNELS.ENGINE_STATUS_EVENT, handler),
  onFullscreen: (handler) => subscribe<boolean>(IPC_CHANNELS.FULLSCREEN_EVENT, handler),
  onThemeChanged: (handler) => subscribe<ThemeName>(IPC_CHANNELS.THEME_CHANGED_EVENT, handler),
  onNavigateStage: (handler) => subscribe<StageId>(IPC_CHANNELS.NAVIGATE_STAGE_EVENT, handler),
};

contextBridge.exposeInMainWorld('dronelabDesktop', bridge);
