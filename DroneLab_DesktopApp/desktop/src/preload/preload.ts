import { contextBridge, ipcRenderer } from 'electron';

export interface DroneLabDesktopBridge {
  getConfig: () => Promise<unknown>;
  updateConfig: (patch: Record<string, unknown>) => Promise<unknown>;
  chooseRepoFolder: () => Promise<string | null>;
  getRuntimeStatus: () => Promise<unknown>;
  getRuntimeLogs: () => Promise<unknown[]>;
  startLocalStack: () => Promise<{ ok: boolean; error?: string }>;
  stopLocalStack: () => Promise<{ ok: boolean }>;
  syncRepository: () => Promise<{ ok: boolean; output: string }>;
  openPanel: () => Promise<boolean>;
  openLauncher: () => Promise<boolean>;
  getUpdaterState: () => Promise<unknown>;
  checkForUpdates: () => Promise<unknown>;
  downloadShellUpdate: () => Promise<void>;
  installShellUpdate: () => Promise<void>;
  onRuntimeLog: (handler: (entry: unknown) => void) => () => void;
  onUpdaterChanged: (handler: (state: unknown) => void) => () => void;
}

const api: DroneLabDesktopBridge = {
  getConfig: () => ipcRenderer.invoke('config:get'),
  updateConfig: (patch) => ipcRenderer.invoke('config:update', patch),
  chooseRepoFolder: () => ipcRenderer.invoke('repo:choose-folder'),
  getRuntimeStatus: () => ipcRenderer.invoke('runtime:status'),
  getRuntimeLogs: () => ipcRenderer.invoke('runtime:logs'),
  startLocalStack: () => ipcRenderer.invoke('runtime:start'),
  stopLocalStack: () => ipcRenderer.invoke('runtime:stop'),
  syncRepository: () => ipcRenderer.invoke('runtime:sync-repo'),
  openPanel: () => ipcRenderer.invoke('window:open-panel'),
  openLauncher: () => ipcRenderer.invoke('window:open-launcher'),
  getUpdaterState: () => ipcRenderer.invoke('updater:state'),
  checkForUpdates: () => ipcRenderer.invoke('updater:check'),
  downloadShellUpdate: () => ipcRenderer.invoke('updater:download'),
  installShellUpdate: () => ipcRenderer.invoke('updater:install'),
  onRuntimeLog: (handler) => {
    const wrapped = (_event: Electron.IpcRendererEvent, entry: unknown) => handler(entry);
    ipcRenderer.on('runtime:log', wrapped);
    return () => ipcRenderer.removeListener('runtime:log', wrapped);
  },
  onUpdaterChanged: (handler) => {
    const wrapped = (_event: Electron.IpcRendererEvent, state: unknown) => handler(state);
    ipcRenderer.on('updater:changed', wrapped);
    return () => ipcRenderer.removeListener('updater:changed', wrapped);
  },
};

contextBridge.exposeInMainWorld('droneLabDesktop', api);
