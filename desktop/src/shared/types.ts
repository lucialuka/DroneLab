export type ThemeName = 'dark' | 'light';
export type UpdateChannel = 'stable' | 'beta';
export type StageId = 'device' | 'world' | 'train' | 'dataset';

export type EngineState = 'starting' | 'ready' | 'restarting' | 'failed' | 'stopped';

export interface SimStatusSnapshot {
  mode: string;
  episode?: number;
  step?: number;
}

export interface EngineStatus {
  state: EngineState;
  /** Origin the UI is served from once ready, e.g. http://127.0.0.1:47821 */
  url: string | null;
  message: string | null;
}

export interface DesktopSettings {
  theme: ThemeName;
  updateChannel: UpdateChannel;
  lastCheckedAt: string | null;
  windowBounds: { width: number; height: number; x?: number; y?: number };
}

export interface DesktopInfo {
  version: string;
  platform: string;
  arch: string;
  theme: ThemeName;
  fullscreen: boolean;
}

export interface RuntimeLogEntry {
  timestamp: string;
  source: 'engine' | 'app' | 'updater';
  level: 'info' | 'warn' | 'error';
  message: string;
}

export interface UpdateState {
  shellVersion: string;
  channel: UpdateChannel;
  status: 'idle' | 'checking' | 'available' | 'up-to-date' | 'downloading' | 'downloaded' | 'error';
  availableVersion?: string;
  progressPercent?: number;
  canAutoInstall: boolean;
  releaseUrl: string;
  lastCheckedAt: string | null;
  errorMessage?: string;
}

export interface DroneLabDesktopBridge {
  getInfo: () => Promise<DesktopInfo>;
  setTheme: (theme: ThemeName) => Promise<void>;
  getEngineStatus: () => Promise<EngineStatus>;
  retryEngine: () => Promise<void>;
  openLogsFolder: () => Promise<void>;
  onEngineStatus: (handler: (status: EngineStatus) => void) => () => void;
  onFullscreen: (handler: (fullscreen: boolean) => void) => () => void;
  onThemeChanged: (handler: (theme: ThemeName) => void) => () => void;
  onNavigateStage: (handler: (stage: StageId) => void) => () => void;
}
