export type UpdateChannel = 'stable' | 'beta';

export type WorkspaceMode = 'attach' | 'managed' | 'cloud';

export interface WorkspaceProfile {
  id: string;
  name: string;
  mode: WorkspaceMode;
  uiHost: string;
  uiPort: number;
  apiHost: string;
  apiPort: number;
  protocol: 'http' | 'https';
  description?: string;
}

export interface WindowBounds {
  x?: number;
  y?: number;
  width: number;
  height: number;
}

export interface DesktopConfigV2 {
  schemaVersion: number;
  activeProfileId: string;
  workspaceMode: WorkspaceMode;
  profiles: WorkspaceProfile[];
  repoPath: string;
  repoUrl: string;
  repoBranch: string;
  autoStartLocalStack: boolean;
  autoCheckUpdates: boolean;
  updateChannel: UpdateChannel;
  sidebarCollapsed: boolean;
  sidebarWidth: number;
  lastUpdateCheckAt: string | null;
  windowBounds: WindowBounds;
  [extraKey: string]: unknown;
}

export type DesktopConfig = DesktopConfigV2;

export interface RuntimeLogEntry {
  timestamp: string;
  source: 'backend' | 'frontend' | 'git' | 'setup' | 'updater' | 'system';
  level: 'info' | 'warn' | 'error';
  message: string;
}

export interface HealthPayload {
  status?: string;
  version?: string;
  commit?: string;
  device?: string;
  public_mode?: boolean;
  min_shell_version?: string;
  recommended_shell_version?: string;
  [key: string]: unknown;
}

export interface StackStatus {
  profileId: string;
  mode: WorkspaceMode;
  managed: boolean;
  backendRunning: boolean;
  frontendRunning: boolean;
  uiReachable: boolean;
  apiReachable: boolean;
  uiLatencyMs: number | null;
  apiLatencyMs: number | null;
  uiUrl: string;
  healthUrl: string;
  backendVersion: string | null;
  backendCommit: string | null;
  repoValid: boolean;
  repoValidationReason: string | null;
  lastError: string | null;
  checkedAt: string;
}

export interface DependencyItem {
  id: 'git' | 'python3' | 'node' | 'npm';
  label: string;
  found: boolean;
  version: string | null;
  minVersion?: string;
  versionOk: boolean;
  executablePath: string | null;
  installUrl: string;
  hint: string;
}

export interface DependencyCheckResult {
  allOk: boolean;
  items: DependencyItem[];
  enhancedPath: string;
}

export type SetupStepId = 'clone' | 'venv' | 'pip' | 'npm';
export type SetupStepStatus = 'pending' | 'running' | 'skipped' | 'done' | 'error' | 'cancelled';

export interface WorkspaceSetupProgress {
  running: boolean;
  targetDir: string;
  currentStep: SetupStepId | null;
  steps: Record<SetupStepId, { status: SetupStepStatus; message?: string }>;
  error?: string;
  completed?: boolean;
}

export interface DesktopCompatSpec {
  minShellVersion: string;
  recommendedShellVersion: string;
  apiHealthPath: string;
  uiPort: number;
  apiPort: number;
}

export interface CompatReport {
  status: 'compatible' | 'upgrade-recommended' | 'upgrade-required';
  shellVersion: string;
  minShellVersion: string;
  recommendedShellVersion: string;
  backendVersion: string | null;
  backendCommit: string | null;
  source: 'default' | 'compat-file' | 'health' | 'both';
  message: string | null;
  spec: DesktopCompatSpec;
}

export interface UpdateState {
  shellVersion: string;
  channel: UpdateChannel;
  status: 'idle' | 'checking' | 'available' | 'downloading' | 'downloaded' | 'up-to-date' | 'error';
  availableVersion?: string;
  progressPercent?: number;
  canAutoInstall: boolean;
  releaseUrl: string;
  lastCheckedAt?: string | null;
  remoteRepoCommit?: {
    sha: string;
    message: string;
    date: string;
  };
  errorMessage?: string;
}

export type ShellViewMode = 'panel' | 'launcher' | 'wizard' | 'settings';

export interface WindowLayoutState {
  viewMode: ShellViewMode;
  sidebarCollapsed: boolean;
  sidebarWidth: number;
  panelLoaded: boolean;
  panelFailureReason: string | null;
}

export interface SyncRepoResult {
  ok: boolean;
  output: string;
  dirty?: boolean;
  pipUpdated?: boolean;
  npmUpdated?: boolean;
}

export interface DroneLabDesktopBridge {
  getConfig: () => Promise<DesktopConfig>;
  updateConfig: (patch: Partial<DesktopConfig>) => Promise<DesktopConfig>;
  switchProfile: (profileId: string) => Promise<DesktopConfig>;
  chooseRepoFolder: () => Promise<string | null>;
  getRuntimeStatus: () => Promise<StackStatus>;
  getRuntimeLogs: () => Promise<RuntimeLogEntry[]>;
  startLocalStack: () => Promise<{ ok: boolean; error?: string }>;
  stopLocalStack: () => Promise<{ ok: boolean }>;
  syncRepository: () => Promise<SyncRepoResult>;
  checkDependencies: () => Promise<DependencyCheckResult>;
  startWorkspaceSetup: (targetDir?: string) => Promise<WorkspaceSetupProgress>;
  cancelWorkspaceSetup: () => Promise<{ ok: boolean }>;
  openPanel: () => Promise<boolean>;
  openLauncher: () => Promise<boolean>;
  reloadPanel: () => Promise<boolean>;
  toggleSidebar: (collapsed?: boolean) => Promise<WindowLayoutState>;
  setViewMode: (mode: ShellViewMode) => Promise<WindowLayoutState>;
  openLogsFolder: () => Promise<boolean>;
  openExternal: (url: string) => Promise<boolean>;
  getUpdaterState: () => Promise<UpdateState>;
  checkForUpdates: () => Promise<UpdateState>;
  downloadShellUpdate: () => Promise<void>;
  installShellUpdate: () => Promise<void>;
  openReleasesPage: (url?: string) => Promise<boolean>;
  checkCompat: () => Promise<CompatReport>;
  onRuntimeLog: (handler: (entry: RuntimeLogEntry) => void) => () => void;
  onRuntimeStatus: (handler: (status: StackStatus) => void) => () => void;
  onUpdaterChanged: (handler: (state: UpdateState) => void) => () => void;
  onSetupProgress: (handler: (progress: WorkspaceSetupProgress) => void) => () => void;
  onLayoutChanged: (handler: (layout: WindowLayoutState) => void) => () => void;
  onNavigateView: (handler: (view: ShellViewMode) => void) => () => void;
}
