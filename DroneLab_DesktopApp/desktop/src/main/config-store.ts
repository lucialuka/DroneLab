import fs from 'fs';
import path from 'path';
import { app } from 'electron';

export type UpdateChannel = 'stable' | 'beta';

export interface WorkspaceProfile {
  id: string;
  name: string;
  uiHost: string;
  uiPort: number;
  apiHost: string;
  apiPort: number;
  protocol: 'http' | 'https';
}

export interface DesktopConfigV1 {
  schemaVersion: 1;
  activeProfileId: string;
  profiles: WorkspaceProfile[];
  repoPath: string;
  repoUrl: string;
  repoBranch: string;
  autoStartLocalStack: boolean;
  autoCheckUpdates: boolean;
  updateChannel: UpdateChannel;
  windowBounds: {
    width: number;
    height: number;
  };
}

export type DesktopConfig = DesktopConfigV1;

export const DEFAULT_PROFILES: WorkspaceProfile[] = [
  {
    id: 'local-default',
    name: 'Local DroneLab Studio',
    uiHost: '127.0.0.1',
    uiPort: 5173,
    apiHost: '127.0.0.1',
    apiPort: 8420,
    protocol: 'http',
  },
  {
    id: 'local-preview',
    name: 'Local Vite Preview',
    uiHost: '127.0.0.1',
    uiPort: 4173,
    apiHost: '127.0.0.1',
    apiPort: 8420,
    protocol: 'http',
  },
];

export function createDefaultConfig(): DesktopConfig {
  return {
    schemaVersion: 1,
    activeProfileId: 'local-default',
    profiles: DEFAULT_PROFILES,
    repoPath: '',
    repoUrl: 'https://github.com/lucialuka/DroneLab.git',
    repoBranch: 'main',
    autoStartLocalStack: false,
    autoCheckUpdates: true,
    updateChannel: 'stable',
    windowBounds: {
      width: 1440,
      height: 920,
    },
  };
}

/**
 * Forward-compatible migration pipeline so v1.0 desktop settings seamlessly
 * upgrade when future DroneLab releases add fields or bump schemaVersion.
 */
export function migrateConfig(raw: unknown): DesktopConfig {
  const defaults = createDefaultConfig();
  if (!raw || typeof raw !== 'object') {
    return defaults;
  }

  const candidate = raw as Partial<DesktopConfig>;
  const profiles =
    Array.isArray(candidate.profiles) && candidate.profiles.length > 0
      ? candidate.profiles
      : defaults.profiles;

  const activeProfileId = profiles.some((p) => p.id === candidate.activeProfileId)
    ? (candidate.activeProfileId as string)
    : profiles[0].id;

  return {
    schemaVersion: 1,
    activeProfileId,
    profiles,
    repoPath: typeof candidate.repoPath === 'string' ? candidate.repoPath : defaults.repoPath,
    repoUrl: typeof candidate.repoUrl === 'string' && candidate.repoUrl.startsWith('https://')
      ? candidate.repoUrl
      : defaults.repoUrl,
    repoBranch: typeof candidate.repoBranch === 'string' && candidate.repoBranch.trim()
      ? candidate.repoBranch.trim()
      : defaults.repoBranch,
    autoStartLocalStack: Boolean(candidate.autoStartLocalStack),
    autoCheckUpdates: candidate.autoCheckUpdates !== false,
    updateChannel: candidate.updateChannel === 'beta' ? 'beta' : 'stable',
    windowBounds: {
      width:
        typeof candidate.windowBounds?.width === 'number' && candidate.windowBounds.width >= 960
          ? candidate.windowBounds.width
          : defaults.windowBounds.width,
      height:
        typeof candidate.windowBounds?.height === 'number' && candidate.windowBounds.height >= 640
          ? candidate.windowBounds.height
          : defaults.windowBounds.height,
    },
  };
}

export class ConfigStore {
  private readonly filePath: string;
  private config: DesktopConfig;

  constructor() {
    this.filePath = path.join(app.getPath('userData'), 'dronelab-desktop.json');
    this.config = this.load();
  }

  private load(): DesktopConfig {
    try {
      if (!fs.existsSync(this.filePath)) {
        const initial = createDefaultConfig();
        this.saveToDisk(initial);
        return initial;
      }
      const raw = JSON.parse(fs.readFileSync(this.filePath, 'utf-8'));
      const migrated = migrateConfig(raw);
      return migrated;
    } catch {
      return createDefaultConfig();
    }
  }

  private saveToDisk(next: DesktopConfig): void {
    fs.mkdirSync(path.dirname(this.filePath), { recursive: true });
    fs.writeFileSync(this.filePath, JSON.stringify(next, null, 2), 'utf-8');
  }

  get(): DesktopConfig {
    return this.config;
  }

  getActiveProfile(): WorkspaceProfile {
    return (
      this.config.profiles.find((p) => p.id === this.config.activeProfileId) ||
      this.config.profiles[0]
    );
  }

  getPanelUrl(): string {
    const profile = this.getActiveProfile();
    return `${profile.protocol}://${profile.uiHost}:${profile.uiPort}`;
  }

  getHealthUrl(): string {
    const profile = this.getActiveProfile();
    return `${profile.protocol}://${profile.apiHost}:${profile.apiPort}/api/health`;
  }

  update(patch: Partial<DesktopConfig>): DesktopConfig {
    this.config = migrateConfig({ ...this.config, ...patch });
    this.saveToDisk(this.config);
    return this.config;
  }
}
