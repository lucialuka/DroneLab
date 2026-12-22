import fs from 'fs';
import path from 'path';
import {
  DesktopConfig,
  UpdateChannel,
  WindowBounds,
  WorkspaceMode,
  WorkspaceProfile,
} from '../shared/types';

export const CURRENT_SCHEMA_VERSION = 2;

export const ALLOWED_LOCAL_HOSTS = new Set(['127.0.0.1', 'localhost', '::1', '[::1]']);

export const DEFAULT_PROFILES: WorkspaceProfile[] = [
  {
    id: 'local-default',
    name: 'Local Running Service',
    mode: 'attach',
    uiHost: '127.0.0.1',
    uiPort: 5173,
    apiHost: '127.0.0.1',
    apiPort: 8420,
    protocol: 'http',
    description: 'Attach to an existing ./start.sh session without managing processes.',
  },
  {
    id: 'local-managed',
    name: 'Managed Local Workspace',
    mode: 'managed',
    uiHost: '127.0.0.1',
    uiPort: 5173,
    apiHost: '127.0.0.1',
    apiPort: 8420,
    protocol: 'http',
    description: 'Start and manage FastAPI + Vite directly from DroneLab Desktop.',
  },
  {
    id: 'cloud-hosted',
    name: 'DroneLab Cloud',
    mode: 'cloud',
    uiHost: 'dronelab.lucaf.me',
    uiPort: 443,
    apiHost: 'api.dronelab.lucaf.me',
    apiPort: 443,
    protocol: 'https',
    description: 'Connect to hosted dronelab.lucaf.me with zero local dependencies.',
  },
];

export function createDefaultConfig(): DesktopConfig {
  return {
    schemaVersion: CURRENT_SCHEMA_VERSION,
    activeProfileId: 'local-default',
    workspaceMode: 'attach',
    profiles: DEFAULT_PROFILES.map((p) => ({ ...p })),
    repoPath: '',
    repoUrl: 'https://github.com/lucialuka/DroneLab.git',
    repoBranch: 'main',
    autoStartLocalStack: false,
    autoCheckUpdates: true,
    updateChannel: 'stable',
    sidebarCollapsed: false,
    sidebarWidth: 296,
    lastUpdateCheckAt: null,
    windowBounds: {
      width: 1440,
      height: 920,
    },
  };
}

function normalizePort(value: unknown, fallback: number): number {
  const num = typeof value === 'number' ? value : Number(value);
  if (Number.isInteger(num) && num >= 1 && num <= 65535) return num;
  return fallback;
}

function normalizeMode(value: unknown, fallback: WorkspaceMode = 'attach'): WorkspaceMode {
  if (value === 'attach' || value === 'managed' || value === 'cloud') return value;
  return fallback;
}

function normalizeProfile(raw: unknown, fallbackIndex: number): WorkspaceProfile | null {
  if (!raw || typeof raw !== 'object') return null;
  const obj = raw as Record<string, unknown>;
  const id = typeof obj.id === 'string' && obj.id.trim() ? obj.id.trim() : `profile-${fallbackIndex}`;
  const name = typeof obj.name === 'string' && obj.name.trim() ? obj.name.trim() : id;
  const protocol: 'http' | 'https' = obj.protocol === 'https' ? 'https' : 'http';
  const uiHost = typeof obj.uiHost === 'string' && obj.uiHost.trim() ? obj.uiHost.trim() : '127.0.0.1';
  const apiHost = typeof obj.apiHost === 'string' && obj.apiHost.trim() ? obj.apiHost.trim() : uiHost;
  const defaultPort = protocol === 'https' ? 443 : 5173;
  const defaultApiPort = protocol === 'https' ? 443 : 8420;
  const inferredMode: WorkspaceMode =
    !ALLOWED_LOCAL_HOSTS.has(uiHost) && protocol === 'https' ? 'cloud' : 'attach';

  return {
    id,
    name,
    mode: normalizeMode(obj.mode, inferredMode),
    uiHost,
    uiPort: normalizePort(obj.uiPort, defaultPort),
    apiHost,
    apiPort: normalizePort(obj.apiPort, defaultApiPort),
    protocol,
    description: typeof obj.description === 'string' ? obj.description : undefined,
  };
}

export type ConfigMigration = (cfg: Record<string, unknown>) => Record<string, unknown>;

/**
 * Ordered schema migration table: key `v` migrates a config object from version `v` to `v + 1`.
 */
export const migrations: Record<number, ConfigMigration> = {
  1: (cfg) => {
    const rawProfiles = Array.isArray(cfg.profiles) ? cfg.profiles : [];
    const migratedProfiles: WorkspaceProfile[] = [];
    for (let i = 0; i < rawProfiles.length; i++) {
      const p = normalizeProfile(rawProfiles[i], i);
      if (p) migratedProfiles.push(p);
    }

    // Ensure the three canonical modes exist without losing any custom v1 profiles
    const existingIds = new Set(migratedProfiles.map((p) => p.id));
    for (const def of DEFAULT_PROFILES) {
      if (!existingIds.has(def.id)) {
        migratedProfiles.push({ ...def });
      }
    }

    const autoStart = Boolean(cfg.autoStartLocalStack);
    const activeId = typeof cfg.activeProfileId === 'string' ? cfg.activeProfileId : 'local-default';
    const activeProfile = migratedProfiles.find((p) => p.id === activeId) || migratedProfiles[0];

    return {
      ...cfg,
      schemaVersion: 2,
      profiles: migratedProfiles,
      activeProfileId: activeProfile.id,
      workspaceMode: autoStart && activeProfile.mode === 'attach' ? 'managed' : activeProfile.mode,
      sidebarCollapsed: typeof cfg.sidebarCollapsed === 'boolean' ? cfg.sidebarCollapsed : false,
      sidebarWidth: typeof cfg.sidebarWidth === 'number' ? cfg.sidebarWidth : 296,
      lastUpdateCheckAt: typeof cfg.lastUpdateCheckAt === 'string' ? cfg.lastUpdateCheckAt : null,
    };
  },
};

function sanitizeBounds(raw: unknown, defaults: WindowBounds): WindowBounds {
  if (!raw || typeof raw !== 'object') return { ...defaults };
  const b = raw as Record<string, unknown>;
  const width =
    typeof b.width === 'number' && Number.isFinite(b.width) && b.width >= 960
      ? Math.round(b.width)
      : defaults.width;
  const height =
    typeof b.height === 'number' && Number.isFinite(b.height) && b.height >= 640
      ? Math.round(b.height)
      : defaults.height;
  const bounds: WindowBounds = { width, height };
  if (typeof b.x === 'number' && Number.isFinite(b.x)) bounds.x = Math.round(b.x);
  if (typeof b.y === 'number' && Number.isFinite(b.y)) bounds.y = Math.round(b.y);
  return bounds;
}

/**
 * Forward- and backward-compatible migration pipeline:
 * - Upgrades v1 -> v2 -> ... via ordered `migrations` table.
 * - Preserves unknown fields and original `schemaVersion` when reading a config
 *   written by a newer version of DroneLab Desktop (downgrade-safe).
 * - Recovers cleanly from corrupted/dirty values.
 */
export function migrateConfig(raw: unknown): DesktopConfig {
  const defaults = createDefaultConfig();
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return defaults;
  }

  let working: Record<string, unknown> = { ...(raw as Record<string, unknown>) };
  const rawVersion =
    typeof working.schemaVersion === 'number' && Number.isInteger(working.schemaVersion) && working.schemaVersion >= 1
      ? working.schemaVersion
      : 1;

  const isFutureSchema = rawVersion > CURRENT_SCHEMA_VERSION;
  let version = rawVersion;
  while (version < CURRENT_SCHEMA_VERSION) {
    const step = migrations[version];
    if (!step) break;
    working = step(working);
    version += 1;
  }

  const normalizedProfiles: WorkspaceProfile[] = [];
  if (Array.isArray(working.profiles)) {
    for (let i = 0; i < working.profiles.length; i++) {
      const p = normalizeProfile(working.profiles[i], i);
      if (p) normalizedProfiles.push(p);
    }
  }
  const profiles = normalizedProfiles.length > 0 ? normalizedProfiles : defaults.profiles;

  const activeProfile =
    profiles.find((p) => p.id === working.activeProfileId) || profiles[0];

  const updateChannel: UpdateChannel = working.updateChannel === 'beta' ? 'beta' : 'stable';
  const rawSidebarWidth =
    typeof working.sidebarWidth === 'number' && Number.isFinite(working.sidebarWidth)
      ? Math.round(working.sidebarWidth)
      : defaults.sidebarWidth;
  const sidebarWidth = Math.min(420, Math.max(240, rawSidebarWidth));

  const normalizedKnown: DesktopConfig = {
    // Preserve any unknown fields from future versions first, then overlay validated known fields
    ...(isFutureSchema ? working : {}),
    schemaVersion: isFutureSchema ? rawVersion : CURRENT_SCHEMA_VERSION,
    activeProfileId: activeProfile.id,
    workspaceMode: normalizeMode(working.workspaceMode, activeProfile.mode),
    profiles,
    repoPath: typeof working.repoPath === 'string' ? working.repoPath : defaults.repoPath,
    repoUrl:
      typeof working.repoUrl === 'string' && working.repoUrl.startsWith('https://')
        ? working.repoUrl
        : defaults.repoUrl,
    repoBranch:
      typeof working.repoBranch === 'string' && working.repoBranch.trim()
        ? working.repoBranch.trim()
        : defaults.repoBranch,
    autoStartLocalStack: Boolean(working.autoStartLocalStack),
    autoCheckUpdates: working.autoCheckUpdates !== false,
    updateChannel,
    sidebarCollapsed: Boolean(working.sidebarCollapsed),
    sidebarWidth,
    lastUpdateCheckAt:
      typeof working.lastUpdateCheckAt === 'string' ? working.lastUpdateCheckAt : null,
    windowBounds: sanitizeBounds(working.windowBounds, defaults.windowBounds),
  };

  return normalizedKnown;
}

function formatHostPort(protocol: 'http' | 'https', host: string, port: number): string {
  const omitPort =
    (protocol === 'http' && port === 80) || (protocol === 'https' && port === 443);
  return omitPort ? `${protocol}://${host}` : `${protocol}://${host}:${port}`;
}

export function getProfilePanelUrl(profile: WorkspaceProfile): string {
  return formatHostPort(profile.protocol, profile.uiHost, profile.uiPort);
}

export function getProfileHealthUrl(profile: WorkspaceProfile, healthPath = '/api/health'): string {
  const cleanPath = healthPath.startsWith('/') ? healthPath : `/${healthPath}`;
  return `${formatHostPort(profile.protocol, profile.apiHost, profile.apiPort)}${cleanPath}`;
}

/**
 * Profile-aware URL whitelist: permits local loopback hosts AND configured
 * profile hosts (e.g., dronelab.lucaf.me / api.dronelab.lucaf.me).
 * All other external links open in the user's default system browser.
 */
export function isAllowedPanelUrl(rawUrl: string, profiles: WorkspaceProfile[] = DEFAULT_PROFILES): boolean {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return false;
    }
    const hostname = parsed.hostname.toLowerCase();
    if (ALLOWED_LOCAL_HOSTS.has(hostname)) {
      return true;
    }
    for (const profile of profiles) {
      if (
        profile.uiHost.toLowerCase() === hostname ||
        profile.apiHost.toLowerCase() === hostname
      ) {
        return true;
      }
    }
    return false;
  } catch {
    return false;
  }
}

export class ConfigStore {
  private readonly filePath: string;
  private config: DesktopConfig;

  constructor(filePath: string) {
    this.filePath = filePath;
    this.config = this.load();
  }

  getFilePath(): string {
    return this.filePath;
  }

  private load(): DesktopConfig {
    try {
      if (!fs.existsSync(this.filePath)) {
        const initial = createDefaultConfig();
        this.saveToDisk(initial);
        return initial;
      }
      const rawText = fs.readFileSync(this.filePath, 'utf-8');
      const raw = JSON.parse(rawText);
      const migrated = migrateConfig(raw);
      if ((raw as Record<string, unknown>)?.schemaVersion !== migrated.schemaVersion) {
        this.saveToDisk(migrated);
      }
      return migrated;
    } catch {
      const fallback = createDefaultConfig();
      try {
        // Preserve corrupt file as .bak before resetting
        if (fs.existsSync(this.filePath)) {
          fs.copyFileSync(this.filePath, `${this.filePath}.bak`);
        }
        this.saveToDisk(fallback);
      } catch {
        // ignore disk write error on recovery
      }
      return fallback;
    }
  }

  private saveToDisk(next: DesktopConfig): void {
    const dir = path.dirname(this.filePath);
    fs.mkdirSync(dir, { recursive: true });
    if (fs.existsSync(this.filePath)) {
      try {
        fs.copyFileSync(this.filePath, `${this.filePath}.bak`);
      } catch {
        // best-effort backup
      }
    }
    const tmpPath = `${this.filePath}.${process.pid}.${Date.now()}.tmp`;
    fs.writeFileSync(tmpPath, JSON.stringify(next, null, 2) + '\n', 'utf-8');
    fs.renameSync(tmpPath, this.filePath);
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
    return getProfilePanelUrl(this.getActiveProfile());
  }

  getHealthUrl(healthPath = '/api/health'): string {
    return getProfileHealthUrl(this.getActiveProfile(), healthPath);
  }

  update(patch: Partial<DesktopConfig>): DesktopConfig {
    const merged: Record<string, unknown> = { ...this.config, ...patch };
    if (patch.activeProfileId && !patch.workspaceMode) {
      const target = (merged.profiles as WorkspaceProfile[] | undefined)?.find(
        (p) => p.id === patch.activeProfileId
      );
      if (target) merged.workspaceMode = target.mode;
    }
    this.config = migrateConfig(merged);
    this.saveToDisk(this.config);
    return this.config;
  }

  switchProfile(profileId: string): DesktopConfig {
    const found = this.config.profiles.find((p) => p.id === profileId);
    if (!found) return this.config;
    return this.update({ activeProfileId: found.id, workspaceMode: found.mode });
  }
}
