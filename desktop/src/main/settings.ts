import fs from 'fs';
import path from 'path';
import { DesktopSettings } from '../shared/types';

export const DEFAULT_SETTINGS: DesktopSettings = {
  theme: 'dark',
  updateChannel: 'stable',
  lastCheckedAt: null,
  windowBounds: { width: 1440, height: 920 },
};

export function sanitizeSettings(raw: unknown): DesktopSettings {
  const value = (raw && typeof raw === 'object' ? raw : {}) as Partial<DesktopSettings>;
  const bounds = (value.windowBounds ?? {}) as Partial<DesktopSettings['windowBounds']>;
  const size = (n: unknown, min: number, fallback: number) =>
    typeof n === 'number' && Number.isFinite(n) && n >= min ? Math.round(n) : fallback;
  const coord = (n: unknown) => (typeof n === 'number' && Number.isFinite(n) ? Math.round(n) : undefined);
  return {
    theme: value.theme === 'light' ? 'light' : 'dark',
    updateChannel: value.updateChannel === 'beta' ? 'beta' : 'stable',
    lastCheckedAt: typeof value.lastCheckedAt === 'string' ? value.lastCheckedAt : null,
    enginePort: typeof value.enginePort === 'number' && Number.isInteger(value.enginePort) &&
      value.enginePort >= 1024 && value.enginePort <= 65535 ? value.enginePort : undefined,
    windowBounds: {
      width: size(bounds.width, 960, DEFAULT_SETTINGS.windowBounds.width),
      height: size(bounds.height, 620, DEFAULT_SETTINGS.windowBounds.height),
      x: coord(bounds.x),
      y: coord(bounds.y),
    },
  };
}

export class SettingsStore {
  private current: DesktopSettings;

  constructor(private readonly filePath: string) {
    let raw: unknown = null;
    try {
      raw = JSON.parse(fs.readFileSync(filePath, 'utf-8'));
    } catch {
      raw = null;
    }
    this.current = sanitizeSettings(raw);
  }

  get(): DesktopSettings {
    return { ...this.current, windowBounds: { ...this.current.windowBounds } };
  }

  update(patch: Partial<DesktopSettings>): void {
    this.current = sanitizeSettings({ ...this.current, ...patch });
    try {
      fs.mkdirSync(path.dirname(this.filePath), { recursive: true });
      const tmp = `${this.filePath}.tmp`;
      fs.writeFileSync(tmp, JSON.stringify(this.current, null, 2), 'utf-8');
      fs.renameSync(tmp, this.filePath);
    } catch {
      // Preferences are best effort; a read-only disk must not break the app.
    }
  }
}
