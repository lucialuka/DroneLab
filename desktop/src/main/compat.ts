import fs from 'fs';
import path from 'path';
import { CompatReport, DesktopCompatSpec, HealthPayload } from '../shared/types';

export const DEFAULT_COMPAT_SPEC: DesktopCompatSpec = {
  minShellVersion: '1.0.0',
  recommendedShellVersion: '1.0.1',
  apiHealthPath: '/api/health',
  uiPort: 5173,
  apiPort: 8420,
};

export function parseSemver(version: string): [number, number, number] {
  const clean = version.trim().replace(/^v/i, '').split('-')[0].split('+')[0];
  const parts = clean.split('.').map((p) => Number.parseInt(p, 10));
  return [
    Number.isFinite(parts[0]) ? parts[0] : 0,
    Number.isFinite(parts[1]) ? parts[1] : 0,
    Number.isFinite(parts[2]) ? parts[2] : 0,
  ];
}

/**
 * Returns -1 if a < b, 0 if equal, 1 if a > b.
 */
export function compareSemver(a: string, b: string): number {
  const pa = parseSemver(a);
  const pb = parseSemver(b);
  for (let i = 0; i < 3; i++) {
    if (pa[i] < pb[i]) return -1;
    if (pa[i] > pb[i]) return 1;
  }
  return 0;
}

export function readCompatFile(repoPath?: string): { spec: DesktopCompatSpec; found: boolean } {
  if (!repoPath) return { spec: { ...DEFAULT_COMPAT_SPEC }, found: false };
  const filePath = path.join(repoPath, 'desktop-compat.json');
  try {
    if (!fs.existsSync(filePath)) {
      return { spec: { ...DEFAULT_COMPAT_SPEC }, found: false };
    }
    const raw = JSON.parse(fs.readFileSync(filePath, 'utf-8')) as Partial<DesktopCompatSpec>;
    return {
      found: true,
      spec: {
        minShellVersion:
          typeof raw.minShellVersion === 'string' && raw.minShellVersion.trim()
            ? raw.minShellVersion.trim()
            : DEFAULT_COMPAT_SPEC.minShellVersion,
        recommendedShellVersion:
          typeof raw.recommendedShellVersion === 'string' && raw.recommendedShellVersion.trim()
            ? raw.recommendedShellVersion.trim()
            : DEFAULT_COMPAT_SPEC.recommendedShellVersion,
        apiHealthPath:
          typeof raw.apiHealthPath === 'string' && raw.apiHealthPath.startsWith('/')
            ? raw.apiHealthPath
            : DEFAULT_COMPAT_SPEC.apiHealthPath,
        uiPort:
          typeof raw.uiPort === 'number' && raw.uiPort >= 1024 && raw.uiPort <= 65535
            ? raw.uiPort
            : DEFAULT_COMPAT_SPEC.uiPort,
        apiPort:
          typeof raw.apiPort === 'number' && raw.apiPort >= 1024 && raw.apiPort <= 65535
            ? raw.apiPort
            : DEFAULT_COMPAT_SPEC.apiPort,
      },
    };
  } catch {
    return { spec: { ...DEFAULT_COMPAT_SPEC }, found: false };
  }
}

export function evaluateCompatibility(
  shellVersion: string,
  options: {
    repoPath?: string;
    health?: HealthPayload | null;
  } = {}
): CompatReport {
  const { spec, found } = readCompatFile(options.repoPath);
  const health = options.health ?? null;

  let minShell = spec.minShellVersion;
  let recShell = spec.recommendedShellVersion;
  let usedHealth = false;

  if (health && typeof health.min_shell_version === 'string' && health.min_shell_version.trim()) {
    if (compareSemver(health.min_shell_version, minShell) > 0) {
      minShell = health.min_shell_version.trim();
    }
    usedHealth = true;
  }
  if (
    health &&
    typeof health.recommended_shell_version === 'string' &&
    health.recommended_shell_version.trim()
  ) {
    if (compareSemver(health.recommended_shell_version, recShell) > 0) {
      recShell = health.recommended_shell_version.trim();
    }
    usedHealth = true;
  }

  const source: CompatReport['source'] =
    found && usedHealth ? 'both' : found ? 'compat-file' : usedHealth ? 'health' : 'default';

  const backendVersion = typeof health?.version === 'string' ? health.version : null;
  const backendCommit = typeof health?.commit === 'string' ? health.commit : null;

  if (compareSemver(shellVersion, minShell) < 0) {
    return {
      status: 'upgrade-required',
      shellVersion,
      minShellVersion: minShell,
      recommendedShellVersion: recShell,
      backendVersion,
      backendCommit,
      source,
      message: `DroneLab workspace requires Desktop Shell v${minShell}+ (current v${shellVersion}). Please upgrade DroneLab Desktop.`,
      spec,
    };
  }

  if (compareSemver(shellVersion, recShell) < 0) {
    return {
      status: 'upgrade-recommended',
      shellVersion,
      minShellVersion: minShell,
      recommendedShellVersion: recShell,
      backendVersion,
      backendCommit,
      source,
      message: `Desktop Shell v${recShell} is recommended for this DroneLab workspace (current v${shellVersion}).`,
      spec,
    };
  }

  return {
    status: 'compatible',
    shellVersion,
    minShellVersion: minShell,
    recommendedShellVersion: recShell,
    backendVersion,
    backendCommit,
    source,
    message: null,
    spec,
  };
}
