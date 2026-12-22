import fs from 'fs';
import os from 'os';
import path from 'path';

export interface EnhancedPathOptions {
  homeDir?: string;
  platform?: NodeJS.Platform;
  extraBins?: string[];
  existsSync?: (p: string) => boolean;
  readdirSync?: (p: string) => string[];
}

function compareNodeVersionDesc(a: string, b: string): number {
  const parse = (v: string) =>
    v
      .replace(/^v/i, '')
      .split('.')
      .map((part) => Number.parseInt(part, 10) || 0);
  const pa = parse(a);
  const pb = parse(b);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const diff = (pb[i] ?? 0) - (pa[i] ?? 0);
    if (diff !== 0) return diff;
  }
  return b.localeCompare(a);
}

/**
 * macOS GUI apps launched from Finder/Spotlight inherit a minimal PATH
 * (`/usr/bin:/bin:/usr/sbin:/sbin`), missing Homebrew, nvm, volta, pyenv, etc.
 * This builds a deterministic, deduplicated PATH so spawned `node`/`npm`/`python3`/`git`
 * work reliably outside a terminal session.
 */
export function buildEnhancedPath(basePath = process.env.PATH || '', opts: EnhancedPathOptions = {}): string {
  const homeDir = opts.homeDir ?? os.homedir();
  const platform = opts.platform ?? process.platform;
  const exists = opts.existsSync ?? fs.existsSync;
  const readdir = opts.readdirSync ?? ((dir: string) => fs.readdirSync(dir));
  const sep = platform === 'win32' ? ';' : ':';

  const candidates: string[] = [];

  if (opts.extraBins) {
    candidates.push(...opts.extraBins);
  }

  // Detect nvm Node versions (prefer newest installed)
  const nvmVersionsDir = path.join(homeDir, '.nvm', 'versions', 'node');
  try {
    if (exists(nvmVersionsDir)) {
      const versions = readdir(nvmVersionsDir).sort(compareNodeVersionDesc);
      for (const v of versions) {
        const binDir = path.join(nvmVersionsDir, v, 'bin');
        if (exists(binDir)) candidates.push(binDir);
      }
    }
  } catch {
    // ignore unreadable nvm dir
  }

  // Common macOS / user-level tool managers & package managers
  const standardDirs = [
    path.join(homeDir, '.volta', 'bin'),
    path.join(homeDir, '.fnm', 'current', 'bin'),
    path.join(homeDir, '.asdf', 'shims'),
    path.join(homeDir, '.pyenv', 'shims'),
    path.join(homeDir, '.pyenv', 'bin'),
    path.join(homeDir, '.local', 'bin'),
    path.join(homeDir, '.cargo', 'bin'),
    '/opt/homebrew/bin',
    '/opt/homebrew/sbin',
    '/usr/local/bin',
    '/usr/local/sbin',
    '/Library/Frameworks/Python.framework/Versions/Current/bin',
    '/usr/bin',
    '/bin',
    '/usr/sbin',
    '/sbin',
  ];

  for (const dir of standardDirs) {
    if (dir === '/usr/bin' || dir === '/bin' || dir === '/usr/sbin' || dir === '/sbin' || exists(dir)) {
      candidates.push(dir);
    }
  }

  if (basePath) {
    candidates.push(...basePath.split(sep).filter(Boolean));
  }

  const seen = new Set<string>();
  const unique: string[] = [];
  for (const dir of candidates) {
    const trimmed = dir.trim();
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    unique.push(trimmed);
  }
  return unique.join(sep);
}

export function buildChildEnv(
  baseEnv: NodeJS.ProcessEnv = process.env,
  extraEnv: Record<string, string> = {},
  pathOpts?: EnhancedPathOptions
): NodeJS.ProcessEnv {
  return {
    ...baseEnv,
    ...extraEnv,
    PATH: buildEnhancedPath(baseEnv.PATH || '', pathOpts),
  };
}

export function resolveExecutable(
  binaryName: string,
  enhancedPath: string,
  existsSync: (p: string) => boolean = fs.existsSync
): string | null {
  if (!binaryName) return null;
  if (path.isAbsolute(binaryName)) {
    return existsSync(binaryName) ? binaryName : null;
  }
  const sep = process.platform === 'win32' ? ';' : ':';
  for (const dir of enhancedPath.split(sep)) {
    if (!dir) continue;
    const candidate = path.join(dir, binaryName);
    if (existsSync(candidate)) return candidate;
  }
  return null;
}
