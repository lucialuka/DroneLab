import crypto from 'crypto';
import fs from 'fs';
import path from 'path';

export interface DependencySnapshot {
  requirementsHash: string | null;
  frontendLockHash: string | null;
}

export interface DependencyDiff {
  pipChanged: boolean;
  npmChanged: boolean;
  before: DependencySnapshot;
  after: DependencySnapshot;
}

export function computeFileHash(filePath: string): string | null {
  try {
    if (!fs.existsSync(filePath)) return null;
    const content = fs.readFileSync(filePath);
    return crypto.createHash('sha256').update(content).digest('hex');
  } catch {
    return null;
  }
}

export function snapshotRepoDependencies(repoPath: string): DependencySnapshot {
  const reqPath = path.join(repoPath, 'backend', 'requirements.txt');
  const lockPath = path.join(repoPath, 'frontend', 'package-lock.json');
  const pkgPath = path.join(repoPath, 'frontend', 'package.json');

  const requirementsHash = computeFileHash(reqPath);
  const frontendLockHash = computeFileHash(lockPath) ?? computeFileHash(pkgPath);

  return { requirementsHash, frontendLockHash };
}

export function detectDependencyChanges(
  before: DependencySnapshot,
  after: DependencySnapshot
): DependencyDiff {
  return {
    pipChanged: Boolean(after.requirementsHash && before.requirementsHash !== after.requirementsHash),
    npmChanged: Boolean(after.frontendLockHash && before.frontendLockHash !== after.frontendLockHash),
    before,
    after,
  };
}
