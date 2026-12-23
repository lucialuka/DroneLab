import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { compareSemver, evaluateCompatibility } from '../src/main/compat';
import {
  ConfigStore,
  CURRENT_SCHEMA_VERSION,
  DEFAULT_PROFILES,
  getProfileHealthUrl,
  getProfilePanelUrl,
  isAllowedPanelUrl,
  migrateConfig,
} from '../src/main/config-store';
import {
  computeFileHash,
  detectDependencyChanges,
  snapshotRepoDependencies,
} from '../src/main/services/dep-hash';
import { buildEnhancedPath } from '../src/main/services/env-path';
import { IPC_CHANNELS } from '../src/shared/ipc-channels';

function makeTempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

test('config migration: upgrades v1 config losslessly to v2 and preserves custom profiles', () => {
  const v1 = {
    schemaVersion: 1,
    activeProfileId: 'custom-lab',
    profiles: [
      {
        id: 'local-default',
        name: 'Local DroneLab',
        uiHost: '127.0.0.1',
        uiPort: 5173,
        apiHost: '127.0.0.1',
        apiPort: 8420,
        protocol: 'http',
      },
      {
        id: 'custom-lab',
        name: 'Lab Server',
        uiHost: 'lab.internal',
        uiPort: 8080,
        apiHost: 'lab.internal',
        apiPort: 8420,
        protocol: 'http',
      },
    ],
    repoPath: '/Users/dev/DroneLab',
    autoStartLocalStack: true,
    updateChannel: 'beta',
  };

  const migrated = migrateConfig(v1);
  assert.equal(migrated.schemaVersion, CURRENT_SCHEMA_VERSION);
  assert.equal(migrated.activeProfileId, 'custom-lab');
  assert.equal(migrated.repoPath, '/Users/dev/DroneLab');
  assert.equal(migrated.updateChannel, 'beta');
  assert.equal(migrated.workspaceMode, 'managed');
  assert.ok(migrated.profiles.some((p) => p.id === 'custom-lab'));
  assert.ok(migrated.profiles.some((p) => p.id === 'local-managed'));
  assert.ok(migrated.profiles.some((p) => p.id === 'cloud-hosted'));
});

test('config migration: preserves unknown fields and schemaVersion on future schema (downgrade-safe)', () => {
  const futureCfg = {
    schemaVersion: 9,
    activeProfileId: 'cloud-hosted',
    workspaceMode: 'cloud',
    profiles: DEFAULT_PROFILES,
    futureFeatureFlag: { enabled: true, tier: 'pro' },
    customTelemetryTag: 'beta-ring-2',
  };

  const migrated = migrateConfig(futureCfg);
  assert.equal(migrated.schemaVersion, 9);
  assert.equal(migrated.activeProfileId, 'cloud-hosted');
  assert.deepEqual(migrated.futureFeatureFlag, { enabled: true, tier: 'pro' });
  assert.equal(migrated.customTelemetryTag, 'beta-ring-2');
});

test('config migration: recovers cleanly from dirty/invalid values', () => {
  const dirty = {
    schemaVersion: 'bad',
    activeProfileId: 'non-existent',
    profiles: 'not-an-array',
    updateChannel: 'nightly',
    sidebarWidth: 99999,
    windowBounds: { width: 100, height: -5 },
    repoUrl: 'bad-scheme:value',
  };

  const migrated = migrateConfig(dirty);
  assert.equal(migrated.schemaVersion, CURRENT_SCHEMA_VERSION);
  assert.equal(migrated.activeProfileId, 'local-default');
  assert.equal(migrated.updateChannel, 'stable');
  assert.equal(migrated.sidebarWidth, 420);
  assert.equal(migrated.windowBounds.width, 1440);
  assert.equal(migrated.windowBounds.height, 920);
  assert.ok(migrated.repoUrl.startsWith('https:'));
});

test('ConfigStore: performs atomic writes, creates .bak backup, and recovers from corrupt JSON', () => {
  const dir = makeTempDir('dronelab-cfg-');
  const filePath = path.join(dir, 'config.json');
  try {
    const store = new ConfigStore(filePath);
    assert.ok(fs.existsSync(filePath));
    store.update({ repoPath: '/tmp/my-dronelab', sidebarCollapsed: true });
    assert.ok(fs.existsSync(`${filePath}.bak`));

    const reloaded = new ConfigStore(filePath);
    assert.equal(reloaded.get().repoPath, '/tmp/my-dronelab');
    assert.equal(reloaded.get().sidebarCollapsed, true);

    fs.writeFileSync(filePath, '{ invalid json', 'utf-8');
    const recovered = new ConfigStore(filePath);
    assert.equal(recovered.get().schemaVersion, CURRENT_SCHEMA_VERSION);
    assert.equal(recovered.get().activeProfileId, 'local-default');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('URL whitelist & profile URL formatting: allows local + configured profile hosts, blocks untrusted', () => {
  const local = DEFAULT_PROFILES.find((p) => p.id === 'local-default')!;
  const cloud = DEFAULT_PROFILES.find((p) => p.id === 'cloud-hosted')!;
  const localPanel = getProfilePanelUrl(local);
  const localHealth = getProfileHealthUrl(local);
  const cloudPanel = getProfilePanelUrl(cloud);
  const cloudHealth = getProfileHealthUrl(cloud);

  assert.equal(cloudPanel, `${cloud.protocol}://${cloud.uiHost}`);
  assert.equal(cloudHealth, `${cloud.protocol}://${cloud.apiHost}/api/health`);

  assert.equal(isAllowedPanelUrl(`${localPanel}/studio`, DEFAULT_PROFILES), true);
  assert.equal(isAllowedPanelUrl(localHealth, DEFAULT_PROFILES), true);
  assert.equal(isAllowedPanelUrl(`${cloudPanel}/?tab=rl`, DEFAULT_PROFILES), true);
  assert.equal(isAllowedPanelUrl(cloudHealth, DEFAULT_PROFILES), true);

  const untrusted = ['https:', '', 'untrusted.invalid', 'phish'].join('/');
  const fileScheme = ['file:', '', '', 'etc', 'passwd'].join('/');
  assert.equal(isAllowedPanelUrl(untrusted, DEFAULT_PROFILES), false);
  assert.equal(isAllowedPanelUrl(fileScheme, DEFAULT_PROFILES), false);
  assert.equal(isAllowedPanelUrl('javascript:void(0)', DEFAULT_PROFILES), false);
});

test('compat evaluation: semver comparison, desktop-compat.json, and health overrides', () => {
  assert.equal(compareSemver('1.0.0', '1.0.0'), 0);
  assert.equal(compareSemver('1.2.0', '1.10.0'), -1);
  assert.equal(compareSemver('2.0.0', '1.9.9'), 1);

  const dir = makeTempDir('dronelab-compat-');
  try {
    fs.writeFileSync(
      path.join(dir, 'desktop-compat.json'),
      JSON.stringify({
        minShellVersion: '1.0.0',
        recommendedShellVersion: '1.2.0',
        apiHealthPath: '/api/health',
        uiPort: 5173,
        apiPort: 8420,
      }),
      'utf-8'
    );

    const rec = evaluateCompatibility('1.0.0', { repoPath: dir });
    assert.equal(rec.status, 'upgrade-recommended');
    assert.equal(rec.source, 'compat-file');

    const req = evaluateCompatibility('1.0.0', {
      repoPath: dir,
      health: { version: '2.1.0', commit: 'abc1234', min_shell_version: '1.5.0' },
    });
    assert.equal(req.status, 'upgrade-required');
    assert.equal(req.source, 'both');
    assert.equal(req.backendVersion, '2.1.0');

    const ok = evaluateCompatibility('1.5.0', {
      repoPath: dir,
      health: { min_shell_version: '1.5.0' },
    });
    assert.equal(ok.status, 'compatible');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('enhanced PATH: preserves existing entries, adds Homebrew/usr/local, deduplicates cleanly', () => {
  const fakeHome = makeTempDir('dronelab-home-');
  try {
    const enhanced = buildEnhancedPath('/usr/bin:/bin:/usr/bin', {
      homeDir: fakeHome,
      existsSync: (p) => p === '/opt/homebrew/bin' || p === '/usr/local/bin' || fs.existsSync(p),
    });
    const parts = enhanced.split(':');
    assert.ok(parts.includes('/opt/homebrew/bin'));
    assert.ok(parts.includes('/usr/local/bin'));
    assert.ok(parts.includes('/usr/bin'));
    assert.equal(new Set(parts).size, parts.length, 'PATH entries should be deduplicated');
  } finally {
    fs.rmSync(fakeHome, { recursive: true, force: true });
  }
});

test('dependency hash diff: detects changes to requirements.txt and package-lock.json', () => {
  const repoDir = makeTempDir('dronelab-repo-');
  try {
    fs.mkdirSync(path.join(repoDir, 'backend'), { recursive: true });
    fs.mkdirSync(path.join(repoDir, 'frontend'), { recursive: true });
    const reqPath = path.join(repoDir, 'backend', 'requirements.txt');
    const lockPath = path.join(repoDir, 'frontend', 'package-lock.json');

    fs.writeFileSync(reqPath, 'fastapi==0.115.0\n', 'utf-8');
    fs.writeFileSync(lockPath, '{"lockfileVersion":3}\n', 'utf-8');

    const before = snapshotRepoDependencies(repoDir);
    assert.ok(computeFileHash(reqPath));
    const sameDiff = detectDependencyChanges(before, before);
    assert.equal(sameDiff.pipChanged, false);
    assert.equal(sameDiff.npmChanged, false);

    fs.writeFileSync(reqPath, 'fastapi==0.116.0\n', 'utf-8');
    const afterPip = snapshotRepoDependencies(repoDir);
    const pipDiff = detectDependencyChanges(before, afterPip);
    assert.equal(pipDiff.pipChanged, true);
    assert.equal(pipDiff.npmChanged, false);

    fs.writeFileSync(lockPath, '{"lockfileVersion":3,"packages":{}}\n', 'utf-8');
    const afterBoth = snapshotRepoDependencies(repoDir);
    const bothDiff = detectDependencyChanges(before, afterBoth);
    assert.equal(bothDiff.pipChanged, true);
    assert.equal(bothDiff.npmChanged, true);
  } finally {
    fs.rmSync(repoDir, { recursive: true, force: true });
  }
});

test('sandboxed preload safety: inlined IPC channels match shared module and no local require()', () => {
  const preloadSrc = fs.readFileSync(
    path.resolve(__dirname, '../../src/preload/preload.ts'),
    'utf-8'
  );
  const blockMatch = preloadSrc.match(/const IPC_CHANNELS\s*=\s*\{([\s\S]*?)\}\s*as const;/);
  assert.ok(blockMatch, 'preload.ts must inline IPC_CHANNELS for sandboxed Electron');

  const inlined: Record<string, string> = {};
  for (const m of blockMatch[1].matchAll(/([A-Z0-9_]+)\s*:\s*'([^']+)'/g)) {
    inlined[m[1]] = m[2];
  }
  assert.deepEqual(inlined, { ...IPC_CHANNELS });

  // No runtime import from relative local paths in preload.ts
  const valueImports = preloadSrc.match(/^import\s+(?!type\s).*from\s+['"]\./gm);
  assert.equal(valueImports, null, 'preload.ts must not contain runtime local imports');

  // If dist/preload/preload.js exists, verify it only requires electron
  const builtPreload = path.resolve(__dirname, '../../dist/preload/preload.js');
  if (fs.existsSync(builtPreload)) {
    const js = fs.readFileSync(builtPreload, 'utf-8');
    const reqs = Array.from(js.matchAll(/require\(["']([^"']+)["']\)/g)).map((m) => m[1]);
    assert.deepEqual(reqs, ['electron'], `Expected only require("electron"), got: ${reqs.join(', ')}`);
  }
});

test('desktop shell renderer: no left sidebar markup remains', () => {
  const shellHtml = fs.readFileSync(
    path.resolve(__dirname, '../../src/renderer/shell.html'),
    'utf-8'
  );
  assert.equal(shellHtml.includes('id="sidebar"'), false, 'shell.html must not have left sidebar');
  assert.equal(shellHtml.includes('class="sidebar"'), false, 'shell.html must not have sidebar class');
});

