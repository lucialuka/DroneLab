import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { compareSemver } from '../src/main/semver';
import { sanitizeSettings, SettingsStore } from '../src/main/settings';
import { buildEngineEnv, Engine } from '../src/main/services/engine';
import { resolveEngineLayout } from '../src/main/services/engine-paths';
import { isAppUrl, isExternalUrl } from '../src/main/services/navigation';
import { IPC_CHANNELS } from '../src/shared/ipc-channels';

function makeTempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

test('settings: defaults to dark and repairs invalid values', () => {
  const bad = sanitizeSettings({ theme: 'neon', updateChannel: 1, windowBounds: { width: 10, height: -1, x: 'a' } });
  assert.equal(bad.theme, 'dark');
  assert.equal(bad.updateChannel, 'stable');
  assert.equal(bad.windowBounds.width, 1440);
  assert.equal(bad.windowBounds.x, undefined);
  assert.equal(sanitizeSettings({ theme: 'light' }).theme, 'light');
});

test('settings store: persists and survives a corrupt file', () => {
  const dir = makeTempDir('dronelab-settings-');
  const file = path.join(dir, 'settings.json');
  try {
    new SettingsStore(file).update({ theme: 'light' });
    assert.equal(new SettingsStore(file).get().theme, 'light');
    fs.writeFileSync(file, '{ nope', 'utf-8');
    assert.equal(new SettingsStore(file).get().theme, 'dark');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('semver comparison', () => {
  assert.equal(compareSemver('1.0.0', '1.0.0'), 0);
  assert.equal(compareSemver('1.2.0', '1.10.0'), -1);
  assert.equal(compareSemver('v2.0.0', '1.9.9'), 1);
});

test('engine layout: packaged apps only use the bundled engine', () => {
  const everything = () => true;
  const layout = resolveEngineLayout({
    packaged: true,
    resourcesPath: '/Applications/DroneLab.app/Contents/Resources',
    desktopDir: '/src/desktop',
    envEngineDir: '/tmp/evil',
    exists: everything,
  });
  assert.equal(layout?.python, '/Applications/DroneLab.app/Contents/Resources/engine/python/bin/python3');
  for (const arch of ['arm64', 'x64']) {
    const universal = resolveEngineLayout({
      packaged: true,
      resourcesPath: '/r',
      desktopDir: '/d',
      arch,
      exists: (p) => p !== '/r/engine/python/bin/python3',
    });
    assert.equal(universal?.python, `/r/engine/python/${arch}/bin/python3`);
    assert.equal(universal?.appDir, '/r/engine/app');
  }
  assert.equal(
    resolveEngineLayout({ packaged: true, resourcesPath: '/r', desktopDir: '/d', exists: () => false }),
    null
  );
});

test('engine layout: development falls back to the checkout venv and built UI', () => {
  const layout = resolveEngineLayout({
    packaged: false,
    resourcesPath: '/unused',
    desktopDir: '/repo/desktop',
    exists: (p) => !p.startsWith('/repo/desktop/engine'),
  });
  assert.equal(layout?.python, '/repo/backend/.venv/bin/python3');
  assert.equal(layout?.uiDir, '/repo/frontend/dist');
});

test('engine environment: isolates Python and passes the token', () => {
  const env = buildEngineEnv(
    { PYTHONHOME: '/opt/py', PYTHONPATH: '/elsewhere', ELECTRON_RUN_AS_NODE: '1', HOME: '/h' },
    '/app',
    'secret'
  );
  assert.equal(env.PYTHONHOME, undefined);
  assert.equal(env.ELECTRON_RUN_AS_NODE, undefined);
  assert.equal(env.PYTHONPATH, '/app');
  assert.equal(env.DRONELAB_APP_TOKEN, 'secret');
  assert.equal(env.HOME, '/h');
});

test('engine: reports a missing bundle instead of hanging', async () => {
  const engine = new Engine({ layout: () => null, workDir: os.tmpdir(), log: () => undefined, onToken: async () => {} });
  await engine.start();
  assert.equal(engine.getStatus().state, 'failed');
  assert.match(engine.getStatus().message ?? '', /Reinstall/);
});

test('engine: surfaces a crash during startup without retrying forever', async () => {
  const dir = makeTempDir('dronelab-engine-');
  const engine = new Engine({
    layout: () => ({ python: path.join(dir, 'no-such-python'), appDir: dir, uiDir: dir }),
    workDir: dir,
    log: () => undefined,
    onToken: async () => {},
  });
  try {
    await engine.start();
    await new Promise((resolve) => setTimeout(resolve, 200));
    assert.equal(engine.getStatus().state, 'failed');
  } finally {
    await engine.stop();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('navigation: only the local engine and splash page load in the window', () => {
  const splash = 'file:///app/renderer/splash.html';
  const engineUrl = 'http://127.0.0.1:47821';
  assert.equal(isAppUrl(`${engineUrl}/?tab=rl`, engineUrl, splash), true);
  assert.equal(isAppUrl(`${splash}?theme=light`, null, splash), true);
  assert.equal(isAppUrl('http://127.0.0.1:47822/', engineUrl, splash), false);
  assert.equal(isAppUrl('file:///etc/passwd', engineUrl, splash), false);
  assert.equal(isAppUrl('https://example.com/', engineUrl, splash), false);
  assert.equal(isExternalUrl('https://openrouter.ai/keys'), true);
  assert.equal(isExternalUrl('file:///etc/passwd'), false);
  assert.equal(isExternalUrl('javascript:alert(1)'), false);
});

test('sandboxed preload safety: inlined IPC channels match shared module and no local require()', () => {
  const preloadSrc = fs.readFileSync(path.resolve(__dirname, '../../src/preload/preload.ts'), 'utf-8');
  const blockMatch = preloadSrc.match(/const IPC_CHANNELS\s*=\s*\{([\s\S]*?)\}\s*as const;/);
  assert.ok(blockMatch, 'preload.ts must inline IPC_CHANNELS for sandboxed Electron');

  const inlined: Record<string, string> = {};
  for (const m of blockMatch[1].matchAll(/([A-Z0-9_]+)\s*:\s*'([^']+)'/g)) {
    inlined[m[1]] = m[2];
  }
  assert.deepEqual(inlined, { ...IPC_CHANNELS });

  const valueImports = preloadSrc.match(/^import\s+(?!type\s).*from\s+['"]\./gm);
  assert.equal(valueImports, null, 'preload.ts must not contain runtime local imports');

  const builtPreload = path.resolve(__dirname, '../../dist/preload/preload.js');
  if (fs.existsSync(builtPreload)) {
    const js = fs.readFileSync(builtPreload, 'utf-8');
    const reqs = Array.from(js.matchAll(/require\(["']([^"']+)["']\)/g)).map((m) => m[1]);
    assert.deepEqual(reqs, ['electron'], `Expected only require("electron"), got: ${reqs.join(', ')}`);
  }
});
