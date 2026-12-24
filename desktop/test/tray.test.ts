import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import zlib from 'node:zlib';
import type { MenuItemConstructorOptions } from 'electron';
import { Engine } from '../src/main/services/engine';
import {
  buildTrayMenuTemplate,
  formatArchLabel,
  formatTrayStatusLabel,
  formatTrayTooltip,
  resolveTrayIconVariant,
  TrayActions,
  trayMenuSignature,
  TrayViewState,
} from '../src/main/tray';

function makeActions(): TrayActions {
  const noop = () => undefined;
  return {
    onShowWindow: noop,
    onHideWindow: noop,
    onReloadWindow: noop,
    onNavigateStage: noop,
    onStartRL: noop,
    onPauseRL: noop,
    onResumeRL: noop,
    onStopRL: noop,
    onPreviewSim: noop,
    onTriggerIncident: noop,
    onSetTheme: noop,
    onRestartEngine: noop,
    onOpenData: noop,
    onOpenLogs: noop,
    onCheckUpdates: noop,
    onQuit: noop,
  };
}

function makeState(overrides: Partial<TrayViewState> = {}): TrayViewState {
  return {
    version: '1.1.0',
    arch: 'arm64',
    theme: 'dark',
    engine: { state: 'ready', url: 'http://127.0.0.1:47821', message: null },
    sim: { mode: 'preview' },
    update: { status: 'idle' },
    windowVisible: true,
    windowFocused: false,
    ...overrides,
  };
}

function findItem(
  items: MenuItemConstructorOptions[],
  label: string
): MenuItemConstructorOptions | undefined {
  return items.find((item) => item.label === label);
}

/** Minimal dependency-free RGBA PNG decoder for verifying bundled tray icon pixels. */
function decodePngRgba(filePath: string): { width: number; height: number; pixels: Buffer } {
  const buf = fs.readFileSync(filePath);
  assert.deepEqual(
    buf.subarray(0, 8),
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    `${path.basename(filePath)} must have a valid PNG signature`
  );
  let offset = 8;
  let width = 0;
  let height = 0;
  let colorType = 0;
  const idatChunks: Buffer[] = [];
  while (offset < buf.length) {
    const length = buf.readUInt32BE(offset);
    const type = buf.subarray(offset + 4, offset + 8).toString('ascii');
    const data = buf.subarray(offset + 8, offset + 8 + length);
    offset += 12 + length;
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      colorType = data[9];
      assert.equal(data[8], 8, 'expected 8-bit PNG');
      assert.equal(colorType, 6, 'expected RGBA PNG');
    } else if (type === 'IDAT') {
      idatChunks.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }
  const raw = zlib.inflateSync(Buffer.concat(idatChunks));
  const stride = width * 4;
  const pixels = Buffer.alloc(height * stride);
  const paeth = (a: number, b: number, c: number) => {
    const p = a + b - c;
    const pa = Math.abs(p - a);
    const pb = Math.abs(p - b);
    const pc = Math.abs(p - c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
  };
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const rowStart = y * (stride + 1) + 1;
    const outStart = y * stride;
    for (let x = 0; x < stride; x++) {
      const val = raw[rowStart + x];
      const left = x >= 4 ? pixels[outStart + x - 4] : 0;
      const up = y > 0 ? pixels[outStart - stride + x] : 0;
      const upLeft = y > 0 && x >= 4 ? pixels[outStart - stride + x - 4] : 0;
      let decoded = val;
      if (filter === 1) decoded = (val + left) & 0xff;
      else if (filter === 2) decoded = (val + up) & 0xff;
      else if (filter === 3) decoded = (val + Math.floor((left + up) / 2)) & 0xff;
      else if (filter === 4) decoded = (val + paeth(left, up, upLeft)) & 0xff;
      pixels[outStart + x] = decoded;
    }
  }
  return { width, height, pixels };
}

test('tray: resolves light and dark icon variants from system menu bar appearance', () => {
  assert.equal(resolveTrayIconVariant(false), 'light');
  assert.equal(resolveTrayIconVariant(true), 'dark');
  assert.equal(formatArchLabel('arm64'), 'Apple Silicon');
  assert.equal(formatArchLabel('x64'), 'Intel');
});

test('tray: formats status and tooltip labels across engine and sim states', () => {
  assert.equal(formatTrayStatusLabel({ state: 'starting', url: null, message: null }, null), 'Starting engine…');
  assert.equal(formatTrayStatusLabel({ state: 'restarting', url: null, message: null }, null), 'Restarting engine…');
  assert.equal(formatTrayStatusLabel({ state: 'failed', url: null, message: 'boom' }, null), 'Engine unavailable');
  assert.equal(formatTrayStatusLabel({ state: 'stopped', url: null, message: null }, null), 'Engine stopped');
  assert.equal(
    formatTrayStatusLabel({ state: 'ready', url: 'http://127.0.0.1:47821', message: null }, { mode: 'training', episode: 12 }),
    'Engine ready · Training (Ep 12)'
  );
  assert.equal(
    formatTrayStatusLabel({ state: 'ready', url: 'http://127.0.0.1:47821', message: null }, { mode: 'paused' }),
    'Engine ready · Paused'
  );
  assert.equal(
    formatTrayTooltip('1.1.0', 'x64', { state: 'ready', url: 'http://127.0.0.1:47821', message: null }, { mode: 'preview' }),
    'DroneLab 1.1.0 (Intel) — Engine ready · Preview'
  );
});

test('tray menu: switches window toggle, simulation actions, and theme radio state', () => {
  const actions = makeActions();

  const idleMenu = buildTrayMenuTemplate(
    makeState({ sim: { mode: 'stopped' }, windowFocused: false }),
    actions
  );
  assert.ok(findItem(idleMenu, 'Show DroneLab'));
  assert.equal(findItem(idleMenu, 'Start Online RL')?.enabled, true);
  assert.equal(findItem(idleMenu, 'Stop Training')?.enabled, false);
  assert.equal(findItem(idleMenu, 'Physics Preview')?.enabled, true);
  assert.equal(findItem(idleMenu, 'Trigger Incident')?.enabled, true);
  assert.equal(findItem(idleMenu, 'Quit DroneLab')?.accelerator, 'CmdOrCtrl+Q');

  const trainingMenu = buildTrayMenuTemplate(
    makeState({
      sim: { mode: 'training', episode: 7 },
      windowVisible: true,
      windowFocused: true,
      theme: 'light',
      update: { status: 'available', availableVersion: '1.2.0' },
    }),
    actions
  );
  assert.ok(findItem(trainingMenu, 'Hide DroneLab'));
  assert.ok(findItem(trainingMenu, 'Pause Training'));
  assert.equal(findItem(trainingMenu, 'Stop Training')?.enabled, true);
  assert.equal(findItem(trainingMenu, 'Physics Preview')?.enabled, false);
  assert.ok(findItem(trainingMenu, 'Update Available (v1.2.0)…'));

  const appearance = findItem(trainingMenu, 'Appearance')?.submenu as MenuItemConstructorOptions[];
  assert.equal(findItem(appearance, 'Dark')?.checked, false);
  assert.equal(findItem(appearance, 'Light')?.checked, true);

  const pausedMenu = buildTrayMenuTemplate(makeState({ sim: { mode: 'paused' } }), actions);
  assert.ok(findItem(pausedMenu, 'Resume Training'));
  assert.equal(findItem(pausedMenu, 'Stop Training')?.enabled, true);

  const failedMenu = buildTrayMenuTemplate(
    makeState({
      engine: { state: 'failed', url: null, message: 'err' },
      sim: null,
      update: { status: 'downloaded', availableVersion: '1.2.0' },
    }),
    actions
  );
  assert.ok(findItem(failedMenu, 'Retry Engine'));
  assert.equal(findItem(failedMenu, 'Start Online RL'), undefined);
  assert.ok(findItem(failedMenu, 'Restart to Install v1.2.0…'));
});

test('tray signature: changes only when visible menu state changes', () => {
  const a = trayMenuSignature(makeState({ sim: { mode: 'training', episode: 4, step: 100 } }));
  const b = trayMenuSignature(makeState({ sim: { mode: 'training', episode: 4, step: 140 } }));
  const c = trayMenuSignature(makeState({ sim: { mode: 'training', episode: 5, step: 140 } }));
  assert.equal(a, b);
  assert.notEqual(b, c);
});

test('tray icons: light mode is pure black on transparent; dark mode preserves current black-and-white icon', () => {
  const buildDir = path.resolve(__dirname, '../../build/tray');
  const distDir = path.resolve(__dirname, '../../dist/assets/tray');
  const dirs = fs.existsSync(distDir) ? [buildDir, distDir] : [buildDir];

  for (const dir of dirs) {
    for (const [name, expectedSize] of [
      ['tray-light.png', 18],
      ['tray-light@2x.png', 36],
    ] as const) {
      const { width, height, pixels } = decodePngRgba(path.join(dir, name));
      assert.equal(width, expectedSize, `${name} width`);
      assert.equal(height, expectedSize, `${name} height`);
      let transparentCount = 0;
      let visibleCount = 0;
      for (let i = 0; i < pixels.length; i += 4) {
        const [r, g, b, a] = [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]];
        if (a === 0) {
          transparentCount++;
        } else {
          visibleCount++;
          assert.deepEqual([r, g, b], [0, 0, 0], `${name} visible pixel must be pure black`);
        }
      }
      assert.ok(transparentCount > width * height * 0.4, `${name} must have transparent background`);
      assert.ok(visibleCount > 40, `${name} must contain the drone skeleton`);
    }

    for (const [name, expectedSize] of [
      ['tray-dark.png', 18],
      ['tray-dark@2x.png', 36],
    ] as const) {
      const { width, height, pixels } = decodePngRgba(path.join(dir, name));
      assert.equal(width, expectedSize, `${name} width`);
      assert.equal(height, expectedSize, `${name} height`);
      let brightPixels = 0;
      let blackOpaquePixels = 0;
      const lumThreshold = expectedSize === 18 ? 120 : 200;
      for (let i = 0; i < pixels.length; i += 4) {
        const [r, g, b, a] = [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]];
        if (a > 200 && r < 20 && g < 20 && b < 20) blackOpaquePixels++;
        if (a > 200 && r > lumThreshold && g > lumThreshold && b > lumThreshold) brightPixels++;
      }
      assert.ok(blackOpaquePixels > width * height * 0.4, `${name} must have black rounded-square icon fill`);
      assert.ok(brightPixels >= (expectedSize === 18 ? 15 : 80), `${name} must have crisp white drone skeleton`);
    }
  }
});

test('engine request: rejects when not ready and exposes no stale token', async () => {
  const engine = new Engine({
    layout: () => null,
    workDir: os.tmpdir(),
    log: () => undefined,
    onToken: async () => undefined,
  });
  assert.equal(engine.getToken(), null);
  await assert.rejects(() => engine.request('/api/rl/status'), /not ready/i);
});
