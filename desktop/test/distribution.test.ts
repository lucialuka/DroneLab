import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import vm from 'node:vm';
import { RELEASES_BASE_URL, selectMacUpdate } from '../src/main/services/update-release';

const root = path.resolve(__dirname, '../../..');
const read = (name: string) => fs.readFileSync(path.join(root, name), 'utf8');
const cask = read('Casks/dronelab.rb');
const installer = read('scripts/install-macos.sh');
const html = read('frontend/public/download/index.html');
const script = read('frontend/public/download/download.js');
const version = cask.match(/version "([0-9.]+)"/)?.[1];
const base = `${RELEASES_BASE_URL}/download/v${version}/`;

test('the Homebrew and curl installers pin the same native DMGs', () => {
  assert.ok(version);
  assert.ok(installer.includes(`version=${version}\n`));
  execFileSync('/bin/bash', ['-n', path.join(root, 'scripts/install-macos.sh')]);
  const hashes = [...cask.matchAll(/(?:arm|intel):\s*"([a-f0-9]{64})"/g)].map(m => m[1]);
  assert.equal(new Set(hashes).size, 2);
  assert.ok(installer.includes(`arm64) expected=${hashes[0]}`));
  assert.ok(installer.includes(`x86_64) arch=x64; expected=${hashes[1]}`));
  assert.match(installer, /actual=\$\(shasum[\s\S]*SHA-256 mismatch[\s\S]*hdiutil attach/);
  assert.doesNotMatch(installer + cask, /--no-quarantine|xattr\s+-|sudo\s|spctl\s+--disable/);
});

test('the README and download page link to the DMGs and both command line options', () => {
  for (const text of [read('README.md'), read('README.zh.md'), html]) {
    for (const arch of ['arm64', 'x64', 'universal']) {
      assert.ok(text.includes(`${base}DroneLab-macOS-${arch}.dmg`));
    }
    assert.ok(text.includes('brew install --cask lucialuka/dronelab/dronelab'));
    assert.ok(text.includes(`raw.githubusercontent.com/lucialuka/DroneLab/v${version}/scripts/install-macos.sh`));
  }
});

test('only desktop Macs start an automatic download', () => {
  const href = html.match(/id="universal"[^>]*href="([^"]+)"/)?.[1];
  assert.equal(href, base + 'DroneLab-macOS-universal.dmg');
  for (const [platform, maxTouchPoints, mac] of [
    ['MacIntel', 0, true], ['MacIntel', 5, false], ['macOS', 0, true], ['Linux', 0, false], ['Win32', 0, false],
  ] as const) {
    const redirects: string[] = [];
    const element = { href, classList: { add() {}, remove() {} } };
    vm.runInNewContext(script, {
      navigator: { platform, maxTouchPoints, userAgent: 'Macintosh' },
      document: { getElementById: () => element },
      window: {
        location: { replace: (url: string) => redirects.push(url) },
        addEventListener(event: string, fn: () => void) { if (event === 'load') fn(); },
      },
    });
    assert.deepEqual(redirects, mac ? [href] : []);
  }
});

test('community release DMGs remain discoverable by the in-app updater', () => {
  for (const target of ['arm64', 'x64', 'universal'] as const) {
    const name = `DroneLab-${version}-${target}.dmg`;
    const asset = { name, state: 'uploaded', size: 10, digest: 'sha256:' + '1'.repeat(64) };
    const release = { tag_name: `v${version}`, assets: [asset] };
    const choose = () => selectMacUpdate([release], '1.4.0', 'stable', target);
    assert.equal(choose()?.downloadUrl, base + name);
    asset.digest = '';
    assert.equal(choose(), undefined);
  }
});
