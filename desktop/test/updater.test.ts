import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { downloadUpdate } from '../src/main/services/mac-update';
import { RELEASES_BASE_URL, ReleaseUpdate, selectMacUpdate } from '../src/main/services/update-release';

function release(version: string, target = 'arm64') {
  return {
    tag_name: `desktop-v${version}`,
    assets: [{
      name: `DroneLab-${version}-${target}.dmg`,
      state: 'uploaded',
      digest: `sha256:${'a'.repeat(64)}`,
      size: 150,
    }],
  };
}

test('selects the newest verified desktop update for the installed architecture and channel', () => {
  const items = [
    { ...release('9.0.0'), tag_name: 'v9.0.0', assets: [] },
    { ...release('2.1.0'), draft: true },
    release('2.0.0-beta.11'),
    release('1.3.0'),
    release('2.0.0-beta.9'),
  ];
  const stable = selectMacUpdate(items, '1.2.4', 'stable', 'arm64');
  assert.equal(stable?.version, '1.3.0');
  assert.equal(stable.downloadUrl, `${RELEASES_BASE_URL}/download/desktop-v1.3.0/DroneLab-1.3.0-arm64.dmg`);
  assert.equal(selectMacUpdate(items, '1.3.0', 'stable', 'arm64'), undefined);
  assert.equal(selectMacUpdate(items, '1.3.0', 'beta', 'arm64')?.version, '2.0.0-beta.11');
  assert.equal(selectMacUpdate([release('2.0.0')], '2.0.0-rc.1', 'beta', 'arm64')?.version, '2.0.0');
  assert.throws(() => selectMacUpdate(items, '1.2.4', 'stable', 'x64'), /verified x64/);
  items[3].assets[0].digest = '';
  assert.throws(() => selectMacUpdate(items, '1.2.4', 'stable', 'arm64'), /verified arm64/);
});

test('downloads an installer through a GitHub redirect and checks its bytes', async t => {
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'dronelab-update-test-'));
  t.after(() => fs.rmSync(temp, { recursive: true }));
  const contents = 'test disk image bytes';
  const update: ReleaseUpdate = {
    version: '1.3.1',
    size: Buffer.byteLength(contents),
    sha256: createHash('sha256').update(contents).digest('hex'),
    downloadUrl: `${RELEASES_BASE_URL}/download/desktop-v1.3.1/DroneLab-1.3.1-arm64.dmg`,
  };
  const signal = new AbortController().signal;
  const target = path.join(temp, 'valid.dmg');
  const progress: number[] = [];
  const requests: string[] = [];
  await downloadUpdate(update, target, percent => progress.push(percent), signal, async url => {
    requests.push(String(url));
    return requests.length === 1 ? Response.redirect('https://release-assets.githubusercontent.com/asset') : new Response(contents);
  });
  assert.equal(requests.length, 2);
  assert.equal(progress.at(-1), 100);
  assert.equal(fs.readFileSync(target, 'utf8'), contents);

  await assert.rejects(downloadUpdate(update, path.join(temp, 'bad.dmg'), () => {}, signal,
    async () => new Response(contents.toUpperCase())), /checksum/);
  await assert.rejects(downloadUpdate(update, path.join(temp, 'long.dmg'), () => {}, signal,
    async () => new Response(contents + '!')), /larger/);
  await assert.rejects(downloadUpdate(update, path.join(temp, 'offsite.dmg'), () => {}, signal, async url => {
    assert.equal(String(url), update.downloadUrl);
    return Response.redirect('https://example.org/installer');
  }), /outside GitHub/);
});

test('macOS helper exchanges both bundles and can restore the previous one', { skip: process.platform !== 'darwin' }, t => {
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'dronelab-swap-test-'));
  t.after(() => fs.rmSync(temp, { recursive: true }));
  const executable = path.join(temp, 'dronelab-swap-app');
  execFileSync('xcrun', ['clang', '-arch', 'arm64', '-arch', 'x86_64',
    path.resolve(__dirname, '../../scripts/swap-app.c'), '-o', executable]);
  const installed = path.join(temp, 'DroneLab.app');
  const candidate = path.join(temp, 'staged', 'DroneLab.app');
  for (const [bundle, version] of [[installed, 'old'], [candidate, 'new']]) {
    fs.mkdirSync(bundle, { recursive: true });
    fs.writeFileSync(path.join(bundle, 'version'), version);
  }
  execFileSync(executable, [installed, candidate]);
  assert.equal(fs.readFileSync(path.join(installed, 'version'), 'utf8'), 'new');
  assert.equal(fs.readFileSync(path.join(candidate, 'version'), 'utf8'), 'old');
  execFileSync(executable, [installed, candidate]);
  assert.equal(fs.readFileSync(path.join(installed, 'version'), 'utf8'), 'old');
});
