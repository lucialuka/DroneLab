#!/usr/bin/env node
// Pack, sign, and build the Mac DMG outside the checkout. iCloud Desktop and
// Documents re-stamp com.apple.FinderInfo on every file File Provider watches,
// and codesign --strict rejects that. /tmp is not watched, so the signed app
// and the DMG stay valid. Finished artifacts are copied back to desktop/release/.

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { copyReleaseArtifacts, electronBuilderArgs } = require('./mac-package-lib.cjs');

const desktopDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const releaseDir = path.join(desktopDir, 'release');

if (process.platform !== 'darwin') {
  console.error('macOS packaging must run on macOS.');
  process.exit(1);
}

// GitHub Actions sets missing secrets to empty strings. electron-builder then
// treats CSC_LINK as a certificate path and fails with "<cwd> not a file".
for (const key of [
  'CSC_LINK',
  'CSC_KEY_PASSWORD',
  'CSC_NAME',
  'APPLE_ID',
  'APPLE_APP_SPECIFIC_PASSWORD',
  'APPLE_TEAM_ID',
]) {
  if (!process.env[key]) delete process.env[key];
}
if (!process.env.CSC_LINK) process.env.CSC_IDENTITY_AUTO_DISCOVERY = 'false';

const icon = spawnSync(process.execPath, [path.join(desktopDir, 'scripts', 'build-icon.mjs')], {
  cwd: desktopDir,
  stdio: 'inherit',
});
if (icon.status !== 0) process.exit(icon.status ?? 1);

const builderCli = path.join(desktopDir, 'node_modules', 'electron-builder', 'cli.js');
const args = process.argv.slice(2);
const universalOnly = args.includes('--universal-dmg');
const bothMacArchitectures = args.includes('--arm64') && args.includes('--x64');
const universalOptions = universalOnly ? args.filter((arg) => arg !== '--universal-dmg') : [];

function packageMac(universalDmg) {
  const tmpOut = fs.mkdtempSync(path.join(os.tmpdir(), 'dronelab-release-'));
  const modeArgs = universalDmg
    ? ['--mac', 'dmg', '--universal', '--config', 'electron-builder.universal.cjs', ...universalOptions]
    : args;
  try {
    const result = spawnSync(process.execPath, [
      builderCli,
      ...electronBuilderArgs(modeArgs),
      `--config.directories.output=${tmpOut}`,
    ], {
      cwd: desktopDir,
      stdio: 'inherit',
      env: process.env,
    });
    if (result.status !== 0) return result.status ?? 1;

    const copied = universalDmg
      ? copyReleaseArtifacts(tmpOut, releaseDir, (name) => name === 'mac-universal' || name.includes('-universal.dmg'))
      : copyReleaseArtifacts(tmpOut, releaseDir);
    if (!copied.some((name) => name.endsWith('.dmg') || name.startsWith('mac'))) {
      throw new Error(`Packaging finished but ${tmpOut} had no Mac artifacts to copy.`);
    }
    if (universalDmg) {
      const { version } = require('../package.json');
      fs.copyFileSync(
        path.join(releaseDir, `DroneLab-${version}-universal.dmg`),
        path.join(releaseDir, 'DroneLab-macOS-universal.dmg'),
      );
    }
    console.log(`Copied Mac artifacts from ${tmpOut} to ${releaseDir}`);
    return 0;
  } finally {
    fs.rmSync(tmpOut, { recursive: true, force: true });
  }
}

const status = packageMac(universalOnly);
process.exit(status === 0 && bothMacArchitectures && !universalOnly ? packageMac(true) : status);
