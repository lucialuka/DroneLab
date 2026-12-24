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

const tmpOut = fs.mkdtempSync(path.join(os.tmpdir(), 'dronelab-release-'));
const builderCli = path.join(desktopDir, 'node_modules', 'electron-builder', 'cli.js');
const builderArgs = [
  ...electronBuilderArgs(process.argv.slice(2)),
  `--config.directories.output=${tmpOut}`,
];

let status = 1;
try {
  const result = spawnSync(process.execPath, [builderCli, ...builderArgs], {
    cwd: desktopDir,
    stdio: 'inherit',
    env: process.env,
  });
  status = result.status ?? 1;
  if (status === 0) {
    const copied = copyReleaseArtifacts(tmpOut, releaseDir);
    if (!copied.some((name) => name.endsWith('.dmg') || name.startsWith('mac'))) {
      throw new Error(`Packaging finished but ${tmpOut} had no Mac artifacts to copy.`);
    }
    console.log(`Copied Mac artifacts from ${tmpOut} to ${releaseDir}`);
  }
} finally {
  fs.rmSync(tmpOut, { recursive: true, force: true });
}

process.exit(status);
