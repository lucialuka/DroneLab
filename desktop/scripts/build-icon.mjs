#!/usr/bin/env node
// Rebuild build/icon.icns from the current icon.png. electron-builder prefers an
// existing icns, and a stale gitignored copy would otherwise ship the old logo.

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const desktopDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const png = path.join(desktopDir, 'build', 'icon.png');
const icns = path.join(desktopDir, 'build', 'icon.icns');
const iconset = path.join(desktopDir, 'build', 'icon.iconset');

if (process.platform !== 'darwin') {
  console.error('macOS icon generation must run on macOS.');
  process.exit(1);
}
if (!fs.existsSync(png)) {
  throw new Error(`Missing ${png}`);
}

const sizes = [
  [16, 'icon_16x16.png'],
  [32, 'icon_16x16@2x.png'],
  [32, 'icon_32x32.png'],
  [64, 'icon_32x32@2x.png'],
  [128, 'icon_128x128.png'],
  [256, 'icon_128x128@2x.png'],
  [256, 'icon_256x256.png'],
  [512, 'icon_256x256@2x.png'],
  [512, 'icon_512x512.png'],
  [1024, 'icon_512x512@2x.png'],
];

fs.rmSync(iconset, { recursive: true, force: true });
fs.mkdirSync(iconset, { recursive: true });
for (const [size, name] of sizes) {
  execFileSync('sips', ['-z', String(size), String(size), png, '--out', path.join(iconset, name)], {
    stdio: 'ignore',
  });
}
execFileSync('iconutil', ['-c', 'icns', iconset, '-o', icns], { stdio: 'inherit' });
fs.rmSync(iconset, { recursive: true, force: true });
console.log(`[icon] Wrote ${path.relative(desktopDir, icns)} from icon.png`);
