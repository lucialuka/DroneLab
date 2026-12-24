#!/usr/bin/env node
// Rasterizes desktop/build/tray/{tray-light,tray-dark}.svg into crisp 1x (18x18)
// and 2x (36x36) PNG assets using Electron's embedded Chromium SVG renderer.
// Run manually whenever tray SVGs change: `node scripts/build-tray-icons.mjs`.

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const desktopDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const trayDir = path.join(desktopDir, 'build', 'tray');
const electronBin = path.join(desktopDir, 'node_modules', '.bin', 'electron');

const script = `
const { app, BrowserWindow } = require('electron');
const fs = require('fs');
const path = require('path');

const trayDir = ${JSON.stringify(trayDir)};
app.disableHardwareAcceleration();
app.whenReady().then(async () => {
  const win = new BrowserWindow({
    width: 128,
    height: 128,
    show: false,
    transparent: true,
    frame: false,
    webPreferences: { offscreen: true },
  });
  await win.loadURL('about:blank');

  async function render(svgText, pxSize, forcePureBlack) {
    const b64 = Buffer.from(svgText).toString('base64');
    const dataUrl = await win.webContents.executeJavaScript(\`
      new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => {
          const c = document.createElement('canvas');
          c.width = \${pxSize};
          c.height = \${pxSize};
          const ctx = c.getContext('2d');
          ctx.clearRect(0, 0, \${pxSize}, \${pxSize});
          ctx.drawImage(img, 0, 0, \${pxSize}, \${pxSize});
          if (\${forcePureBlack}) {
            const id = ctx.getImageData(0, 0, \${pxSize}, \${pxSize});
            for (let i = 0; i < id.data.length; i += 4) {
              if (id.data[i + 3] > 0) {
                id.data[i] = 0;
                id.data[i + 1] = 0;
                id.data[i + 2] = 0;
              }
            }
            ctx.putImageData(id, 0, 0);
          }
          resolve(c.toDataURL('image/png'));
        };
        img.onerror = (e) => reject(String(e));
        img.src = 'data:image/svg+xml;base64,' + \${JSON.stringify(b64)};
      })
    \`);
    return Buffer.from(dataUrl.replace(/^data:image\\/png;base64,/, ''), 'base64');
  }

  for (const [variant, pureBlack] of [['light', true], ['dark', false]]) {
    const svg = fs.readFileSync(path.join(trayDir, \`tray-\${variant}.svg\`), 'utf-8');
    fs.writeFileSync(path.join(trayDir, \`tray-\${variant}.png\`), await render(svg, 18, pureBlack));
    fs.writeFileSync(path.join(trayDir, \`tray-\${variant}@2x.png\`), await render(svg, 36, pureBlack));
  }
  console.log('[tray-icons] Wrote 1x and 2x PNG assets to build/tray/');
  app.quit();
}).catch((err) => {
  console.error(err);
  process.exit(1);
});
`;

const tmpScript = path.join(os.tmpdir(), `dronelab-tray-render-${process.pid}.cjs`);
fs.writeFileSync(tmpScript, script, 'utf-8');
try {
  const result = spawnSync(electronBin, [tmpScript], { stdio: 'inherit', cwd: desktopDir });
  process.exit(result.status ?? 1);
} finally {
  fs.rmSync(tmpScript, { force: true });
}
