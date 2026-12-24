import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const root = path.resolve(__dirname, '..');

const srcRenderer = path.join(root, 'src', 'renderer');
const distRenderer = path.join(root, 'dist', 'renderer');
const srcTrayIcons = path.join(root, 'build', 'tray');
const distTrayIcons = path.join(root, 'dist', 'assets', 'tray');

function copyRecursive(srcDir, dstDir, filter) {
  if (!fs.existsSync(srcDir)) return;
  fs.mkdirSync(dstDir, { recursive: true });
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    const srcPath = path.join(srcDir, entry.name);
    const dstPath = path.join(dstDir, entry.name);
    if (entry.isDirectory()) {
      copyRecursive(srcPath, dstPath, filter);
    } else if (entry.isFile() && (!filter || filter(entry.name))) {
      fs.copyFileSync(srcPath, dstPath);
    }
  }
}

copyRecursive(srcRenderer, distRenderer);
copyRecursive(srcTrayIcons, distTrayIcons, (name) => name.endsWith('.png'));
console.log('[copy-assets] Copied renderer assets to dist/renderer and tray icons to dist/assets/tray');
