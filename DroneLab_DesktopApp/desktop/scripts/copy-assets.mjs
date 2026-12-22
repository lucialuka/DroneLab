import fs from 'fs';
import path from 'path';

const srcDir = path.resolve('src', 'renderer');
const distDir = path.resolve('dist', 'renderer');

fs.mkdirSync(distDir, { recursive: true });
for (const entry of fs.readdirSync(srcDir)) {
  fs.copyFileSync(path.join(srcDir, entry), path.join(distDir, entry));
}
console.log('Copied renderer assets to dist/renderer');
