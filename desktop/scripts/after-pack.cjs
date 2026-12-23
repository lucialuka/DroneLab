const { execFileSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

exports.default = async function afterPack(context) {
  const mac = context.electronPlatformName === 'darwin';
  const resources = mac
    ? path.join(context.appOutDir, `${context.packager.appInfo.productFilename}.app`, 'Contents', 'Resources')
    : path.join(context.appOutDir, 'resources');
  for (const file of ['python/bin/python3', 'app/backend/desktop_server.py', 'ui/index.html']) {
    if (!fs.existsSync(path.join(resources, 'engine', file))) {
      throw new Error(`Engine is missing ${file}. Run: node scripts/build-engine.mjs --arch <arch>`);
    }
  }
  if (!mac) return;
  const appPath = path.resolve(resources, '..', '..');
  // iCloud Desktop and Finder copies stamp FinderInfo, and codesign refuses that.
  execFileSync('xattr', ['-cr', appPath], { stdio: 'inherit' });
  // Ad-hoc signature so unsigned builds still open on Apple Silicon. A Developer ID
  // identity, when configured, re-signs over this afterwards.
  execFileSync('codesign', ['--force', '--deep', '--sign', '-', appPath], {
    stdio: 'inherit',
  });
};
