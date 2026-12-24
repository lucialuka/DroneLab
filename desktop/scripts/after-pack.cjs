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
  // iCloud Desktop re-stamps FinderInfo as soon as it is cleared, and codesign
  // refuses that. Sign a copy in the temp folder, which File Provider does not watch.
  const stage = fs.mkdtempSync(path.join(os.tmpdir(), 'dronelab-sign-'));
  const staged = path.join(stage, path.basename(appPath));
  try {
    execFileSync('ditto', [appPath, staged], { stdio: 'inherit' });
    execFileSync('xattr', ['-cr', staged], { stdio: 'inherit' });
    // Ad-hoc signature so unsigned builds still open on Apple Silicon. A Developer ID
    // identity, when configured, re-signs over this afterwards.
    execFileSync('codesign', ['--force', '--deep', '--sign', '-', staged], { stdio: 'inherit' });
    execFileSync('codesign', ['--verify', '--deep', '--strict', staged], { stdio: 'inherit' });
    fs.rmSync(appPath, { recursive: true, force: true });
    execFileSync('ditto', [staged, appPath], { stdio: 'inherit' });
  } finally {
    fs.rmSync(stage, { recursive: true, force: true });
  }
};
