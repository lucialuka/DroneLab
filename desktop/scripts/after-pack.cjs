const { execFileSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const { copyPath } = require('./mac-package-lib.cjs');
const path = require('path');

exports.default = async function afterPack(context) {
  const mac = context.electronPlatformName === 'darwin';
  const resources = mac
    ? path.join(context.appOutDir, `${context.packager.appInfo.productFilename}.app`, 'Contents', 'Resources')
    : path.join(context.appOutDir, 'resources');
  const runtime = path.join(resources, 'engine', 'python');
  const pythonFiles = fs.existsSync(path.join(runtime, 'bin', 'python3'))
    ? ['python/bin/python3']
    : ['python/arm64/bin/python3', 'python/x64/bin/python3'];
  for (const file of [...pythonFiles, 'app/backend/desktop_server.py', 'ui/index.html']) {
    if (!fs.existsSync(path.join(resources, 'engine', file))) {
      throw new Error(`Engine is missing ${file}. Run: node scripts/build-engine.mjs --arch <arch>`);
    }
  }
  if (!mac) return;
  // The same unprivileged helper can atomically exchange bundles on either Mac architecture.
  execFileSync('xcrun', [
    'clang', '-arch', 'arm64', '-arch', 'x86_64', '-mmacosx-version-min=12.0',
    path.join(__dirname, 'swap-app.c'), '-o', path.join(resources, 'dronelab-swap-app'),
  ], { stdio: 'inherit' });
  fs.copyFileSync(path.join(__dirname, 'install-update.sh'), path.join(resources, 'install-update.sh'));
  const appPath = path.resolve(resources, '..', '..');
  // iCloud Desktop re-stamps FinderInfo as soon as it is cleared, and codesign
  // refuses that. Sign a copy in the temp folder, which File Provider does not watch.
  const stage = fs.mkdtempSync(path.join(os.tmpdir(), 'dronelab-sign-'));
  const staged = path.join(stage, path.basename(appPath));
  try {
    copyPath(appPath, staged);
    // HFS+ disk images convert hidden file flags into FinderInfo attributes.
    execFileSync('chflags', ['-R', 'nohidden', staged], { stdio: 'inherit' });
    execFileSync('xattr', ['-cr', staged], { stdio: 'inherit' });
    // Ad-hoc signature so unsigned builds still open on Apple Silicon. A Developer ID
    // identity, when configured, re-signs over this afterwards.
    execFileSync('codesign', ['--force', '--deep', '--sign', '-', staged], { stdio: 'inherit' });
    execFileSync('codesign', ['--verify', '--deep', '--strict', staged], { stdio: 'inherit' });
    fs.rmSync(appPath, { recursive: true, force: true });
    // Avoid a third full-sized copy on the temporary build volume.
    try {
      fs.renameSync(staged, appPath);
    } catch (err) {
      if (err.code !== 'EXDEV') throw err;
      execFileSync('ditto', [staged, appPath], { stdio: 'inherit' });
    }
  } finally {
    fs.rmSync(stage, { recursive: true, force: true });
  }
};
