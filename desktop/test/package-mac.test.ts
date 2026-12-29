import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

const { copyReleaseArtifacts, electronBuilderArgs } = require('../../scripts/mac-package-lib.cjs') as {
  copyReleaseArtifacts: (fromDir: string, toDir: string) => string[];
  electronBuilderArgs: (argv: string[]) => string[];
};

function makeTempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

test('mac pack: artifacts copy from the temp output into release/', () => {
  const fromDir = makeTempDir('dronelab-pack-from-');
  const toDir = makeTempDir('dronelab-pack-to-');
  try {
    fs.writeFileSync(path.join(fromDir, 'DroneLab-1.2.1-arm64.dmg'), 'dmg');
    fs.mkdirSync(path.join(fromDir, 'mac-arm64', 'DroneLab.app', 'Contents'), { recursive: true });
    fs.writeFileSync(path.join(fromDir, 'mac-arm64', 'DroneLab.app', 'Contents', 'Info.plist'), 'plist');
    fs.writeFileSync(path.join(toDir, 'stale.txt'), 'old');

    const copied = copyReleaseArtifacts(fromDir, toDir);
    assert.deepEqual(copied.sort(), ['DroneLab-1.2.1-arm64.dmg', 'mac-arm64']);
    assert.equal(fs.readFileSync(path.join(toDir, 'DroneLab-1.2.1-arm64.dmg'), 'utf-8'), 'dmg');
    assert.equal(
      fs.readFileSync(path.join(toDir, 'mac-arm64', 'DroneLab.app', 'Contents', 'Info.plist'), 'utf-8'),
      'plist'
    );
    assert.equal(fs.existsSync(path.join(toDir, 'stale.txt')), true);
  } finally {
    fs.rmSync(fromDir, { recursive: true, force: true });
    fs.rmSync(toDir, { recursive: true, force: true });
  }
});

test('mac pack: electron-builder is pointed at a temp output directory', () => {
  assert.deepEqual(electronBuilderArgs(['--arm64']), ['--mac', 'dmg', 'zip', '--arm64', '--publish', 'never']);
  assert.deepEqual(
    electronBuilderArgs(['--mac', 'dmg', 'zip', '--x64', '--publish', 'never', '--config.directories.output=/ignored']),
    ['--mac', 'dmg', 'zip', '--x64', '--publish', 'never']
  );
});

test('mac pack: signing verifies the temp copy and packaging stays off iCloud paths', () => {
  const afterPack = fs.readFileSync(path.resolve(__dirname, '../../scripts/after-pack.cjs'), 'utf-8');
  assert.match(afterPack, /codesign', \['--verify', '--deep', '--strict', staged\]/);
  assert.match(afterPack, /ditto', \[staged, appPath\]/);

  const pack = fs.readFileSync(path.resolve(__dirname, '../../scripts/package-mac.mjs'), 'utf-8');
  assert.match(pack, /mkdtempSync\(path\.join\(os\.tmpdir\(\), 'dronelab-release-'\)\)/);
  assert.match(pack, /--config\.directories\.output=\$\{tmpOut\}/);
  assert.match(pack, /copyReleaseArtifacts\(tmpOut, releaseDir\)/);
  assert.match(pack, /build-icon\.mjs/);
  assert.match(pack, /if \(!process\.env\[key\]\) delete process\.env\[key\]/);
  assert.match(pack, /CSC_IDENTITY_AUTO_DISCOVERY = 'false'/);

  const icon = fs.readFileSync(path.resolve(__dirname, '../../scripts/build-icon.mjs'), 'utf-8');
  assert.match(icon, /icon\.png/);
  assert.match(icon, /iconutil/);

  const release = fs.readFileSync(path.resolve(__dirname, '../../../.github/workflows/release-desktop.yml'), 'utf-8');
  assert.match(release, /needs: verify/);
  assert.match(release, /CSC_LINK: \$\{\{ secrets\.MAC_CERTS \}\}/);
  assert.match(release, /for name in CSC_LINK CSC_KEY_PASSWORD APPLE_ID APPLE_APP_SPECIFIC_PASSWORD APPLE_TEAM_ID/);
  assert.match(release, /xcrun stapler validate "\$1"[\s\S]*spctl --assess[\s\S]*uses: softprops\/action-gh-release/);

  const pkg = JSON.parse(fs.readFileSync(path.resolve(__dirname, '../../package.json'), 'utf-8')) as {
    scripts: Record<string, string>;
  };
  assert.match(pkg.scripts['dist:mac:arm64'], /package-mac\.mjs --arm64/);
  assert.match(pkg.scripts['dist:mac:x64'], /package-mac\.mjs --x64/);
  assert.match(pkg.scripts['dist:mac:all'], /package-mac\.mjs --arm64 --x64/);

  const ci = fs.readFileSync(path.resolve(__dirname, '../../../.github/workflows/desktop-ci.yml'), 'utf-8');
  assert.match(ci, /node scripts\/package-mac\.mjs --mac dmg zip/);
  assert.match(ci, /codesign --verify --deep --strict "\$APP"/);
  assert.match(ci, /codesign --verify --deep --strict "\$MOUNT\/DroneLab\.app"/);
});
