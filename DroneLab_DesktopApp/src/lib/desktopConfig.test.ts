import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_BUILD_CONFIG,
  validateBuildConfig,
  hasValidationErrors,
  getMacArtifactFilenames,
  renderElectronBuilderYaml,
  renderDesktopPackageJson,
  migrateStudioConfig,
} from './desktopConfig';

test('default DroneLab build config passes validation with both Apple Silicon and Intel targets', () => {
  const errors = validateBuildConfig(DEFAULT_BUILD_CONFIG);
  assert.equal(hasValidationErrors(errors), false);
  assert.deepEqual(DEFAULT_BUILD_CONFIG.architectures, ['arm64', 'x64']);
});

test('validation rejects invalid semver, out-of-range ports, duplicate ports, and empty architectures', () => {
  const errors = validateBuildConfig({
    ...DEFAULT_BUILD_CONFIG,
    version: 'v1',
    uiPort: 80,
    apiPort: 80,
    architectures: [],
    appId: 'invalid',
  });
  assert.equal(hasValidationErrors(errors), true);
  assert.ok(errors.version);
  assert.ok(errors.uiPort);
  assert.ok(errors.apiPort);
  assert.ok(errors.architectures);
  assert.ok(errors.appId);
});

test('validation rejects identical UI and API ports', () => {
  const errors = validateBuildConfig({
    ...DEFAULT_BUILD_CONFIG,
    uiPort: 5173,
    apiPort: 5173,
  });
  assert.equal(hasValidationErrors(errors), true);
  assert.match(errors.apiPort || '', /differ/i);
});

test('artifact filenames include both arm64 and x64 .dmg and .zip outputs', () => {
  const artifacts = getMacArtifactFilenames({
    ...DEFAULT_BUILD_CONFIG,
    version: '1.2.1',
    architectures: ['arm64', 'x64'],
    includeAutoUpdateZip: true,
  });
  assert.equal(artifacts.length, 2);
  assert.equal(artifacts[0].dmg, 'DroneLab-1.2.1-arm64.dmg');
  assert.equal(artifacts[0].zip, 'DroneLab-1.2.1-arm64-mac.zip');
  assert.equal(artifacts[1].dmg, 'DroneLab-1.2.1-x64.dmg');
  assert.equal(artifacts[1].zip, 'DroneLab-1.2.1-x64-mac.zip');
});

test('rendered electron-builder.yml reflects Intel + Apple Silicon targets, signing mode, and GitHub release channel', () => {
  const yaml = renderElectronBuilderYaml({
    ...DEFAULT_BUILD_CONFIG,
    updateChannel: 'beta',
    signingMode: 'developer-id',
  });
  assert.match(yaml, /- arm64/);
  assert.match(yaml, /- x64/);
  assert.match(yaml, /hardenedRuntime: true/);
  assert.match(yaml, /releaseType: prerelease/);
  assert.match(yaml, /owner: lucialuka/);
  assert.match(yaml, /repo: DroneLab/);
});

test('rendered package.json contains valid JSON with selected macOS dist scripts', () => {
  const pkg = JSON.parse(
    renderDesktopPackageJson({
      ...DEFAULT_BUILD_CONFIG,
      version: '1.0.1',
      architectures: ['arm64', 'x64'],
    })
  );
  assert.equal(pkg.version, '1.0.1');
  assert.match(pkg.scripts['dist:mac:all'], /--arm64 --x64/);
  assert.match(pkg.scripts['dist:mac:x64'], /--x64/);
});

test('migrateStudioConfig safely recovers from malformed or older saved state', () => {
  const migrated = migrateStudioConfig({
    version: '1.3.0',
    uiPort: 5190,
    architectures: ['arm64', 'bogus'],
    updateChannel: 'beta',
  });
  assert.equal(migrated.schemaVersion, 1);
  assert.equal(migrated.version, '1.3.0');
  assert.equal(migrated.uiPort, 5190);
  assert.deepEqual(migrated.architectures, ['arm64']);
  assert.equal(migrated.updateChannel, 'beta');
});
