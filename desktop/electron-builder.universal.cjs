module.exports = {
  extends: './electron-builder.base.yml',
  extraResources: [
    { from: 'engine/arm64/app', to: 'engine/app' },
    { from: 'engine/arm64/ui', to: 'engine/ui' },
    { from: 'engine/arm64/python', to: 'engine/python/arm64' },
    { from: 'engine/x64/python', to: 'engine/python/x64' },
  ],
  mac: {
    target: [{ target: 'dmg', arch: ['universal'] }],
    // Both staging apps deliberately carry the same two private runtimes.
    x64ArchFiles: 'Contents/Resources/engine/python/**',
  },
};
