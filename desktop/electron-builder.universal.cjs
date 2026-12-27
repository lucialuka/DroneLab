module.exports = {
  extends: './electron-builder.base.yml',
  afterPack: 'scripts/after-pack-universal.cjs',
  mac: {
    target: [{ target: 'dmg', arch: ['universal'] }],
  },
};
