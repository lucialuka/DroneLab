const { Arch } = require('electron-builder');
const path = require('node:path');
const { copyPath } = require('./mac-package-lib.cjs');
const { default: afterPack } = require('./after-pack.cjs');

exports.default = async function afterPackUniversal(context) {
  // electron-builder calls this hook for both slices and again for the merged app.
  // The slices must stay unsigned and the Python runtimes are already architecture-specific.
  if (context.arch !== Arch.universal) return;

  const source = path.resolve(__dirname, '..', 'engine');
  const app = `${context.packager.appInfo.productFilename}.app`;
  const engine = path.join(context.appOutDir, app, 'Contents', 'Resources', 'engine');
  copyPath(path.join(source, 'arm64', 'app'), path.join(engine, 'app'));
  copyPath(path.join(source, 'arm64', 'ui'), path.join(engine, 'ui'));
  for (const arch of ['arm64', 'x64']) {
    copyPath(path.join(source, arch, 'python'), path.join(engine, 'python', arch));
  }
  await afterPack(context);
};
