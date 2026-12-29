const { execFileSync } = require('child_process');
const fs = require('fs');
const path = require('path');

function copyPath(src, dest) {
  fs.rmSync(dest, { recursive: true, force: true });
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  // ditto keeps the code signature, resource forks, and executable bits.
  if (process.platform === 'darwin') {
    // APFS clones share unmodified blocks for the two Python runtimes.
    // Keep ditto for destinations that do not support copy-on-write.
    try {
      execFileSync('/bin/cp', ['-cR', src, dest], { stdio: 'pipe' });
    } catch {
      fs.rmSync(dest, { recursive: true, force: true });
      execFileSync('ditto', [src, dest], { stdio: 'inherit' });
    }
    return;
  }
  fs.cpSync(src, dest, { recursive: true });
}

function copyReleaseArtifacts(fromDir, toDir, include = () => true) {
  fs.mkdirSync(toDir, { recursive: true });
  const copied = [];
  for (const name of fs.readdirSync(fromDir).filter(include)) {
    copyPath(path.join(fromDir, name), path.join(toDir, name));
    copied.push(name);
  }
  return copied;
}

function electronBuilderArgs(argv) {
  const args = argv.filter((arg) => !arg.startsWith('--config.directories.output='));
  if (!args.includes('--mac') && !args.includes('-m') && !args.includes('--macos')) {
    args.unshift('--mac', 'dmg', 'zip');
  }
  if (!args.includes('--publish') && !args.includes('-p')) {
    args.push('--publish', 'never');
  }
  return args;
}

module.exports = { copyPath, copyReleaseArtifacts, electronBuilderArgs };
