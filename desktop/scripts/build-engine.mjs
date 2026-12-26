#!/usr/bin/env node
// Stages the self-contained engine (private Python, backend code, built UI) that
// electron-builder copies into the app, so users install nothing and run no commands.
//
//   node scripts/build-engine.mjs [--arch arm64|x64] [--skip-ui]
//   node scripts/build-engine.mjs --lock [--platform darwin|linux] [--arch ...]

import { execFileSync } from 'child_process';
import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const desktopDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const repoDir = path.resolve(desktopDir, '..');
const runtimeDir = path.join(desktopDir, 'runtime');
const cacheDir = path.join(desktopDir, '.cache');

const PYTHON_RELEASE = '20261215';
const PYTHON_VERSION = '3.12.16';
const UV_VERSION = '0.9.18';
const MACOS_MIN = '12.0';

const TARGETS = {
  'darwin-arm64': {
    triple: 'aarch64-apple-darwin',
    sha256: '608715a9847420a9928bdf8d2fb8138b85fdd688880a5f957c25513160597255',
    uvPlatform: 'aarch64-apple-darwin',
    pins: ['torch==2.11.0'],
  },
  'darwin-x64': {
    triple: 'x86_64-apple-darwin',
    sha256: 'c6383b7e07bfda82bde259e716b1a66b57e794601bc883c4a60a14d5685fa995',
    uvPlatform: 'x86_64-apple-darwin',
    // Last PyTorch with Intel Mac wheels; it needs NumPy 1.x (and PyArrow <20 for NumPy 1.x).
    pins: ['torch==2.2.2', 'numpy==1.26.4', 'pyarrow<20'],
  },
  'linux-x64': {
    triple: 'x86_64-unknown-linux-gnu',
    sha256: '482ab7e324d42b0701f9ae88a8a86e9591b84a9a89d69e91d760796474609aad',
    uvPlatform: 'x86_64-unknown-linux-gnu',
    pins: ['torch==2.11.0'],
    index: 'https://download.pytorch.org/whl/cpu',
  },
};

const args = process.argv.slice(2);
const flag = (name) => args.includes(name);
const option = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
};

const arch = option('--arch', process.arch);
const platform = flag('--lock') ? option('--platform', process.platform) : process.platform;
const key = `${platform}-${arch}`;
const target = TARGETS[key];
if (!target) {
  console.error(`[engine] Unsupported target ${key}. Use one of: ${Object.keys(TARGETS).join(', ')}`);
  process.exit(1);
}

const outDir = path.resolve(option('--out', path.join(desktopDir, 'engine', arch)));
const lockFile = path.join(runtimeDir, `requirements-${key}.lock`);

const log = (message) => console.log(`[engine] ${message}`);
const run = (cmd, cmdArgs, opts = {}) => execFileSync(cmd, cmdArgs, { stdio: 'inherit', ...opts });
const sha256 = (file) => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');

async function downloadPython(target) {
  const name = `cpython-${PYTHON_VERSION}+${PYTHON_RELEASE}-${target.triple}-install_only_stripped.tar.gz`;
  const file = path.join(cacheDir, name);
  if (!fs.existsSync(file) || sha256(file) !== target.sha256) {
    const url = `https://github.com/astral-sh/python-build-standalone/releases/download/${PYTHON_RELEASE}/${encodeURIComponent(name)}`;
    log(`Downloading ${name}`);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Download failed: ${res.status} ${url}`);
    fs.mkdirSync(cacheDir, { recursive: true });
    fs.writeFileSync(file, Buffer.from(await res.arrayBuffer()));
    const actual = sha256(file);
    if (actual !== target.sha256) {
      fs.rmSync(file);
      throw new Error(`Checksum mismatch for ${name}: ${actual}`);
    }
  }
  return file;
}

function extractPython(tarball, into) {
  fs.rmSync(into, { recursive: true, force: true });
  fs.mkdirSync(into, { recursive: true });
  run('tar', ['-xzf', tarball, '-C', into]);
  return path.join(into, 'python', 'bin', 'python3');
}

function uvBinary(python, hostKey) {
  const venv = path.join(cacheDir, `uv-${UV_VERSION}-${hostKey}`);
  const uv = path.join(venv, 'bin', 'uv');
  if (!fs.existsSync(uv)) {
    run(python, ['-m', 'venv', venv]);
    run(path.join(venv, 'bin', 'python'), ['-m', 'pip', 'install', '--quiet', `uv==${UV_VERSION}`]);
  }
  return uv;
}

const uvEnv = { ...process.env, MACOSX_DEPLOYMENT_TARGET: MACOS_MIN };
const indexArgs = target.index ? ['--extra-index-url', target.index, '--index-strategy', 'unsafe-best-match'] : [];

function lock(uv) {
  const constraints = path.join(cacheDir, `constraints-${key}.txt`);
  fs.writeFileSync(constraints, `${target.pins.join('\n')}\n`);
  run(
    uv,
    [
      'pip', 'compile', path.join(runtimeDir, 'requirements.in'),
      '--constraint', constraints,
      '--python-platform', target.uvPlatform,
      '--python-version', '3.12',
      '--only-binary', ':all:',
      '--no-header', '--no-annotate',
      '--emit-index-url',
      '--output-file', lockFile,
      ...indexArgs,
    ],
    { env: uvEnv }
  );
  log(`Wrote ${path.relative(desktopDir, lockFile)}`);
}

function installPackages(uv, python) {
  if (!fs.existsSync(lockFile)) lock(uv);
  run(
    uv,
    [
      'pip', 'install',
      '--python', python,
      '--break-system-packages',
      '--python-platform', target.uvPlatform,
      '--only-binary', ':all:',
      '--link-mode', 'copy',
      '--requirement', lockFile,
      ...indexArgs,
    ],
    { env: uvEnv }
  );
}

function copyTree(src, dst, skip) {
  fs.cpSync(src, dst, {
    recursive: true,
    filter: (entry) => !skip(path.relative(src, entry).split(path.sep), path.basename(entry)),
  });
}

function copyBackend(appDir) {
  copyTree(path.join(repoDir, 'backend'), path.join(appDir, 'backend'), (parts, name) => {
    if (['.venv', '__pycache__', '.pytest_cache'].includes(name)) return true;
    // Tests, developer scripts and any local secrets never ship.
    if (parts[0] === 'tests' || parts[0] === 'scripts') return true;
    return name.startsWith('.env');
  });
  const relay = (process.env.DRONELAB_LUCIA_RELAY_URL || '').trim();
  if (relay) fs.writeFileSync(path.join(appDir, 'backend', 'ai', 'lucia', 'relay_url.txt'), `${relay}\n`);
}

function buildUi(uiDir) {
  const frontend = path.join(repoDir, 'frontend');
  const dist = path.join(frontend, 'dist');
  if (!flag('--skip-ui')) {
    if (!fs.existsSync(path.join(frontend, 'node_modules'))) run('npm', ['ci'], { cwd: frontend });
    // An empty base URL keeps every request on the app's own local server.
    run('npm', ['run', 'build'], { cwd: frontend, env: { ...process.env, VITE_API_BASE_URL: '' } });
  }
  if (!fs.existsSync(path.join(dist, 'index.html'))) throw new Error('frontend/dist is missing; build the UI first.');
  copyTree(dist, uiDir, (_parts, name) => name === 'CNAME' || name === '.nojekyll');
}

function prune(pythonRoot) {
  const lib = path.join(pythonRoot, 'lib', 'python3.12');
  const site = path.join(lib, 'site-packages');
  const remove = [
    path.join(pythonRoot, 'include'),
    path.join(pythonRoot, 'share'),
    path.join(lib, 'idlelib'),
    path.join(lib, 'tkinter'),
    path.join(lib, 'turtledemo'),
    path.join(lib, 'ensurepip'),
    path.join(site, 'pip'),
    path.join(site, 'torch', 'include'),
    path.join(site, 'torch', 'share'),
    path.join(site, 'torch', 'test'),
    path.join(site, 'pyarrow', 'include'),
  ];
  for (const dir of remove) fs.rmSync(dir, { recursive: true, force: true });
  const walk = (dir) => {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        const testSuite = entry.name === 'tests' && full.startsWith(site + path.sep);
        if (entry.name === '__pycache__' || testSuite) fs.rmSync(full, { recursive: true, force: true });
        else walk(full);
      } else if (entry.name.endsWith('.a') || entry.name.endsWith('.lib')) {
        fs.rmSync(full);
      }
    }
  };
  walk(pythonRoot);
}

function precompile(python, dirs) {
  // Hash-based, unchecked .pyc stay valid after packaging and nothing is written
  // into the signed app bundle at run time.
  try {
    run(python, ['-m', 'compileall', '-q', '-j', '0', '--invalidation-mode', 'unchecked-hash', ...dirs], {
      stdio: ['ignore', 'ignore', 'inherit'],
    });
  } catch {
    log('Some files did not precompile (templates and test data are expected).');
  }
}

if (flag('--lock')) {
  // Resolution is cross-platform, so uv always runs on this machine's Python.
  const hostKey = `${process.platform}-${process.arch}`;
  const tarball = await downloadPython(TARGETS[hostKey]);
  const python = extractPython(tarball, path.join(cacheDir, `lock-python-${hostKey}`));
  lock(uvBinary(python, hostKey));
  process.exit(0);
}
const tarball = await downloadPython(target);

log(`Staging ${key} engine in ${path.relative(desktopDir, outDir) || outDir}`);
for (const part of ['python', 'app', 'ui']) fs.rmSync(path.join(outDir, part), { recursive: true, force: true });
fs.mkdirSync(outDir, { recursive: true });
const staging = path.join(cacheDir, `stage-${key}`);
extractPython(tarball, staging);
fs.cpSync(path.join(staging, 'python'), path.join(outDir, 'python'), { recursive: true, verbatimSymlinks: true });
fs.rmSync(staging, { recursive: true, force: true });
const python = path.join(outDir, 'python', 'bin', 'python3');

installPackages(uvBinary(python, key), python);
copyBackend(path.join(outDir, 'app'));
buildUi(path.join(outDir, 'ui'));
prune(path.join(outDir, 'python'));
precompile(python, [path.join(outDir, 'python', 'lib'), path.join(outDir, 'app')]);
run(python, ['-s', '-B', '-c', 'import torch, numpy, fastapi, uvicorn, safetensors; import backend.main'], {
  env: { ...process.env, PYTHONPATH: path.join(outDir, 'app'), DRONELAB_HOME: path.join(cacheDir, 'import-check') },
});
log('Engine ready.');
