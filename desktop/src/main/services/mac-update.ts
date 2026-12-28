import { execFile, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { constants, existsSync, promises as fs } from 'node:fs';
import path from 'node:path';
import { promisify } from 'node:util';
import { resolveEngineLayout } from './engine-paths';
import { GITHUB_HEADERS, isReleaseDownloadUrl, MacTarget, ReleaseUpdate } from './update-release';

const BUNDLE_ID = 'com.lucialuka.dronelab.desktop';
const run = promisify(execFile);
const SWAPPER = 'dronelab-swap-app';
const LAUNCHER = 'install-update.sh';

export function macUpdateTarget(resources: string, arch: string): MacTarget | undefined {
  const python = path.join(resources, 'engine', 'python');
  if (existsSync(path.join(python, 'arm64/bin/python3')) && existsSync(path.join(python, 'x64/bin/python3'))) {
    return 'universal';
  }
  return arch === 'arm64' || arch === 'x64' ? arch : undefined;
}

export async function downloadUpdate(
  release: ReleaseUpdate, file: string, progress: (percent: number) => void,
  signal: AbortSignal, request: typeof fetch = fetch
): Promise<void> {
  let url = new URL(release.downloadUrl);
  for (let redirects = 0; redirects <= 5; redirects++) {
    if (!isReleaseDownloadUrl(url)) throw new Error('The installer download was redirected outside GitHub.');
    const response = await request(url, {
      headers: { 'User-Agent': GITHUB_HEADERS['User-Agent'] },
      redirect: 'manual',
      signal,
    });
    if ([301, 302, 303, 307, 308].includes(response.status)) {
      await response.body?.cancel();
      const location = response.headers.get('location');
      if (!location) throw new Error('GitHub returned an incomplete installer redirect.');
      url = new URL(location, url);
      continue;
    }
    if (response.status !== 200 || !response.body) {
      await response.body?.cancel();
      throw new Error(`The installer download failed (HTTP ${response.status}).`);
    }
    await writeVerifiedDownload(response.body, release, file, progress);
    return;
  }
  throw new Error('The installer download followed too many redirects.');
}

async function writeVerifiedDownload(
  body: ReadableStream<Uint8Array>, release: ReleaseUpdate, file: string,
  progress: (percent: number) => void
): Promise<void> {
  const reader = body.getReader();
  try {
    const output = await fs.open(file, 'wx', 0o600);
    try {
      const sha = createHash('sha256');
      let received = 0;
      let percent = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        received += value.byteLength;
        if (received > release.size) throw new Error('The installer is larger than the published release asset.');
        await output.writeFile(value);
        sha.update(value);
        const nextPercent = Math.min(99, Math.floor(received * 100 / release.size));
        if (nextPercent !== percent) progress(percent = nextPercent);
      }
      if (received !== release.size || sha.digest('hex') !== release.sha256) {
        throw new Error('The installer checksum or size did not match the published release.');
      }
      progress(100);
    } finally {
      await output.close();
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

async function resolveDataPath(dataPath: string): Promise<string> {
  // Resolve symlinks even when the last component has not been created yet.
  const full = path.resolve(dataPath);
  try {
    return await fs.realpath(full);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT' || path.dirname(full) === full) throw error;
    return path.join(await resolveDataPath(path.dirname(full)), path.basename(full));
  }
}

async function verifyBundle(candidate: string, installed: string, version: string, target: MacTarget): Promise<void> {
  const info = path.join(candidate, 'Contents', 'Info.plist');
  const readInfo = async (field: string) => (await run('/usr/bin/plutil', ['-extract', field, 'raw', '-o', '-', info])).stdout.trim();
  const [identifier, bundleVersion] = await Promise.all([readInfo('CFBundleIdentifier'), readInfo('CFBundleShortVersionString')]);
  if (identifier !== BUNDLE_ID || bundleVersion !== version) {
    throw new Error('The downloaded app does not match the published DroneLab version.');
  }

  const signature = (await run('/usr/bin/codesign', ['-dv', installed])).stderr;
  let requirement = `identifier "${BUNDLE_ID}"`;
  if (!/^Signature=adhoc$/m.test(signature)) {
    const { stderr } = await run('/usr/bin/codesign', ['-d', '-r-', installed]);
    const installedRequirement = /^designated => (.+)$/m.exec(stderr)?.[1];
    if (!installedRequirement) throw new Error('Unable to read the installed app’s signing requirement.');
    requirement = `(${requirement}) and (${installedRequirement})`;
  }
  try {
    await run('/usr/bin/codesign', ['--verify', '--deep', '--strict', '-R', `=${requirement}`, candidate], { timeout: 120_000 });
  } catch {
    throw new Error('The downloaded app failed macOS code signature verification.');
  }

  const resourcesPath = path.join(candidate, 'Contents', 'Resources');
  const architectures = target === 'universal' ? ['arm64', 'x64'] : [target];
  if (macUpdateTarget(resourcesPath, architectures[0]) !== target ||
      !architectures.every(arch => resolveEngineLayout({ packaged: true, resourcesPath, desktopDir: '', arch }))) {
    throw new Error('The downloaded app is missing the bundled engine or Studio.');
  }
}

interface InstallLocation {
  executable: string;
  resources: string;
  workspace: string;
  userData: string;
  logFile: string;
}

export interface StagedUpdate {
  launchInstaller: () => Promise<void>;
  discard: () => Promise<void>;
}

export async function stageMacUpdate(
  location: InstallLocation, release: ReleaseUpdate, target: MacTarget,
  progress: (percent: number) => void, signal: AbortSignal, request?: typeof fetch
): Promise<StagedUpdate> {
  const bundle = path.resolve(location.executable, '../../..');
  if (!bundle.endsWith('.app') || bundle.includes('/AppTranslocation/') ||
      !(await fs.lstat(bundle)).isDirectory()) {
    throw new Error('Open your installed DroneLab app from a writable Applications folder to update it.');
  }
  const installed = await fs.realpath(bundle);
  const [workspace, userData] = await Promise.all([resolveDataPath(location.workspace), resolveDataPath(location.userData)]);
  if ([workspace, userData].some(dir => dir === installed || dir.startsWith(installed + path.sep))) {
    throw new Error('Your DroneLab workspace and profile must be outside the app bundle to update it.');
  }

  const stage = await fs.mkdtemp(path.join(path.dirname(installed), '.dronelab-update-'));
  const mount = path.join(stage, 'disk');
  const discard = async () => {
    const [parent, disk] = await Promise.all([fs.stat(stage), fs.stat(mount).catch(() => undefined)]);
    if (!disk || parent.dev === disk.dev) await fs.rm(stage, { recursive: true, force: true });
  };
  try {
    const installer = path.join(stage, 'update.dmg');
    const candidate = path.join(stage, 'DroneLab.app');
    await fs.mkdir(mount);
    await fs.copyFile(path.join(location.resources, SWAPPER), path.join(stage, SWAPPER));
    await fs.copyFile(path.join(location.resources, LAUNCHER), path.join(stage, LAUNCHER));
    await fs.access(path.join(stage, SWAPPER), constants.X_OK);
    await downloadUpdate(release, installer, progress, signal, request);
    signal.throwIfAborted();

    await run('/usr/bin/hdiutil', ['attach', '-readonly', '-nobrowse', '-noautoopen', '-mountpoint', mount, installer], { timeout: 120_000 });
    try {
      const source = path.join(mount, 'DroneLab.app');
      if (!(await fs.lstat(source)).isDirectory()) throw new Error('The installer is missing the DroneLab app bundle.');
      await run('/usr/bin/ditto', [source, candidate], { timeout: 240_000, signal });
    } finally {
      // Detach before cleaning up the staged installer.
      try {
        await run('/usr/bin/hdiutil', ['detach', mount], { timeout: 30_000 });
      } catch {
        await run('/usr/bin/hdiutil', ['detach', '-force', mount], { timeout: 30_000 });
      }
    }
    await verifyBundle(candidate, installed, release.version, target);
    await fs.unlink(installer);
    signal.throwIfAborted();

    return {
      discard,
      launchInstaller: async () => {
        const log = await fs.open(location.logFile, 'a', 0o600);
        try {
          const child = spawn('/bin/sh', [
            path.join(stage, LAUNCHER), String(process.pid), installed, stage, workspace, location.userData,
          ], { detached: true, stdio: ['ignore', log.fd, log.fd] });
          await new Promise<void>((resolve, reject) => {
            child.once('spawn', resolve);
            child.once('error', reject);
          });
          child.unref();
        } finally {
          await log.close();
        }
      },
    };
  } catch (error) {
    // An image that macOS could not detach is left mounted read-only.
    await discard().catch(() => undefined);
    throw error;
  }
}
