import { execFile, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { constants, existsSync, promises as fs } from 'node:fs';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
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

const DOWNLOAD_ATTEMPTS = 4;
const STALL_TIMEOUT_MS = 30_000;

class InterruptedTransfer extends Error {}

function canRetry(status: number): boolean {
  return status === 408 || status === 429 || status >= 500;
}

async function openDownload(
  initialUrl: string, received: number, request: typeof fetch, signal: AbortSignal,
): Promise<Response> {
  let url = new URL(initialUrl);
  for (let redirects = 0; redirects <= 5; redirects++) {
    if (!isReleaseDownloadUrl(url)) throw new Error('The installer download was redirected outside GitHub.');
    const headers: Record<string, string> = {
      'User-Agent': GITHUB_HEADERS['User-Agent'],
      'Accept-Encoding': 'identity',
    };
    if (received > 0) headers.Range = `bytes=${received}-`;
    let response: Response;
    try {
      response = await request(url, { headers, redirect: 'manual', signal });
    } catch (error) {
      if (signal.aborted) throw signal.reason;
      throw new InterruptedTransfer('Could not connect to the update server.', { cause: error });
    }
    if (![301, 302, 303, 307, 308].includes(response.status)) return response;
    await response.body?.cancel();
    const location = response.headers.get('location');
    if (!location) throw new Error('GitHub returned an incomplete installer redirect.');
    url = new URL(location, url);
  }
  throw new Error('The installer download followed too many redirects.');
}

export async function downloadUpdate(
  release: ReleaseUpdate, file: string, progress: (percent: number) => void,
  signal: AbortSignal, request: typeof fetch = fetch,
): Promise<void> {
  const output = await fs.open(file, 'wx', 0o600);
  let verified = false;
  let received = 0;
  let sha = createHash('sha256');
  let percent = -1;
  try {
    for (let attempt = 0; attempt < DOWNLOAD_ATTEMPTS; attempt++) {
      signal.throwIfAborted();
      const stall = new AbortController();
      const transferSignal = AbortSignal.any([signal, stall.signal]);
      let timer: ReturnType<typeof setTimeout>;
      const resetTimer = () => {
        clearTimeout(timer);
        timer = setTimeout(() => stall.abort(new InterruptedTransfer('The installer transfer stopped responding.')), STALL_TIMEOUT_MS);
      };
      resetTimer();

      try {
        const response = await openDownload(release.downloadUrl, received, request, transferSignal);
        const { status, body } = response;
        if ((status !== 200 && status !== 206) || !body) {
          await body?.cancel();
          const message = `The installer download failed (HTTP ${status}).`;
          if (canRetry(status)) throw new InterruptedTransfer(message);
          throw new Error(message);
        }
        if (status === 206) {
          const expectedRange = `bytes ${received}-${release.size - 1}/${release.size}`;
          if (response.headers.get('content-range') !== expectedRange) {
            await body.cancel();
            throw new Error('The update server sent an invalid range for the installer.');
          }
        } else if (received > 0) {
          // A host may ignore Range. Restart from byte zero using the full response.
          await output.truncate(0);
          received = 0;
          sha = createHash('sha256');
        }
        const reader = body.getReader();
        try {
          for (;;) {
            transferSignal.throwIfAborted();
            resetTimer();
            let chunk: ReadableStreamReadResult<Uint8Array>;
            try {
              chunk = await reader.read();
            } catch (error) {
              signal.throwIfAborted();
              if (received === release.size) break;
              throw new InterruptedTransfer('The connection was interrupted while downloading DroneLab.', { cause: error });
            }
            if (chunk.done) break;
            const { value } = chunk;
            if (received + value.byteLength > release.size) {
              throw new Error('The installer is larger than the published release asset.');
            }
            let written = 0;
            while (written < value.byteLength) {
              const result = await output.write(value, written, value.byteLength - written, received + written);
              if (result.bytesWritten === 0) throw new Error('Could not write the installer to disk.');
              written += result.bytesWritten;
            }
            sha.update(value);
            received += value.byteLength;
            const nextPercent = Math.min(99, Math.floor(received * 100 / release.size));
            if (nextPercent !== percent) progress(percent = nextPercent);
          }
        } finally {
          await reader.cancel().catch(() => undefined);
          reader.releaseLock();
        }
        signal.throwIfAborted();
        if (received < release.size) throw new InterruptedTransfer('The update server ended the installer transfer early.');
        if (sha.digest('hex') !== release.sha256) throw new Error('The installer checksum did not match the published release.');
        verified = true;
        progress(100);
        return;
      } catch (error) {
        signal.throwIfAborted();
        if (!(error instanceof InterruptedTransfer) || attempt === DOWNLOAD_ATTEMPTS - 1) throw error;
      } finally {
        clearTimeout(timer!);
      }
      await delay(500 * 2 ** attempt, undefined, { signal });
    }
  } finally {
    await output.close();
    if (!verified) await fs.unlink(file).catch(() => undefined);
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

  let stage: string;
  try {
    stage = await fs.mkdtemp(path.join(path.dirname(installed), '.dronelab-update-'));
  } catch (error) {
    if (['EACCES', 'EPERM', 'EROFS'].includes((error as NodeJS.ErrnoException).code ?? '')) {
      throw new Error('Move DroneLab to a writable Applications folder, open it there, and try again.');
    }
    throw error;
  }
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
