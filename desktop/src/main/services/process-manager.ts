import { spawn, ChildProcess, execFile } from 'child_process';
import fs from 'fs';
import net from 'net';
import path from 'path';
import { promisify } from 'util';
import {
  HealthPayload,
  RuntimeLogEntry,
  StackStatus,
  SyncRepoResult,
  WorkspaceProfile,
} from '../../shared/types';
import { getProfileHealthUrl, getProfilePanelUrl } from '../config-store';
import { buildChildEnv, buildEnhancedPath, resolveExecutable } from './env-path';
import { detectDependencyChanges, snapshotRepoDependencies } from './dep-hash';

const execFileAsync = promisify(execFile);

const MAX_LOG_ENTRIES = 400;

export interface ProbeResult {
  ok: boolean;
  latencyMs: number | null;
  payload?: HealthPayload | null;
}

export class ProcessManager {
  private backendProc: ChildProcess | null = null;
  private frontendProc: ChildProcess | null = null;
  private logs: RuntimeLogEntry[] = [];
  private lastError: string | null = null;
  private lastHealth: HealthPayload | null = null;
  private onLogCallback?: (entry: RuntimeLogEntry) => void;

  setLogListener(cb: (entry: RuntimeLogEntry) => void): void {
    this.onLogCallback = cb;
  }

  getLogs(): RuntimeLogEntry[] {
    return [...this.logs];
  }

  getLastHealth(): HealthPayload | null {
    return this.lastHealth;
  }

  isManagingProcesses(): boolean {
    return Boolean(this.backendProc || this.frontendProc);
  }

  pushLog(
    source: RuntimeLogEntry['source'],
    level: RuntimeLogEntry['level'],
    message: string
  ): void {
    const lines = message
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    for (const line of lines) {
      const entry: RuntimeLogEntry = {
        timestamp: new Date().toISOString(),
        source,
        level,
        message: line,
      };
      this.logs.push(entry);
      if (this.logs.length > MAX_LOG_ENTRIES) {
        this.logs.splice(0, this.logs.length - MAX_LOG_ENTRIES);
      }
      this.onLogCallback?.(entry);
    }
  }

  validateRepoPath(repoPath: string): { valid: boolean; reason?: string } {
    if (!repoPath || !fs.existsSync(repoPath)) {
      return { valid: false, reason: 'Repository directory does not exist.' };
    }
    const backendPy = path.join(repoPath, 'backend', '.venv', 'bin', 'python');
    const frontendPkg = path.join(repoPath, 'frontend', 'package.json');
    if (!fs.existsSync(frontendPkg)) {
      return { valid: false, reason: 'Missing frontend/package.json in selected folder.' };
    }
    if (!fs.existsSync(backendPy)) {
      return {
        valid: false,
        reason: 'Missing backend/.venv/bin/python. Run the Workspace Setup Wizard first.',
      };
    }
    return { valid: true };
  }

  async isPortOccupied(host: string, port: number, timeoutMs = 600): Promise<boolean> {
    return new Promise((resolve) => {
      const socket = new net.Socket();
      let settled = false;
      const done = (occupied: boolean) => {
        if (settled) return;
        settled = true;
        socket.destroy();
        resolve(occupied);
      };
      socket.setTimeout(timeoutMs);
      socket.once('connect', () => done(true));
      socket.once('timeout', () => done(false));
      socket.once('error', () => done(false));
      socket.connect(port, host);
    });
  }

  async probeHttp(url: string, timeoutMs = 1500, parseJson = false): Promise<ProbeResult> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const start = Date.now();
    try {
      const res = await fetch(url, { signal: controller.signal });
      const latencyMs = Date.now() - start;
      const ok = res.ok || res.status < 500;
      let payload: HealthPayload | null = null;
      if (parseJson && ok) {
        try {
          payload = (await res.json()) as HealthPayload;
        } catch {
          payload = null;
        }
      }
      return { ok, latencyMs, payload };
    } catch {
      return { ok: false, latencyMs: null, payload: null };
    } finally {
      clearTimeout(timer);
    }
  }

  async getStatus(
    repoPath: string,
    profile: WorkspaceProfile,
    healthPath = '/api/health'
  ): Promise<StackStatus> {
    const uiUrl = getProfilePanelUrl(profile);
    const healthUrl = getProfileHealthUrl(profile, healthPath);
    const [uiProbe, apiProbe] = await Promise.all([
      this.probeHttp(uiUrl, 1500, false),
      this.probeHttp(healthUrl, 1500, true),
    ]);

    if (apiProbe.ok && apiProbe.payload) {
      this.lastHealth = apiProbe.payload;
    } else if (!apiProbe.ok) {
      this.lastHealth = null;
    }

    const validation = this.validateRepoPath(repoPath);
    const backendVersion =
      apiProbe.payload && typeof apiProbe.payload.version === 'string'
        ? apiProbe.payload.version
        : null;
    const backendCommit =
      apiProbe.payload && typeof apiProbe.payload.commit === 'string'
        ? apiProbe.payload.commit
        : null;

    return {
      profileId: profile.id,
      mode: profile.mode,
      managed: this.isManagingProcesses(),
      backendRunning: Boolean(this.backendProc && this.backendProc.exitCode === null),
      frontendRunning: Boolean(this.frontendProc && this.frontendProc.exitCode === null),
      uiReachable: uiProbe.ok,
      apiReachable: apiProbe.ok,
      uiLatencyMs: uiProbe.latencyMs,
      apiLatencyMs: apiProbe.latencyMs,
      uiUrl,
      healthUrl,
      backendVersion,
      backendCommit,
      repoValid: validation.valid,
      repoValidationReason: validation.valid ? null : validation.reason || null,
      lastError: this.lastError,
      checkedAt: new Date().toISOString(),
    };
  }

  async startLocalStack(
    repoPath: string,
    profile: WorkspaceProfile
  ): Promise<{ ok: boolean; error?: string }> {
    this.lastError = null;

    if (profile.mode === 'cloud') {
      const msg = 'Cloud profile connects directly to hosted DroneLab — no local stack needed.';
      this.pushLog('system', 'info', msg);
      return { ok: true };
    }

    const validation = this.validateRepoPath(repoPath);
    if (!validation.valid) {
      this.lastError = validation.reason || 'Invalid DroneLab repository path.';
      this.pushLog('system', 'error', this.lastError);
      return { ok: false, error: this.lastError };
    }

    // Stop any previously managed processes first, never touching external processes
    await this.stopLocalStack();

    // Check if ports are already occupied by an external process (e.g. user's ./start.sh)
    const [apiBusy, uiBusy] = await Promise.all([
      this.isPortOccupied(profile.apiHost, profile.apiPort),
      this.isPortOccupied(profile.uiHost, profile.uiPort),
    ]);

    if (apiBusy || uiBusy) {
      const busyList: string[] = [];
      if (apiBusy) busyList.push(`${profile.apiHost}:${profile.apiPort} (API)`);
      if (uiBusy) busyList.push(`${profile.uiHost}:${profile.uiPort} (UI)`);
      this.lastError = `Port already in use: ${busyList.join(', ')}. Switch to "Local Running Service" profile to attach, or free the port first.`;
      this.pushLog('system', 'error', this.lastError);
      return { ok: false, error: this.lastError };
    }

    const enhancedPath = buildEnhancedPath();
    const npmBin = resolveExecutable('npm', enhancedPath);
    if (!npmBin) {
      this.lastError =
        'Could not find `npm` in PATH (checked Homebrew, nvm, volta, /usr/local/bin). Install Node.js 20+ or run the Workspace Setup Wizard.';
      this.pushLog('system', 'error', this.lastError);
      return { ok: false, error: this.lastError };
    }

    const backendPy = path.join(repoPath, 'backend', '.venv', 'bin', 'python');
    const frontendDir = path.join(repoPath, 'frontend');
    const childEnv = buildChildEnv(process.env, { PYTHONUNBUFFERED: '1' });

    this.pushLog(
      'system',
      'info',
      `Starting DroneLab FastAPI backend on ${profile.apiHost}:${profile.apiPort}`
    );

    const backendProc = spawn(
      backendPy,
      [
        '-m',
        'uvicorn',
        'backend.main:app',
        '--host',
        profile.apiHost,
        '--port',
        String(profile.apiPort),
      ],
      {
        cwd: repoPath,
        env: childEnv,
        detached: process.platform !== 'win32',
        stdio: ['ignore', 'pipe', 'pipe'],
      }
    );
    this.backendProc = backendProc;

    backendProc.stdout?.on('data', (chunk: Buffer) =>
      this.pushLog('backend', 'info', chunk.toString())
    );
    backendProc.stderr?.on('data', (chunk: Buffer) =>
      this.pushLog('backend', 'warn', chunk.toString())
    );
    backendProc.on('error', (err) => {
      this.lastError = `Backend failed to spawn: ${err.message}`;
      this.pushLog('backend', 'error', this.lastError);
    });
    backendProc.on('exit', (code, signal) => {
      this.pushLog(
        'backend',
        code === 0 || signal === 'SIGTERM' ? 'info' : 'error',
        `Backend exited (code=${code ?? 'null'}, signal=${signal ?? 'none'})`
      );
      if (this.backendProc === backendProc) {
        this.backendProc = null;
      }
    });

    this.pushLog(
      'system',
      'info',
      `Starting DroneLab Vite Studio UI on ${profile.uiHost}:${profile.uiPort} using ${npmBin}`
    );

    const frontendProc = spawn(
      npmBin,
      ['run', 'dev', '--', '--host', profile.uiHost, '--port', String(profile.uiPort)],
      {
        cwd: frontendDir,
        env: childEnv,
        detached: process.platform !== 'win32',
        stdio: ['ignore', 'pipe', 'pipe'],
      }
    );
    this.frontendProc = frontendProc;

    frontendProc.stdout?.on('data', (chunk: Buffer) =>
      this.pushLog('frontend', 'info', chunk.toString())
    );
    frontendProc.stderr?.on('data', (chunk: Buffer) =>
      this.pushLog('frontend', 'warn', chunk.toString())
    );
    frontendProc.on('error', (err) => {
      this.lastError = `Frontend failed to spawn: ${err.message}`;
      this.pushLog('frontend', 'error', this.lastError);
    });
    frontendProc.on('exit', (code, signal) => {
      this.pushLog(
        'frontend',
        code === 0 || signal === 'SIGTERM' ? 'info' : 'error',
        `Frontend exited (code=${code ?? 'null'}, signal=${signal ?? 'none'})`
      );
      if (this.frontendProc === frontendProc) {
        this.frontendProc = null;
      }
    });

    return { ok: true };
  }

  private killProcessGroup(proc: ChildProcess, signal: NodeJS.Signals): void {
    const pid = proc.pid;
    if (!pid) return;
    if (process.platform !== 'win32') {
      try {
        process.kill(-pid, signal);
        return;
      } catch {
        // Fallback to direct child kill if process group already exited
      }
    }
    try {
      proc.kill(signal);
    } catch {
      // ignore
    }
  }

  /**
   * Stops ONLY processes spawned by this ProcessManager (never external `./start.sh`).
   * Uses negative PID on POSIX to tear down the entire process group (npm -> vite -> esbuild).
   */
  async stopLocalStack(): Promise<void> {
    const procs = [this.frontendProc, this.backendProc].filter(Boolean) as ChildProcess[];
    this.frontendProc = null;
    this.backendProc = null;

    if (procs.length === 0) return;

    this.pushLog('system', 'info', `Stopping ${procs.length} managed process group(s)...`);

    await Promise.all(
      procs.map(
        (proc) =>
          new Promise<void>((resolve) => {
            if (proc.exitCode !== null || proc.signalCode !== null) {
              resolve();
              return;
            }
            const killTimer = setTimeout(() => {
              this.killProcessGroup(proc, 'SIGKILL');
              resolve();
            }, 3500);

            proc.once('exit', () => {
              clearTimeout(killTimer);
              resolve();
            });

            this.killProcessGroup(proc, 'SIGTERM');
          })
      )
    );
  }

  /**
   * Content-layer zero-reinstall update:
   * 1. Refuses to pull if working tree has local uncommitted changes.
   * 2. Snapshots hashes of backend/requirements.txt & frontend/package-lock.json.
   * 3. Runs `git fetch` + `git pull --ff-only`.
   * 4. Automatically refreshes pip and/or npm dependencies if their hashes changed.
   */
  async syncRepository(repoPath: string, branch = 'main'): Promise<SyncRepoResult> {
    if (!repoPath || !fs.existsSync(path.join(repoPath, '.git'))) {
      return {
        ok: false,
        output: 'Selected folder is not a git clone of lucialuka/DroneLab.',
      };
    }

    const enhancedPath = buildEnhancedPath();
    const gitBin = resolveExecutable('git', enhancedPath) || 'git';
    const childEnv = buildChildEnv(process.env);

    try {
      const { stdout: statusOut } = await execFileAsync(gitBin, ['status', '--porcelain'], {
        cwd: repoPath,
        env: childEnv,
      });
      if (statusOut.trim().length > 0) {
        const msg =
          'Local workspace has uncommitted changes. Commit or stash your edits before pulling updates to avoid data loss.';
        this.pushLog('git', 'warn', msg);
        return { ok: false, dirty: true, output: msg };
      }

      const before = snapshotRepoDependencies(repoPath);

      this.pushLog('git', 'info', `Fetching origin/${branch}...`);
      await execFileAsync(gitBin, ['fetch', 'origin', branch], {
        cwd: repoPath,
        env: childEnv,
      });
      const { stdout } = await execFileAsync(gitBin, ['pull', '--ff-only', 'origin', branch], {
        cwd: repoPath,
        env: childEnv,
      });

      const after = snapshotRepoDependencies(repoPath);
      const diff = detectDependencyChanges(before, after);
      let pipUpdated = false;
      let npmUpdated = false;
      const notes: string[] = [stdout.trim() || 'Already up to date.'];

      if (diff.pipChanged) {
        const pipBin = path.join(repoPath, 'backend', '.venv', 'bin', 'pip');
        if (fs.existsSync(pipBin)) {
          this.pushLog('git', 'info', 'backend/requirements.txt changed — refreshing pip packages...');
          await execFileAsync(pipBin, ['install', '-r', 'backend/requirements.txt'], {
            cwd: repoPath,
            env: childEnv,
          });
          pipUpdated = true;
          notes.push('Refreshed Python dependencies (pip).');
        }
      }

      if (diff.npmChanged) {
        const npmBin = resolveExecutable('npm', enhancedPath);
        if (npmBin && fs.existsSync(path.join(repoPath, 'frontend', 'package.json'))) {
          this.pushLog('git', 'info', 'frontend lockfile changed — refreshing npm packages...');
          await execFileAsync(npmBin, ['install'], {
            cwd: path.join(repoPath, 'frontend'),
            env: childEnv,
          });
          npmUpdated = true;
          notes.push('Refreshed frontend dependencies (npm).');
        }
      }

      const summary = notes.join(' ');
      this.pushLog('git', 'info', summary);
      return { ok: true, output: summary, pipUpdated, npmUpdated };
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Git sync failed.';
      this.pushLog('git', 'error', msg);
      return { ok: false, output: msg };
    }
  }
}
