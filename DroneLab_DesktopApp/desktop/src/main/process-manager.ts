import { spawn, ChildProcess, execFile } from 'child_process';
import fs from 'fs';
import path from 'path';
import { promisify } from 'util';
import { WorkspaceProfile } from './config-store';

const execFileAsync = promisify(execFile);

export interface RuntimeLogEntry {
  timestamp: string;
  source: 'backend' | 'frontend' | 'git' | 'system';
  level: 'info' | 'warn' | 'error';
  message: string;
}

export interface StackStatus {
  managed: boolean;
  backendRunning: boolean;
  frontendRunning: boolean;
  uiReachable: boolean;
  apiReachable: boolean;
  repoValid: boolean;
  lastError: string | null;
}

const MAX_LOG_ENTRIES = 250;

export class ProcessManager {
  private backendProc: ChildProcess | null = null;
  private frontendProc: ChildProcess | null = null;
  private logs: RuntimeLogEntry[] = [];
  private lastError: string | null = null;
  private onLogCallback?: (entry: RuntimeLogEntry) => void;

  setLogListener(cb: (entry: RuntimeLogEntry) => void): void {
    this.onLogCallback = cb;
  }

  getLogs(): RuntimeLogEntry[] {
    return [...this.logs];
  }

  private pushLog(
    source: RuntimeLogEntry['source'],
    level: RuntimeLogEntry['level'],
    message: string
  ): void {
    const entry: RuntimeLogEntry = {
      timestamp: new Date().toISOString(),
      source,
      level,
      message: message.trim(),
    };
    if (!entry.message) return;
    this.logs.push(entry);
    if (this.logs.length > MAX_LOG_ENTRIES) {
      this.logs.splice(0, this.logs.length - MAX_LOG_ENTRIES);
    }
    this.onLogCallback?.(entry);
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
        reason: 'Missing backend/.venv/bin/python. Create the Python 3.10 virtualenv first.',
      };
    }
    return { valid: true };
  }

  async probeHttp(url: string, timeoutMs = 1500): Promise<boolean> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(url, { signal: controller.signal });
      return res.ok || res.status < 500;
    } catch {
      return false;
    } finally {
      clearTimeout(timer);
    }
  }

  async getStatus(repoPath: string, profile: WorkspaceProfile): Promise<StackStatus> {
    const uiUrl = `${profile.protocol}://${profile.uiHost}:${profile.uiPort}`;
    const healthUrl = `${profile.protocol}://${profile.apiHost}:${profile.apiPort}/api/health`;
    const [uiReachable, apiReachable] = await Promise.all([
      this.probeHttp(uiUrl),
      this.probeHttp(healthUrl),
    ]);

    return {
      managed: Boolean(this.backendProc || this.frontendProc),
      backendRunning: Boolean(this.backendProc && !this.backendProc.killed),
      frontendRunning: Boolean(this.frontendProc && !this.frontendProc.killed),
      uiReachable,
      apiReachable,
      repoValid: this.validateRepoPath(repoPath).valid,
      lastError: this.lastError,
    };
  }

  async startLocalStack(repoPath: string, profile: WorkspaceProfile): Promise<{ ok: boolean; error?: string }> {
    this.lastError = null;
    const validation = this.validateRepoPath(repoPath);
    if (!validation.valid) {
      this.lastError = validation.reason || 'Invalid DroneLab repository path.';
      this.pushLog('system', 'error', this.lastError);
      return { ok: false, error: this.lastError };
    }

    await this.stopLocalStack();

    const backendPy = path.join(repoPath, 'backend', '.venv', 'bin', 'python');
    const frontendDir = path.join(repoPath, 'frontend');

    this.pushLog(
      'system',
      'info',
      `Starting DroneLab FastAPI backend on ${profile.apiHost}:${profile.apiPort}`
    );

    this.backendProc = spawn(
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
        env: { ...process.env, PYTHONUNBUFFERED: '1' },
        stdio: ['ignore', 'pipe', 'pipe'],
      }
    );

    this.backendProc.stdout?.on('data', (chunk: Buffer) =>
      this.pushLog('backend', 'info', chunk.toString())
    );
    this.backendProc.stderr?.on('data', (chunk: Buffer) =>
      this.pushLog('backend', 'warn', chunk.toString())
    );
    this.backendProc.on('exit', (code) => {
      this.pushLog('backend', code === 0 ? 'info' : 'error', `Backend exited with code ${code ?? 'signal'}`);
      this.backendProc = null;
    });

    this.pushLog(
      'system',
      'info',
      `Starting DroneLab Vite Studio UI on ${profile.uiHost}:${profile.uiPort}`
    );

    this.frontendProc = spawn(
      'npm',
      ['run', 'dev', '--', '--host', profile.uiHost, '--port', String(profile.uiPort)],
      {
        cwd: frontendDir,
        env: { ...process.env },
        stdio: ['ignore', 'pipe', 'pipe'],
      }
    );

    this.frontendProc.stdout?.on('data', (chunk: Buffer) =>
      this.pushLog('frontend', 'info', chunk.toString())
    );
    this.frontendProc.stderr?.on('data', (chunk: Buffer) =>
      this.pushLog('frontend', 'warn', chunk.toString())
    );
    this.frontendProc.on('exit', (code) => {
      this.pushLog('frontend', code === 0 ? 'info' : 'error', `Frontend exited with code ${code ?? 'signal'}`);
      this.frontendProc = null;
    });

    return { ok: true };
  }

  async stopLocalStack(): Promise<void> {
    const procs = [this.frontendProc, this.backendProc];
    this.frontendProc = null;
    this.backendProc = null;

    await Promise.all(
      procs.map(
        (proc) =>
          new Promise<void>((resolve) => {
            if (!proc || proc.killed) {
              resolve();
              return;
            }
            const killTimer = setTimeout(() => {
              try {
                proc.kill('SIGKILL');
              } catch {
                // ignore already exited
              }
              resolve();
            }, 3500);

            proc.once('exit', () => {
              clearTimeout(killTimer);
              resolve();
            });

            try {
              proc.kill('SIGTERM');
            } catch {
              clearTimeout(killTimer);
              resolve();
            }
          })
      )
    );
  }

  /**
   * Pulls future updates directly from github.com/lucialuka/DroneLab so users
   * get new robotics models, physics updates, and UI features without waiting
   * for a new .dmg installer build.
   */
  async syncRepository(repoPath: string, branch = 'main'): Promise<{ ok: boolean; output: string }> {
    if (!repoPath || !fs.existsSync(path.join(repoPath, '.git'))) {
      return { ok: false, output: 'Selected folder is not a git clone of lucialuka/DroneLab.' };
    }
    try {
      this.pushLog('git', 'info', `Fetching origin/${branch} from github.com/lucialuka/DroneLab...`);
      await execFileAsync('git', ['fetch', 'origin', branch], { cwd: repoPath });
      const { stdout } = await execFileAsync('git', ['pull', '--ff-only', 'origin', branch], {
        cwd: repoPath,
      });
      const summary = stdout.trim() || 'Already up to date.';
      this.pushLog('git', 'info', summary);
      return { ok: true, output: summary };
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Git sync failed.';
      this.pushLog('git', 'error', msg);
      return { ok: false, output: msg };
    }
  }
}
