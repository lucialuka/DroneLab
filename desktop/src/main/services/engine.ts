import { ChildProcess, spawn } from 'child_process';
import crypto from 'crypto';
import fs from 'fs';
import { EngineStatus, RuntimeLogEntry } from '../../shared/types';
import { EngineLayout } from './engine-paths';

const START_TIMEOUT_MS = 240_000;
const MAX_RESTARTS = 3;
const RESTART_WINDOW_MS = 10 * 60_000;

export interface EngineOptions {
  layout: () => EngineLayout | null;
  workDir: string;
  log: (entry: RuntimeLogEntry) => void;
  /** Runs before status turns ready, so the UI cookie is in place before it loads. */
  onToken: (url: string, token: string) => Promise<void>;
  startTimeoutMs?: number;
}

export function buildEngineEnv(base: NodeJS.ProcessEnv, appDir: string, token: string): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { ...base };
  delete env.PYTHONHOME;
  delete env.PYTHONSTARTUP;
  delete env.ELECTRON_RUN_AS_NODE;
  env.PYTHONPATH = appDir;
  env.PYTHONNOUSERSITE = '1';
  env.PYTHONDONTWRITEBYTECODE = '1';
  env.PYTHONUNBUFFERED = '1';
  env.DRONELAB_APP_TOKEN = token;
  return env;
}

/** Owns the local Python engine: start, health wait, crash restart and shutdown. */
export class Engine {
  private child: ChildProcess | null = null;
  private status: EngineStatus = { state: 'stopped', url: null, message: null };
  private listeners: Array<(status: EngineStatus) => void> = [];
  private restarts: number[] = [];
  private stopping = false;
  private generation = 0;
  private recentErrors: string[] = [];

  constructor(private readonly opts: EngineOptions) {}

  getStatus(): EngineStatus {
    return { ...this.status };
  }

  onStatus(listener: (status: EngineStatus) => void): void {
    this.listeners.push(listener);
  }

  async start(): Promise<void> {
    if (this.child) return;
    this.stopping = false;
    const generation = ++this.generation;
    const layout = this.opts.layout();
    if (!layout) {
      this.setStatus({
        state: 'failed',
        url: null,
        message: 'The DroneLab engine is missing from this app. Reinstall DroneLab.',
      });
      return;
    }
    this.setStatus({ state: this.status.state === 'restarting' ? 'restarting' : 'starting', url: null, message: null });
    this.recentErrors = [];
    fs.mkdirSync(this.opts.workDir, { recursive: true });
    const token = crypto.randomBytes(32).toString('hex');
    const child = spawn(
      layout.python,
      ['-s', '-B', '-P', '-m', 'backend.desktop_server', '--ui-dir', layout.uiDir, '--watch-stdin'],
      {
        cwd: this.opts.workDir,
        env: buildEngineEnv(process.env, layout.appDir, token),
        stdio: ['pipe', 'pipe', 'pipe'],
        // Own process group so worker processes can be stopped together.
        detached: process.platform !== 'win32',
      }
    );
    this.child = child;

    let port: number | null = null;
    const onLine = (level: RuntimeLogEntry['level']) => {
      let buffer = '';
      return (chunk: Buffer) => {
        buffer += chunk.toString('utf-8');
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';
        for (const line of lines) {
          const listening = line.match(/^DRONELAB_LISTENING (\d+)/);
          if (listening) port = Number(listening[1]);
          if (level === 'warn' && line.trim()) {
            this.recentErrors = [...this.recentErrors.slice(-5), line.trim()];
          }
          this.opts.log({ timestamp: new Date().toISOString(), source: 'engine', level, message: line });
        }
      };
    };
    child.stdout?.on('data', onLine('info'));
    child.stderr?.on('data', onLine('warn'));
    child.stdin?.on('error', () => undefined);

    child.on('error', (err) => {
      this.recentErrors.push(err.message);
    });
    child.on('close', (code, signal) => {
      if (this.child !== child) return;
      this.child = null;
      this.handleExit(code, signal);
    });

    const deadline = Date.now() + (this.opts.startTimeoutMs ?? START_TIMEOUT_MS);
    while (Date.now() < deadline) {
      if (generation !== this.generation || this.child !== child) return;
      if (port !== null) {
        const url = `http://127.0.0.1:${port}`;
        if (await this.healthy(url, token)) {
          await this.opts.onToken(url, token);
          if (generation === this.generation && this.child === child) {
            this.setStatus({ state: 'ready', url, message: null });
          }
          return;
        }
      }
      await new Promise((resolve) => setTimeout(resolve, 300));
    }
    if (generation === this.generation && this.child === child) {
      await this.stop();
      this.setStatus({ state: 'failed', url: null, message: 'The engine did not start in time. See the logs for details.' });
    }
  }

  async restart(): Promise<void> {
    await this.stop();
    this.restarts = [];
    await this.start();
  }

  async stop(): Promise<void> {
    this.stopping = true;
    this.generation++;
    const child = this.child;
    this.child = null;
    if (child && child.exitCode === null && child.signalCode === null) {
      await new Promise<void>((resolve) => {
        const signal = (name: NodeJS.Signals) => {
          try {
            if (child.pid && process.platform !== 'win32') process.kill(-child.pid, name);
            else child.kill(name);
          } catch {
            // already gone
          }
        };
        const term = setTimeout(() => signal('SIGTERM'), 3000);
        const kill = setTimeout(() => signal('SIGKILL'), 7000);
        child.once('close', () => {
          clearTimeout(term);
          clearTimeout(kill);
          // Sweep any worker processes left in the group.
          signal('SIGKILL');
          resolve();
        });
        child.stdin?.end();
      });
    }
    this.setStatus({ state: 'stopped', url: null, message: null });
  }

  private handleExit(code: number | null, signal: NodeJS.Signals | null): void {
    if (this.stopping) return;
    const detail = this.recentErrors.at(-1) ?? '';
    const reason = `Engine stopped (${signal ?? `exit ${code}`}).${detail ? ` ${detail.slice(0, 300)}` : ''}`;
    this.opts.log({ timestamp: new Date().toISOString(), source: 'app', level: 'error', message: reason });
    const now = Date.now();
    this.restarts = this.restarts.filter((t) => now - t < RESTART_WINDOW_MS);
    // Only restart an engine that had been working; a startup failure would just repeat.
    if (this.status.state === 'ready' && this.restarts.length < MAX_RESTARTS) {
      this.restarts.push(now);
      this.setStatus({ state: 'restarting', url: null, message: 'Restarting the engine…' });
      void this.start();
      return;
    }
    this.generation++;
    this.setStatus({ state: 'failed', url: null, message: reason });
  }

  private async healthy(url: string, token: string): Promise<boolean> {
    try {
      const res = await fetch(`${url}/api/health`, {
        headers: { 'X-DroneLab-Token': token },
        signal: AbortSignal.timeout(2000),
      });
      return res.ok;
    } catch {
      return false;
    }
  }

  private setStatus(next: EngineStatus): void {
    this.status = next;
    for (const listener of this.listeners) listener(this.getStatus());
  }
}
