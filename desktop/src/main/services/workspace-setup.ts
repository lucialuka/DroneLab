import { ChildProcess, execFile, spawn } from 'child_process';
import fs from 'fs';
import path from 'path';
import { promisify } from 'util';
import {
  DependencyCheckResult,
  DependencyItem,
  RuntimeLogEntry,
  SetupStepId,
  WorkspaceSetupProgress,
} from '../../shared/types';
import { compareSemver } from '../compat';
import { computeFileHash } from './dep-hash';
import { buildChildEnv, buildEnhancedPath, resolveExecutable } from './env-path';

const execFileAsync = promisify(execFile);

interface DepSpec {
  id: DependencyItem['id'];
  label: string;
  binary: string;
  versionArgs: string[];
  minVersion?: string;
  installUrl: string;
  hint: string;
}

const DEPENDENCY_SPECS: DepSpec[] = [
  {
    id: 'git',
    label: 'Git',
    binary: 'git',
    versionArgs: ['--version'],
    installUrl: 'https://git-scm.com/download/mac',
    hint: 'Install Xcode Command Line Tools (`xcode-select --install`) or Homebrew git.',
  },
  {
    id: 'python3',
    label: 'Python 3.10+',
    binary: 'python3',
    versionArgs: ['--version'],
    minVersion: '3.10.0',
    installUrl: 'https://www.python.org/downloads/macos/',
    hint: 'Install Python 3.10+ (`brew install python@3.11`) for the FastAPI + PyTorch backend.',
  },
  {
    id: 'node',
    label: 'Node.js 20+',
    binary: 'node',
    versionArgs: ['--version'],
    minVersion: '18.0.0',
    installUrl: 'https://nodejs.org/en/download',
    hint: 'Install Node.js LTS (`brew install node` or nvm) for the Vite frontend.',
  },
  {
    id: 'npm',
    label: 'npm',
    binary: 'npm',
    versionArgs: ['--version'],
    installUrl: 'https://nodejs.org/en/download',
    hint: 'Bundled with Node.js.',
  },
];

function extractVersion(raw: string): string | null {
  const match = raw.match(/(\d+\.\d+(?:\.\d+)?)/);
  return match ? match[1] : null;
}

export class WorkspaceSetupService {
  private activeProc: ChildProcess | null = null;
  private cancelled = false;
  private running = false;

  async checkDependencies(): Promise<DependencyCheckResult> {
    const enhancedPath = buildEnhancedPath();
    const env = buildChildEnv(process.env);
    const items: DependencyItem[] = [];

    for (const spec of DEPENDENCY_SPECS) {
      const execPath = resolveExecutable(spec.binary, enhancedPath);
      if (!execPath) {
        items.push({
          id: spec.id,
          label: spec.label,
          found: false,
          version: null,
          minVersion: spec.minVersion,
          versionOk: false,
          executablePath: null,
          installUrl: spec.installUrl,
          hint: spec.hint,
        });
        continue;
      }

      try {
        const { stdout, stderr } = await execFileAsync(execPath, spec.versionArgs, {
          env,
          timeout: 5000,
        });
        const version = extractVersion(`${stdout} ${stderr}`);
        const versionOk = spec.minVersion
          ? Boolean(version && compareSemver(version, spec.minVersion) >= 0)
          : true;
        items.push({
          id: spec.id,
          label: spec.label,
          found: true,
          version,
          minVersion: spec.minVersion,
          versionOk,
          executablePath: execPath,
          installUrl: spec.installUrl,
          hint: spec.hint,
        });
      } catch {
        items.push({
          id: spec.id,
          label: spec.label,
          found: false,
          version: null,
          minVersion: spec.minVersion,
          versionOk: false,
          executablePath: execPath,
          installUrl: spec.installUrl,
          hint: spec.hint,
        });
      }
    }

    return {
      allOk: items.every((i) => i.found && i.versionOk),
      items,
      enhancedPath,
    };
  }

  private runCommand(
    cmd: string,
    args: string[],
    cwd: string,
    env: NodeJS.ProcessEnv,
    onLog: (entry: RuntimeLogEntry) => void
  ): Promise<void> {
    return new Promise((resolve, reject) => {
      if (this.cancelled) {
        reject(new Error('Setup cancelled by user.'));
        return;
      }
      const proc = spawn(cmd, args, {
        cwd,
        env,
        detached: process.platform !== 'win32',
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      this.activeProc = proc;

      const emit = (level: RuntimeLogEntry['level'], chunk: Buffer) => {
        for (const line of chunk.toString().split(/\r?\n/)) {
          const trimmed = line.trim();
          if (!trimmed) continue;
          onLog({
            timestamp: new Date().toISOString(),
            source: 'setup',
            level,
            message: trimmed,
          });
        }
      };

      proc.stdout?.on('data', (c: Buffer) => emit('info', c));
      proc.stderr?.on('data', (c: Buffer) => emit('warn', c));
      proc.on('error', (err) => {
        if (this.activeProc === proc) this.activeProc = null;
        reject(err);
      });
      proc.on('exit', (code, signal) => {
        if (this.activeProc === proc) this.activeProc = null;
        if (this.cancelled) {
          reject(new Error('Setup cancelled by user.'));
        } else if (code === 0) {
          resolve();
        } else {
          reject(new Error(`Command \`${path.basename(cmd)} ${args.join(' ')}\` failed (code=${code ?? signal})`));
        }
      });
    });
  }

  cancel(): void {
    this.cancelled = true;
    const proc = this.activeProc;
    if (!proc || !proc.pid) return;
    if (process.platform !== 'win32') {
      try {
        process.kill(-proc.pid, 'SIGTERM');
        return;
      } catch {
        // fallback
      }
    }
    try {
      proc.kill('SIGTERM');
    } catch {
      // ignore
    }
  }

  async setupWorkspace(
    targetDir: string,
    repoUrl: string,
    branch: string,
    onProgress: (p: WorkspaceSetupProgress) => void,
    onLog: (entry: RuntimeLogEntry) => void
  ): Promise<WorkspaceSetupProgress> {
    if (this.running) {
      throw new Error('Workspace setup is already running.');
    }
    this.running = true;
    this.cancelled = false;

    const state: WorkspaceSetupProgress = {
      running: true,
      targetDir,
      currentStep: null,
      steps: {
        clone: { status: 'pending' },
        venv: { status: 'pending' },
        pip: { status: 'pending' },
        npm: { status: 'pending' },
      },
    };

    const emit = () => onProgress(JSON.parse(JSON.stringify(state)) as WorkspaceSetupProgress);
    const setStep = (id: SetupStepId, status: WorkspaceSetupProgress['steps'][SetupStepId]['status'], message?: string) => {
      state.currentStep = status === 'running' ? id : state.currentStep;
      state.steps[id] = { status, message };
      emit();
    };

    const deps = await this.checkDependencies();
    if (!deps.allOk) {
      const missing = deps.items
        .filter((i) => !i.found || !i.versionOk)
        .map((i) => i.label)
        .join(', ');
      state.running = false;
      state.error = `Missing or outdated dependencies: ${missing}`;
      emit();
      this.running = false;
      return state;
    }

    const byId = Object.fromEntries(deps.items.map((i) => [i.id, i.executablePath!])) as Record<
      DependencyItem['id'],
      string
    >;
    const env = buildChildEnv(process.env);
    const markerDir = path.join(targetDir, '.dronelab-desktop-state');

    try {
      fs.mkdirSync(path.dirname(targetDir), { recursive: true });

      // Step 1: Clone repository (idempotent)
      if (fs.existsSync(path.join(targetDir, '.git'))) {
        setStep('clone', 'skipped', 'Repository already cloned.');
      } else {
        setStep('clone', 'running', `Cloning ${repoUrl} (${branch})...`);
        await this.runCommand(
          byId.git,
          ['clone', '--branch', branch, '--single-branch', repoUrl, targetDir],
          path.dirname(targetDir),
          env,
          onLog
        );
        setStep('clone', 'done', 'Cloned repository.');
      }

      // Step 2: Create Python virtualenv (idempotent)
      const venvDir = path.join(targetDir, 'backend', '.venv');
      const venvPython = path.join(venvDir, 'bin', 'python');
      const venvPip = path.join(venvDir, 'bin', 'pip');
      if (fs.existsSync(venvPython)) {
        setStep('venv', 'skipped', 'backend/.venv already exists.');
      } else {
        setStep('venv', 'running', 'Creating Python virtual environment...');
        await this.runCommand(byId.python3, ['-m', 'venv', venvDir], targetDir, env, onLog);
        setStep('venv', 'done', 'Created backend/.venv.');
      }

      fs.mkdirSync(markerDir, { recursive: true });

      // Step 3: Install Python requirements (idempotent via requirements.txt hash)
      const reqFile = path.join(targetDir, 'backend', 'requirements.txt');
      const reqHash = computeFileHash(reqFile);
      const pipMarker = path.join(markerDir, 'pip.sha256');
      const installedPipHash = fs.existsSync(pipMarker)
        ? fs.readFileSync(pipMarker, 'utf-8').trim()
        : null;

      if (reqHash && installedPipHash === reqHash) {
        setStep('pip', 'skipped', 'Python dependencies already up to date.');
      } else {
        setStep('pip', 'running', 'Installing backend Python dependencies...');
        await this.runCommand(venvPip, ['install', '-r', reqFile], targetDir, env, onLog);
        if (reqHash) fs.writeFileSync(pipMarker, reqHash, 'utf-8');
        setStep('pip', 'done', 'Installed Python dependencies.');
      }

      // Step 4: Install frontend npm dependencies (idempotent via lockfile hash + node_modules)
      const frontendDir = path.join(targetDir, 'frontend');
      const lockHash =
        computeFileHash(path.join(frontendDir, 'package-lock.json')) ??
        computeFileHash(path.join(frontendDir, 'package.json'));
      const npmMarker = path.join(markerDir, 'npm.sha256');
      const installedNpmHash = fs.existsSync(npmMarker)
        ? fs.readFileSync(npmMarker, 'utf-8').trim()
        : null;

      if (
        lockHash &&
        installedNpmHash === lockHash &&
        fs.existsSync(path.join(frontendDir, 'node_modules'))
      ) {
        setStep('npm', 'skipped', 'Frontend packages already up to date.');
      } else {
        setStep('npm', 'running', 'Installing frontend npm packages...');
        await this.runCommand(byId.npm, ['install'], frontendDir, env, onLog);
        if (lockHash) fs.writeFileSync(npmMarker, lockHash, 'utf-8');
        setStep('npm', 'done', 'Installed frontend packages.');
      }

      state.running = false;
      state.currentStep = null;
      state.completed = true;
      emit();
      return state;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (state.currentStep) {
        setStep(state.currentStep, this.cancelled ? 'cancelled' : 'error', msg);
      }
      state.running = false;
      state.error = msg;
      emit();
      return state;
    } finally {
      this.running = false;
    }
  }
}
