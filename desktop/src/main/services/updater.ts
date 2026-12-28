import { app } from 'electron';
import { UpdateChannel, UpdateState } from '../../shared/types';
import { macUpdateTarget, stageMacUpdate, StagedUpdate } from './mac-update';
import { GITHUB_HEADERS, RELEASES_API_URL, ReleaseUpdate, selectMacUpdate } from './update-release';

export class DesktopUpdater {
  private state: UpdateState;
  private release?: ReleaseUpdate;
  private onChange?: (next: UpdateState) => void;
  private controller?: AbortController;
  private installation?: Promise<void>;
  private installerLaunched = false;

  constructor(channel: UpdateChannel) {
    this.state = { shellVersion: app.getVersion(), channel, status: 'idle' };
  }

  subscribe(cb: (next: UpdateState) => void): void {
    this.onChange = cb;
  }

  getState(): UpdateState {
    return { ...this.state };
  }

  private setState(patch: Partial<UpdateState>): void {
    this.state = { ...this.state, ...patch };
    this.onChange?.(this.getState());
  }

  async checkForUpdates(): Promise<UpdateState> {
    if (this.installation || this.state.status === 'checking') return this.getState();
    this.release = undefined;
    this.setState({ status: 'checking', errorMessage: undefined, availableVersion: undefined });
    try {
      const target = process.platform === 'darwin' && app.isPackaged ?
        macUpdateTarget(process.resourcesPath, process.arch) : undefined;
      if (!target) throw new Error('In-app updates are available in packaged macOS builds.');
      const response = await fetch(RELEASES_API_URL, {
        headers: GITHUB_HEADERS,
        redirect: 'error',
        signal: AbortSignal.timeout(20_000),
      });
      if (!response.ok) throw new Error(`GitHub could not check for updates (HTTP ${response.status}).`);
      this.release = selectMacUpdate(await response.json(), this.state.shellVersion, this.state.channel, target);
      this.setState({
        status: this.release ? 'available' : 'up-to-date',
        availableVersion: this.release?.version,
      });
    } catch (err) {
      this.setState({ status: 'error', errorMessage: (err as Error).message });
    }
    return this.getState();
  }

  async installUpdate(
    workspace: string, logFile: string, prepareToRestart: (signal: AbortSignal) => Promise<void>
  ): Promise<void> {
    if (this.installation || !this.release) return;
    const target = macUpdateTarget(process.resourcesPath, process.arch);
    if (!target) return;
    const controller = this.controller = new AbortController();
    const release = this.release;
    const apply = async () => {
      let staged: StagedUpdate | undefined;
      try {
        this.setState({ status: 'downloading', progressPercent: 0, errorMessage: undefined });
        staged = await stageMacUpdate({
          executable: app.getPath('exe'),
          resources: process.resourcesPath,
          workspace,
          userData: app.getPath('userData'),
          logFile,
        }, release, target, progressPercent => {
          this.setState({ status: progressPercent === 100 ? 'verifying' : 'downloading', progressPercent });
        }, AbortSignal.any([controller.signal, AbortSignal.timeout(45 * 60_000)]));
        this.setState({ status: 'waiting' });
        await prepareToRestart(controller.signal);
        controller.signal.throwIfAborted();
        this.setState({ status: 'installing' });
        await staged.launchInstaller();
        this.installerLaunched = true;
        app.quit();
      } catch (error) {
        this.setState({ status: 'error', errorMessage: (error as Error).message });
      } finally {
        if (!this.installerLaunched) await staged?.discard().catch(() => undefined);
      }
    };
    this.installation = apply();
    try {
      await this.installation;
    } finally {
      this.installation = undefined;
      this.controller = undefined;
    }
  }

  async cancelPendingInstall(): Promise<void> {
    if (this.installerLaunched) return;
    this.controller?.abort();
    await this.installation;
  }
}
