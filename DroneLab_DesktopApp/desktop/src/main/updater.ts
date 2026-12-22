import { app, BrowserWindow } from 'electron';
import { autoUpdater } from 'electron-updater';
import { UpdateChannel } from './config-store';

export interface UpdateState {
  shellVersion: string;
  channel: UpdateChannel;
  status: 'idle' | 'checking' | 'available' | 'downloading' | 'downloaded' | 'up-to-date' | 'error';
  availableVersion?: string;
  progressPercent?: number;
  remoteRepoCommit?: {
    sha: string;
    message: string;
    date: string;
  };
  errorMessage?: string;
}

export class DesktopUpdater {
  private state: UpdateState;
  private onChange?: (next: UpdateState) => void;

  constructor(channel: UpdateChannel) {
    this.state = {
      shellVersion: app.getVersion(),
      channel,
      status: 'idle',
    };

    autoUpdater.autoDownload = false;
    autoUpdater.allowPrerelease = channel === 'beta';

    autoUpdater.on('checking-for-update', () => {
      this.setState({ status: 'checking', errorMessage: undefined });
    });

    autoUpdater.on('update-available', (info) => {
      this.setState({
        status: 'available',
        availableVersion: info.version,
      });
    });

    autoUpdater.on('update-not-available', () => {
      this.setState({ status: 'up-to-date' });
    });

    autoUpdater.on('download-progress', (progress) => {
      this.setState({
        status: 'downloading',
        progressPercent: Math.round(progress.percent),
      });
    });

    autoUpdater.on('update-downloaded', (info) => {
      this.setState({
        status: 'downloaded',
        availableVersion: info.version,
        progressPercent: 100,
      });
    });

    autoUpdater.on('error', (err) => {
      this.setState({
        status: 'error',
        errorMessage: err.message,
      });
    });
  }

  setChannel(channel: UpdateChannel): void {
    autoUpdater.allowPrerelease = channel === 'beta';
    this.setState({ channel });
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
    await this.checkUpstreamRepoCommit();

    if (!app.isPackaged) {
      this.setState({ status: 'up-to-date' });
      return this.getState();
    }

    try {
      await autoUpdater.checkForUpdates();
    } catch (err) {
      this.setState({
        status: 'error',
        errorMessage: err instanceof Error ? err.message : 'Unable to check GitHub Releases.',
      });
    }
    return this.getState();
  }

  async checkUpstreamRepoCommit(branch = 'main'): Promise<void> {
    try {
      const res = await fetch(
        `https://api.github.com/repos/lucialuka/DroneLab/commits/${encodeURIComponent(branch)}`,
        { headers: { 'User-Agent': `DroneLab-Desktop/${app.getVersion()}` } }
      );
      if (!res.ok) return;
      const data = (await res.json()) as {
        sha?: string;
        commit?: { message?: string; author?: { date?: string } };
      };
      if (data.sha) {
        this.setState({
          remoteRepoCommit: {
            sha: data.sha.slice(0, 7),
            message: (data.commit?.message || '').split('\n')[0],
            date: data.commit?.author?.date || '',
          },
        });
      }
    } catch {
      // Offline mode is fully supported for local DroneLab execution
    }
  }

  async downloadShellUpdate(): Promise<void> {
    if (!app.isPackaged) return;
    await autoUpdater.downloadUpdate();
  }

  installDownloadedUpdate(mainWindow: BrowserWindow | null): void {
    if (this.state.status !== 'downloaded') return;
    mainWindow?.destroy();
    autoUpdater.quitAndInstall();
  }
}
