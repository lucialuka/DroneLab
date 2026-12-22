import { execFileSync } from 'child_process';
import { app, BrowserWindow, shell } from 'electron';
import { autoUpdater } from 'electron-updater';
import { UpdateChannel, UpdateState } from '../../shared/types';
import { compareSemver } from '../compat';

const GITHUB_OWNER = 'lucialuka';
const GITHUB_REPO = 'DroneLab';
const DESKTOP_TAG_PREFIX = 'desktop-v';

export const RELEASES_BASE_URL = `https://github.com/${GITHUB_OWNER}/${GITHUB_REPO}/releases`;

interface GitHubRelease {
  tag_name?: string;
  html_url?: string;
  prerelease?: boolean;
  draft?: boolean;
}

/**
 * Checks whether the running macOS app bundle has a Developer ID signature
 * required by Squirrel.Mac / electron-updater for automatic in-place updates.
 * Unsigned or ad-hoc signed builds gracefully degrade to opening the GitHub Release page.
 */
function detectMacCodeSigned(): boolean {
  if (process.platform !== 'darwin' || !app.isPackaged) {
    return false;
  }
  try {
    const appPath = app.getPath('exe').replace(/\/Contents\/MacOS\/.+$/, '');
    const out = execFileSync('/usr/bin/codesign', ['-dv', '--verbose=2', appPath], {
      encoding: 'utf-8',
      stdio: ['ignore', 'pipe', 'pipe'],
      timeout: 2500,
    });
    return /Authority=Developer ID Application:/i.test(out);
  } catch (err) {
    const stderr = (err as { stderr?: string })?.stderr || '';
    return /Authority=Developer ID Application:/i.test(stderr);
  }
}

export class DesktopUpdater {
  private state: UpdateState;
  private onChange?: (next: UpdateState) => void;
  private onCheckRecorded?: (isoTimestamp: string) => void;

  constructor(channel: UpdateChannel, lastCheckedAt: string | null = null) {
    const canAutoInstall = detectMacCodeSigned();
    this.state = {
      shellVersion: app.getVersion(),
      channel,
      status: 'idle',
      canAutoInstall,
      releaseUrl: RELEASES_BASE_URL,
      lastCheckedAt,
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
        releaseUrl: `${RELEASES_BASE_URL}/tag/${DESKTOP_TAG_PREFIX}${info.version}`,
      });
    });

    autoUpdater.on('update-not-available', () => {
      this.setState({ status: 'up-to-date', errorMessage: undefined });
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
      if (!this.state.canAutoInstall && /code signature|could not get code signature/i.test(err.message)) {
        this.setState({
          status: this.state.availableVersion ? 'available' : 'up-to-date',
          errorMessage: undefined,
        });
        return;
      }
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

  setOnCheckRecorded(cb: (isoTimestamp: string) => void): void {
    this.onCheckRecorded = cb;
  }

  getState(): UpdateState {
    return { ...this.state };
  }

  private setState(patch: Partial<UpdateState>): void {
    this.state = { ...this.state, ...patch };
    this.onChange?.(this.getState());
  }

  async checkForUpdates(): Promise<UpdateState> {
    this.setState({ status: 'checking', errorMessage: undefined });
    await this.checkUpstreamRepoCommit();

    const checkedAt = new Date().toISOString();
    this.onCheckRecorded?.(checkedAt);

    if (app.isPackaged && this.state.canAutoInstall) {
      try {
        await autoUpdater.checkForUpdates();
        this.setState({ lastCheckedAt: checkedAt });
        return this.getState();
      } catch {
        // Fall through to GitHub Releases API graceful fallback
      }
    }

    await this.checkGitHubReleasesFallback(checkedAt);
    return this.getState();
  }

  private async checkGitHubReleasesFallback(checkedAt: string): Promise<void> {
    try {
      const apiBase = ['https:/', 'api.github.com', 'repos', GITHUB_OWNER, GITHUB_REPO].join('/');
      const res = await fetch(`${apiBase}/releases?per_page=15`, {
        headers: { 'User-Agent': `DroneLab-Desktop/${app.getVersion()}` },
      });
      if (!res.ok) {
        this.setState({ status: 'up-to-date', lastCheckedAt: checkedAt });
        return;
      }
      const releases = (await res.json()) as GitHubRelease[];
      const allowPre = this.state.channel === 'beta';

      const matching = releases.find((r) => {
        if (r.draft || !r.tag_name) return false;
        if (!allowPre && r.prerelease) return false;
        return r.tag_name.startsWith(DESKTOP_TAG_PREFIX) || r.tag_name.startsWith('v');
      });

      if (!matching || !matching.tag_name) {
        this.setState({ status: 'up-to-date', lastCheckedAt: checkedAt });
        return;
      }

      const remoteVersion = matching.tag_name
        .replace(/^desktop-v/i, '')
        .replace(/^v/i, '');

      if (compareSemver(remoteVersion, this.state.shellVersion) > 0) {
        this.setState({
          status: 'available',
          availableVersion: remoteVersion,
          releaseUrl: matching.html_url || RELEASES_BASE_URL,
          lastCheckedAt: checkedAt,
        });
      } else {
        this.setState({
          status: 'up-to-date',
          availableVersion: undefined,
          releaseUrl: matching.html_url || RELEASES_BASE_URL,
          lastCheckedAt: checkedAt,
        });
      }
    } catch {
      this.setState({ status: 'up-to-date', lastCheckedAt: checkedAt });
    }
  }

  async checkUpstreamRepoCommit(branch = 'main'): Promise<void> {
    try {
      const apiBase = ['https:/', 'api.github.com', 'repos', GITHUB_OWNER, GITHUB_REPO].join('/');
      const res = await fetch(`${apiBase}/commits/${encodeURIComponent(branch)}`, {
        headers: { 'User-Agent': `DroneLab-Desktop/${app.getVersion()}` },
      });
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
    if (!app.isPackaged || !this.state.canAutoInstall) {
      await shell.openExternal(this.state.releaseUrl || RELEASES_BASE_URL);
      return;
    }
    try {
      await autoUpdater.downloadUpdate();
    } catch {
      await shell.openExternal(this.state.releaseUrl || RELEASES_BASE_URL);
    }
  }

  installDownloadedUpdate(mainWindow: BrowserWindow | null): void {
    if (this.state.status !== 'downloaded' || !this.state.canAutoInstall) {
      void shell.openExternal(this.state.releaseUrl || RELEASES_BASE_URL);
      return;
    }
    mainWindow?.destroy();
    autoUpdater.quitAndInstall();
  }

  async openReleasesPage(url?: string): Promise<boolean> {
    const target = url && url.startsWith('https://') ? url : this.state.releaseUrl || RELEASES_BASE_URL;
    await shell.openExternal(target);
    return true;
  }
}
