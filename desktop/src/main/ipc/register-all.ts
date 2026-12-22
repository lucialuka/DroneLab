import { app, BrowserWindow, dialog, ipcMain, shell } from 'electron';
import { IPC_CHANNELS } from '../../shared/ipc-channels';
import {
  DesktopConfig,
  ShellViewMode,
  StackStatus,
  WindowLayoutState,
} from '../../shared/types';
import { evaluateCompatibility } from '../compat';
import { ConfigStore } from '../config-store';
import { RollingFileLogger } from '../services/logger';
import { ProcessManager } from '../services/process-manager';
import { DesktopUpdater } from '../services/updater';
import { WorkspaceSetupService } from '../services/workspace-setup';

export interface DesktopAppContext {
  configStore: ConfigStore;
  processManager: ProcessManager;
  updater: DesktopUpdater;
  workspaceSetup: WorkspaceSetupService;
  logger: RollingFileLogger;
  getMainWindow: () => BrowserWindow | null;
  getDefaultWorkspaceDir: () => string;
  openPanel: () => Promise<boolean>;
  openLauncher: () => Promise<boolean>;
  reloadPanel: () => Promise<boolean>;
  toggleSidebar: (collapsed?: boolean) => WindowLayoutState;
  setViewMode: (mode: ShellViewMode) => WindowLayoutState;
  refreshStatusNow: () => Promise<StackStatus>;
  onConfigChanged: (cfg: DesktopConfig) => void;
  sendToShell: (channel: string, payload: unknown) => void;
}

export function registerAllIpcHandlers(ctx: DesktopAppContext): void {
  // Config & profiles
  ipcMain.handle(IPC_CHANNELS.CONFIG_GET, () => ctx.configStore.get());

  ipcMain.handle(IPC_CHANNELS.CONFIG_UPDATE, (_evt, patch: Partial<DesktopConfig>) => {
    const updated = ctx.configStore.update(patch);
    ctx.updater.setChannel(updated.updateChannel);
    ctx.onConfigChanged(updated);
    return updated;
  });

  ipcMain.handle(IPC_CHANNELS.PROFILE_SWITCH, async (_evt, profileId: string) => {
    const updated = ctx.configStore.switchProfile(profileId);
    ctx.onConfigChanged(updated);
    await ctx.refreshStatusNow();
    return updated;
  });

  ipcMain.handle(IPC_CHANNELS.REPO_CHOOSE_FOLDER, async () => {
    const win = ctx.getMainWindow();
    const res = win
      ? await dialog.showOpenDialog(win, {
          properties: ['openDirectory'],
          title: 'Select local lucialuka/DroneLab repository folder',
        })
      : await dialog.showOpenDialog({
          properties: ['openDirectory'],
          title: 'Select local lucialuka/DroneLab repository folder',
        });
    if (res.canceled || res.filePaths.length === 0) return null;
    const chosen = res.filePaths[0];
    const updated = ctx.configStore.update({ repoPath: chosen });
    ctx.onConfigChanged(updated);
    await ctx.refreshStatusNow();
    return chosen;
  });

  // Runtime & process manager
  ipcMain.handle(IPC_CHANNELS.RUNTIME_STATUS, async () => ctx.refreshStatusNow());

  ipcMain.handle(IPC_CHANNELS.RUNTIME_LOGS, () => ctx.processManager.getLogs());

  ipcMain.handle(IPC_CHANNELS.RUNTIME_START, async () => {
    const cfg = ctx.configStore.get();
    const profile = ctx.configStore.getActiveProfile();
    const result = await ctx.processManager.startLocalStack(cfg.repoPath, profile);
    await ctx.refreshStatusNow();
    return result;
  });

  ipcMain.handle(IPC_CHANNELS.RUNTIME_STOP, async () => {
    await ctx.processManager.stopLocalStack();
    await ctx.refreshStatusNow();
    return { ok: true };
  });

  ipcMain.handle(IPC_CHANNELS.RUNTIME_SYNC_REPO, async () => {
    const cfg = ctx.configStore.get();
    const result = await ctx.processManager.syncRepository(cfg.repoPath, cfg.repoBranch);
    await ctx.refreshStatusNow();
    return result;
  });

  // First-run workspace setup wizard
  ipcMain.handle(IPC_CHANNELS.WORKSPACE_CHECK_DEPS, async () => {
    return ctx.workspaceSetup.checkDependencies();
  });

  ipcMain.handle(IPC_CHANNELS.WORKSPACE_SETUP_START, async (_evt, customTargetDir?: string) => {
    const cfg = ctx.configStore.get();
    const targetDir =
      typeof customTargetDir === 'string' && customTargetDir.trim()
        ? customTargetDir.trim()
        : cfg.repoPath.trim() || ctx.getDefaultWorkspaceDir();

    const progress = await ctx.workspaceSetup.setupWorkspace(
      targetDir,
      cfg.repoUrl,
      cfg.repoBranch,
      (p) => ctx.sendToShell(IPC_CHANNELS.WORKSPACE_SETUP_PROGRESS, p),
      (entry) => {
        ctx.processManager.pushLog(entry.source, entry.level, entry.message);
      }
    );

    if (progress.completed) {
      const updated = ctx.configStore.update({
        repoPath: targetDir,
        activeProfileId: 'local-managed',
        workspaceMode: 'managed',
      });
      ctx.onConfigChanged(updated);
      await ctx.refreshStatusNow();
    }
    return progress;
  });

  ipcMain.handle(IPC_CHANNELS.WORKSPACE_SETUP_CANCEL, () => {
    ctx.workspaceSetup.cancel();
    return { ok: true };
  });

  // Window & layout control
  ipcMain.handle(IPC_CHANNELS.WINDOW_OPEN_PANEL, async () => ctx.openPanel());
  ipcMain.handle(IPC_CHANNELS.WINDOW_OPEN_LAUNCHER, async () => ctx.openLauncher());
  ipcMain.handle(IPC_CHANNELS.WINDOW_RELOAD_PANEL, async () => ctx.reloadPanel());
  ipcMain.handle(IPC_CHANNELS.WINDOW_TOGGLE_SIDEBAR, (_evt, collapsed?: boolean) =>
    ctx.toggleSidebar(collapsed)
  );
  ipcMain.handle(IPC_CHANNELS.WINDOW_SET_VIEW_MODE, (_evt, mode: ShellViewMode) =>
    ctx.setViewMode(mode)
  );
  ipcMain.handle(IPC_CHANNELS.WINDOW_OPEN_LOGS_FOLDER, async () => {
    const err = await shell.openPath(ctx.logger.getLogsDir());
    return !err;
  });
  ipcMain.handle(IPC_CHANNELS.WINDOW_OPEN_EXTERNAL, async (_evt, url: string) => {
    if (typeof url !== 'string' || (!url.startsWith('https://') && !url.startsWith('http://'))) {
      return false;
    }
    await shell.openExternal(url);
    return true;
  });

  // Updater & compatibility
  ipcMain.handle(IPC_CHANNELS.UPDATER_STATE, () => ctx.updater.getState());
  ipcMain.handle(IPC_CHANNELS.UPDATER_CHECK, () => ctx.updater.checkForUpdates());
  ipcMain.handle(IPC_CHANNELS.UPDATER_DOWNLOAD, () => ctx.updater.downloadShellUpdate());
  ipcMain.handle(IPC_CHANNELS.UPDATER_INSTALL, () =>
    ctx.updater.installDownloadedUpdate(ctx.getMainWindow())
  );
  ipcMain.handle(IPC_CHANNELS.UPDATER_OPEN_RELEASES, (_evt, url?: string) =>
    ctx.updater.openReleasesPage(url)
  );

  ipcMain.handle(IPC_CHANNELS.COMPAT_CHECK, () => {
    const cfg = ctx.configStore.get();
    return evaluateCompatibility(app.getVersion(), {
      repoPath: cfg.repoPath,
      health: ctx.processManager.getLastHealth(),
    });
  });
}
