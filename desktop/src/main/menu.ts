import { app, BrowserWindow, Menu, MenuItemConstructorOptions, shell } from 'electron';
import { WorkspaceProfile } from '../shared/types';
import { RELEASES_BASE_URL } from './services/updater';

export interface MenuCallbacks {
  getProfiles: () => WorkspaceProfile[];
  getActiveProfileId: () => string;
  onOpenPanel: () => void;
  onOpenLauncher: () => void;
  onOpenWizard: () => void;
  onOpenSettings: () => void;
  onStartLocalStack: () => void;
  onStopLocalStack: () => void;
  onReloadPanel: () => void;
  onSyncRepo: () => void;
  onToggleSidebar: () => void;
  onSwitchProfile: (profileId: string) => void;
  onCheckUpdates: () => void;
  onOpenLogsFolder: () => void;
  onTogglePanelDevTools: () => void;
  getMainWindow: () => BrowserWindow | null;
}

export function buildApplicationMenu(callbacks: MenuCallbacks): Menu {
  const isMac = process.platform === 'darwin';
  const activeProfileId = callbacks.getActiveProfileId();

  const profileSubmenu: MenuItemConstructorOptions[] = callbacks.getProfiles().map((p) => ({
    label: `${p.name} (${p.mode})`,
    type: 'radio',
    checked: p.id === activeProfileId,
    click: () => callbacks.onSwitchProfile(p.id),
  }));

  const template: MenuItemConstructorOptions[] = [
    ...(isMac
      ? [
          {
            label: app.name,
            submenu: [
              { role: 'about' as const },
              {
                label: 'Check for Updates…',
                click: () => callbacks.onCheckUpdates(),
              },
              { type: 'separator' as const },
              {
                label: 'Settings…',
                accelerator: 'CmdOrCtrl+,',
                click: () => callbacks.onOpenSettings(),
              },
              { type: 'separator' as const },
              { role: 'services' as const },
              { type: 'separator' as const },
              { role: 'hide' as const },
              { role: 'hideOthers' as const },
              { role: 'unhide' as const },
              { type: 'separator' as const },
              { role: 'quit' as const },
            ],
          },
        ]
      : []),
    {
      label: 'Workspace',
      submenu: [
        {
          label: 'Open DroneLab Studio',
          accelerator: 'CmdOrCtrl+1',
          click: () => callbacks.onOpenPanel(),
        },
        {
          label: 'Open Control Launcher',
          accelerator: 'CmdOrCtrl+2',
          click: () => callbacks.onOpenLauncher(),
        },
        {
          label: 'Workspace Setup Wizard',
          accelerator: 'CmdOrCtrl+3',
          click: () => callbacks.onOpenWizard(),
        },
        { type: 'separator' },
        {
          label: 'Start Local Stack',
          accelerator: 'CmdOrCtrl+Shift+S',
          click: () => callbacks.onStartLocalStack(),
        },
        {
          label: 'Stop Local Stack',
          accelerator: 'CmdOrCtrl+Shift+X',
          click: () => callbacks.onStopLocalStack(),
        },
        {
          label: 'Reload Studio Panel',
          accelerator: 'CmdOrCtrl+R',
          click: () => callbacks.onReloadPanel(),
        },
        {
          label: 'Pull Latest Repository',
          accelerator: 'CmdOrCtrl+Shift+U',
          click: () => callbacks.onSyncRepo(),
        },
        { type: 'separator' },
        {
          label: 'Switch Profile',
          submenu: profileSubmenu,
        },
      ],
    },
    {
      label: 'Edit',
      submenu: [
        { role: 'undo' },
        { role: 'redo' },
        { type: 'separator' },
        { role: 'cut' },
        { role: 'copy' },
        { role: 'paste' },
        { role: 'selectAll' },
      ],
    },
    {
      label: 'View',
      submenu: [
        {
          label: 'Toggle Compact Toolbar',
          accelerator: 'CmdOrCtrl+Shift+T',
          click: () => callbacks.onToggleSidebar(),
        },
        { role: 'togglefullscreen' },
        { type: 'separator' },
        {
          label: 'Toggle Shell DevTools',
          accelerator: 'Alt+CmdOrCtrl+I',
          click: () => callbacks.getMainWindow()?.webContents.toggleDevTools(),
        },
        {
          label: 'Toggle Studio Panel DevTools',
          accelerator: 'Alt+CmdOrCtrl+P',
          click: () => callbacks.onTogglePanelDevTools(),
        },
      ],
    },
    {
      label: 'Window',
      submenu: [
        { role: 'minimize' },
        { role: 'zoom' },
        ...(isMac ? [{ type: 'separator' as const }, { role: 'front' as const }] : []),
      ],
    },
    {
      label: 'Help',
      submenu: [
        {
          label: 'Open Logs Folder',
          click: () => callbacks.onOpenLogsFolder(),
        },
        {
          label: 'Download Page (GitHub Releases)',
          click: () => void shell.openExternal(RELEASES_BASE_URL),
        },
        {
          label: 'DroneLab GitHub Repository',
          click: () => void shell.openExternal('https://github.com/lucialuka/DroneLab'),
        },
      ],
    },
  ];

  return Menu.buildFromTemplate(template);
}
