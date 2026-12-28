import { app, BrowserWindow, Menu, MenuItemConstructorOptions, shell } from 'electron';
import { RELEASES_BASE_URL } from './services/update-release';

export interface MenuCallbacks {
  onReload: () => void;
  onRestartEngine: () => void;
  onCheckUpdates: () => void;
  onOpenLogs: () => void;
  onOpenData: () => void;
  getMainWindow: () => BrowserWindow | null;
}

export function buildApplicationMenu(callbacks: MenuCallbacks): Menu {
  const isMac = process.platform === 'darwin';
  const template: MenuItemConstructorOptions[] = [
    ...(isMac
      ? [
          {
            label: app.name,
            submenu: [
              { role: 'about' as const },
              { label: 'Check for Updates…', click: () => callbacks.onCheckUpdates() },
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
      label: 'File',
      submenu: [
        { label: 'Open Data Folder', click: () => callbacks.onOpenData() },
        { type: 'separator' },
        isMac ? { role: 'close' } : { role: 'quit' },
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
        { label: 'Reload', accelerator: 'CmdOrCtrl+R', click: () => callbacks.onReload() },
        { type: 'separator' },
        { role: 'resetZoom' },
        { role: 'zoomIn' },
        { role: 'zoomOut' },
        { type: 'separator' },
        { role: 'togglefullscreen' },
        {
          label: 'Toggle Developer Tools',
          accelerator: 'Alt+CmdOrCtrl+I',
          click: () => callbacks.getMainWindow()?.webContents.toggleDevTools(),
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
        { label: 'Restart Engine', click: () => callbacks.onRestartEngine() },
        { label: 'Open Logs Folder', click: () => callbacks.onOpenLogs() },
        { type: 'separator' },
        ...(isMac ? [] : [{ label: 'Check for Updates…', click: () => callbacks.onCheckUpdates() }]),
        { label: 'Download Page', click: () => void shell.openExternal(RELEASES_BASE_URL) },
        { label: 'DroneLab on GitHub', click: () => void shell.openExternal('https://github.com/lucialuka/DroneLab') },
      ],
    },
  ];
  return Menu.buildFromTemplate(template);
}
