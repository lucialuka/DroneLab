import { app, Menu, MenuItemConstructorOptions, shell } from 'electron';

export interface MenuActions {
  openPanel: () => void;
  openLauncher: () => void;
  reloadPanel: () => void;
  startLocalStack: () => void;
  stopLocalStack: () => void;
  checkUpdates: () => void;
}

export function buildMacMenu(actions: MenuActions): Menu {
  const template: MenuItemConstructorOptions[] = [
    {
      label: app.name,
      submenu: [
        { role: 'about' },
        { type: 'separator' },
        {
          label: 'Check for Updates…',
          click: () => actions.checkUpdates(),
        },
        {
          label: 'Launcher & Port Settings…',
          accelerator: 'CommandOrControl+,',
          click: () => actions.openLauncher(),
        },
        { type: 'separator' },
        { role: 'services' },
        { type: 'separator' },
        { role: 'hide' },
        { role: 'hideOthers' },
        { role: 'unhide' },
        { type: 'separator' },
        { role: 'quit' },
      ],
    },
    {
      label: 'Runtime',
      submenu: [
        {
          label: 'Open Local Web Panel',
          accelerator: 'CommandOrControl+1',
          click: () => actions.openPanel(),
        },
        {
          label: 'Launcher & Diagnostics',
          accelerator: 'CommandOrControl+Shift+L',
          click: () => actions.openLauncher(),
        },
        { type: 'separator' },
        {
          label: 'Start Local DroneLab Stack',
          accelerator: 'CommandOrControl+Shift+S',
          click: () => actions.startLocalStack(),
        },
        {
          label: 'Stop Local DroneLab Stack',
          click: () => actions.stopLocalStack(),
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
          label: 'Reload Panel',
          accelerator: 'CommandOrControl+R',
          click: () => actions.reloadPanel(),
        },
        { role: 'toggleDevTools' },
        { type: 'separator' },
        { role: 'resetZoom' },
        { role: 'zoomIn' },
        { role: 'zoomOut' },
        { type: 'separator' },
        { role: 'togglefullscreen' },
      ],
    },
    {
      label: 'Window',
      submenu: [
        { role: 'minimize' },
        { role: 'zoom' },
        { type: 'separator' },
        { role: 'front' },
      ],
    },
    {
      label: 'Help',
      submenu: [
        {
          label: 'DroneLab on GitHub',
          click: () => shell.openExternal('https://github.com/lucialuka/DroneLab'),
        },
        {
          label: 'Report an Issue',
          click: () => shell.openExternal('https://github.com/lucialuka/DroneLab/issues'),
        },
      ],
    },
  ];

  return Menu.buildFromTemplate(template);
}
