import fs from 'fs';
import path from 'path';

export interface EngineLayout {
  python: string;
  appDir: string;
  uiDir: string;
}

export interface ResolveOptions {
  packaged: boolean;
  resourcesPath: string;
  /** desktop/ directory when running unpackaged */
  desktopDir: string;
  envEngineDir?: string;
  arch?: string;
  exists?: (p: string) => boolean;
}

function bundled(root: string): EngineLayout {
  return {
    python: path.join(root, 'python', 'bin', 'python3'),
    appDir: path.join(root, 'app'),
    uiDir: path.join(root, 'ui'),
  };
}

function complete(layout: EngineLayout, exists: (p: string) => boolean): boolean {
  return (
    exists(layout.python) &&
    exists(path.join(layout.appDir, 'backend', 'desktop_server.py')) &&
    exists(path.join(layout.uiDir, 'index.html'))
  );
}

/**
 * Packaged apps only ever run the engine shipped inside the bundle. In development
 * a staged `desktop/engine` wins, otherwise the checkout's venv and built UI.
 */
export function resolveEngineLayout(opts: ResolveOptions): EngineLayout | null {
  const exists = opts.exists ?? fs.existsSync;
  if (opts.packaged) {
    const root = path.join(opts.resourcesPath, 'engine');
    const native = bundled(root);
    const universal = {
      ...native,
      python: path.join(root, 'python', opts.arch ?? process.arch, 'bin', 'python3'),
    };
    return [native, universal].find((layout) => complete(layout, exists)) ?? null;
  }
  const repo = path.resolve(opts.desktopDir, '..');
  const candidates: EngineLayout[] = [
    ...(opts.envEngineDir ? [bundled(opts.envEngineDir)] : []),
    bundled(path.join(opts.desktopDir, 'engine', opts.arch ?? process.arch)),
    {
      python: path.join(repo, 'backend', '.venv', 'bin', 'python3'),
      appDir: repo,
      uiDir: path.join(repo, 'frontend', 'dist'),
    },
  ];
  return candidates.find((layout) => complete(layout, exists)) ?? null;
}
