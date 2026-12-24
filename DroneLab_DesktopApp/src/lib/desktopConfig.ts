export type MacArch = 'arm64' | 'x64' | 'universal';
export type SigningMode = 'adhoc' | 'developer-id';
export type UpdateChannel = 'stable' | 'beta';

export interface LocalProfile {
  id: string;
  name: string;
  uiHost: string;
  uiPort: number;
  apiHost: string;
  apiPort: number;
  protocol: 'http' | 'https';
  description: string;
}

export interface DesktopBuildConfig {
  schemaVersion: 1;
  version: string;
  productName: string;
  appId: string;
  repoOwner: string;
  repoName: string;
  repoBranch: string;
  uiHost: string;
  uiPort: number;
  apiHost: string;
  apiPort: number;
  architectures: MacArch[];
  updateChannel: UpdateChannel;
  signingMode: SigningMode;
  minMacOS: string;
  includeAutoUpdateZip: boolean;
}

export interface ValidationErrors {
  version?: string;
  productName?: string;
  appId?: string;
  uiPort?: string;
  apiPort?: string;
  architectures?: string;
  repoBranch?: string;
}

export const DEFAULT_LOCAL_PROFILES: LocalProfile[] = [
  {
    id: 'local-default',
    name: 'Local DroneLab Studio',
    uiHost: '127.0.0.1',
    uiPort: 5173,
    apiHost: '127.0.0.1',
    apiPort: 8420,
    protocol: 'http',
    description: 'Default ./start.sh ports for lucialuka/DroneLab (Vite UI + FastAPI physics)',
  },
  {
    id: 'local-preview',
    name: 'Production Preview Build',
    uiHost: '127.0.0.1',
    uiPort: 4173,
    apiHost: '127.0.0.1',
    apiPort: 8420,
    protocol: 'http',
    description: 'Static vite preview bundle served locally against FastAPI backend',
  },
  {
    id: 'local-alt',
    name: 'Secondary Sim Instance',
    uiHost: '127.0.0.1',
    uiPort: 5174,
    apiHost: '127.0.0.1',
    apiPort: 8421,
    protocol: 'http',
    description: 'Isolated port pair for parallel RL training or A/B branch testing',
  },
];

export const DEFAULT_BUILD_CONFIG: DesktopBuildConfig = {
  schemaVersion: 1,
  version: '1.0.0',
  productName: 'DroneLab',
  appId: 'com.lucialuka.dronelab.desktop',
  repoOwner: 'lucialuka',
  repoName: 'DroneLab',
  repoBranch: 'main',
  uiHost: '127.0.0.1',
  uiPort: 5173,
  apiHost: '127.0.0.1',
  apiPort: 8420,
  architectures: ['arm64', 'x64'],
  updateChannel: 'stable',
  signingMode: 'adhoc',
  minMacOS: '12.0.0',
  includeAutoUpdateZip: true,
};

const SEMVER_RE = /^\d+\.\d+\.\d+(?:-[a-z0-9]+(?:\.[a-z0-9]+)*)?$/i;
const APP_ID_RE = /^[a-zA-Z][a-zA-Z0-9-]*(\.[a-zA-Z][a-zA-Z0-9-]*){2,}$/;
const BRANCH_RE = /^[a-zA-Z0-9._/-]{1,64}$/;

export function isValidPort(port: number): boolean {
  return Number.isInteger(port) && port >= 1024 && port <= 65535;
}

export function validateBuildConfig(cfg: DesktopBuildConfig): ValidationErrors {
  const errors: ValidationErrors = {};

  if (!SEMVER_RE.test(cfg.version.trim())) {
    errors.version = 'Use semantic versioning (e.g. 1.0.0 or 1.1.1-beta.1).';
  }
  if (!cfg.productName.trim() || cfg.productName.trim().length > 40) {
    errors.productName = 'Product name must be 1–40 characters.';
  }
  if (!APP_ID_RE.test(cfg.appId.trim())) {
    errors.appId = 'Use reverse-DNS format (e.g. com.lucialuka.dronelab.desktop).';
  }
  if (!isValidPort(cfg.uiPort)) {
    errors.uiPort = 'UI port must be between 1024 and 65535.';
  }
  if (!isValidPort(cfg.apiPort)) {
    errors.apiPort = 'API port must be between 1024 and 65535.';
  }
  if (isValidPort(cfg.uiPort) && isValidPort(cfg.apiPort) && cfg.uiPort === cfg.apiPort) {
    errors.apiPort = 'API port must differ from UI port.';
  }
  if (!Array.isArray(cfg.architectures) || cfg.architectures.length === 0) {
    errors.architectures = 'Select at least one macOS architecture (Apple Silicon or Intel).';
  }
  if (!BRANCH_RE.test(cfg.repoBranch.trim())) {
    errors.repoBranch = 'Enter a valid git branch name (e.g. main).';
  }

  return errors;
}

export function hasValidationErrors(errors: ValidationErrors): boolean {
  return Object.keys(errors).length > 0;
}

export function getMacArtifactFilenames(cfg: DesktopBuildConfig): {
  arch: MacArch;
  archLabel: string;
  dmg: string;
  zip: string | null;
}[] {
  const safeName = cfg.productName.trim().replace(/\s+/g, '') || 'DroneLab';
  const ver = cfg.version.trim() || '1.0.0';
  const labels: Record<MacArch, string> = {
    arm64: 'Apple Silicon (M1–M4)',
    x64: 'Mac Intel (x86_64)',
    universal: 'Universal (Apple Silicon + Intel)',
  };

  return cfg.architectures.map((arch) => ({
    arch,
    archLabel: labels[arch],
    dmg: `${safeName}-${ver}-${arch}.dmg`,
    zip: cfg.includeAutoUpdateZip ? `${safeName}-${ver}-${arch}-mac.zip` : null,
  }));
}

export function renderElectronBuilderYaml(cfg: DesktopBuildConfig): string {
  const archLines = cfg.architectures.map((a) => `        - ${a}`).join('\n');
  const zipTargetBlock = cfg.includeAutoUpdateZip
    ? `    - target: zip
      arch:
${archLines}`
    : '';

  const safeName = cfg.productName.trim().replace(/\s+/g, '') || 'DroneLab';
  const hardened = cfg.signingMode === 'developer-id' ? 'true' : 'false';
  const identityLine = cfg.signingMode === 'adhoc' ? '  identity: null\n' : '';

  return `appId: ${cfg.appId.trim()}
productName: ${cfg.productName.trim()}
copyright: Copyright © 2026 DroneLab Contributors
directories:
  output: release
  buildResources: build
files:
  - dist/**/*
  - package.json
asar: true
mac:
  category: public.app-category.developer-tools
  icon: build/icon.icns
${identityLine}  hardenedRuntime: ${hardened}
  gatekeeperAssess: false
  entitlements: build/entitlements.mac.plist
  entitlementsInherit: build/entitlements.mac.plist
  minimumSystemVersion: "${cfg.minMacOS}"
  target:
    - target: dmg
      arch:
${archLines}
${zipTargetBlock ? zipTargetBlock + '\n' : ''}dmg:
  title: ${cfg.productName.trim()} \${version} (\${arch})
  artifactName: ${safeName}-\${version}-\${arch}.dmg
  iconSize: 96
  window:
    width: 560
    height: 380
  contents:
    - x: 150
      y: 185
      type: file
    - x: 410
      y: 185
      type: link
      path: /Applications
${
  cfg.includeAutoUpdateZip
    ? `zip:
  artifactName: ${safeName}-\${version}-\${arch}-mac.zip
`
    : ''
}publish:
  - provider: github
    owner: ${cfg.repoOwner}
    repo: ${cfg.repoName}
    releaseType: ${cfg.updateChannel === 'beta' ? 'prerelease' : 'release'}
    vPrefixedTagName: true
`;
}

export function renderDesktopPackageJson(cfg: DesktopBuildConfig): string {
  const archFlags = cfg.architectures.map((a) => `--${a}`).join(' ');
  const targets = cfg.includeAutoUpdateZip ? 'dmg zip' : 'dmg';
  return JSON.stringify(
    {
      name: 'dronelab-desktop',
      productName: cfg.productName.trim(),
      version: cfg.version.trim(),
      description: `Native macOS desktop shell (${cfg.architectures.join(' + ')}) for github.com/${cfg.repoOwner}/${cfg.repoName} local web panel.`,
      author: cfg.repoOwner,
      license: 'MIT',
      main: 'dist/main/main.js',
      repository: {
        type: 'git',
        url: `https://github.com/${cfg.repoOwner}/${cfg.repoName}.git`,
      },
      scripts: {
        build: 'tsc -p tsconfig.json && node scripts/copy-assets.mjs',
        dev: 'npm run build && electron .',
        typecheck: 'tsc -p tsconfig.json --noEmit',
        'dist:mac:arm64': `npm run build && electron-builder --mac ${targets} --arm64`,
        'dist:mac:x64': `npm run build && electron-builder --mac ${targets} --x64`,
        'dist:mac:universal': `npm run build && electron-builder --mac ${targets} --universal`,
        'dist:mac:all': `npm run build && electron-builder --mac ${targets} ${archFlags}`,
        'sync:repo': `bash scripts/sync-dronelab.sh "$HOME/DroneLab" "${cfg.repoBranch.trim()}"`,
      },
      dependencies: {
        'electron-updater': '^6.3.9',
      },
      devDependencies: {
        electron: '^35.1.5',
        'electron-builder': '^26.0.12',
        typescript: '^5.8.2',
      },
      engines: {
        node: '>=20.0.0',
      },
    },
    null,
    2
  );
}

export function buildLocalCommands(cfg: DesktopBuildConfig): {
  startRepo: string;
  buildSelected: string;
  syncRepo: string;
  releaseTag: string;
} {
  const targetArg =
    cfg.architectures.length === 1
      ? cfg.architectures[0]
      : cfg.architectures.includes('universal') && cfg.architectures.length === 1
        ? 'universal'
        : 'all';

  return {
    startRepo: `git clone https://github.com/${cfg.repoOwner}/${cfg.repoName}.git && cd ${cfg.repoName} && ./start.sh`,
    buildSelected: `cd dronelab-desktop && npm install && chmod +x scripts/build-dmg.sh && ./scripts/build-dmg.sh ${targetArg}`,
    syncRepo: `bash scripts/sync-dronelab.sh ~/DroneLab ${cfg.repoBranch.trim()}`,
    releaseTag: `git tag -a v${cfg.version.trim()} -m "DroneLab Desktop v${cfg.version.trim()}" && git push origin v${cfg.version.trim()}`,
  };
}

export function migrateStudioConfig(raw: unknown): DesktopBuildConfig {
  if (!raw || typeof raw !== 'object') return { ...DEFAULT_BUILD_CONFIG };
  const candidate = raw as Partial<DesktopBuildConfig>;
  const validArchs: MacArch[] = Array.isArray(candidate.architectures)
    ? candidate.architectures.filter(
        (a): a is MacArch => a === 'arm64' || a === 'x64' || a === 'universal'
      )
    : DEFAULT_BUILD_CONFIG.architectures;

  return {
    schemaVersion: 1,
    version:
      typeof candidate.version === 'string' && candidate.version.trim()
        ? candidate.version.trim()
        : DEFAULT_BUILD_CONFIG.version,
    productName:
      typeof candidate.productName === 'string' && candidate.productName.trim()
        ? candidate.productName.trim()
        : DEFAULT_BUILD_CONFIG.productName,
    appId:
      typeof candidate.appId === 'string' && candidate.appId.trim()
        ? candidate.appId.trim()
        : DEFAULT_BUILD_CONFIG.appId,
    repoOwner: DEFAULT_BUILD_CONFIG.repoOwner,
    repoName: DEFAULT_BUILD_CONFIG.repoName,
    repoBranch:
      typeof candidate.repoBranch === 'string' && candidate.repoBranch.trim()
        ? candidate.repoBranch.trim()
        : DEFAULT_BUILD_CONFIG.repoBranch,
    uiHost:
      typeof candidate.uiHost === 'string' && candidate.uiHost.trim()
        ? candidate.uiHost.trim()
        : DEFAULT_BUILD_CONFIG.uiHost,
    uiPort:
      typeof candidate.uiPort === 'number' && isValidPort(candidate.uiPort)
        ? candidate.uiPort
        : DEFAULT_BUILD_CONFIG.uiPort,
    apiHost:
      typeof candidate.apiHost === 'string' && candidate.apiHost.trim()
        ? candidate.apiHost.trim()
        : DEFAULT_BUILD_CONFIG.apiHost,
    apiPort:
      typeof candidate.apiPort === 'number' && isValidPort(candidate.apiPort)
        ? candidate.apiPort
        : DEFAULT_BUILD_CONFIG.apiPort,
    architectures: validArchs.length > 0 ? validArchs : DEFAULT_BUILD_CONFIG.architectures,
    updateChannel: candidate.updateChannel === 'beta' ? 'beta' : 'stable',
    signingMode: candidate.signingMode === 'developer-id' ? 'developer-id' : 'adhoc',
    minMacOS:
      typeof candidate.minMacOS === 'string' && candidate.minMacOS.trim()
        ? candidate.minMacOS.trim()
        : DEFAULT_BUILD_CONFIG.minMacOS,
    includeAutoUpdateZip: candidate.includeAutoUpdateZip !== false,
  };
}
