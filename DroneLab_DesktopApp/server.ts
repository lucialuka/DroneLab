import express from 'express';
import fs from 'fs';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import {
  DEFAULT_BUILD_CONFIG,
  DesktopBuildConfig,
  hasValidationErrors,
  migrateStudioConfig,
  renderDesktopPackageJson,
  renderElectronBuilderYaml,
  validateBuildConfig,
} from './src/lib/desktopConfig';
import { createZipArchive, ZipEntryInput } from './src/lib/zipBuilder';

const PORT = Number(process.env.PORT || 3000);
const ROOT_DIR = path.resolve(process.cwd());
const DESKTOP_DIR = path.join(ROOT_DIR, 'desktop');
const ICON_ASSET_PATH = path.join(
  ROOT_DIR,
  'src',
  'assets',
  'images',
  'dronelab_mac_icon_1797944273981.jpg'
);

interface DesktopFileDescriptor {
  path: string;
  category: 'Main Process' | 'Packaging & CI' | 'Launcher & Scripts';
  language: string;
  sizeBytes: number;
  content: string;
}

interface GitHubStatusPayload {
  repoFullName: string;
  htmlUrl: string;
  description: string;
  defaultBranch: string;
  stars: number;
  openIssues: number;
  latestCommit: {
    sha: string;
    message: string;
    date: string;
    author: string;
  } | null;
  latestRelease: {
    tagName: string;
    name: string;
    publishedAt: string;
    assetsCount: number;
  } | null;
  fetchedAt: string;
  source: 'live' | 'cached' | 'fallback';
}

let githubCache: { expiresAt: number; payload: GitHubStatusPayload } | null = null;

function classifyDesktopFile(relPath: string): DesktopFileDescriptor['category'] {
  if (relPath.startsWith('src/main/') || relPath.startsWith('src/preload/')) {
    return 'Main Process';
  }
  if (
    relPath.startsWith('.github/') ||
    relPath.startsWith('build/') ||
    relPath === 'package.json' ||
    relPath === 'electron-builder.yml' ||
    relPath === 'tsconfig.json' ||
    relPath === 'README.md'
  ) {
    return 'Packaging & CI';
  }
  return 'Launcher & Scripts';
}

function detectLanguage(relPath: string): string {
  if (relPath.endsWith('.ts')) return 'typescript';
  if (relPath.endsWith('.mjs') || relPath.endsWith('.js')) return 'javascript';
  if (relPath.endsWith('.json')) return 'json';
  if (relPath.endsWith('.yml') || relPath.endsWith('.yaml')) return 'yaml';
  if (relPath.endsWith('.sh')) return 'bash';
  if (relPath.endsWith('.html')) return 'html';
  if (relPath.endsWith('.plist') || relPath.endsWith('.xml')) return 'xml';
  return 'markdown';
}

function walkDesktopFiles(dir: string, baseDir: string, out: DesktopFileDescriptor[] = []): DesktopFileDescriptor[] {
  if (!fs.existsSync(dir)) return out;
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  for (const entry of entries) {
    if (entry.name === 'node_modules' || entry.name === 'dist' || entry.name === 'release') {
      continue;
    }
    const fullPath = path.resolve(dir, entry.name);
    if (!fullPath.startsWith(baseDir)) continue;
    if (entry.isDirectory()) {
      walkDesktopFiles(fullPath, baseDir, out);
    } else if (entry.isFile()) {
      const relPath = path.relative(baseDir, fullPath).split(path.sep).join('/');
      const content = fs.readFileSync(fullPath, 'utf-8');
      out.push({
        path: relPath,
        category: classifyDesktopFile(relPath),
        language: detectLanguage(relPath),
        sizeBytes: Buffer.byteLength(content, 'utf-8'),
        content,
      });
    }
  }
  return out.sort((a, b) => a.path.localeCompare(b.path));
}

async function fetchGitHubStatus(force = false): Promise<GitHubStatusPayload> {
  if (!force && githubCache && Date.now() < githubCache.expiresAt) {
    return { ...githubCache.payload, source: 'cached' };
  }

  const headers = {
    'User-Agent': 'DroneLab-Desktop-Studio/1.2.1',
    Accept: 'application/vnd.github+json',
  };

  try {
    const [repoRes, commitRes, releasesRes] = await Promise.all([
      fetch('https://api.github.com/repos/lucialuka/DroneLab', { headers }),
      fetch('https://api.github.com/repos/lucialuka/DroneLab/commits/main', { headers }),
      fetch('https://api.github.com/repos/lucialuka/DroneLab/releases?per_page=1', { headers }),
    ]);

    if (!repoRes.ok) {
      throw new Error(`GitHub API returned ${repoRes.status}`);
    }

    const repoData = (await repoRes.json()) as {
      full_name?: string;
      html_url?: string;
      description?: string;
      default_branch?: string;
      stargazers_count?: number;
      open_issues_count?: number;
    };

    let latestCommit: GitHubStatusPayload['latestCommit'] = null;
    if (commitRes.ok) {
      const commitData = (await commitRes.json()) as {
        sha?: string;
        commit?: {
          message?: string;
          author?: { name?: string; date?: string };
        };
      };
      if (commitData.sha) {
        latestCommit = {
          sha: commitData.sha.slice(0, 7),
          message: (commitData.commit?.message || 'Initial DroneLab commit').split('\n')[0],
          date: commitData.commit?.author?.date || new Date().toISOString(),
          author: commitData.commit?.author?.name || 'lucialuka',
        };
      }
    }

    let latestRelease: GitHubStatusPayload['latestRelease'] = null;
    if (releasesRes.ok) {
      const releases = (await releasesRes.json()) as Array<{
        tag_name?: string;
        name?: string;
        published_at?: string;
        assets?: unknown[];
      }>;
      if (Array.isArray(releases) && releases.length > 0 && releases[0].tag_name) {
        latestRelease = {
          tagName: releases[0].tag_name,
          name: releases[0].name || releases[0].tag_name,
          publishedAt: releases[0].published_at || '',
          assetsCount: Array.isArray(releases[0].assets) ? releases[0].assets.length : 0,
        };
      }
    }

    const payload: GitHubStatusPayload = {
      repoFullName: repoData.full_name || 'lucialuka/DroneLab',
      htmlUrl: repoData.html_url || 'https://github.com/lucialuka/DroneLab',
      description:
        repoData.description ||
        'Open source 3D physics real world simulation and online Reinforcement Learning (RL) platform for training autonomous edge-AI models for drones and robotics.',
      defaultBranch: repoData.default_branch || 'main',
      stars: typeof repoData.stargazers_count === 'number' ? repoData.stargazers_count : 0,
      openIssues: typeof repoData.open_issues_count === 'number' ? repoData.open_issues_count : 0,
      latestCommit,
      latestRelease,
      fetchedAt: new Date().toISOString(),
      source: 'live',
    };

    githubCache = {
      expiresAt: Date.now() + 5 * 60 * 1000,
      payload,
    };
    return payload;
  } catch {
    return {
      repoFullName: 'lucialuka/DroneLab',
      htmlUrl: 'https://github.com/lucialuka/DroneLab',
      description:
        'Open source 3D physics real world simulation and online Reinforcement Learning (RL) platform for training autonomous edge-AI models for drones and robotics.',
      defaultBranch: 'main',
      stars: 0,
      openIssues: 0,
      latestCommit: null,
      latestRelease: null,
      fetchedAt: new Date().toISOString(),
      source: 'fallback',
    };
  }
}

function buildCustomizedZip(cfg: DesktopBuildConfig): Buffer {
  const files = walkDesktopFiles(DESKTOP_DIR, DESKTOP_DIR);
  const rootFolder = `dronelab-desktop-v${cfg.version.trim()}`;
  const entries: ZipEntryInput[] = [];

  for (const file of files) {
    let content = file.content;

    if (file.path === 'package.json') {
      content = renderDesktopPackageJson(cfg);
    } else if (file.path === 'electron-builder.yml') {
      content = renderElectronBuilderYaml(cfg);
    } else if (file.path === 'src/main/config-store.ts') {
      content = content
        .replace(/uiHost:\s*'127\.0\.0\.1'/g, `uiHost: '${cfg.uiHost}'`)
        .replace(/uiPort:\s*5173/g, `uiPort: ${cfg.uiPort}`)
        .replace(/apiHost:\s*'127\.0\.0\.1'/g, `apiHost: '${cfg.apiHost}'`)
        .replace(/apiPort:\s*8420/g, `apiPort: ${cfg.apiPort}`)
        .replace(/repoBranch:\s*'main'/g, `repoBranch: '${cfg.repoBranch}'`)
        .replace(/updateChannel:\s*'stable'/g, `updateChannel: '${cfg.updateChannel}'`);
    }

    entries.push({
      path: `${rootFolder}/${file.path}`,
      content,
      executable: file.path.endsWith('.sh'),
    });
  }

  if (fs.existsSync(ICON_ASSET_PATH)) {
    entries.push({
      path: `${rootFolder}/build/icon.png`,
      content: fs.readFileSync(ICON_ASSET_PATH),
    });
  }

  return createZipArchive(entries);
}

async function startServer(): Promise<void> {
  const app = express();
  app.use(express.json({ limit: '256kb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok', service: 'dronelab-desktop-studio', version: DEFAULT_BUILD_CONFIG.version });
  });

  app.get('/api/github/status', async (req, res) => {
    const force = req.query.refresh === '1';
    const status = await fetchGitHubStatus(force);
    res.json(status);
  });

  app.get('/api/desktop/files', (_req, res) => {
    const files = walkDesktopFiles(DESKTOP_DIR, DESKTOP_DIR);
    res.json({ files });
  });

  app.post('/api/bundle.zip', (req, res) => {
    const config = migrateStudioConfig(req.body);
    const errors = validateBuildConfig(config);
    if (hasValidationErrors(errors)) {
      res.status(400).json({ error: 'Invalid build configuration', errors });
      return;
    }

    const zipBuffer = buildCustomizedZip(config);
    const safeVersion = config.version.replace(/[^a-zA-Z0-9.-]/g, '');
    res.setHeader('Content-Type', 'application/zip');
    res.setHeader(
      'Content-Disposition',
      `attachment; filename="DroneLab-Desktop-v${safeVersion}-macOS-project.zip"`
    );
    res.setHeader('Content-Length', String(zipBuffer.length));
    res.send(zipBuffer);
  });

  if (process.env.NODE_ENV === 'production') {
    const distDir = path.join(ROOT_DIR, 'dist');
    app.use(express.static(distDir));
    app.get('*path', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`DroneLab Desktop Studio running on http://0.0.0.0:${PORT}`);
  });
}

void startServer();
