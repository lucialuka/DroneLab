import { compareSemver } from '../semver';
import { UpdateChannel } from '../../shared/types';

const REPOSITORY = 'lucialuka/DroneLab';
const VERSION = '(0|[1-9]\\d*)\\.(0|[1-9]\\d*)\\.(0|[1-9]\\d*)(?:-([0-9A-Za-z-]+(?:\\.[0-9A-Za-z-]+)*))?';
const releaseTag = new RegExp(`^(?:desktop-v|v)(${VERSION})$`);
const versionPattern = new RegExp(`^${VERSION}$`);
const downloadHosts = new Set(['github.com', 'release-assets.githubusercontent.com', 'objects.githubusercontent.com', 'github-releases.githubusercontent.com']);

export const RELEASES_BASE_URL = `https://github.com/${REPOSITORY}/releases`;
export const RELEASES_API_URL = `https://api.github.com/repos/${REPOSITORY}/releases?per_page=30`;
export const GITHUB_HEADERS = { Accept: 'application/vnd.github+json', 'User-Agent': 'DroneLab-Desktop' };

export type MacTarget = 'arm64' | 'x64' | 'universal';

export interface ReleaseUpdate {
  version: string;
  downloadUrl: string;
  sha256: string;
  size: number;
}

interface GitHubAsset {
  name?: string;
  state?: string;
  size?: number;
  digest?: string;
}

interface GitHubRelease {
  tag_name?: string;
  prerelease?: boolean;
  draft?: boolean;
  assets?: GitHubAsset[];
}

function compareReleaseVersions(a: string, b: string): number {
  const base = compareSemver(a, b);
  if (base) return base;
  const suffixA = versionPattern.exec(a)?.[4]?.split('.');
  const suffixB = versionPattern.exec(b)?.[4]?.split('.');
  if (!suffixA || !suffixB) return Number(!suffixA) - Number(!suffixB);
  for (let i = 0; i < Math.min(suffixA.length, suffixB.length); i++) {
    const left = suffixA[i];
    const right = suffixB[i];
    if (left === right) continue;
    const leftNumber = /^\d+$/.test(left);
    const rightNumber = /^\d+$/.test(right);
    if (leftNumber !== rightNumber) return leftNumber ? -1 : 1;
    if (leftNumber && left.length !== right.length) return left.length - right.length;
    return left < right ? -1 : 1;
  }
  return suffixA.length - suffixB.length;
}

/** Only offer forward updates with a digest for the installed architecture's full DMG. */
export function selectMacUpdate(input: unknown, current: string, channel: UpdateChannel, target: MacTarget): ReleaseUpdate | undefined {
  if (!Array.isArray(input) || !versionPattern.test(current)) throw new Error('Unable to read the desktop release versions.');
  let best: ReleaseUpdate | undefined;
  let unsupported: string | undefined;
  for (const release of input as GitHubRelease[]) {
    if (!release || release.draft || typeof release.tag_name !== 'string') continue;
    const version = releaseTag.exec(release.tag_name)?.[1];
    if (!version || (channel === 'stable' && (release.prerelease || version.includes('-')))) continue;
    if (compareReleaseVersions(version, current) <= 0) continue;

    const name = `DroneLab-${version}-${target}.dmg`;
    const asset = Array.isArray(release.assets) ? release.assets.find(item => item?.name === name && item.state === 'uploaded') : undefined;
    const size = asset?.size;
    const digest = typeof asset?.digest === 'string' ? /^sha256:([a-f0-9]{64})$/i.exec(asset.digest)?.[1] : undefined;
    if (!digest || !size || !Number.isSafeInteger(size) || size < 0 || size > 2 * 1024 ** 3) {
      if (release.tag_name.startsWith('desktop-v') &&
          (!unsupported || compareReleaseVersions(version, unsupported) > 0)) unsupported = version;
      continue;
    }
    if (best && compareReleaseVersions(version, best.version) <= 0) continue;
    const tag = encodeURIComponent(release.tag_name);
    best = {
      version,
      downloadUrl: `${RELEASES_BASE_URL}/download/${tag}/${name}`,
      sha256: digest.toLowerCase(),
      size,
    };
  }
  if (unsupported && (!best || compareReleaseVersions(unsupported, best.version) > 0)) {
    throw new Error(`DroneLab ${unsupported} does not have a verified ${target} installer yet.`);
  }
  return best;
}

export function isReleaseDownloadUrl(url: URL): boolean {
  return url.protocol === 'https:' && !url.username && !url.password && !url.port && downloadHosts.has(url.hostname);
}
