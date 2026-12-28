#!/usr/bin/env bash
set -euo pipefail

# DroneLab Desktop release helper (local commit + desktop-v<version> tag only; never pushes).
# Usage: bash desktop/scripts/release.sh <patch|minor|major|x.y.z>

if [ $# -ne 1 ]; then
  echo "Usage: $0 <patch|minor|major|x.y.z>" >&2
  exit 1
fi

BUMP="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DESKTOP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${DESKTOP_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

if [ -n "$(git status --porcelain)" ]; then
  echo "Error: working tree is not clean. Commit or stash changes before cutting a release." >&2
  exit 1
fi

cd "${DESKTOP_DIR}"

echo "[release] Running typecheck and unit tests..."
npm run typecheck
npm test

VERSION_DIR="$(mktemp -d)"
trap 'rm -rf -- "${VERSION_DIR}"' EXIT
cp package.json "${VERSION_DIR}/package.json"
NEW_VERSION="$(cd "${VERSION_DIR}" && npm version "${BUMP}" --no-git-tag-version --no-package-lock --ignore-scripts)"
NEW_VERSION="${NEW_VERSION#v}"
TAG="desktop-v${NEW_VERSION}"

cd "${REPO_ROOT}"

if git rev-parse "${TAG}" >/dev/null 2>&1; then
  echo "Error: git tag ${TAG} already exists." >&2
  exit 1
fi

VERSION_FILES=(
  backend/__init__.py
  backend/onboard/pyproject.toml
  desktop/package.json
  desktop/package-lock.json
  desktop/desktop-compat.example.json
  frontend/package.json
  frontend/package-lock.json
  DroneLab_DesktopApp/package.json
  DroneLab_DesktopApp/desktop/package.json
  DroneLab_DesktopApp/desktop/src/renderer/launcher.html
  DroneLab_DesktopApp/server.ts
  DroneLab_DesktopApp/src/components/BuildConfigView.tsx
  DroneLab_DesktopApp/src/lib/desktopConfig.ts
)

echo "[release] Setting runtime and package versions to ${NEW_VERSION}..."
node - "${NEW_VERSION}" "${VERSION_FILES[@]}" <<'NODE'
const fs = require('node:fs');
const [version, ...files] = process.argv.slice(2);
const oldVersion = require('./desktop/package.json').version;
const updates = files.map(file => {
  const source = fs.readFileSync(file, 'utf8');
  let updated;
  if (file.endsWith('package-lock.json')) {
    const lock = JSON.parse(source);
    lock.version = version;
    lock.packages[''].version = version;
    updated = JSON.stringify(lock, null, 2) + '\n';
  } else if (file.endsWith('package.json')) {
    const manifest = JSON.parse(source);
    manifest.version = version;
    updated = JSON.stringify(manifest, null, 2) + '\n';
  } else {
    if (!source.includes(oldVersion)) throw new Error(`Version mismatch in ${file}`);
    updated = source.replaceAll(oldVersion, version);
  }
  return [file, updated];
});
for (const [file, updated] of updates) fs.writeFileSync(file, updated);
NODE

git add -- "${VERSION_FILES[@]}"

git commit -m "chore(desktop): release ${TAG}"
git tag -a "${TAG}" -m "DroneLab Desktop ${TAG}"

echo ""
echo "[release] Created local commit and tag: ${TAG}"
echo "[release] Review with: git show --stat HEAD"
echo "[release] When ready to trigger GitHub Actions macOS build & Release, run:"
echo ""
echo "  git push --follow-tags"
echo ""
