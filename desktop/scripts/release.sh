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

echo "[release] Bumping desktop/package.json version (${BUMP})..."
npm version "${BUMP}" --no-git-tag-version >/dev/null
NEW_VERSION="$(node -p "require('./package.json').version")"
TAG="desktop-v${NEW_VERSION}"

cd "${REPO_ROOT}"

if git rev-parse "${TAG}" >/dev/null 2>&1; then
  echo "Error: git tag ${TAG} already exists." >&2
  exit 1
fi

git add desktop/package.json
if [ -f desktop/package-lock.json ]; then
  git add desktop/package-lock.json
fi

git commit -m "chore(desktop): release ${TAG}"
git tag -a "${TAG}" -m "DroneLab Desktop ${TAG}"

echo ""
echo "[release] Created local commit and tag: ${TAG}"
echo "[release] Review with: git show --stat HEAD"
echo "[release] When ready to trigger GitHub Actions macOS build & Release, run:"
echo ""
echo "  git push --follow-tags"
echo ""
