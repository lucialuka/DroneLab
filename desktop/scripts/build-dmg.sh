#!/usr/bin/env bash
set -euo pipefail

# Build macOS Apple Silicon (arm64) and Mac Intel (x64) .dmg installers for DroneLab Desktop.
# Usage:
#   ./scripts/build-dmg.sh           # builds both arm64 + x64 .dmg and .zip
#   ./scripts/build-dmg.sh arm64     # builds Apple Silicon only
#   ./scripts/build-dmg.sh x64       # builds Mac Intel only
#   ./scripts/build-dmg.sh universal # builds the dual-architecture DMG
# Building x64 on Apple Silicon needs Rosetta.

TARGET="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Warning: macOS .dmg packaging must run on macOS (or via the included GitHub Actions workflow)."
  exit 1
fi

if [[ ! -d "node_modules" ]]; then
  npm ci
fi

case "$TARGET" in
  arm64)
    npm run dist:mac:arm64
    ;;
  x64)
    npm run dist:mac:x64
    ;;
  universal)
    npm run dist:mac:universal
    ;;
  all)
    npm run dist:mac:all
    ;;
  *)
    echo "Unknown target '$TARGET'. Use: all | arm64 | x64 | universal"
    exit 1
    ;;
esac

if compgen -G 'release/*.dmg' >/dev/null; then
  (cd release && shopt -s nullglob && shasum -a 256 *.dmg *.zip > SHA256SUMS.txt)
  echo "Wrote release/SHA256SUMS.txt"
fi

echo ""
echo "Build artifacts ready in $ROOT_DIR/release/:"
ls -lh "$ROOT_DIR/release/"*.dmg "$ROOT_DIR/release/"*.zip 2>/dev/null || true
