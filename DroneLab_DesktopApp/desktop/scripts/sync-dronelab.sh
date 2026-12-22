#!/usr/bin/env bash
set -euo pipefail

# Syncs a local github.com/lucialuka/DroneLab checkout to the latest commit
# and refreshes frontend packages when package-lock.json changes.
REPO_DIR="${1:-$HOME/DroneLab}"
BRANCH="${2:-main}"

if [[ ! -d "$REPO_DIR/.git" ]]; then
  echo "Cloning github.com/lucialuka/DroneLab into $REPO_DIR..."
  git clone --branch "$BRANCH" https://github.com/lucialuka/DroneLab.git "$REPO_DIR"
else
  echo "Updating $REPO_DIR ($BRANCH)..."
  git -C "$REPO_DIR" fetch origin "$BRANCH"
  git -C "$REPO_DIR" pull --ff-only origin "$BRANCH"
fi

if [[ -f "$REPO_DIR/frontend/package.json" ]]; then
  echo "Refreshing frontend dependencies..."
  (cd "$REPO_DIR/frontend" && npm install)
fi

echo "DroneLab checkout is synced at $(git -C "$REPO_DIR" rev-parse --short HEAD)."
