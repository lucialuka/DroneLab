#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_PY="$ROOT_DIR/backend/.venv/bin/python"

if [ ! -x "$BACKEND_PY" ]; then
  echo "Error: backend virtualenv not found at $BACKEND_PY"
  exit 1
fi

cleanup() {
  echo ""
  echo "Shutting down DroneLab..."
  kill "${BACKEND_PID:-}" "${FRONTEND_PID:-}" 2>/dev/null || true
  wait "${BACKEND_PID:-}" "${FRONTEND_PID:-}" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

echo "Starting DroneLab backend on http://127.0.0.1:8420 ..."
cd "$ROOT_DIR"
"$BACKEND_PY" -m uvicorn backend.main:app --host 127.0.0.1 --port 8420 &
BACKEND_PID=$!

echo "Starting DroneLab frontend on http://127.0.0.1:5173 ..."
cd "$ROOT_DIR/frontend"
npm run dev -- --host 127.0.0.1 --port 5173 &
FRONTEND_PID=$!

echo "DroneLab is running:"
echo "  UI:  http://127.0.0.1:5173"
echo "  API: http://127.0.0.1:8420/api/health"
echo "Press Ctrl+C to stop both services."
wait
