#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PORT="${PORT:-8000}"

if [ ! -d "$ROOT/web/frontend/dist" ]; then
  echo "Building React + TypeScript frontend..."
  (cd "$ROOT/web/frontend" && npm run build)
fi

echo "Starting VECC 3-Tier Simulator at http://127.0.0.1:${PORT}"
cd "$ROOT"
exec "$PYTHON_BIN" -m uvicorn web.backend.server:app --host 127.0.0.1 --port "$PORT"
