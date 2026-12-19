#!/usr/bin/env bash
# Fitcheck launcher.
#
# The desktop app owns the backend: electron/main.js spawns the venv's uvicorn
# on a free localhost port and tells the UI when it is ready (or why it is
# not). This script only checks prerequisites and starts the app — starting a
# second backend here would collide with the one the app spawns.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  echo "error: .venv not found. Create it first:" >&2
  echo "  python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  echo "(see README.md)" >&2
  exit 1
fi

if [ ! -d electron/node_modules ]; then
  echo "installing Electron (first run)…" >&2
  (cd electron && npm install)
fi

# Fail fast only on deps rating cannot do without. mediapipe and rembg are
# optional at runtime (person_bands falls back to color segmentation;
# garment cutouts fall back to GrabCut/whole-photo), and tensorflow only
# backs garment embeddings — none may block the launch.
if ! .venv/bin/python -c "import fastapi, uvicorn, cv2, numpy" 2>/dev/null; then
  echo "error: backend dependencies incomplete. Run:" >&2
  echo "  .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi
if ! .venv/bin/python -c "import mediapipe" 2>/dev/null; then
  echo "note: mediapipe not installed — pose-located garment bands are off;" >&2
  echo "      rating falls back to border-strip + color segmentation." >&2
  echo "      (pip install mediapipe to enable the pose path.)" >&2
fi
if ! .venv/bin/python -c "import rembg" 2>/dev/null; then
  echo "note: rembg not installed — garment cutouts fall back to" >&2
  echo "      GrabCut/whole-photo segmentation." >&2
  echo "      (pip install -r requirements.txt to enable.)" >&2
fi

cd electron
exec npm start
