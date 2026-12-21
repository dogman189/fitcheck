#!/usr/bin/env bash
# Build the frozen Fitcheck backend: PyInstaller onedir, no TensorFlow.
# Idempotent — reuses packaging/build/venv when it exists.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

VENV="$ROOT/packaging/build/venv"
if [ ! -x "$VENV/bin/python" ]; then
  echo "first run: creating the build venv (a few minutes)…" >&2
  python3.12 -m venv "$VENV"
fi
# Refresh deps every run: a no-op when satisfied, and it keeps a stale venv
# from shipping drifted versions after requirements-build.txt changes.
"$VENV/bin/pip" install -q -r "$ROOT/packaging/requirements-build.txt"

# The release must not bundle TensorFlow — fail loudly if it crept in.
if "$VENV/bin/python" -c "import tensorflow" 2>/dev/null; then
  echo "error: tensorflow present in the build venv; the release must not bundle it." >&2
  exit 1
fi

( cd "$ROOT/packaging" && "$VENV/bin/pyinstaller" --noconfirm \
    --distpath dist --workpath build/pyi-work \
    fitcheck-backend.spec )

test -x "$ROOT/packaging/dist/fitcheck-backend/fitcheck-backend"
echo "ok: packaging/dist/fitcheck-backend/fitcheck-backend"

# ---- Asset staging: the shipped app resolves models via env vars only ----
# Pose asset — bundled from the repo cache (models/ is gitignored but present
# after the README warm-up). Missing => fail loudly: a silent runtime download
# would break the offline promise.
if [ ! -f "$ROOT/models/pose_landmarker_lite.task" ]; then
  echo "error: models/pose_landmarker_lite.task missing — run the README warm-up first." >&2
  exit 1
fi
mkdir -p "$ROOT/packaging/dist/assets"
cp "$ROOT/models/pose_landmarker_lite.task" \
   "$ROOT/packaging/dist/assets/pose_landmarker_lite.task"

# rembg U²-Net — fetch ONCE into a staging home, then stage the resolved file.
# The build machine has internet; the shipped app never does. Idempotent:
# rembg's resolve_existing() reuses a staged copy on re-runs.
if [ ! -f "$ROOT/packaging/build/rembg-home/models/u2net/u2net.onnx" ]; then
  echo "first run: fetching U²-Net weights (once)…" >&2
  REMBG_HOME="$ROOT/packaging/build/rembg-home" \
    "$VENV/bin/python" -c "from rembg import new_session; new_session('u2net')"
fi
# rembg verifies the digest at fetch time, but a planted or half-copied file
# in the staging home would ship unverified — prove the pin here.
got="$(md5 -q "$ROOT/packaging/build/rembg-home/models/u2net/u2net.onnx")"
if [ "$got" != "60024c5c889badc19c04ad937298a77b" ]; then
  echo "error: staged u2net.onnx digest $got != pinned 60024c5c889badc19c04ad937298a77b" >&2
  echo "       (delete packaging/build/rembg-home to re-fetch)" >&2
  exit 1
fi
mkdir -p "$ROOT/packaging/dist/assets/rembg/models"
rm -rf "$ROOT/packaging/dist/assets/rembg/models/u2net"
cp -R "$ROOT/packaging/build/rembg-home/models/u2net" \
      "$ROOT/packaging/dist/assets/rembg/models/"
echo "ok: packaging/dist/assets (pose + rembg u2net staged)"
