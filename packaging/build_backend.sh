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
  "$VENV/bin/pip" install -q -r "$ROOT/packaging/requirements-build.txt"
fi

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
