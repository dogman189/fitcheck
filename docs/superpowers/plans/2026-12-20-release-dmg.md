# Fitcheck — Shippable DMG Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce `release/Fitcheck-0.1.0.dmg` — a drag-to-install, ad-hoc-signed macOS app that rates outfit photos, adds garments, and combines them, fully offline, with no repo, venv, or node on the target machine.

**Architecture:** PyInstaller (onedir) freezes the FastAPI backend into one bundle; electron-builder packages the existing Electron shell + frozen backend + two model assets into a `.app`, then a `.dmg`. The only production-code change is making the TensorFlow-dependent import chain lazy so the backend boots without TensorFlow (excluded from the release). The dev flow (`run.sh`, `.venv`) stays untouched.

**Tech Stack:** PyInstaller, electron-builder, Python 3.12 build venv, Electron 45 (existing), uvicorn (existing).

**Spec:** `docs/superpowers/specs/2026-12-20-release-dmg-design.md`

## Global Constraints

- Build for arm64 (this machine is Apple Silicon); the dmg is arch-specific.
- The shipped app never touches the network at runtime; assets are bundled and resolved via env vars only.
- No TensorFlow in the shipped backend; no MobileNetV2 weights; no `datasets`/pytest/training deps in the bundle.
- Env var names (exact, verified in code): `FITCHECK_POSE_PATH` (`fitcheck_ml/pose.py:44`), `REMBG_HOME` (rembg 2.0.94 `sessions/base.py`; the model resolves at `$REMBG_HOME/models/u2net/u2net.onnx`, md5 `60024c5c889badc19c04ad937298a77b`).
- Ready-line contract unchanged: uvicorn logs `Uvicorn running on http://127.0.0.1:<port>` — the regex in `electron/backend_stream.js` (`READY_RE`) is the contract.
- Version 0.1.0; ad-hoc signed, no Developer ID / notarization (design decision).
- Dev flow and the full pytest suite stay green throughout.
- Wardrobe data stays at `~/Library/Application Support/fitcheck`.
- Gitignored build outputs: `packaging/build/`, `packaging/dist/`, `release/`. Committed: everything under `packaging/` except those, `electron/build/icon.png`, and config changes.

## Review Focus

The five failure classes most likely to bite a user of the shipped app; each is pinned by a test in the owning task:

1. Frozen backend misses a hidden import (mediapipe/onnxruntime/rembg) → backend never becomes ready → app shows an error instead of rating. Pinned in Task 2: `packaging/smoke_frozen.js` — the app's own ready regex fires and `/rate` returns a rating.
2. Packaged app downloads weights at runtime (assets unresolved) → breaks the privacy promise. Pinned in Task 3: bundled `u2net.onnx` md5 matches, the resolve path exists, and `/garments` against the frozen binary logs no download.
3. No-TensorFlow degradation crashes instead of showing the soft-degrade note. Pinned in Task 1 (import test) and Task 5 (garment add on the packaged app shows the "embedding unavailable" note).
4. Frozen uvicorn emits the ready line in a different shape (ANSI/host string) → app hangs 120 s then errors. Pinned in Task 2: the smoke runs `electron/backend_stream.js`'s `watchBackendReady` against the frozen binary itself.
5. Packaged-app wardrobe data drifts (cwd-relative write into the app bundle, or an empty wardrobe). Pinned in Task 5: a garment added through the packaged app persists under `~/Library/Application Support/fitcheck`.

---

### Task 1: Backend boots without TensorFlow

**Files:**
- Modify: `fitcheck_ml/perception.py`
- Test: `tests/test_backend.py`

**Interfaces:**
- Consumes: nothing new.
- Produces: `import backend.main` succeeds in an environment where `tensorflow` cannot be imported; `perception.embed_outfit(image) -> list[np.ndarray]` keeps its current behavior where TensorFlow is present (dev venv).

- [ ] **Step 1: Write the failing test** — append to `tests/test_backend.py`:

```python
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_backend_boots_without_tensorflow():
    # The shipped release bundles no TensorFlow. The rating chain
    # backend.main -> fitcheck_ml.bands -> perception must not pull it in:
    # sys.modules['tensorflow'] = None makes `import tensorflow` raise
    # ImportError, exactly as an absent package would.
    code = (
        "import sys; sys.modules['tensorflow'] = None;"
        "import backend.main;"
        "print('ok')"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert "ok" in r.stdout
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_backend.py::test_backend_boots_without_tensorflow -v`
Expected: FAIL — `ImportError: No module named 'tensorflow'` (via `perception` → `embedding`).

- [ ] **Step 3: Make `embedding` lazy in `fitcheck_ml/perception.py`**

Remove the module-level `from . import embedding` (line 14) and import inside its only consumer:

```python
def embed_outfit(image: np.ndarray) -> list[np.ndarray]:
    """Embed each garment band of an RGB photo (one 128-d vector per band)."""
    # Lazy: the shipped release bundles no TensorFlow (see
    # docs/superpowers/specs/2026-12-20-release-dmg-design.md).
    from . import embedding
    return [embedding.embed(region) for region in segment_garments(image)]
```

- [ ] **Step 4: Run the new test and the full suite**

Run: `.venv/bin/python -m pytest tests/ -v`
Expected: all PASS (dev venv still has TensorFlow; `embed_outfit` behavior unchanged).

- [ ] **Step 5: Commit**

```bash
git add fitcheck_ml/perception.py tests/test_backend.py
git commit -m "fix: backend boots without tensorflow (lazy embedding import)"
```

---

### Task 2: Frozen backend binary (PyInstaller)

**Files:**
- Create: `packaging/backend_entry.py`
- Create: `packaging/requirements-build.txt`
- Create: `packaging/fitcheck-backend.spec`
- Create: `packaging/build_backend.sh`
- Create: `packaging/smoke_frozen.js`
- Create: `packaging/fixtures/rate_sample.png` (committed 64×64 fixture; `images/` is gitignored, so the smoke must not depend on it)
- Modify: `.gitignore`

**Interfaces:**
- Consumes: repo packages `backend/` and `fitcheck_ml/` (imported by name).
- Produces: `packaging/dist/fitcheck-backend/fitcheck-backend` — an onedir executable that serves the same API (uvicorn on `127.0.0.1`, port 0) and logs the same ready line; runs with **no TensorFlow installed**. Env knobs `FITCHECK_POSE_PATH` / `REMBG_HOME` are honored through existing code — no new resolution code.

- [ ] **Step 1: Create `packaging/requirements-build.txt`** (exact; headless opencv, no tensorflow, no datasets/pytest):

```
fastapi
uvicorn
python-multipart
numpy
opencv-python-headless
pillow
mediapipe
rembg[cpu]
pyinstaller
```

- [ ] **Step 2: Create `packaging/backend_entry.py`** (exact):

```python
"""Frozen backend entry: the same uvicorn server electron/main.js expects.

uvicorn.run logs its ready line to stderr ("Uvicorn running on
http://127.0.0.1:<port>"), the contract electron/backend_stream.js watches —
the packaged app needs no separate readiness machinery.
"""

import uvicorn


def main() -> None:
    uvicorn.run("backend.main:app", host="127.0.0.1", port=0)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Create the fixture and the build script**

`packaging/fixtures/rate_sample.png`: generate once with
`.venv/bin/python -c "from PIL import Image; Image.new('RGB', (64, 64), (120, 60, 30)).save('packaging/fixtures/rate_sample.png')"` — same bytes the rating tests use; commit it.

`packaging/build_backend.sh` (bash, `set -euo pipefail`, runs from anywhere — `cd` to repo root first):
1. If `packaging/build/venv` is missing: `python3.12 -m venv packaging/build/venv` then install `packaging/requirements-build.txt` into it. (Idempotent: existing venv is reused.)
2. Run PyInstaller from `packaging/` against `fitcheck-backend.spec` with distpath `../dist` (i.e. `packaging/dist/`). The binary must be a **console** build — stderr carries the ready line.
3. Assert the build venv has no tensorflow (`venv/bin/python -c "import tensorflow"` must fail).

`packaging/fitcheck-backend.spec` skeleton (tune `hiddenimports`/`collect_submodules` until the smoke passes — expect 2–3 iterations for mediapipe/onnxruntime/rembg; the smoke is the gate):

```python
# -*- mode: python ; coding: utf-8 -*-
# Run from packaging/:  venv/bin/pyinstaller fitcheck-backend.spec
a = Analysis(
    ["backend_entry.py"],
    pathex=[".."],  # repo root: backend/ and fitcheck_ml/ import by name
    hiddenimports=[
        "backend.main", "backend.wardrobe", "backend.images", "backend.suggestions",
        "fitcheck_ml.bands", "fitcheck_ml.cohesion", "fitcheck_ml.features",
        "fitcheck_ml.pose", "fitcheck_ml.rating", "fitcheck_ml.garment",
        "fitcheck_ml.combine", "fitcheck_ml.mask",
    ],
    ...
)
# onedir, name=fitcheck-backend; no console=False (ready line lives on stderr).
```

Do **not** add `fitcheck_ml.embedding` to hiddenimports: PyInstaller picks it up from the lazy-import scan, and at runtime its top-level `import tensorflow` fails into the existing `except` in `garment.embed_garment` — the designed soft degrade. TensorFlow must not be in the bundle.

- [ ] **Step 4: Build and smoke — the gate**

Create `packaging/smoke_frozen.js` (mirrors `electron/smoke_ready.js`; exit 0 = pass): spawn `packaging/dist/fitcheck-backend/fitcheck-backend` with `watchBackendReady` from `../electron/backend_stream.js`; on ready, `spawnSync` `curl -s -f -F "image=@packaging/fixtures/rate_sample.png" http://127.0.0.1:<port>/rate`, parse JSON, assert `rating` is a number 0–10; 120 s timeout → fail (mirrors `READY_TIMEOUT_MS`). Inherit `FITCHECK_POSE_PATH`/`REMBG_HOME` from the caller (Task 3 uses this to prove offline resolution).

Run: `bash packaging/build_backend.sh && FITCHECK_POSE_PATH="$PWD/models/pose_landmarker_lite.task" node packaging/smoke_frozen.js`
Expected: build succeeds; smoke prints `ok: frozen backend ready on <port>, rated <n>/10`. A ready-line miss or a hidden-import crash fails here — iterate on the spec until green. Success also proves the binary is TensorFlow-free (the build venv has none).

The smoke must never download: `FITCHECK_POSE_PATH` points at the repo's cached pose asset (if `models/` is missing, run the README warm-up first). Task 3 re-runs the same smoke against the staged asset instead.

- [ ] **Step 5: Update `.gitignore`**

Add:

```
packaging/build/
packaging/dist/
```

- [ ] **Step 6: Commit**

```bash
git add packaging/ .gitignore
git commit -m "feat: frozen backend bundle (pyinstaller onedir, no tensorflow)"
```

---

### Task 3: Asset staging + offline-resolution proof

**Files:**
- Modify: `packaging/build_backend.sh` (asset staging after PyInstaller)

**Interfaces:**
- Consumes: `models/pose_landmarker_lite.task` (repo); rembg 2.0.94 resolution (`$REMBG_HOME/models/u2net/u2net.onnx`); `packaging/smoke_frozen.js` (Task 2).
- Produces: `packaging/dist/assets/pose_landmarker_lite.task` and `packaging/dist/assets/rembg/models/u2net/u2net.onnx`; a build where the frozen binary serves `/rate` (pose asset resolved) and `/garments` (rembg cutout) with **no network**.

- [ ] **Step 1: Extend `packaging/build_backend.sh` with an asset-staging section** (exact commands, after PyInstaller):

```bash
# Pose asset — already in the repo (models/ is gitignored but present locally).
mkdir -p packaging/dist/assets
cp models/pose_landmarker_lite.task packaging/dist/assets/pose_landmarker_lite.task

# rembg U²-Net — fetch ONCE into a staging home, then copy the resolved file.
# The build machine has internet; the shipped app never does. Idempotent:
# rembg's resolve_existing() reuses a staged copy on re-runs.
REMBG_HOME="$PWD/packaging/build/rembg-home" \
  packaging/build/venv/bin/python -c "from rembg import new_session; new_session('u2net')"
mkdir -p packaging/dist/assets/rembg/models
rm -rf packaging/dist/assets/rembg/models/u2net   # cp -R is not idempotent otherwise
cp -R packaging/build/rembg-home/models/u2net packaging/dist/assets/rembg/models/
```

If `models/pose_landmarker_lite.task` is missing, the script must fail with the README warm-up hint (no silent runtime download — that would break the offline promise).

- [ ] **Step 2: Prove offline resolution** (exact checks):

```bash
bash packaging/build_backend.sh

# 1. Pose asset: the smoke with FITCHECK_POSE_PATH set must pass.
FITCHECK_POSE_PATH="$PWD/packaging/dist/assets/pose_landmarker_lite.task" \
REMBG_HOME="$PWD/packaging/dist/assets/rembg" \
  node packaging/smoke_frozen.js

# 2. u2net.onnx md5 matches the digest rembg verifies:
md5 packaging/dist/assets/rembg/models/u2net/u2net.onnx
#    -> MD5 (...) = 60024c5c889badc19c04ad937298a77b

# 3. /garments on the frozen binary: rembg cutout works, no download in the log,
#    and the no-TensorFlow degrade shows its note. Launch the binary with the
#    two env vars above, log stderr to a file, then:
#    curl -s -F "image=@packaging/fixtures/rate_sample.png" -F "label=test" \
#         http://127.0.0.1:<port>/garments
#    -> 200; response note mentions "embedding unavailable"; log has no
#       download/urllib lines; DELETE the test garment afterwards.
```

Also run the smoke once against a real photo (`images/extra-01-street-arcades.jpg`, local-only) with `FITCHECK_POSE_PATH` set, to exercise the pose path itself — 200 + rating, no download lines in the log.

- [ ] **Step 3: Commit**

```bash
git add packaging/build_backend.sh
git commit -m "feat: stage pose + rembg assets into the release bundle"
```

---

### Task 4: electron-builder → DMG

**Files:**
- Modify: `electron/main.js`, `electron/package.json`, `.gitignore`
- Create: `electron/electron-builder.yml`, `electron/build/icon.png` (generated, committed), `packaging/release.sh`

**Interfaces:**
- Consumes: `packaging/dist/fitcheck-backend/` (Task 2), `packaging/dist/assets/` (Task 3), `electron/backend_stream.js` (`READY_RE`).
- Produces: `release/Fitcheck-0.1.0.dmg`; `bash packaging/release.sh` (and `npm run dist` from `electron/`) rebuilds everything end-to-end; the packaged app spawns `<resources>/fitcheck-backend/fitcheck-backend` with `FITCHECK_POSE_PATH` and `REMBG_HOME` set to the bundled assets.

- [ ] **Step 1: Add electron-builder**

`cd electron && npm install -D electron-builder` (latest major; the config below targets electron-builder 25/26 — adapt key names if the installed major differs; Step 6's build is the gate). Commit `package.json` + `package-lock.json` with this task.

- [ ] **Step 2: Generate the icon**

`electron/build/icon.png` — 512×512 PNG generated with PIL (no AI image generation; a simple, swappable mark). Suggested look: dark rounded square with one warm accent element. Keep it modest; the design doc leaves the look to the builder.

- [ ] **Step 3: Create `electron/electron-builder.yml`** (pinned fields; builder tunes the rest):

```yaml
appId: com.dogman189.fitcheck
productName: Fitcheck
directories:
  output: ../release
files:
  - package.json
  - main.js
  - preload.js
  - backend_stream.js
  - renderer/**/*
extraResources:
  - from: ../packaging/dist/fitcheck-backend
    to: fitcheck-backend
  - from: ../packaging/dist/assets
    to: assets
mac:
  target: dmg
  icon: build/icon.png
```

Signing: no Developer ID (design). arm64 requires at least an ad-hoc signature; electron-builder ad-hoc-signs when no identity is found. If it refuses to build, resolve the exact mechanism at build time (`CSC_IDENTITY_AUTO_DISCOVERY=false` + explicit ad-hoc, or the config equivalent) — Step 6's launch smoke is the gate that the result runs.

- [ ] **Step 4: Modify `electron/main.js` — packaged branch** (exact shape; dev behavior stays byte-identical):

```js
const IS_PACKAGED = app.isPackaged;

function backendCommand() {
  if (IS_PACKAGED) {
    const resources = process.resourcesPath;
    return {
      cmd: path.join(resources, "fitcheck-backend", "fitcheck-backend"),
      args: [],
      env: {
        ...process.env,
        FITCHECK_POSE_PATH: path.join(resources, "assets", "pose_landmarker_lite.task"),
        REMBG_HOME: path.join(resources, "assets", "rembg"),
      },
    };
  }
  return {
    cmd: path.join(ROOT, ".venv", "bin", "python"),
    args: ["-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "0"],
    env: process.env,
  };
}
```

`startBackend` spawns `backendCommand().cmd` with `.args`/`.env` (cwd stays `ROOT`; irrelevant for the frozen binary — imports are frozen). Ready timeout, error relay, and kill-on-close stay as they are.

- [ ] **Step 5: Create `packaging/release.sh`** (the one repeatable command) and wire npm:

```bash
#!/usr/bin/env bash
# Build the shippable dmg end-to-end: frozen backend + staged assets, then dmg.
set -euo pipefail
cd "$(dirname "$0")/.."
bash packaging/build_backend.sh
cd electron
npx electron-builder --config electron-builder.yml
echo "dmg: $(cd .. && ls release/*.dmg)"
```

`electron/package.json` scripts: add `"dist": "bash ../packaging/release.sh"`.

- [ ] **Step 6: Build until `release/Fitcheck-0.1.0.dmg` exists**, then the install smoke (exact):

```bash
bash packaging/release.sh
hdiutil attach release/Fitcheck-0.1.0.dmg -nobrowse
cp -R "/Volumes/Fitcheck/Fitcheck.app" "/private/var/folders/7y/1ns_lb1j4mjg4h_qxpjvg8cm0000gn/T/opencode/Fitcheck.app"
hdiutil detach "/Volumes/Fitcheck"
open "/private/var/folders/7y/1ns_lb1j4mjg4h_qxpjvg8cm0000gn/T/opencode/Fitcheck.app"
# wait ~15 s, then:
pgrep -fl fitcheck-backend    # must show the BUNDLED binary, not .venv python
```

Find the spawned backend's port (`lsof -p <child pid>`), `curl` `/rate` with `images/extra-01-street-arcades.jpg` → 200 + rating. Kill the app. If the window or backend never comes up, the Review-Focus lines 1/4/5 are why — fix before committing.

- [ ] **Step 7: Update `.gitignore`** — add `release/`.

- [ ] **Step 8: Commit**

```bash
git add electron/main.js electron/package.json electron/package-lock.json \
        electron/electron-builder.yml electron/build/icon.png \
        packaging/release.sh .gitignore
git commit -m "feat: package Fitcheck.app and ship the dmg (electron-builder)"
```

---

### Task 5: Clean rebuild, drive the packaged app, document

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: Tasks 1–4 outputs.
- Produces: proof the build reproduces from scratch; a documented release path; the green suite.

- [ ] **Step 1: Full suite**

Run: `.venv/bin/python -m pytest tests/ -v`
Expected: all green (includes Task 1's no-TensorFlow test).

- [ ] **Step 2: Clean-state rebuild (repeatability proof)**

```bash
rm -rf packaging/build packaging/dist release
bash packaging/release.sh
node packaging/smoke_frozen.js   # against the fresh bundle
```

Expected: dmg reappears; smoke passes. (A venv rebuild takes minutes — that is the point: no hidden state.)

- [ ] **Step 3: Drive the packaged app like a user** (scripted part)

From the fresh dmg, copy + `open` the app (Task 4 Step 6 commands). Then against the app's spawned backend port:
- `POST /rate` with `images/extra-01-street-arcades.jpg` → 200 + rating (pose path, offline).
- `POST /garments` with the fixture → 200, note mentions "embedding unavailable" (Review Focus 3), no download in logs (Review Focus 2).
- `POST /combine` with two garment ids → 200, rules-only rating.
- Check the wardrobe DB + garment files landed under `~/Library/Application Support/fitcheck` — not inside the app bundle (Review Focus 5). Clean up the test garment.

Manual drive for the human partner (final message): open the app, drop a photo, add a garment, combine — first launch should feel faster than the dev path (no TensorFlow cold start).

- [ ] **Step 4: README — add a "Release" section** (after "Run"): one repeatable command (`bash packaging/release.sh` or `npm run dist` in `electron/`), output `release/Fitcheck-0.1.0.dmg`, drag-to-install, the Gatekeeper note (fine on the build Mac; other Macs right-click-to-open — Developer ID + notarization is a future option), and the TensorFlow note: the release has no pair-model embeddings — Combine is rules-only; the dev checkout keeps the full model path. Reaffirm the privacy line: no runtime network, photos stay local.

- [ ] **Step 5: Commit**

```bash
git add README.md
git commit -m "docs: release build instructions (dmg)"
```
