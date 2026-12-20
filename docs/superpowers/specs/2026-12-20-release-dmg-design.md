# Fitcheck — shippable DMG release

**Status:** design approved in conversation (2026-12-20). Short design per Size the Work: one cohesive build-pipeline change, covered together in conversation before writing.

## Intent and why

Fitcheck runs today only as a dev checkout: `run.sh` → Electron spawns `.venv/bin/python -m uvicorn backend.main:app` from the repo root. Shipping today means handing someone the repo, a Python venv, and node_modules. A shippable release is one artifact — a drag-to-install `.dmg` — that runs on a Mac with no repo, no venv, no node, and no internet at runtime. The privacy promise (photos never leave the machine; no runtime network, ever) must survive packaging.

## Goals

- `Fitcheck-0.1.0.dmg`, produced by one repeatable command.
- The packaged app rates worn photos, adds garments, and combines — fully offline.
- Dev workflow (`run.sh`, `pytest`) unchanged.
- Wardrobe data keeps living in `~/Library/Application Support/fitcheck`.

## Non-goals

- Public-distribution signing (Developer ID + notarization). Ad-hoc sign only; other users get the Gatekeeper right-click warning — accepted. Add notarization later if wanted.
- Auto-update channel.
- Shipping the pair model: the stub `models/compat.keras` is excluded; Combine is rules-only in the release.
- TensorFlow in the shipped app.

## Constraints

- macOS packaging via electron-builder + PyInstaller, built on the dev machine.
- Bundle budget: rembg U²-Net (~170 MB) + pose asset (~6 MB) dominate the asset cost. TensorFlow (~500 MB installed) and the MobileNetV2 ImageNet weights have no runtime consumer in the release and stay out.
- The backend must boot without TensorFlow: today `bands.py → perception.py → embedding.py → import tensorflow` is a module-level chain on the rating path (`backend/main.py` imports `bands`). The earlier lazy-keras fix only covered `model.py`/`combine.py`.
- rembg's U²-Net weights are not cached on this machine; the build fetches them once at build time (the build machine has internet; the shipped app never does).

## Approaches

1. **electron-builder + PyInstaller (onedir)** — chosen. Standard macOS packaging: electron-builder handles the `.app`, DMG, and signing hooks; PyInstaller onedir is the battle-tested way to embed a Python backend in an Electron app. Cost: hidden-import tuning for mediapipe/onnxruntime/rembg, contained in one build spec.
2. **electron-builder + staged standalone Python runtime** — a standalone Python with pre-populated site-packages inside the `.app`, spawned with env overrides. No PyInstaller fiddliness, but hand-rolled relocatability and bespoke machinery to maintain. Rejected: less standard, more maintenance than option 1.
3. **Manual packaging** — hand-assembled `.app` layout + `hdiutil`. Zero extra tooling and full control, but every piece (dmg styling, signing hooks, repeatable script) is bespoke. Rejected.

## Decisions

Made in conversation, or builder calls marked so the user can check while reading:

- **TensorFlow out of the bundle** (conversation). One production fix: lazy-import `embedding` inside `perception.embed_outfit()` (its only consumer), plus a test that `backend.main` imports with `tensorflow` blocked from import. Accepted user-visible consequence: garment capture shows "embedding unavailable" notes by default — the app's existing soft-degradation path (`garment.embed_garment` already returns None with a note).
- **Two bundled assets, not three** (conversation): the pose asset and rembg U²-Net weights land in `Fitcheck.app/Contents/Resources/`; the packaged app points at them via env so nothing downloads at runtime. MobileNetV2 weights are not bundled — no TensorFlow means no embeddings, and the pair-model path is out of the release anyway.
- **`opencv-python-headless`** in the build venv (builder call): the app never uses cv2's GUI; saves ~100 MB.
- **PyInstaller entry** runs `uvicorn.run("backend.main:app", host="127.0.0.1", port=0)`; uvicorn's ready line keeps `backend_stream.js` and the readiness handshake unchanged (builder call: exact spec/entry details).
- **`main.js`**: when `app.isPackaged`, spawn the bundled backend binary and set the pose-asset / rembg-weights env; dev path (`.venv` python, `run.sh`) untouched.
- **Version 0.1.0; ad-hoc signed; no notarization** (conversation).
- **Icon**: builder proposes a simple mark; swappable later.
- **Exclusions**: stub checkpoint, tests, training-only deps (`datasets`), build outputs gitignored.
- **One repeatable command** (`npm run dist` or `packaging/build.sh`) produces the dmg (builder call: exact wiring).

## Verification

- Existing pytest suite green, plus the new no-TensorFlow import test.
- Install the dmg on this Mac and drive it like a user: launch, rate a photo, add a garment, combine — with no network attempts (watch for any), and the expected degradation notes where TensorFlow used to be required.

## What's left to the builder

- PyInstaller spec: hidden imports (mediapipe/onnxruntime/rembg/uvicorn), data files, onedir layout, frozen-binary import of `backend` + `fitcheck_ml`.
- rembg cache mechanics: stage the U²-Net weights deterministically at build time and make the packaged app resolve them offline (env/pinned path).
- electron-builder config: `files`, `extraResources`, dmg target, ad-hoc signing, icon.
- Icon mark proposal.
