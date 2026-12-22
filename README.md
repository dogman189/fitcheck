# Fitcheck

A personal macOS desktop app that rates a photo of an outfit you're wearing:
drop in the photo, get a **0–10 coordination rating** ("do these pieces go
together?") plus 2–3 improvement tips.

- **Coordination, not style/quality** — the rating answers whether the pieces
  work together, nothing more.
- **Runs entirely on your machine.** Rating is deterministic color analysis
  on pose-located garment bands — no runtime internet, ever. **Your photos
  never leave your computer** — they are only ever sent to the local backend.
- Tips come from a deterministic template bank — no LLM, no internet at
  runtime.
- **A local journal** — every rated photo is stored on your machine and
  browsable/prunable in the History view.

## How it works

```
electron/ (native UI)  ──spawns──▶  backend/ (FastAPI, local uvicorn)
                                      │
                                      ▼
                      fitcheck_ml/  locate garment bands (mediapipe pose
                                    landmarks — shoulders → hips → ankles;
                                    offline or no person: border-bar strip +
                                    color-jump segmentation fallback)
                                    → color features on the bands (palette,
                                      color count, contrast)
                                    → deterministic cohesion score → 0–10 rating
                                    → features → issue detection → tips
```

The pair compatibility model is **out of the worn-photo rating path**: on
worn/street photos its scores track crop background texture, not garment
compatibility (see `docs/superpowers/specs/2026-12-16-feature-based-rating-design.md`).
The Combine view is the exception: it uses the pair model when a trained
`models/compat.keras` exists (see "Wardrobe & combine"). The training path
below is kept for that retrain.

## Wardrobe & combine

Photograph each garment once into a local wardrobe, then combine pieces for
a 0–10 rating + tips:

- **Wardrobe** — add garment photos (JPEG/PNG, one garment per photo).
  Each add runs the capture pipeline: rembg cutout (GrabCut/whole-photo
  fallbacks when rembg or its weights are missing), color features, and a
  128-d pair-model embedding. Capture degrades softly — a visible note
  tells you when the whole photo is used or the embedding is off. Items
  persist in `~/Library/Application Support/fitcheck` (override:
  `FITCHECK_WARDROBE_DIR`) and survive restarts.
- **Combine** — pick 2+ garments → rating + 2–3 tips. Deterministic color
  rules always rate; when a trained checkpoint exists at
  `models/compat.keras` (override: `FITCHECK_MODEL_PATH`) and every
  selected garment has an embedding, the mean pairwise model score becomes
  the headline rating, with the weakest pair named first. No checkpoint →
  rules-only, day one.
- **Outfit** — the same wardrobe grouped by garment category (top/bottom/
  shoes/outerwear/accessory, or Unspecified): pick 2+ pieces → rating +
  tips through the same combine path.

Endpoints at a glance (all local, `127.0.0.1` only):

| Endpoint | Does |
| --- | --- |
| `POST /rate` | worn-photo rating (unchanged) |
| `GET /history` | list rated outfits, newest first |
| `GET /history/{id}/image` | stored photo bytes for a rated outfit |
| `DELETE /history/{id}` | delete a journal entry (row + photo) |
| `POST /garments` | add a garment (JPEG/PNG upload, optional label and category) |
| `GET /garments` | list garments |
| `GET /garments/{id}/image?kind=original\|cutout` | stored photo/cutout bytes |
| `DELETE /garments/{id}` | delete a garment (row + both files) |
| `POST /garments/{id}/reembed` | recompute a garment's embedding |
| `POST /combine` | rate a selection — body `{"ids": [id, ...]}` (2+) |

Garment photos and cutouts stay on your machine; the only network touches
are the two one-time setup downloads for this feature — the rembg U²-Net
model and the MobileNetV2 ImageNet weights (Setup step 3).

## Setup

Prerequisites: macOS with [Homebrew](https://brew.sh), `brew install node`,
and Python 3.11/3.12 (`brew install python@3.12`).

```bash
# 1. Python environment
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Electron app dependencies
cd electron && npm install && cd ..

# 3. One-time warm-up (needs internet ONCE): downloads all three model
#    assets — the mediapipe pose asset (~6 MB, into models/), the rembg
#    U²-Net model (~170 MB), and the MobileNetV2 ImageNet weights (~9 MB,
#    into ~/.keras/models/). Afterwards, rating is fully offline —
#    no runtime internet, ever.
.venv/bin/python -c "from fitcheck_ml.pose import _ensure_asset, pose_asset_path; \
_ensure_asset(pose_asset_path())"
.venv/bin/python -c "from rembg import new_session; new_session('u2net')"
.venv/bin/python -c "import numpy as np; from fitcheck_ml.embedding import embed; embed(np.zeros((224, 224, 3), np.uint8))"

# 4. Stub move-aside — only for machines that ran the stub smoke test under
#    "The pair model" below. models/ is gitignored (machine-local), and an
#    untrained stub still "loads" and scores garbage, so Combine's headline
#    rating would be model noise instead of the rules. Move it aside so day
#    one is rules-only; reversible — move it back to restore. A trained
#    checkpoint exported to models/compat.keras lights up the Combine model
#    path automatically (step 5).
[ -f models/compat.keras ] && mv models/compat.keras models/compat.stub.keras

# 5. Optional: a trained pair-model checkpoint — export it to
#    models/compat.keras and the Combine view's model path lights up
#    automatically; worn-photo rating never needs it. See "The pair model"
#    below.
```

## The pair model (training)

Worn-photo rating does not use the pair model (see "How it works") — you
can skip all of it and the app still rates photos. The Combine view does
use it when a trained checkpoint exists, so run the training path below if
you want model-scored combines.

**Option A — quick start (stub checkpoint).** Exports an untrained model,
useful only to smoke-test the training path:

```bash
mkdir -p models
.venv/bin/python -c "from fitcheck_ml.model import build_model; \
from fitcheck_ml.export import export_model; \
export_model(build_model(embedding_dim=128), 'models/compat')"
```

After the smoke test, move the stub aside (Setup step 4) so Combine stays
rules-only until a trained checkpoint replaces it.

**Option B — real training (Google Colab).** Open
`training/fitcheck_train.ipynb` in Colab and follow its cells:

1. Mount Google Drive (dataset, embeddings, and checkpoints persist there,
   so disconnects resume instead of restarting).
2. The Polyvore dataset on Hugging Face is **gated**: request access on
   huggingface.co (`mvasil/polyvore-outfits`, institutional/research email)
   and paste your HF token in the notebook's login cell.
3. Upload the local `fitcheck_ml/` folder zipped to
   `MyDrive/fitcheck/fitcheck_ml.zip` (the notebook says where).
4. Run the cells. When done, download
   `MyDrive/fitcheck/models/compat.keras` from Drive and place it at
   **`models/compat.keras`** in this repo — the Combine view picks it up
   automatically; worn-photo rating never loads it.

**Option C — train on your own Windows PC (no Colab).** Copy this repo to the
PC and run:

```powershell
powershell -ExecutionPolicy Bypass -File training\train_windows.ps1
```

It finds Python 3.10+, creates `.venv`, installs dependencies, and runs
`training/train_local.py`: batched embeddings (faster than the notebook's
one-at-a-time loop), resumes from `cache/` if interrupted, trains 8 epochs,
and exports `models/compat.keras` — copy that file back into this repo. The
dataset is the same gated Polyvore set, so you need the HF access approval +
token (the trainer prompts for it once and stores it on the machine for
later runs, or set `HF_TOKEN` to override). CPU-only is fine
(~1–2 h for 261k items); an NVIDIA GPU with CUDA is used automatically. The
trainer also runs on macOS/Linux: `python training/train_local.py`.

The local trainer guards against the "scores everything high" failure mode:
positives are capped (`POS_CAP`) to balance the training mix, mined hard
negatives (`fitcheck_ml/hardneg.py` — look-alike items from different
outfits) are joined in, and every run evaluates on held-out valid/test
outfits, saving `cache/eval_metrics.json` (AUC + mean positive/negative
scores — that's the leniency gauge). Baseline an existing model without
retraining: `python training/train_local.py --eval-only models/compat.keras`.

Dataset citation (license requires it): Vasileva et al., *Learning
Type-Aware Embeddings for Fashion Compatibility*, ECCV 2018 —
https://arxiv.org/abs/1803.09196

## Run

```bash
./run.sh
```

The app checks prerequisites, starts the backend, and opens the window. Drop
in a JPEG/PNG photo of an outfit → rating + suggestions appear. If the
backend can't start (missing deps, etc.), the UI shows a clear error instead
of hanging.

## Release

```bash
bash packaging/release.sh        # or: cd electron && npm run dist
```

Builds the release dmg (`release/Fitcheck-<version>.dmg`, named after the
app version in `electron/package.json`) end-to-end: PyInstaller freezes the
backend (no TensorFlow — no repo, venv, or node needed on the target
machine), electron-builder assembles the signed `.app`, and the dmg is
packaged for drag-to-install: open it, drag Fitcheck.app to Applications.

What the build needs: Python 3.12 + node, and the Setup warm-up's pose asset
(`models/pose_landmarker_lite.task`). Dependency installs (pip, npm) and the
one-time rembg U²-Net weight fetch are the build's only network touches;
the shipped app never goes online.

Two differences from the dev checkout:

- **No TensorFlow in the release** — garment captures show an
  "embedding unavailable" note and Combine is rules-only; the pair-model
  path stays a dev/training feature. Worn-photo rating is unaffected.
- **Development-signed, not notarized** — installs fine on the build Mac; on
  other Macs, right-click → Open the first time. Developer ID + notarization
  is a future option.

Your photos still never leave the machine: the packaged app talks only to
`127.0.0.1`, and every model asset is bundled inside the app. The app also
refuses to fetch anything at runtime — if a bundled asset is missing (corrupt
install), it fails with a clear error instead of reaching out.

## Tests

```bash
.venv/bin/python -m pytest tests/ -v
```

## Privacy

- Rating a photo, adding garment photos, and combining garments talk only
  to `127.0.0.1` on your machine — garment photos and cutouts never leave
  your computer.
- The only network touches are the one-time setup downloads (Setup step 3):
  the mediapipe pose asset (~6 MB), the rembg U²-Net model (~170 MB), and
  the MobileNetV2 ImageNet weights (~9 MB). No runtime internet, ever.
- Training uses only the public Polyvore dataset; personal photos are never
  uploaded anywhere.
