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

The pair compatibility model is **out of the runtime path**: on worn/street
photos its scores track crop background texture, not garment compatibility
(see `docs/superpowers/specs/2026-12-16-feature-based-rating-design.md`).
It stays on disk for a future domain retrain on worn photos; the training
path below is kept for that retrain.

## Setup

Prerequisites: macOS with [Homebrew](https://brew.sh), `brew install node`,
and Python 3.11/3.12 (`brew install python@3.12`).

```bash
# 1. Python environment
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Electron app dependencies
cd electron && npm install && cd ..

# 3. One-time warm-up (needs internet ONCE): downloads the mediapipe pose
#    asset (~6 MB) into models/. Afterwards, rating is fully offline —
#    no runtime internet, ever.
.venv/bin/python -c "from fitcheck_ml.pose import _ensure_asset, pose_asset_path; \
_ensure_asset(pose_asset_path())"

# 4. Optional: a pair-model checkpoint at models/compat.keras — training
#    only, see "The pair model" below. Rating does not need it.
```

## The pair model (training-only)

Rating does not use the pair model (see "How it works"). Everything below is
for a future domain retrain on worn photos — you can skip all of it and the
app still rates photos.

**Option A — quick start (stub checkpoint).** Exports an untrained model,
useful only to smoke-test the training path:

```bash
mkdir -p models
.venv/bin/python -c "from fitcheck_ml.model import build_model; \
from fitcheck_ml.export import export_model; \
export_model(build_model(embedding_dim=128), 'models/compat')"
```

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
   **`models/compat.keras`** in this repo (the checkpoint's home for the
   future retrain; rating does not load it).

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

## Tests

```bash
.venv/bin/python -m pytest tests/ -v
```

## Privacy

- Rating a photo talks only to `127.0.0.1` on your machine.
- Training uses only the public Polyvore dataset; personal photos are never
  uploaded anywhere.
