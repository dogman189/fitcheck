# Fitcheck — Local Outfit Rater (Design)

**Date:** 2026-12-15
**Status:** Updated with user answers + builder-review decisions + Colab training — pending approval
**Size:** Project (full design doc)

## Intent & why

Fitcheck is a personal desktop app: you upload a photo of your outfit and it returns a
**rating (0–10)** plus **concrete suggestions** for improvement.

Confirmed via builder review:

- **The rating means "do these pieces go together"** — coordination/compatibility, *not*
  "is this stylish/quality." A coherent outfit scores high. This is the honest, locally
  trainable target (Polyvore item pairs). Trade-off accepted: a plain-but-coherent outfit
  can score high even if it's dull.
- **This is a learning/experiment project.** Working plumbing + a "good enough" rough
  model; the custom-training exercise is the point. Less effort on rating accuracy, more
  on the build itself.
- **Input is worn-outfit photos** (mirror / full-body selfie of a person wearing clothes),
  not flat-lay item shots.
- **Training runs on Google Colab** (cloud GPU); the trained model runs **locally**. This
  keeps the "local model" guarantee intact — see *Training & Model Workflow*.

*Why:* a personal learning tool for exploring local ML and fashion analysis. Not a product
meant to be shipped.

## Goals

- Upload a **worn-outfit photo** (drag-and-drop or file picker) in a desktop app.
- Get a **coordination rating (0–10)**: "do these pieces go together / is this outfit
  cohesive?"
- Get **suggestions** — 2–3 concrete, actionable tips (e.g., color clash, low contrast).
- Stack: **Python** backend + **Electron** native UI.
- Rating model is **custom TensorFlow/Keras**, trained on Colab, run locally.
- The app works **offline** after setup (no API keys, no internet needed for the rating).

## Non-goals

- **Not** shipping to other people; personal/learning tool.
- No user accounts, no cloud sync, no user database.
- **No "style/quality" judgment** — the rating is coordination only (confirmed).
- **iOS port is shelved** — not designing for it now. (TensorFlow keeps a future TFLite
  option open, but it is not a current constraint.)
- No cloud AI API for the **runtime rating**. (Colab is training-time only. Optional: an
  LLM could later polish suggestion *wording*, server-side, never a core dependency.)

## Anti-goals

- Not a general chatbot.
- Not "just call GPT/Claude" for the rating.
- The **rating does not require internet** — inference is local on the trained model.

## Constraints

- **Platform:** Apple Silicon Mac mini — **Apple M6, 12 cores, 16 GB unified memory,
  Metal 4.** The local machine runs **inference only** (lightweight; fits easily in 16 GB).
  Metal GPU (`tensorflow-metal`) is optional for faster inference, not needed for training.
- **Training compute:** **Google Colab** (cloud GPU; free tier typically provides a
  Tesla-T4-class GPU or CPU). Free-tier caveats: GPU availability varies and the runtime
  disconnects when idle — rely on **Google Drive** to persist the dataset and checkpoints.
- **Python:** 3.9.6 present locally; upgrading to 3.11/3.12 is cleaner for TensorFlow
  (builder to confirm). Colab provides its own (recent) Python.
- **Model framework:** TensorFlow/Keras (custom + local; keeps a future iOS/TFLite option
  open).
- **Training data:** **Polyvore Outfits** dataset — the only viable local signal for
  coordination (items in the same outfit = positive pairs, shuffled = negatives). Public
  data; no privacy concern using it on Colab.
- **Domain gap (known hard problem):** Polyvore is flat-lay *item* images; the user uploads
  *worn* outfit photos. The perception layer must bridge this. Given the learning-project
  goal, a rough bridge is acceptable.
- **Node not installed:** Electron needs it; install via Homebrew (`brew install node`).

## Approaches considered (and chosen)

How to power the rating + suggestions:

1. **Cloud vision LLM (GPT-4o / Claude / Gemini).** Best critique quality; needs an API
   key, internet, per-photo cost. **Rejected** — user wants a local model.
2. **Hosted decision model (Jev, TypeSafe AI).** Calibrated scores, cheap, multimodal.
   **Rejected** — closed/hosted-only ("there is no Jev local build"), vision experimental,
   and it does not write suggestion text.
3. **Local open "Jev-class" decision model (decider-4b, lev, Laya).** **Rejected** —
   multi-billion parameters (too heavy), weak image support.
4. **scikit-learn trees/rules over image features.** Fast, explainable. **Rejected** — no
   realistic iOS path (shelved anyway), less of a "custom model" than the user wanted.
5. **✅ CHOSEN: custom TensorFlow/Keras model**, trained on Colab, run locally. Since the
   rating is confirmed as **coordination**, Polyvore item-pairs are the correct training
   signal.

UI approach: **Electron-native** (chosen over "web app wrapped in Electron"). User wants a
native UI for now; iOS is shelved, so web-portability does not apply.

## Training & model workflow

Training happens on **Google Colab**; the trained model runs **locally** in the app. This
preserves the "local model" guarantee:

- **Colab (dev-time):** a training notebook (`training/fitcheck_train.ipynb`) downloads
  Polyvore, generates positive/negative item pairs, extracts embeddings, and trains the
  compatibility model. **Google Drive** caches the dataset and periodic checkpoints so a
  disconnected free-tier session doesn't restart from zero.
- **Export:** save the trained model (SavedModel, or TFLite if optimizing size/speed) and
  download it to the local machine.
- **Local app (runtime):** the Python backend loads the exported model and runs inference
  on the user's worn-outfit photo. **Personal photos never leave the machine** — only the
  public Polyvore dataset touches Colab. The app works fully offline after setup.

Net: the heavy work (dataset download, embedding extraction, training) is on Colab's GPU;
the local Mac only does lightweight inference.

## Architecture (the "how")

```
        [ Google Colab (dev-time) ]                  [ Local machine (runtime) ]
        train on Polyvore pairs                      Electron app + Python backend
        export model ───────────────────────────►    load model, infer on worn photo
                                                     │
┌────────────────────────────┐   HTTP   ┌────────────▼───────────────────────┐
│  Electron app (native UI)  │ ───────► │  Python backend (FastAPI)          │
│  - drag & drop photo upload│ ◄─────── │  - POST /rate  (image)             │
│  - show rating + suggestions│          │  - returns {score, notes}          │
└────────────────────────────┘          └────────────────────────────────────┘
                                                 │
                                                 ▼
                                        ┌────────────────────────────┐
                                        │  Model pipeline (inference)│
                                        │  1. Perception: worn photo │
                                        │     → garment regions      │
                                        │     (rough segmentation +  │
                                        │      OpenCV color/contrast │
                                        │      + frozen Keras        │
                                        │      backbone embeddings)  │
                                        │  2. Pairwise scoring:      │
                                        │     trained compatibility  │
                                        │     model scores garment   │
                                        │     pairs                  │
                                        │  3. Aggregate pairs → 0–1  │
                                        │     coordination score     │
                                        │  4. Map 0–1 → 0–10 rating  │
                                        │  5. Template bank →        │
                                        │     suggestion text        │
                                        └────────────────────────────┘
```

- **Electron app:** main process spawns/manages the Python backend (child process on a
  localhost port); renderer shows the UI. Native HTML/CSS/JS; framework vs vanilla is the
  builder's call.
- **Python backend (FastAPI):** localhost HTTP server; endpoint accepts an image, runs the
  pipeline, returns rating + suggestions. Spawn/IPC details are the builder's call.
- **Model pipeline (pairs-vs-single-image gap resolved — builder call):** the rating is
  item-to-item coordination, but inference gets one worn photo. Resolution:
  - *Perception:* identify **garment regions** in the worn photo (rough segmentation —
    e.g., color-region clustering or a lightweight human-parsing model). Embed each
    region (OpenCV color/contrast features + frozen Keras backbone).
  - *Pairwise scoring:* the **Polyvore-trained compatibility model** scores compatibility
    between garment embeddings (pairwise).
  - *Aggregate:* pairwise scores combine (e.g., weighted average of the most relevant
    pairs) into one 0–1 coordination score.
  - *Rating:* map 0–1 → 0–10.
  - *Suggestions:* **template bank** keyed on flagged issues (color clash, low contrast,
    formality mismatch, too many colors, etc.). Deterministic text; no LLM for the core.
- **Known hard problem (builder call, rough is acceptable):** garment segmentation on worn
  photos + the flat-lay-vs-worn domain gap. The builder may start simpler (e.g., a
  top/bottom split via color clustering, or a photo-level coherence proxy) and upgrade
  toward garment-aware pairwise scoring. Exact approach is left to the builder.

## Left to the builder

Deliberately not decided here — a talented builder can plan without returning to the user:

- Colab notebook structure (data download, pair generation, embedding extraction,
  training, export, Drive persistence/checkpointing).
- Export format (SavedModel vs TFLite) and how the app bundles/loads the model.
- Handling Colab free-tier disconnects (checkpoint cadence, resume).
- Exact garment-segmentation approach (and whether to start with a simpler proxy).
- Exact model architecture, training hyperparameters, and compute budget.
- Feature-extraction details (which OpenCV features, which backbone, how to fuse).
- Polyvore download/preprocessing steps and pair generation.
- Template bank: which issues to detect and the suggestion text for each.
- Electron ↔ Python communication (spawn, port selection, HTTP contract).
- UI layout and polish (upload affordance, rating display, suggestion list).
- Whether to upgrade local Python (3.9 → 3.11/3.12).
- Project layout, run scripts, and packaging.
- UI framework choice for the Electron renderer (or vanilla).

## Decisions — made by the user (locked in, not the builder's call)

- **Local model** (not a hosted API) — privacy/control. *Preserved: the trained model runs
  locally/offline; Colab is training-time compute only, and personal photos stay local.*
- **TensorFlow/Keras** as the model framework (custom, trained locally-then-exported).
- **Electron-native UI** (not web-wrapped) for now.
- **iOS port shelved.**
- Stack is **Python + Electron**.
- The app gives a **rating + suggestions** from an uploaded outfit photo.
- **Rating = coordination** ("do these pieces go together"), not style/quality. *(confirmed)*
- **Learning/experiment project** — rough model acceptable; plumbing + the custom-training
  exercise is the point. *(confirmed)*
- **Input = worn-outfit photos** (mirror/full-body), not flat-lay item shots. *(confirmed)*
- **Training on Google Colab.** *(confirmed)*

## Decisions — builder/designer calls (marked so the user can check while reading)

- **Train on Google Colab** (cloud GPU); the local machine does **inference only** (Metal
  optional for speed). Hardware confirmed: Apple M6, Metal 4, 16 GB — ample for inference.
  This keeps runtime local; only training touches the cloud, and only on public data.
- **Google Drive persists the dataset + checkpoints** (Colab's disk is ephemeral and
  free-tier sessions disconnect when idle).
- **Export the trained model** (SavedModel or TFLite) and bundle it with the app so the
  Python backend loads it for local inference.
- **Pairs-vs-single-image resolution:** score coordination via **garment-aware pairwise
  compatibility** (detect garment regions → embed → Polyvore-trained pairwise scoring →
  aggregate). Faithful to "do these pieces go together." Rough segmentation is acceptable
  for a learning MVP; the builder may start simpler and upgrade.
- **Polyvore is the training signal** (the only viable local coordination data).
- **Template bank (not an LLM) for core suggestions**; an LLM is optional later for wording
  polish only, server-side.
- **Likely local Python upgrade** (3.9 → 3.11/3.12) for TensorFlow cleanliness (builder to
  confirm).
