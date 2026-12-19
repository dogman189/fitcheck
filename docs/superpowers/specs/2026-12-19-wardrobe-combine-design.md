# Wardrobe + combine rating — design

Date: 2026-12-19
Status: approved (conversation 2026-12-19; user confirmed the hybrid and
confirmed they can train the pair-model checkpoint; builder check run and
resolved the same day — stub-checkpoint question answered by the user:
move the stub aside)

## Intent and why

fitcheck rates worn-outfit photos and then forgets them — nothing is stored
anywhere (`backend/main.py` is a single `POST /rate`). The user wants to
photograph each garment they own once, keep them in a local wardrobe, and
rate combinations assembled from those garments (0–10 + tips), alongside the
existing worn-photo rating.

The pairwise compatibility model (`fitcheck_ml/model.py`) was demoted out of
the runtime path because on worn photos its scores track crop background
texture, not garment compatibility (see
`2026-12-16-feature-based-rating-design.md`). Its training domain is clean
catalog-style item shots (Polyvore). A garment photo cut out onto a clean
background — via background removal — lands back in that domain, which makes
the model viable for garment-pair scoring again. The user has confirmed they
can train `models/compat.keras` (gated Polyvore dataset; existing trainer
paths in the README: Colab notebook or `training/train_local.py`).

## Goals

- Capture individual garments: upload a garment photo -> clean cutout ->
  color features + 128-d embedding, persisted locally.
- Wardrobe view: browse, add, and delete garments; everything survives
  restarts.
- Combine view: pick 2+ wardrobe garments -> rating (0–10) + 2–3 tips.
- Pair-model scoring whenever a trained `models/compat.keras` exists;
  deterministic color rules always work (day-one behavior and tip
  generation). Setup moves any pre-existing untrained stub aside first, so
  day one is genuinely rules-only even on machines that ran the README's
  stub smoke test.
- Worn-photo rating (`POST /rate`) unchanged — same endpoints, same math,
  same tests.
- Privacy promise intact: photos and cutouts never leave the machine; the
  only network touches are the two one-time setup downloads — the rembg
  model and the MobileNetV2 ImageNet backbone weights (same pattern as the
  mediapipe pose asset).
- Full pytest suite green; no network in tests.

## Non-goals

- No object detection and no garment-category tagging (top/bottom/shoes) in
  v1 — bg removal already yields the cutout for single-garment photos, and
  the pair model does not use categories.
- No multi-garment flat-lay splitting (v1 assumes one garment per photo).
- No persistence of rated combinations in v1 (combines are computed on
  demand; revisit if the user wants a history).
- No changes to the training path (`train.py`, `pairs.py`, `hardneg.py`,
  `eval.py`, the Colab notebook, `train_local.py` untouched).
- No LLM, no runtime network.

## Approaches considered

- **A. Color rules only.** Cutout features -> merged-palette cohesion rules
  -> rating. Works day one, fully deterministic — but ignores the pair model
  the user is willing to train, which was the point of reviving it.
- **B. Pair model only.** Cutouts -> embeddings -> pair scores. Nothing
  works until the checkpoint exists and training finishes; no deterministic
  fallback.
- **C. Hybrid (chosen).** Color rules always on; pair model lights up
  automatically when `models/compat.keras` is present. Day-one behavior is
  rules-only; after training, the model's mean pair score becomes the
  headline rating while rules keep producing tips.

## How (decisions stated here)

1. **Garment capture pipeline** (new `fitcheck_ml/garment.py`):
   - Downscale to longest edge <= 1024 px (same precedent as
     `mask.py::_GRABCUT_MAX_EDGE`).
   - **rembg** (U²-Net) cutout as the primary segmenter; keep the largest
     foreground connected component. One-time model download at setup,
     cached afterwards (rembg's cache dir), mirroring the pose-asset pattern.
   - Fallback chain when rembg is unavailable or fails: GrabCut seeded with
     a center rect (reuse `mask.py` machinery, reseeded — pose landmarks do
     not exist for garment photos), then whole-photo features if that also
     fails. The app must never hard-fail a garment upload.
   - Outputs: cutout image (saved), color features via the existing
     `features.outfit_features([cutout_pixels])`, and the 128-d embedding
     via `embedding.embed(cutout_rgb)` computed **once at add-time** and
     stored, so combining never re-runs TensorFlow per item.
   - The embedding is best-effort: if TensorFlow is unavailable or the
     MobileNetV2 backbone weights are not cached, the row is still created
     with a NULL embedding and the response carries a note — the upload
     never hard-fails, and nothing downloads mid-request (the warm-up in
     item 5 pre-fetches the weights; a garment add missing them errors
     clearly with the warm-up command instead of hanging).
2. **Storage.** SQLite via stdlib `sqlite3` (no new dependency) at
   `~/Library/Application Support/fitcheck/fitcheck.db`, with original and
   cutout images in a sibling `garments/` directory. Schema (sketch):
   `garments(id, label, photo_path, cutout_path, palette json, brightness,
   saturation, contrast, color_count, embedding blob[float32 x128] NULLable,
   created_at)`. Created if absent on backend startup. `label` is an
   optional user-supplied name, defaulting to the photo filename stem.
3. **Backend endpoints** (`backend/main.py` or a new `backend/wardrobe.py`
   router): `POST /garments` (multipart photo + optional label -> item),
   `GET /garments` (list with metadata), `GET /garments/{id}/image`
   (original or cutout bytes — the renderer is a file:// page and fetches
   from the same local port as `/rate`), `DELETE /garments/{id}` (row +
   files), `POST /combine` (JSON list of >= 2 garment ids -> rating +
   tips). All local, CORS unchanged.
4. **Combine rating.**
   - Rules path (always): the selected garments' cutout pixels are fed in
     as "bands" to `features.outfit_features` -> `cohesion.score_cohesion`
     -> `rating.to_rating`. This reuses the exact calibrated worn-photo
     math, so constants stay valid and `suggestions.detect_issues` keeps
     producing tips from the merged palette.
   - Model path (when `models/compat.keras` exists and every selected
     garment has an embedding): load the checkpoint lazily once, score every
     pair via `model.score_pair`, average the pair scores, map with
     `rating.to_rating`. Report the weakest pair ("weakest pair: tee x
     jeans") as an extra tip.
   - Headline rating: model mean when the checkpoint exists, loads, and all
     selected garments have embeddings; rules score otherwise. A missing
     embedding on a selected garment falls back to rules with a visible
     note — never silently dropped, never a 4xx. A corrupt checkpoint
     degrades to rules with a visible status note, never a crash.
5. **Dependencies and setup.** `rembg` added to `requirements.txt` (pulls
   onnxruntime; runs fully local). The one-time warm-up (README step, in the
   style of the existing pose-asset warm-up) pre-fetches **both** model
   downloads: the rembg U²-Net model and the MobileNetV2 ImageNet backbone
   weights (~9 MB, `~/.keras/models/`). Without the warm-up, the first
   garment add would download weights mid-request — which the no-silent-hang
   rule forbids — so a garment add that finds the weights missing errors
   clearly with the warm-up command instead of hanging. The same warm-up
   moves a pre-existing untrained stub aside
   (`models/compat.keras` -> `models/compat.stub.keras`, reversible) so day
   one is rules-only even where the README's stub smoke test already ran;
   the user's trained checkpoint, exported to `models/compat.keras`, lights
   up the model path automatically. TensorFlow is already in
   `requirements.txt` and stays a hard dependency for garment capture
   (embedding); the worn-photo path is untouched by this.
6. **UI** (`electron/renderer/`). Three views with simple nav: **Rate
   photo** (existing, unchanged), **Wardrobe** (grid of items with cutout
   thumbnails + labels; add garment; delete with confirmation), **Combine**
   (pick 2+ items, rate, show ring rating + tips + weakest pair when the
   model is active). Existing patterns followed: status line for every
   state (never a silent hang), `theme.js` theming, `smoke_*.js` harness
   for new flows.
7. **Training (user's side, no code changes).** The user runs the existing
   trainer to produce `models/compat.keras`. Known risk, stated and
   accepted: training embeds Polyvore's raw item images while inference
   embeds rembg cutouts; Polyvore shots are already catalog-clean, so the
   domain mismatch is small. If post-training scores look wrong on real
   garments, revisit (e.g., cutout the Polyvore items during embedding
   extraction).

## Left to the builder

- rembg model choice/params (default U²-Net vs the smaller U²-Netp) and
  cache-location verification.
- SQLite schema details beyond the sketch; startup create-if-absent and
  migration story.
- Thumbnail serving details (size/quality of `GET /garments/{id}/image`).
- Nav and layout details for the Wardrobe and Combine views.
- Test fixtures: synthetic garment images only (matching the repo's
  existing convention — the `images/` photos are watermarked and uncommitted).

## Success criteria

- Add a garment -> it appears in the Wardrobe with thumbnail and label; it
  survives an app restart.
- Delete a garment -> row and both image files are gone.
- Combine 2+ garments -> rating 0–10 and 2–3 tips; identical selection
  gives an identical rating (determinism, pinned).
- With a checkpoint present the rating equals the model's mean pair score
  (smoke-testable by exporting a fresh stub to a temp path — setup moves
  the on-disk stub aside, so tests must not rely on it); without one, the
  rating is the rules score. Both paths covered by tests.
- A garment whose embedding failed to compute still appears in the Wardrobe
  and participates in combines (rules-rated, with the visible note);
  `reembed` fills it in later.
- Worn-photo rating behavior unchanged: the existing suite stays green.
- No network at runtime after setup; `POST /combine` and garment endpoints
  talk only to 127.0.0.1.
- Full pytest suite green; new UI smoke tests pass.