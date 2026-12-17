# Feature-based rating for worn-outfit photos — design

Date: 2026-12-16
Status: proposed (awaiting approval)

## Intent and why

fitcheck rates worn-outfit photos, but on real (street/worn) photos its
responses are inaccurate: the baguette photo titled "uncoordinated clothing"
comes back "Looks cohesive!" rating 7; a defensible mild-clash outfit comes
back rating 0. Investigation (three throwaway spikes + cross-image probe)
showed the cause is not the photo splitter or the crops: the pairwise
compatibility model's scores on worn photos are dominated by **background
texture in the crop**, not by garment compatibility. The same garment pair
scores 0.349 / 0.473 / 0.872 depending only on crop width; cross-photo worn
pairs score 0.65-0.77 while a same-photo cohesive pair scores 0.78. The model
was calibrated on clean product crops (Polyvore items) and never learned
garment-only compatibility, so no segmentation strategy can stabilize it.

This design replaces the model component of the rating path with a
deterministic, explainable color-cohesion score computed on garment bands.

## Goals

- Worn/street photos get ratings and suggestions that track how the outfit
  actually looks, stably (same photo, crop variation => same rating).
- The six test photos in `images/` answer sensibly (see Success).
- The pinned rating formula `max(0, min(10, int(score*10 + 0.5)))` is unchanged.
- Issue flags (`color_clash`, `low_contrast`, `too_many_colors`) stay
  meaningful and deterministic.
- Full pytest suite green; no network in tests.

## Non-goals

- No retrain of the pairwise model (option B) — needs labeled worn-photo data
  that does not exist; revisit if feature-based rating plateaus.
- No input constraint / photo refusal (option C) — street photos are the use
  case.
- No Colab notebook changes; `fitcheck_ml.train/pairs/hardneg/eval` untouched.
- No LLM in the rating path (already true).

## Approaches considered

- **A. Feature-based cohesion (chosen).** Deterministic color rules on
  garment bands -> one 0-1 cohesion score -> pinned rating. Stable,
  explainable, testable on synthetic fixtures; catches busy-print and
  color-count cases. Trades away learned fashion-compatibility nuance.
- **B. Retrain pair model on worn photos.** Principled but weeks of data
  collection/labeling; disproportionate to the ask.
- **C. Constrain inputs to garment-dominant shots.** Keeps the model but
  refuses the user's real photos.

## How (builder's calls, stated here)

1. **Garment bands.** Pose landmarks (mediapipe PoseLandmarker, lite model)
   give shoulder/hip/ankle rows: top band = shoulders-..-hips, bottom band =
   hips-..-ankles, cropped to the person's column span (+padding). Fallback
   chain when pose fails or the model asset is missing: strip uniform border
   bars, then the existing color-jump `segment_garments`, then midpoint split.
   The pose model asset is cached on first use (download once, like the
   keras backbone); offline-after-cache is guaranteed, and the fallback chain
   keeps the app working with no asset at all.
2. **Cohesion score** (new `fitcheck_ml/cohesion.py`): deterministic
   combination of (a) palette hue spread (two or more saturated hues far
   apart on the hue wheel lower cohesion), (b) saturation consistency,
   (c) distinct-color penalty, (d) within-garment lightness contrast bonus.
   Formula shape pinned here; constants calibrated on the test photos and
   locked in tests with synthetic fixtures.
3. **Features on garment bands, not the whole photo.** `color_count` collapses
   to 1 on complex scenes (no quantization bin holds >= 1% of pixels) and
   overcounts background texture; computing it on the garment bands fixes
   both. Also fixes the latent bug: `palette` is always `[]` because
   `np.argsort` is ascending and the loop breaks on the first zero-count bin.
4. **Issue flags.** `too_many_colors` / `low_contrast` unchanged but fed by
   band features. `color_clash` no longer driven by pair scores (unstable);
   it fires when the palette holds >= 2 saturated colors whose hue distance
   exceeds a calibrated threshold — a color-theory rule matching the template
   wording.
5. **Backend wiring.** `backend/main.py` rating path uses cohesion; the pair
   model leaves the runtime path (`model_loader`/`score_pair` imports drop
   out of the rating flow). `models/compat.keras` stays on disk for the
   future domain retrain; nothing deletes it.
6. **Dependency.** `mediapipe` (pinned in requirements), plus its transitive
   `opencv-contrib` note: verify the existing cv2-dependent suite stays green
   with both dists present.

## Left to the builder

- Cohesion constants (calibrate on `images/`, then lock in synthetic tests).
- Hue-distance threshold for `color_clash`.
- Fallback-chain ordering details and pose-asset cache location.
- Test fixtures: synthetic images only (the test photos carry watermarks and
  are not committed).

## Success criteria

On the six photos in `images/`:
- baguette ("uncoordinated"): rating <= 4 and at least one issue flag.
- images (3) (cohesive): rating >= 7, suggestions "Looks cohesive!".
- images (4) (mild clash): rating 5-7, no extreme 0/10.
- Same photo re-rated after random crop jitter: identical rating (stability).
- Full suite green.