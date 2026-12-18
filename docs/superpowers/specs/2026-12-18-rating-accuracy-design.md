# Design: rating accuracy — masked garment bands + perceptual color merging

Date: 2026-12-18
Status: proposed (awaiting approval)

## Intent and why

Fitcheck's rating is a deterministic color-cohesion score over garment bands,
but on the six gate photos the features are contaminated and over-counted, so
the rating tracks scenery and shading instead of the outfit:

- Band crops are column spans (`fitcheck_ml/pose.py:bands_from_landmarks`,
  ±8% padding), so background enters the features: images (3) (tan jacket,
  white tee, jeans — cohesive) scores 10 on a palette that is mostly stone
  wall; images (4)'s color_count=10 includes a brick wall and a teal sofa.
- The quantization-bin merge in `fitcheck_ml/features.py` is RGB-distance
  only (`_MERGE_DIST`), so skin tones, hair, and denim wash shading survive
  as separate "colors": images (2) (white tank + jeans — the textbook-
  cohesive combo) trips `too_many_colors` at color_count=6 and gets wrong
  advice.

This change fixes what the features *see*: mask the person out of the bands
and merge shading perceptually, then recalibrate on the six photos.

## Goals

- Garment-band features reflect the person's garments: background scenery
  stops entering palette / color_count / contrast wherever the person is
  segmentable.
- color_count is honest: shading / skin / wash variation of one color counts
  once; cohesive outfits stop tripping `too_many_colors` (images (2)).
- Every Dec-16 gate criterion still holds on the six photos (baguette <= 4
  with a flag; images (3) >= 7 "Looks cohesive!"; images (4) 5-7; identical
  rating under crop jitter).
- Deterministic, offline, no new runtime dependency; public contracts
  unchanged: `run_pipeline` response shape, feature keys, cohesion formula
  shape, the pinned 0-10 map, and the issue-flag set.
- Full pytest suite green.

## Non-goals

- No retrain of the pair model; `models/compat.keras` stays out of the
  runtime path.
- No changes to the rating map formula, the issue-flag set, or the
  template-bank wording.
- No per-garment structure: bands stay two strips; per-item clustering is
  out of scope.
- No print/texture recognition beyond what merging dampens (the graphic-print
  palette contribution is a watch item, not a goal).

## Approaches considered

- **A. Feature-pipeline fix (chosen).** Person-masked bands + perceptual bin
  merging + recalibrated constants on the six photos. Fixes both root causes;
  deterministic; testable with synthetic fixtures.
- **B. Constants-only recalibration.** Rejected: cannot fix either root
  cause, and tuning on six photos overfits them.
- **C. Learned scorer on masked crops.** Rejected: re-introduces the
  texture-tracking failure documented on Dec 16, and needs worn-photo labels
  that do not exist.

## How (builder's calls, stated here)

1. **Person mask.** New `fitcheck_ml/mask.py`: `cv2.grabCut` (deterministic,
   OpenCV-only — present in the pinned opencv-python) seeded with a rectangle
   from the pose-landmark span, run on the whole photo, intersected with the
   band rows. Masked bands become per-band pixel clouds `(N,3)` uint8;
   `features.outfit_features` accepts pixel clouds alongside `(H,W,3)` bands.
   A degenerate mask (foreground below a threshold fraction, or any grabCut
   failure) falls back to today's column-span crops, so nothing regresses
   when pose or masking fails.
2. **Perceptual merging.** `features.py`: bin centers go to HSV; two bins are
   the same color when both are low-saturation neutrals and their values are
   close, or when hue distance, saturation, and value are each within
   tolerance. `color_count` counts surviving families with meaningful pixel
   mass; `palette` becomes mass-weighted family representatives (top 5).
   Thresholds are calibration targets, locked in tests.
3. **Recalibration.** After 1+2, re-run the six photos and tune the cohesion
   and suggestion constants (`_SAT_MIN`, `_VAL_MIN`, `_HUE_FREE`, `_HUE_SPAN`,
   `_COUNT_FREE`, `_COUNT_STEP`, the three weights; `_MAX_COLORS`,
   `_MIN_CONTRAST`, `_CLASH_HUE`) so the gate holds and images (2) loses
   `too_many_colors`. Watch item: images (1)'s graphic print — if its rating
   drops below 7 after the fix, add print dampening (a per-band hue-variance
   gate); otherwise leave prints as they are. Record before/after ratings for
   all six photos as evidence.
4. **Stability.** Re-verify identical ratings under crop jitter on the six
   photos (existing property, must survive the change).

## Left to the builder

- Mask module placement and GrabCut parameters (rect padding, iterations),
  degenerate-mask threshold.
- Exact merge thresholds and the neutral-family rule.
- Recalibrated constant values.
- Synthetic test fixtures: mask excludes background; shading/skin merges;
  fallback chain unchanged.

## Success criteria

- images (2): no `too_many_colors`; rating >= 8.
- images (3): >= 7, "Looks cohesive!", and the masked palette shows garment
  colors (tan / white / blue), not wall greys.
- images (4): 5-7 with `color_clash` (yellow vs blue), no `too_many_colors`.
- baguette photo: <= 4 with at least one issue flag.
- images (1): >= 7, or a recorded print-dampening decision.
- Crop jitter: identical rating on all six photos.
- Suite green; no network in tests.
