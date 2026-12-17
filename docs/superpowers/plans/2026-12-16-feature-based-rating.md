# Feature-based rating for worn-outfit photos — implementation plan

Spec: `docs/superpowers/specs/2026-12-16-feature-based-rating-design.md` (commit f61dde0)
Branch: `feature-based-rating` off `main`. Test command: `.venv/bin/python -m pytest tests/ -q` (65 pass at plan time).
Never touch/commit user WIP: `electron/renderer/renderer.js`, `electron/smoke_drop.js`, `fitcheck_ml.zip`, `images/`.

Conventions already in the codebase (follow them):
- RGB uint8 `(H, W, 3)` everywhere in `fitcheck_ml` (OpenCV loads BGR; callers convert).
- Small pure modules, one concern each; deterministic, no network in tests.
- Constants named `_UPPER_CASE` at module top with a one-line "why" comment.

---

## Task 1 — Fix the two `features.py` defects

Files: `fitcheck_ml/features.py`, `tests/test_features.py`

**1a. Palette sort bug.** Line 88: `order = np.argsort(counts, kind="stable")` is
ascending, so the loop at line 90 hits `counts[idx] == 0` immediately and
`palette` is always `[]`. Fix: `order = np.argsort(-counts, kind="stable")`
(most common first).

**1b. Sub-threshold color collapse.** `_distinct_color_count` line 31–32: when
no bin holds ≥ `_MIN_BIN_FRAC` of pixels it returns 1 ("treat as single
color"). On complex scenes (no dominant bin) this silently kills the
`color_clash` gate. Fix: when `sig.size == 0` but `total > 0`, fall back to
the top 8 occupied bins (`np.argsort(-counts)[:8]` restricted to
`counts > 0`) and run the same merge logic on them; return that group count.

Failing tests first (in `tests/test_features.py`):
```python
def test_palette_is_not_always_empty():
    f = extract_features(_solid(200, 200, (120, 60, 30)))
    assert len(f["palette"]) >= 1 and f["palette"][0] == (128, 64, 32)  # bin center

def test_noisy_multicolor_scene_counts_multiple_colors():
    # uniform random pixels: every quantization bin holds < 1% of pixels
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (120, 120, 3)).astype(np.uint8)
    assert extract_features(img)["color_count"] >= 2
    assert len(extract_features(img)["palette"]) >= 2
```
Existing tests must stay green (solid white `color_count <= 3`; muted outfit
`<= 5`; six saturated bands `> 5`).

Commit: `features: fix always-empty palette sort; rescue sub-threshold color counting`

## Task 2 — `outfit_features(bands)`

Files: `fitcheck_ml/features.py`, `tests/test_features.py`

Refactor `extract_features` internals into `_pixel_stats(pixels: np.ndarray) -> dict`
where `pixels` is `(N, 3)` uint8. `cv2.cvtColor` needs `(H, W, C)`, so inside
`_pixel_stats` reshape to `(1, N, 3)` for the HSV/gray calls. Then:
- `extract_features(image)` = `_pixel_stats(image.reshape(-1, 3))` (keep gray
  → RGB conversion at the entry point).
- `outfit_features(bands: list[np.ndarray]) -> dict`: same keys as
  `extract_features`, computed over the concatenated pixels of all bands
  (`np.concatenate([b.reshape(-1, 3) for b in bands])` after converting each
  band via the same `_to_rgb`-style rule: gray → RGB). Empty list → same shape
  as `extract_features` on a 1-pixel black image (never crash).

Test:
```python
def test_outfit_features_sees_both_bands():
    top = _solid(100, 200, (200, 50, 50)); bot = _solid(100, 200, (40, 40, 120))
    f = outfit_features([top, bot])
    assert len(f["palette"]) == 2 and set(f) == set(extract_features(top))
```
Plus: `outfit_features([img])` keys equal `extract_features(img)`;
`outfit_features([])` returns the dict without raising.

Commit: `features: outfit_features over garment bands`

## Task 3 — `fitcheck_ml/bands.py` (border-bar stripping + band orchestration)

New module. Pure numpy/cv2, no mediapipe import here.

```python
_STRIP_STD_MAX = 20.0     # strip pixels this uniform -> bar, not garment
_STRIP_MEAN_DARK = 40.0   # near-black bar ceiling (mean grayscale)
_STRIP_MEAN_LIGHT = 215.0 # near-white bar floor
_MAX_STRIP_FRAC = 0.15    # never strip more than this fraction of an edge
_MIN_STRIP_ROWS = 8

def strip_border_bars(image: np.ndarray) -> np.ndarray: ...
def garment_bands(image: np.ndarray, pose_provider=None) -> list[np.ndarray]: ...
```

`strip_border_bars`: peel from each of the 4 edges the longest run of rows/cols
whose strip grayscale std ≤ `_STRIP_STD_MAX` AND (mean ≤ `_STRIP_MEAN_DARK` or
mean ≥ `_STRIP_MEAN_LIGHT`), capped at `_MAX_STRIP_FRAC` per edge, strips
shorter than `_MIN_STRIP_ROWS` left alone. Deterministic; never returns empty
(fallback: original image).

`garment_bands(image, pose_provider=None)`: if `pose_provider` is callable,
`out = pose_provider(image)`; if `out` is a non-empty list → return it.
Otherwise (None, empty, or provider raising — wrap in try/except) fall back to
`segment_garments(strip_border_bars(image))` (which already guarantees ≥ 1
region for any input, including blank images).

Tests (`tests/test_bands.py`, synthetic only):
1. Watermark bar: 300×400 image, rows 0–90 solid black `(10,10,10)`, rows
   90–300 two garment bands → `strip_border_bars` returns rows 90–300 only.
2. Dark textured bottom band (std > `_STRIP_STD_MAX`, e.g. noise-added black)
   is NOT stripped.
3. `garment_bands` with fake `pose_provider` returning 2 bands → those exact
   bands (identity check).
4. `garment_bands` with provider returning `None` → falls back to
   `segment_garments` result on the stripped image (len ≥ 1).
5. `garment_bands` with a provider that raises → same fallback, no crash.
6. Blank image → `len(garment_bands(blank)) >= 1` (Review Focus #2 preserved).

Commit: `bands: border-bar stripping + pose-or-fallback garment bands`

## Task 4 — `fitcheck_ml/pose.py` (mediapipe wiring, testable seams)

```python
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_ASSET = os.path.join(_REPO_ROOT, "models", "pose_landmarker_lite.task")

class PoseAssetError(Exception): ...

def pose_asset_path() -> str:      # env FITCHECK_POSE_PATH override, else _DEFAULT_ASSET
def _ensure_asset(path) -> str:    # download once via urllib if missing; raise PoseAssetError on failure
def _get_landmarker():             # module-level cache; lazy `import mediapipe` inside; create PoseLandmarker
def bands_from_landmarks(rgb, landmarks) -> list | None:   # pure geometry
def person_bands(rgb, landmarker=None) -> list | None:     # wiring; None on ANY failure
```

`bands_from_landmarks` geometry (pinned from the spike, landmarks are
normalized `(x, y)` floats, 33 entries):
```
shoulder = mean(y11, y12); hip = mean(y23, y24); ankle = mean(y27, y28)   # (denormalized by h)
xs = all landmark x * w
pad_x = 0.08 * (xs.max - xs.min + 1); x0,x1 = clamp(xs.min-pad_x, xs.max+pad_x)
top_pad = 0.10 * (ankle - shoulder + 1)
top = rgb[max(0, shoulder-top_pad):hip, x0:x1]
bot = rgb[hip:min(h, ankle+top_pad), x0:x1]
return None if top.shape[0] < 8 or bot.shape[0] < 8
```

`person_bands(rgb, landmarker=None)`: if `landmarker` is None, get one via
`_get_landmarker()` (any exception — missing asset, failed download, import
error — → return None); run detect; on no-landmarks → None; else
`bands_from_landmarks`. The real path must wrap the RGB image in
`mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)` — but only inside the
mediapipe branch, so injected fake landmarkers never need mediapipe objects.
Cache the landmarker module-level (`_LANDMARKER`); reset hook not needed.

Tests (`tests/test_pose.py`, no network, no mediapipe execution):
1. `bands_from_landmarks` with a fake 33-point landmark list (simple x/y
   floats) on a 200×300 RGB image → 2 bands, top rows end at hip row, bottom
   rows start at hip row, columns within padded x-span.
2. Degenerate landmarks (shoulder/hip/ankle collapsed) → None.
3. `person_bands(rgb, landmarker=fake)` where fake.detect returns
   `SimpleNamespace(pose_landmarks=[fake_lms])` → bands; empty
   `pose_landmarks=[]` → None.
4. `person_bands(rgb)` with `_ensure_asset` monkeypatched to raise
   `PoseAssetError` → returns None (proves offline-safe failure).
5. `pose_asset_path()` honors `FITCHECK_POSE_PATH` (monkeypatch.setenv).

Commit: `pose: mediapipe pose-landmark garment bands with offline-safe fallback`

## Task 5 — `fitcheck_ml/cohesion.py` (deterministic cohesion score)

```python
_SAT_MIN = 0.35      # HSV saturation (0-1) at/above which a color counts as saturated
_HUE_FREE = 60.0     # pairwise hue distance (deg) within which colors harmonize
_HUE_SPAN = 90.0     # excess degrees over _HUE_FREE that maps harmony 1.0 -> 0.0
_COUNT_FREE = 3      # colors at/below this count are free
_COUNT_STEP = 0.25   # per extra color beyond _COUNT_FREE
_CONTRAST_FLOOR = 0.30  # grayscale contrast at/above this earns full contrast score
_W_HUE, _W_COUNT, _W_CONTRAST = 0.5, 0.3, 0.2

def _hue_deg(rgb) -> float: ...          # RGB -> hue degrees 0-360 (via cv2 RGB2HSV, H*2)
def _sat(rgb) -> float: ...              # RGB -> saturation 0-1
def score_cohesion(feats: dict) -> float: ...
```

Formula (pinned; calibration may adjust the numeric constants but NOT the
structure — see Task 9):
- `hue_harmony(palette)`: saturated = palette entries with `_sat >= _SAT_MIN`.
  If len < 2 → 1.0. Else worst = max circular hue distance over pairs
  (`min(|h1-h2|, 360-|h1-h2|)`); excess = max(0, worst - `_HUE_FREE`);
  harmony = 1 - min(1, excess / `_HUE_SPAN`).
- `count_score` = 1.0 if `color_count <= _COUNT_FREE` else
  `max(0.0, 1 - _COUNT_STEP * (color_count - _COUNT_FREE))`.
- `contrast_score` = `clip(contrast / _CONTRAST_FLOOR, 0, 1)`.
- `score = clip(_W_HUE*hue + _W_COUNT*count + _W_CONTRAST*contrast, 0, 1)`.

Tests (`tests/test_cohesion.py`, relations not exact values):
1. Solid muted band → score ≥ 0.7 (cohesive mono colorway rates high).
2. Six saturated distinct bands (reuse the colorful fixture) → score ≤ 0.5.
3. Analogous hues (red + orange bands, hue distance ~30°) score strictly
   higher than complementary (red + green, ~120°) on identical other inputs.
4. Output in [0, 1] for any palette; empty palette → 1.0 hue harmony, no crash.
5. `score_cohesion` is deterministic (same feats twice → same float).

Commit: `cohesion: deterministic color-cohesion scoring`

## Task 6 — `backend/suggestions.py` hue-rule clash

Change `detect_issues(feats, pair_scores)` → `detect_issues(feats)` (pair
scores no longer exist in the runtime path). Keep:
- `too_many_colors`: `color_count > _MAX_COLORS` (unchanged, 5).
- `low_contrast`: `contrast < _MIN_CONTRAST` (unchanged, 0.3).
- `color_clash` (NEW rule, replaces mean-score gate): ≥ 2 saturated palette
  colors (`_SAT_MIN` shared from `fitcheck_ml.cohesion`, import it) with a
  circular hue distance > `_CLASH_HUE = 100.0`. Drop `_CLASH_MEAN_SCORE`.
`suggest()` unchanged.

Update `tests/test_suggestions.py`:
- `test_detect_issues_flags_problem`: same feats, call
  `detect_issues(feats)`; red/green/yellow/blue/white/black palette still
  fires `color_clash` (max hue distance 180°) and `too_many_colors` (cc 6).
- New: analogous palette (red, orange, amber, cream) + low cc + good
  contrast → no `color_clash`.

Commit: `suggestions: hue-distance color_clash rule; drop pair-score gate`

## Task 7 — `backend/main.py` rewire (model leaves the runtime path)

- Delete: `model_loader`/`score_pair`/`aggregate` imports, `_model_cache`,
  `_get_model`, the 503 paths, and `run_pipeline`'s embedding/pair loop.
- New `run_pipeline`:
```python
rgb = _decode(image_bytes)  # unchanged; InvalidUploadError -> 400 preserved
bands = bands_mod.garment_bands(rgb, pose_provider=pose.person_bands)
feats = features.outfit_features(bands)
score = cohesion.score_cohesion(feats)
issues = suggestions.detect_issues(feats)
return {"score": score, "rating": rating.to_rating(score),
        "suggestions": suggestions.suggest(issues)}
```
(`bands_mod`/`pose`/`cohesion` imported from `fitcheck_ml`.) Response contract
`{score, rating, suggestions}` unchanged; module docstring updated; 400 for
bad uploads preserved. `backend/model_loader.py` stays on disk (future domain
retrain) but is no longer imported by `backend/main.py`.

Rewrite `tests/test_backend.py`:
```python
def test_rate_returns_score_rating_suggestions():        # no model file needed
    # solid-color PNG bytes; 200; 0<=score<=1; 0<=rating<=10; suggestions list >=1
def test_rate_works_without_model_file(monkeypatch, tmp_path):
    # FITCHECK_MODEL_PATH -> nonexistent path; still 200 (model gone from runtime)
def test_invalid_upload_returns_4xx():                   # unchanged
```
Note: `run_pipeline` must not download the pose asset in tests — tests rely
on `person_bands` failing fast offline OR monkeypatch
`fitcheck_ml.pose._ensure_asset`/`_get_landmarker` to raise (document which
in the test comment). Prefer monkeypatching `_get_landmarker` to raise so the
test proves the fallback path end-to-end.

Commit: `backend: rating via pose bands + cohesion; pair model out of runtime`

## Task 8 — dependencies

- `requirements.txt`: add `mediapipe` (unpinned, matching file style).
- `run.sh`: leave the fail-fast import check as-is (mediapipe is optional at
  runtime — `person_bands` falls back when absent).
- Verify suite green with `mediapipe` + `opencv-contrib-python` coexisting
  (spike already proved cv2 imports fine; the full pytest run is the gate).

Commit: `deps: mediapipe for pose-located garment bands`

## Task 9 — calibrate on the six photos + stability gate

Probe script lives OUTSIDE the repo
(`/private/var/folders/7y/1ns_lb1j4mjg4h_qxpjvg8cm0000gn/T/opencode/fitcheck_probe/`),
never committed. It runs the real `run_pipeline` on each of the 6 images in
`images/` (pose asset already cached there from the spike) and prints
score/rating/issues per image.

Success criteria (from spec):
- baguette ("uncoordinated"): rating ≤ 4 AND ≥ 1 issue flag.
- images (3) (cohesive): rating ≥ 7 AND suggestions include "Looks cohesive!".
- images (4) (mild clash): rating 5–7.
- Stability: each photo re-rated after a random ±3% crop (seeded) → identical
  rating on all 6.
- Full suite green.

If criteria miss: adjust ONLY the numeric constants of Task 5/6 (weights,
hue thresholds, strip constants) — structure is pinned. Record final values
in the commit message. Commit any constant changes as
`calibration: constants tuned on six-photo gate`.

## Task 10 — docs + final verification

- `README.md`: update the pipeline description (pose bands → color features →
  cohesion score; pair model is training-only pending a worn-photo domain
  retrain).
- Full suite: `.venv/bin/python -m pytest tests/ -q` — all green.
- Re-run the probe once more after the final commit; paste the 6-image table
  into the commit message or PR notes.

Commit: `docs: readme pipeline description; final verification`

---

## Done when

- Suite green (old 65 + new tests, minus removed model-stub test).
- Six-photo gate met and recorded.
- `/rate` contract unchanged (Electron renderer untouched — user WIP).
- `fitcheck_ml/embedding.py`, `train/pairs/hardneg/eval` untouched.
- No user-WIP file staged in any commit.