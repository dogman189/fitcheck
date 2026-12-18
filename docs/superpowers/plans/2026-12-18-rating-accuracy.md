# Rating Accuracy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make fitcheck's 0-10 rating track the outfit instead of the scenery and shading, by masking the person out of garment bands and merging color shading perceptually, then recalibrating on the six-photo gate.

**Architecture:** A new `fitcheck_ml/mask.py` segments the person with GrabCut seeded from pose landmarks; `pose.py` exposes band geometry as boxes and builds masked pixel clouds (falling back to today's crops); `features.py` accepts pixel clouds and merges quantization bins into HSV color families; `backend/main.py` switches to the masked provider. Constants are recalibrated afterwards on the six local gate photos and locked by synthetic fixtures.

**Tech Stack:** Python 3.12, OpenCV (grabCut, HSV), numpy, mediapipe (pose, unchanged), FastAPI backend, pytest.

**Spec:** `docs/superpowers/specs/2026-12-18-rating-accuracy-design.md`

## Global Constraints

- Deterministic and offline: no network at runtime or in tests; the pose asset and GrabCut are local-only.
- No new runtime dependency: pinned set is tensorflow, opencv-python, mediapipe, numpy, fastapi, uvicorn, python-multipart, pytest, pillow, datasets.
- Public contracts unchanged: `/rate` response `{score, rating, suggestions}`; feature keys `{brightness, saturation, contrast, color_count, palette}`; cohesion is a weighted blend clamped to [0,1]; rating map `max(0, min(10, int(score * 10 + 0.5)))`; issue flags `{color_clash, low_contrast, too_many_colors}`.
- `bands.garment_bands` returns >= 1 region for any input; every pose or mask failure degrades to None and falls back to border-bar stripping + color-jump segmentation.
- Test fixtures are synthetic images only; the six gate photos in `images/` are local, watermarked, and never committed.
- Full pytest suite green at every commit.

## Review Focus

- No person detected, or pose asset missing: the rating must still come out via the strip+segment fallback (Task 2, Task 5).
- Degenerate mask — GrabCut foreground fraction out of range, or grabCut raises: fall back to plain pose bands, never garbage clouds (Task 1, Task 2).
- Person touching the image edge: the seeded rectangle clamps at the border and the mask still segments the person (Task 1).
- A masked band with fewer than 8 foreground pixels: the whole masked path returns None and the fallback chain runs, no crash (Task 2).
- Grayscale band or `(N,3)` pixel cloud fed to features: same statistics as the equivalent crop, never misread as a grayscale image (Task 3).

---

### Task 1: Person mask (GrabCut)

**Files:**
- Create: `fitcheck_ml/mask.py`
- Test: `tests/test_mask.py`

**Interfaces:**
- Consumes: RGB uint8 `(H,W,3)` array plus normalized `(x, y)` landmark tuples (the convention `pose.py` uses).
- Produces: `mask.person_mask(rgb: np.ndarray, landmarks: list) -> np.ndarray | None` — uint8 `(H,W)` mask, `1` = person, `0` = background/unknown; `None` on any failure or degenerate geometry. Constants pinned here: `_RECT_PAD_FRAC = 0.10` (fraction of the landmark span added to each side of the rectangle), `_GRABCUT_ITERS = 5`, `_FG_MIN = 0.10` and `_FG_MAX = 0.95` (foreground fraction of the rectangle area; outside range = degenerate).

- [ ] **Step 1: Write the failing test** — `tests/test_mask.py`:

```python
import numpy as np
import pytest
import cv2

import fitcheck_ml.mask as mask_mod


def _photo(h=200, w=300):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (128, 128, 128)          # uniform background
    img[60:160, 100:200] = (200, 40, 40)  # person: saturated red blob
    return img


def _landmarks():
    # x must vary: a zero-width landmark span makes the GrabCut rectangle
    # degenerate (width 0), which is not what these tests are about.
    lms = [(0.5, 0.5)] * 33
    lms[11] = lms[12] = (0.5, 0.30)
    lms[23] = lms[24] = (0.5, 0.50)
    lms[27] = lms[28] = (0.5, 0.90)
    for i in range(33):
        lms[i] = (0.35 + 0.3 * (i % 7) / 6, lms[i][1])
    return lms


def test_mask_covers_person_not_background():
    m = mask_mod.person_mask(_photo(), _landmarks())
    assert m is not None and m.dtype == np.uint8
    assert m[100, 150] == 1
    assert m[10, 10] == 0


def test_mask_degenerate_uniform_image_is_none():
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    img[:, :] = (128, 128, 128)
    assert mask_mod.person_mask(img, _landmarks()) is None


def test_mask_grabcut_failure_is_none(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("grabcut down")
    monkeypatch.setattr(cv2, "grabCut", boom)
    assert mask_mod.person_mask(_photo(), _landmarks()) is None


def test_mask_person_touching_edge():
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    img[:, :] = (128, 128, 128)
    img[60:160, 0:80] = (200, 40, 40)
    lms = [(0.1, 0.5)] * 33
    lms[11] = lms[12] = (0.05, 0.30)
    lms[23] = lms[24] = (0.25, 0.50)
    lms[27] = lms[28] = (0.05, 0.90)
    m = mask_mod.person_mask(img, lms)
    assert m is not None and m[100, 40] == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_mask.py -v`
Expected: FAIL with `ModuleNotFoundError: fitcheck_ml.mask`

- [ ] **Step 3: Implement `person_mask` in `fitcheck_ml/mask.py`**

Approach: rectangle from the landmark span padded by `_RECT_PAD_FRAC` on each side and clamped to the image; `cv2.grabCut(rgb, mask, rect, bgd, fgd, _GRABCUT_ITERS, cv2.GC_INIT_WITH_RECT)` on the RGB array; foreground = `mask` in `{cv2.GC_FGD, cv2.GC_PR_FGD}`; reject when the foreground fraction inside the rectangle is outside `[_FG_MIN, _FG_MAX]`; wrap the whole body in `try/except -> None`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_mask.py -v`
Expected: 4 PASS

- [ ] **Step 5: Commit**

```bash
git add fitcheck_ml/mask.py tests/test_mask.py
git commit -m "feat: grabcut person mask for garment bands"
```

### Task 2: Band boxes + masked pose bands

**Files:**
- Modify: `fitcheck_ml/pose.py`
- Test: `tests/test_pose.py`

**Interfaces:**
- Consumes: `mask.person_mask(rgb, landmarks)` from Task 1; the existing cached-landmarker detection in `pose.py`.
- Produces:
  - `pose.band_boxes(rgb: np.ndarray, landmarks: list) -> list[tuple[int, int, int, int]] | None` — `(y0, y1, x0, x1)` per band, the exact slices `bands_from_landmarks` uses today; `bands_from_landmarks` is rewritten on top of it and keeps its output shapes byte-identical.
  - `pose.person_masked_bands(rgb: np.ndarray, landmarker=None) -> list | None` — list of two `(N,3)` uint8 pixel clouds (masked person pixels per band); falls back to plain `bands_from_landmarks` crops when `person_mask` returns None; returns None when any cloud has fewer than 8 pixels or when detection fails. Never raises.

- [ ] **Step 1: Write the failing test** — append to `tests/test_pose.py`:

```python
import fitcheck_ml.mask as mask_mod


def test_band_boxes_match_crop_geometry():
    boxes = pose.band_boxes(_rgb(), _fake_landmarks())
    assert boxes == [(47, 100, 80, 219), (100, 192, 80, 219)]


def _red_blob_photo():
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    img[:, :] = (128, 128, 128)
    img[60:160, 100:200] = (200, 40, 40)
    return img


def test_person_masked_bands_drop_background():
    lm = SimpleNamespace(detect=lambda im: SimpleNamespace(
        pose_landmarks=[_fake_mediapipe_lms()]))
    bands = pose.person_masked_bands(_red_blob_photo(), landmarker=lm)
    assert bands is not None and len(bands) == 2
    for b in bands:
        assert b.ndim == 2 and b.shape[1] == 3
        assert np.mean(b == np.array([128, 128, 128])) < 0.1


def test_person_masked_bands_falls_back_when_mask_is_none(monkeypatch):
    lm = SimpleNamespace(detect=lambda im: SimpleNamespace(
        pose_landmarks=[_fake_mediapipe_lms()]))
    monkeypatch.setattr(mask_mod, "person_mask", lambda *a, **k: None)
    got = pose.person_masked_bands(_red_blob_photo(), landmarker=lm)
    want = pose.bands_from_landmarks(_red_blob_photo(), _fake_landmarks())
    assert [b.shape for b in got] == [b.shape for b in want]


def test_person_masked_bands_none_when_a_band_is_empty(monkeypatch):
    lm = SimpleNamespace(detect=lambda im: SimpleNamespace(
        pose_landmarks=[_fake_mediapipe_lms()]))

    def top_only(rgb, landmarks):
        m = np.zeros(rgb.shape[:2], dtype=np.uint8)
        m[60:100, :] = 1
        return m

    monkeypatch.setattr(mask_mod, "person_mask", top_only)
    assert pose.person_masked_bands(_red_blob_photo(), landmarker=lm) is None


def test_person_masked_bands_no_person_is_none():
    lm = SimpleNamespace(detect=lambda im: SimpleNamespace(pose_landmarks=[]))
    assert pose.person_masked_bands(_rgb(), landmarker=lm) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_pose.py -v`
Expected: the five new tests FAIL with `AttributeError: module 'fitcheck_ml.pose' has no attribute 'band_boxes'`

- [ ] **Step 3: Implement in `fitcheck_ml/pose.py`**

Approach: extract the slice arithmetic of `bands_from_landmarks` into `band_boxes` (same constants: shoulder/hip/ankle midlines, `pad_x = 0.08 * span`, `top_pad = 0.10 * (ankle - shoulder)`, >= 8 rows else None); `bands_from_landmarks` crops `rgb[y0:y1, x0:x1]` from the boxes. Factor detection into `_detect(rgb, landmarker) -> list[(x, y)] | None` (today's `person_bands` body, minus geometry); `person_bands` = `_detect` + `bands_from_landmarks`. `person_masked_bands` = `_detect` + `band_boxes` + `mask.person_mask`; per box, cloud = `rgb[y0:y1, x0:x1][mask[y0:y1, x0:x1] == 1]`; `< 8` pixels in any cloud -> None; mask None -> the plain crops; whole body wrapped in `try/except -> None`. Import as `from . import mask` so tests can monkeypatch the module attribute.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_pose.py -v`
Expected: all PASS (existing 12 + new 5)

- [ ] **Step 5: Commit**

```bash
git add fitcheck_ml/pose.py tests/test_pose.py
git commit -m "feat: masked pose bands via grabcut, crops as fallback"
```

### Task 3: Features accept pixel clouds

**Files:**
- Modify: `fitcheck_ml/features.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: Task 2's `(N,3)` uint8 clouds.
- Produces: `features.outfit_features(bands: list) -> dict` accepting `(H,W,3)` crops, `(H,W)` grayscale, and `(N,3)` uint8 clouds in any mix; same keys and semantics as today.

- [ ] **Step 1: Write the failing test** — append to `tests/test_features.py`:

```python
def test_outfit_features_accepts_pixel_clouds():
    img = _solid(100, 100, (120, 60, 30))
    assert outfit_features([img.reshape(-1, 3)]) == outfit_features([img])


def test_outfit_features_mixed_crop_and_cloud():
    top = _solid(100, 200, (200, 50, 50))
    bot = _solid(100, 200, (40, 40, 120))
    assert outfit_features([top, bot.reshape(-1, 3)]) == outfit_features([top, bot])


def test_outfit_features_grayscale_band_unchanged():
    gray = np.zeros((100, 100), dtype=np.uint8)
    gray[:, :] = 90
    assert outfit_features([gray]) == extract_features(gray)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_features.py -v`
Expected: the cloud tests FAIL (a `(N,3)` array is today read as grayscale via `_as_rgb`); grayscale test already passes.

- [ ] **Step 3: Implement in `fitcheck_ml/features.py`**

Approach: in `outfit_features`, per band: `b.ndim == 2 and b.shape[1] == 3` -> use as-is; otherwise `_as_rgb(b).reshape(-1, 3)`. Keep the empty-bands degenerate branch.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_features.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add fitcheck_ml/features.py tests/test_features.py
git commit -m "feat: outfit features accept masked pixel clouds"
```

### Task 4: Perceptual color-family merging

**Files:**
- Modify: `fitcheck_ml/features.py`
- Test: `tests/test_features.py` (add tests; every existing test stays green)

**Interfaces:**
- Consumes: the quantized-bin counts from `_pixel_stats`.
- Produces: `color_count` = number of merged color families carrying >= `_MIN_BIN_FRAC` of pixels; `palette` = up to 5 family representatives (mass-weighted mean of member bin centers, integer RGB), most-mass first. Pinned thresholds: `_NEUTRAL_S = 0.12`, `_NEUTRAL_V = 0.12` (saturation/value below which a color is a neutral), `_MERGE_HUE = 25.0` (degrees), `_MERGE_S = 0.15`, `_MERGE_V = 0.30` (value units 0-1). The rescue path (no bin >= 1% of pixels) keeps today's RGB-distance merge over the top-8 occupied bins unchanged.

- [ ] **Step 1: Write the failing test** — append to `tests/test_features.py`:

```python
def test_lighting_shading_of_one_color_counts_once():
    rng = np.random.default_rng(11)
    img = np.tile(np.array((210, 200, 185), dtype=np.float32), (200, 160, 1))
    img += rng.normal(0.0, 8.0, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    f = extract_features(img)
    assert f["color_count"] == 1
    assert len(f["palette"]) == 1


def test_three_garment_colors_stay_three():
    img = np.zeros((240, 200, 3), dtype=np.uint8)
    img[0:80] = (245, 245, 245)     # white tank
    img[80:160] = (235, 200, 200)   # skin arm
    img[160:240] = (150, 170, 210)  # light denim
    assert extract_features(img)["color_count"] <= 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_features.py -v`
Expected: the shading test FAILS (RGB-distance merge leaves several bins of one shaded color alive).

- [ ] **Step 3: Implement the merge in `fitcheck_ml/features.py`**

Approach: decode each significant bin's RGB center (as today), convert to HSV with `cv2.cvtColor` on a `(1, n, 3)` array; union-find over significant bins merging `i, j` when (both are neutral and `|v_i - v_j| <= _NEUTRAL_V`) or (hue distance <= `_MERGE_HUE` and `|s_i - s_j| <= _MERGE_S` and `|v_i - v_j| <= _MERGE_V`); family mass = summed bin counts; representative = mass-weighted mean of member centers rounded to int; `color_count` = families with mass >= `_MIN_BIN_FRAC * total`; palette = top-5 representatives by mass. Rescue path unchanged. Keep the `_MERGE_DIST` constant for the rescue path.

- [ ] **Step 4: Run the full feature suite**

Run: `.venv/bin/python -m pytest tests/test_features.py -v`
Expected: all PASS — in particular `test_muted_colorway_with_noise_is_not_too_many_colors` (<= 5), `test_distinct_colorful_outfit_still_counts_many_colors` (> 5), `test_palette_is_not_always_empty` (`palette[0] == (112, 48, 16)` for a solid color), and `test_noisy_multicolor_scene_counts_multiple_colors` (rescue path).

- [ ] **Step 5: Commit**

```bash
git add fitcheck_ml/features.py tests/test_features.py
git commit -m "feat: HSV color-family merging for honest color_count"
```

### Task 5: Wire masked bands into the rating path

**Files:**
- Modify: `backend/main.py`
- Test: `tests/test_backend.py`

**Interfaces:**
- Consumes: `pose.person_masked_bands(rgb)` from Task 2; `features.outfit_features` clouds support from Task 3.
- Produces: `run_pipeline` calls `bands_mod.garment_bands(rgb, pose_provider=pose.person_masked_bands)`; everything else in `run_pipeline` unchanged.

- [ ] **Step 1: Write the failing test** — append to `tests/test_backend.py`:

```python
def test_rate_uses_masked_person_pixels(monkeypatch):
    # masked path yields two muted clouds (white / dark, light-vs-dark contrast
    # so low_contrast cannot fire): cohesive, no issue flags
    rng = np.random.default_rng(5)

    def _band(base):
        b = np.tile(np.array(base, dtype=np.float32), (120, 80, 1))
        b += rng.normal(0.0, 6.0, b.shape)
        return np.clip(b, 0, 255).astype(np.uint8).reshape(-1, 3)

    clouds = [_band((235, 235, 230)), _band((60, 60, 60))]
    monkeypatch.setattr(pose, "person_masked_bands",
                        lambda rgb, landmarker=None: clouds)
    r = TestClient(app).post("/rate", files={"image": ("o.png", _png_bytes(), "image/png")})
    assert r.status_code == 200
    b = r.json()
    assert b["suggestions"] == ["Looks cohesive!"]
    assert b["rating"] >= 8
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_backend.py -v`
Expected: FAIL — today `run_pipeline` passes `pose.person_bands`, so the monkeypatched provider is never called and the solid upload rates through the fallback instead.

- [ ] **Step 3: Implement in `backend/main.py`**

One line: the `pose_provider` argument of `bands_mod.garment_bands` becomes `pose.person_masked_bands`. Update the module docstring's pipeline line to mention the mask.

- [ ] **Step 4: Run the backend suite**

Run: `.venv/bin/python -m pytest tests/test_backend.py -v`
Expected: all PASS — the four existing tests monkeypatch `pose._get_landmarker` to raise, and `person_masked_bands` must degrade to None through that same seam so they keep exercising the fallback path.

- [ ] **Step 5: Commit**

```bash
git add backend/main.py tests/test_backend.py
git commit -m "feat: rating path scores masked garment pixels"
```

### Task 6: Recalibrate constants on the six-photo gate

**Files:**
- Modify: `fitcheck_ml/cohesion.py`, `backend/suggestions.py` (constant values only)
- Modify: `docs/superpowers/plans/2026-12-18-rating-accuracy.md` (append "Gate evidence" section)

**Interfaces:**
- Consumes: Tasks 1-5 behavior; the six photos in `images/`.
- Produces: recalibrated values for `_SAT_MIN`, `_VAL_MIN`, `_HUE_FREE`, `_HUE_SPAN`, `_COUNT_FREE`, `_COUNT_STEP`, `_CONTRAST_FLOOR`, `_W_HUE`, `_W_COUNT`, `_W_CONTRAST` (cohesion.py) and `_MAX_COLORS`, `_MIN_CONTRAST`, `_CLASH_HUE` (suggestions.py), plus the Task 4 merge thresholds if the gate demands it. Formula shapes and the 0-10 map untouched.

- [ ] **Step 1: Capture the pre-recalibration gate table**

Run:

```bash
.venv/bin/python - <<'EOF'
import glob
from backend.main import run_pipeline

for path in sorted(glob.glob("images/*")):
    with open(path, "rb") as f:
        out = run_pipeline(f.read())
    print(f"{path}: rating={out['rating']} score={out['score']:.3f} {out['suggestions']}")
EOF
```

Record the six lines verbatim in the plan's "Gate evidence" section as "before".

- [ ] **Step 2: Tune constants until every spec success criterion holds**

Criteria (from the spec): images (2) no `too_many_colors` and rating >= 8; images (3) >= 7 with "Looks cohesive!" and a masked palette that shows garment colors (tan / white / blue), not wall greys; images (4) 5-7 with `color_clash` and no `too_many_colors`; baguette photo <= 4 with at least one flag; images (1) >= 7, or — if the graphic print drags it below 7 — add print dampening (a per-band hue-variance gate in `features.py` or `cohesion.py`) and record that decision. After each change re-run the Step 1 script.

- [ ] **Step 3: Keep the pinned behavior tests green**

Run: `.venv/bin/python -m pytest tests/test_cohesion.py tests/test_suggestions.py -v`
Expected: all PASS with unchanged test bodies — these pin behavior (muted mono >= 0.7, six saturated <= 0.5, dark-muted >= 0.9, analogous beats complementary), not constant values.

- [ ] **Step 4: Record the post-recalibration table and commit**

Re-run the Step 1 script, append the six lines as "after" plus any print-dampening decision to the plan's "Gate evidence" section, then:

```bash
git add fitcheck_ml/cohesion.py backend/suggestions.py fitcheck_ml/features.py \
        docs/superpowers/plans/2026-12-18-rating-accuracy.md
git commit -m "fix: recalibrate cohesion constants on the six-photo gate"
```

### Task 7: Crop-jitter stability and final verification

**Files:**
- Modify: `docs/superpowers/plans/2026-12-18-rating-accuracy.md` (append stability table)

**Interfaces:**
- Consumes: the finished rating path.
- Produces: evidence that every gate photo rates identically under crop jitter; a green suite.

- [ ] **Step 1: Run the jitter check**

```bash
.venv/bin/python - <<'EOF'
import glob
import cv2
import numpy as np
from backend.main import run_pipeline

rng = np.random.default_rng(0)
for path in sorted(glob.glob("images/*")):
    with open(path, "rb") as f:
        raw = f.read()
    base = run_pipeline(raw)["rating"]
    rgb = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    h, w = rgb.shape[:2]
    flips = 0
    for _ in range(5):
        dy0 = int(rng.integers(0, 0.03 * h)); dy1 = int(h - rng.integers(0, 0.03 * h))
        dx0 = int(rng.integers(0, 0.03 * w)); dx1 = int(w - rng.integers(0, 0.03 * w))
        crop = cv2.imencode(".jpg", rgb[dy0:dy1, dx0:dx1])[1].tobytes()
        if run_pipeline(crop)["rating"] != base:
            flips += 1
    print(f"{path}: base={base} flips={flips}")
EOF
```

Expected: `flips=0` for all six photos. Any flip: nudge the responsible constant (cohesion.py / suggestions.py / features.py thresholds), re-run this script and Task 6's criteria, and record the nudge in the plan.

- [ ] **Step 2: Full suite**

Run: `.venv/bin/python -m pytest tests/ -v`
Expected: all PASS (96 existing + new tests), no network.

- [ ] **Step 3: Record the stability table and commit**

Append the six lines to the plan's "Gate evidence" section, then:

```bash
git add docs/superpowers/plans/2026-12-18-rating-accuracy.md
git commit -m "docs: gate evidence for rating-accuracy change"
```

## Gate evidence

### Before (pre-recalibration, commits 479875c..c84923c: mask + masked bands + HSV families wired)

```
images/images (1).jpeg: rating=10 score=1.000 ['Looks cohesive!']
images/images (2).jpeg: rating=10 score=1.000 ['Looks cohesive!']
images/images (3).jpeg: rating=10 score=0.982 ['Looks cohesive!']
images/images (4).jpeg: rating=4 score=0.350 ['Tone down the color clash — keep at most two saturated colors and let a neutral carry the rest.', 'When in doubt, pair bold colors with neutrals (white, black, denim).']
images/images.jpeg: rating=10 score=1.000 ['Looks cohesive!']
images/woman-in-uncoordinated-clothing-holding-a-baguette-behind-her-back-ligueil-indre-et-loire-37-france-3FDMPWG.jpg: rating=4 score=0.425 ['Tone down the color clash — keep at most two saturated colors and let a neutral carry the rest.', 'When in doubt, pair bold colors with neutrals (white, black, denim).']
```

Spec criteria check: images (1) >=7 OK (10, no print dampening needed); images (2) >=8 no too_many_colors OK; images (3) >=7 cohesive OK (palette check pending); images (4) 5-7 FAIL (4, below band); baguette <=4 with flag OK (4, color_clash); identical ratings under crop jitter: Task 7.

### After (post-recalibration: bounded highlight + accessory merge clauses in fitcheck_ml/features.py; cohesion.py / suggestions.py constants untouched per ledger ruling)

```
images/images (1).jpeg: rating=10 score=1.000 ['Looks cohesive!']
images/images (2).jpeg: rating=10 score=1.000 ['Looks cohesive!']
images/images (3).jpeg: rating=10 score=0.981 ['Looks cohesive!']
images/images (4).jpeg: rating=5 score=0.500 ['Tone down the color clash — keep at most two saturated colors and let a neutral carry the rest.', 'When in doubt, pair bold colors with neutrals (white, black, denim).']
images/images.jpeg: rating=10 score=1.000 ['Looks cohesive!']
images/woman-in-uncoordinated-clothing-holding-a-baguette-behind-her-back-ligueil-indre-et-loire-37-france-3FDMPWG.jpg: rating=4 score=0.425 ['Tone down the color clash — keep at most two saturated colors and let a neutral carry the rest.', 'When in doubt, pair bold colors with neutrals (white, black, denim).']
```

Spec criteria check: images (1) >=7 OK (10) — print dampening NOT needed, no print-recognition code added; images (2) >=8 no too_many_colors OK (10); images (3) >=7 "Looks cohesive!" OK (10, 0.981 — 0.001 drift from before, rating and suggestion unchanged) and masked palette shows garment colors, not wall greys: pooled palette [(59,64,67), (195,208,208)] = jacket/jeans dark grey-blue family + white-tee light grey; band-level evidence (ledger ruling): taupe jacket (92,83,72), dark-blue jeans (49,63,72), wall excluded by mask overlay; images (4) 5-7 OK (5) with color_clash (yellow/gold accessory vs blue shirt+navy) and no too_many_colors — white tee highlight folds into the light-blue shirt family, tie base folds into the suspenders family, navy stays separate (count 5 -> 3); baguette <=4 with flag OK (4, color_clash; warm trio skin/orange/yellow stays three families — clause hue floor and value cap block the collapse); identical ratings under crop jitter: Task 7 (0 flips on all 11 photos).

Extra calibration photos (evidence pool, outside gate criteria): all five rate 10 / 1.000 "Looks cohesive!" (extra-01 street arcades, extra-02 stairs, extra-03 rainy day, extra-04 graphic tee, extra-05 colorful). Deferred observation for review: extra-05's masked garment bands are dark-maroon dominated, so the highlight clause folds its palette 2 -> 1; harmless at rating 10 but noted as the one photo where the clauses merge more aggressively than intended.

### Crop-jitter stability (Task 7: ±3% crop per draw, 5 draws per photo, JPEG re-encode, seed 0)

```
images/extra-01-street-arcades.jpg: base=10 flips=0
images/extra-02-street-stairs.jpg: base=10 flips=0
images/extra-03-rainy-day.jpg: base=10 flips=0
images/extra-04-graphic-tee.jpg: base=10 flips=0
images/extra-05-colorful.jpg: base=10 flips=0
images/images (1).jpeg: base=10 flips=0
images/images (2).jpeg: base=10 flips=0
images/images (3).jpeg: base=10 flips=0
images/images (4).jpeg: base=5 flips=0
images/images.jpeg: base=10 flips=0
images/woman-in-uncoordinated-clothing-holding-a-baguette-behind-her-back-ligueil-indre-et-loire-37-france-3FDMPWG.jpg: base=4 flips=0
```

Criterion "identical ratings under crop jitter": MET — 0 flips on all six gate photos (and all five extras). No constant nudge was needed. images (4) rated 5 on the base photo and on all five crops; the accessory clause's tightest margin (0.009 saturation on the tie↔yellow primary bin pair) never flipped a rating under any crop.
