# Fitcheck Feature Additions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add three contained features to Fitcheck — a local outfit-rating journal (History), two new deterministic tip types, and a category-aware outfit builder — without touching the rating score, the pair model, or the offline/privacy promise.

**Architecture:** Backend work reuses the wardrobe's SQLite + FastAPI-router pattern: a new `backend/history.py` (ratings table + router), an idempotent `category` column migration on `garments`, and two new issues in `backend/suggestions.py`. Frontend work adds two nav views (History, Outfit) to the existing Electron renderer, following the current view-switch contract and reusing `/combine` for outfit rating.

**Tech Stack:** Python 3.12 (FastAPI, stdlib `sqlite3`, NumPy/Pillow/OpenCV via existing modules), pytest (backend); Electron + vanilla-JS renderer with node smoke harnesses (frontend).

**Spec:** `docs/superpowers/specs/2026-12-22-feature-additions-design.md`

## Global Constraints

- The rating score, the 0–10 map, and `fitcheck_ml.cohesion.score_cohesion` are **unchanged**. New tips never move a rating.
- No runtime network. All storage stays under `~/Library/Application Support/fitcheck` (override `FITCHECK_WARDROBE_DIR`), read at call time so tests can monkeypatch it per test.
- No new dependencies. No pair-model retrain; `models/compat.keras` stays out of the runtime path.
- Preserve every existing element ID, view contract, and smoke-test pin. Nav buttons are pinned **by id** in the smokes (`btnIds = ["nav-rate", "nav-wardrobe", "nav-combine"]`), so new buttons are appended after the existing three — never reordered or removed.
- **Do not reset or overwrite the uncommitted Electron backend-relay work** in the working tree (`electron/backend_lifecycle.js`, `backend_relay.js`, `backend_stream.js`, `smoke_relay*.js`, and the relay edits inside `main.js`, `preload.js`, `renderer/*`, and the modified smokes). Build on top of the current working tree; work **in place on `main`, no worktree** (a worktree would strand that uncommitted work).
- Backend tests run with `.venv/bin/python -m pytest tests/ -v`, never touching the network: pose is monkeypatched to fail fast (`pose._get_landmarker` raises) and garment capture is faked where the real pipeline would load rembg/TensorFlow.
- Frontend thumbnails use the CSP-safe fetch→blob→object-URL path (CSP `img-src` is `'self' data: blob:`; a direct `http://127.0.0.1` src is blocked).
- Every new failure path degrades softly with a visible status-line note — never a 500, never a silent state change.
- Smoke harnesses run with `cd electron && ./node_modules/.bin/electron smoke_<name>.js` (exit 0 = all checks pass, 1 = at least one failure).

## Review Focus

The five failure modes most likely to bite a person using this software, each pinned by a test in the owning task:

1. A photo that **fails to rate** (empty/corrupt upload) must NOT create a History row — the journal records only successful ratings. → Task 1
2. A **History save failure** (disk/permissions) must not fail the rating — the rating is the primary output; journaling is best-effort. → Task 1
3. A **pre-existing wardrobe database** (no `category` column) must gain the column on next launch with no data loss and no crash. → Task 4
4. The **new tips must not fire on harmonious or dark-muted palettes** — the existing palette tests and the six-photo gate stay clean. → Task 3
5. The **Outfit view blocks rating below 2 selections** (button disabled AND the handler warns without making a request — the same gate shape as Combine's Review Focus #5). → Task 5

---

### Task 1: History backend — store, endpoints, and journal-on-/rate

**Files:**
- Create: `backend/history.py`
- Modify: `backend/main.py` (include the history router; journal a rating after a successful `/rate`)
- Modify: `README.md` (endpoint table rows for the three history routes)
- Test: `tests/test_history.py`

**Interfaces:**
- Consumes: nothing from earlier tasks. Mirrors `backend/wardrobe.py`'s storage pattern exactly (same env seam, same lazy-init, same per-call connection): `from backend.wardrobe import _connect, _data_dir` — one `_connect` seam, per the spec's storage constraint. No circular imports (wardrobe does not import history).
- Produces (Task 2's renderer relies on these names/shapes):
  - `history.init_db() -> None` — creates `<data dir>/history/` and the `ratings` table (idempotent).
  - `history.save_rating(photo_bytes: bytes, source_name: str | None, result: dict) -> dict` — stores one row + `{id}_original.{ext}` photo; returns the API row dict; **raises** on failure (the `/rate` caller catches).
  - `history.list_history() -> list[dict]` — **newest first**; each dict: `id`, `rating`, `suggestions` (JSON-parsed list), `created_at`, `has_photo` (bool). `score` is stored but not exposed (the spec pins the GET shape without it).
  - `history.get_image(id: int) -> bytes | None` — stored photo bytes; `None` on unknown id or missing file.
  - `history.delete_history(id: int) -> bool` — removes row + photo file; `False` on unknown id.
  - `history.router` — FastAPI `APIRouter`: `GET /history`, `GET /history/{item_id}/image`, `DELETE /history/{item_id}`.

- [ ] **Step 1: Write the failing tests** (`tests/test_history.py`)

Follow `tests/test_wardrobe.py`'s shape (monkeypatch `FITCHECK_WARDROBE_DIR` to `tmp_path`, import the store as `store`) plus `tests/test_backend.py`'s `_no_pose` helper for the `/rate` tests:

```python
import io

import backend.history as store
from fastapi.testclient import TestClient
from PIL import Image

import fitcheck_ml.pose as pose
from backend.main import app


def _png():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (120, 60, 30)).save(buf, "PNG")
    return buf.getvalue()


def _no_pose(monkeypatch):
    def boom():
        raise RuntimeError("pose unavailable in tests")
    monkeypatch.setattr(pose, "_get_landmarker", boom)


def test_save_list_image_delete_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    row = store.save_rating(_png(), "o.png", {"score": 0.8, "rating": 8, "suggestions": ["Looks cohesive!"]})
    assert row["rating"] == 8 and row["suggestions"] == ["Looks cohesive!"]
    assert row["has_photo"] is True
    items = store.list_history()
    assert len(items) == 1 and items[0]["id"] == row["id"]
    assert store.get_image(row["id"]) == _png()
    assert store.delete_history(row["id"]) is True
    assert store.list_history() == []


def test_list_newest_first(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    a = store.save_rating(_png(), "a.png", {"score": 0.5, "rating": 5, "suggestions": ["t"]})
    b = store.save_rating(_png(), "b.png", {"score": 0.9, "rating": 9, "suggestions": ["t"]})
    assert [it["id"] for it in store.list_history()] == [b["id"], a["id"]]


def test_rate_journals_the_rating(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    _no_pose(monkeypatch)
    c = TestClient(app)
    r = c.post("/rate", files={"image": ("o.png", _png(), "image/png")})
    assert r.status_code == 200
    items = c.get("/history").json()["items"]
    assert len(items) == 1
    assert items[0]["rating"] == r.json()["rating"]
    assert items[0]["has_photo"] is True


def test_failed_rate_does_not_journal(monkeypatch, tmp_path):   # Review Focus #1
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    _no_pose(monkeypatch)
    c = TestClient(app)
    r = c.post("/rate", files={"image": ("bad.png", b"not-an-image", "image/png")})
    assert 400 <= r.status_code < 500
    assert c.get("/history").json()["items"] == []


def test_save_failure_does_not_break_rating(monkeypatch, tmp_path):   # Review Focus #2
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    _no_pose(monkeypatch)
    def boom(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(store, "save_rating", boom)
    r = TestClient(app).post("/rate", files={"image": ("o.png", _png(), "image/png")})
    assert r.status_code == 200


def test_unknown_id_404(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    c = TestClient(app)
    assert c.get("/history/999/image").status_code == 404
    assert c.delete("/history/999").status_code == 404


def test_init_db_idempotent(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    store.init_db(); store.init_db()
    assert (tmp_path / "fitcheck.db").exists()
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_history.py -v`
Expected: FAIL — `backend.history` does not exist yet.

- [ ] **Step 3: Implement `backend/history.py`**

Mirror `backend/wardrobe.py` structure-for-structure (`_data_dir`/`_connect` imported from wardrobe, `init_db()`, `_row_to_dict`, router at the bottom). Approach notes for the parts the signature does not pin:

- `_SCHEMA`: `CREATE TABLE IF NOT EXISTS ratings (id INTEGER PRIMARY KEY AUTOINCREMENT, photo_path TEXT, score REAL, rating INTEGER, suggestions TEXT, created_at TEXT)`. `suggestions` stored as `json.dumps(list)`, parsed back in `_row_to_dict`.
- `init_db()` also creates `<data dir>/history/` (`mkdir(parents=True, exist_ok=True)`), mirroring wardrobe's `garments/` dir.
- `save_rating`: insert the row first (id from `lastrowid`), write the photo to `<data dir>/history/{id}_original.{ext}`, then `UPDATE` the row's `photo_path` — same insert-then-fill pattern as `add_garment`. Extension from `Path(source_name).suffix.lstrip(".").lower()` when `source_name` is given and the suffix is in `("jpg", "jpeg", "png")`; otherwise default `jpg` (the `/rate` UI only offers jpeg/png; this keeps the route total). `created_at` is `datetime.now(timezone.utc).isoformat()`.
- `list_history`: `SELECT * FROM ratings ORDER BY id DESC`. `_row_to_dict` returns `{"id", "rating", "suggestions": json.loads(...), "created_at", "has_photo": photo_path is not None and Path(photo_path).exists()}` — the file-existence check mirrors `get_image`'s never-500 contract.
- `get_image` / `delete_history`: same shape as wardrobe's (return `None`/`False` on unknown or missing; never raise).
- `router`: `GET /history` → `{"items": list_history()}`; `GET /history/{item_id}/image` → `Response` with media type from the stored extension (`image/png` for `.png`, else `image/jpeg` — mirror `_original_media_type`), **404** on unknown id (`"history entry not found"`) or missing file (`"image file is missing"`); `DELETE /history/{item_id}` → `{"deleted": True}`, **404** on unknown id. (Spec writes `?kind=original`, but there is exactly one photo per entry — no `kind` param; noted as a deliberate simplification.)

- [ ] **Step 4: Wire it into `backend/main.py`**

- Add `from backend import history` and `app.include_router(history.router)` next to the wardrobe router include.
- In the `/rate` handler, restructure so the rating is computed first, then journaling is best-effort — a save failure never fails the request:

```python
    try:
        result = run_pipeline(data)
    except InvalidUploadError:
        raise HTTPException(status_code=400, detail="upload is not a valid image")
    try:
        history.save_rating(data, image.filename, result)
    except Exception:
        pass  # journaling is best-effort; the rating is the primary output
    return result
```

- [ ] **Step 5: Update the README endpoint table**

Add three rows to the "Endpoints at a glance" table: `GET /history` (list rated outfits, newest first), `GET /history/{id}/image` (stored photo bytes), `DELETE /history/{id}` (remove a journal entry — row + photo). One sentence in the intro or "Wardrobe & combine" section: rated photos are journaled locally in the History view.

- [ ] **Step 6: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_history.py tests/test_backend.py -v`
Expected: PASS (all 7 new + all pre-existing backend tests).

- [ ] **Step 7: Commit**

```bash
git add backend/history.py backend/main.py tests/test_history.py README.md
git commit -m "feat: outfit journal — persist ratings and expose /history"
```

---

### Task 2: History view (frontend)

**Files:**
- Modify: `electron/renderer/index.html` (nav button + `view-history` section)
- Modify: `electron/renderer/renderer.js` (view wiring + load/render/delete; generalize `loadThumb` to take a URL)
- Modify: `electron/renderer/styles.css` (reuse existing tokens; minimal additions only)
- Test: `electron/smoke_history.js` (new)

**Interfaces:**
- Consumes: Task 1's `GET /history` (`{"items": [{id, rating, suggestions, created_at, has_photo}]}`), `GET /history/{item_id}/image` (photo bytes), `DELETE /history/{item_id}`.
- Produces (pinned by the smoke harness): element ids `nav-history`, `view-history`, `history-grid`, `history-empty`; renderer functions `loadHistory()`, `renderHistory(items)`, `deleteHistoryEntry(item)`; `window.switchView("history")` works.

**Approach:** Follow the Wardrobe view's exact shape — a nav button with `aria-pressed` + `data-view`, a hidden `<section>`, a `viewLoaders` entry, a card grid with blob: thumbnails, a confirm-before-remove, an empty state, and an error status on failed load. The History card shows the photo thumbnail, the rating as a number (e.g. "8/10"), the date, and the tips.

- [ ] **Step 1: Add the markup** to `electron/renderer/index.html`

- In `#view-nav`, after `nav-combine`, add:
  `<button id="nav-history" data-view="history" type="button" aria-pressed="false">History</button>`
- Add a sibling section after `#view-combine`:
  `<section id="view-history" class="wardrobe-view" hidden>` containing `<div id="history-grid" class="garment-grid"></div>` and `<p id="history-empty" class="garment-empty" hidden>No rated outfits yet — rate a photo to start your journal.</p>`

- [ ] **Step 2: Write the smoke harness** `electron/smoke_history.js`

Follow `smoke_wardrobe.js`'s shape exactly: hidden `BrowserWindow`, real page + preload, `ipcMain.handle("backend-state", …)`, relay `win.webContents.send("backend-ready", 4321)`, stub `window.fetch` in-page, run an async `PAGE_SCRIPT` via `executeJavaScript`, report `{name, pass, detail}`, exit 0/1. Pin at least:

- `#nav-history` exists inside `#view-nav` with `aria-pressed` + `data-view="history"`; clicking it shows `#view-history` and hides `#view-rate`, and `aria-pressed` follows.
- Switching to History with a stubbed empty response shows `#history-empty` (not silent) and updates the status line.
- A stubbed `/history` response with one item renders a card carrying `data-history-id`, a `blob:` thumbnail, the rating number, and a Remove button; removing (confirm stubbed) issues `DELETE` and confirms in status.
- A failed `/history` load lands in the status line as an error — never silent.

- [ ] **Step 3: Run the harness to verify it fails**

Run: `cd electron && ./node_modules/.bin/electron smoke_history.js`
Expected: exit 1 — `nav-history`/`view-history` don't exist yet.

- [ ] **Step 4: Wire the view** in `electron/renderer/renderer.js`

- Add `history: document.getElementById("view-history")` to `viewSections`, `history: document.getElementById("nav-history")` to `viewButtons`, and `history: loadHistory` to `viewLoaders`.
- Generalize `loadThumb(id, imgEl, noPreviewEl, gen)` → `loadThumb(url, imgEl, noPreviewEl, gen)`: the first argument becomes the full fetch URL; update the two existing call sites (wardrobe cards, combine tiles) to pass their current URLs. Behavior is identical — the smokes pin the `blob:` src, not the signature.
- Implement `loadHistory()` (fetch `/history`, `renderHistory(items)`, status names the count or the empty state, error status on failure — mirror `loadGarments` including `cappedDetail` and the `port === null` → `engineNotReady()` gate).
- Implement `renderHistory(items)` (build cards mirroring `renderGarments`: `data-history-id`, blob: thumbnail via `loadThumb` with the `/history/{id}/image` URL and the shared `thumbGen` guard, rating number, date, tips list, a Remove button) and `deleteHistoryEntry(item)` (confirm → `DELETE /history/{id}` → reload → status confirms — mirror `deleteGarment`).
- Date rendering: `new Date(created_at).toLocaleDateString()` is fine; exact format is free.

- [ ] **Step 5: Minimal styles** in `electron/renderer/styles.css`

Reuse `.garment-card`, `.garment-thumb`, `.garment-label`, `.garment-grid`, `.garment-empty` classes for the History cards; add at most one new class for the meta row (rating + date) if the existing tokens don't cover it. No redesign.

- [ ] **Step 6: Run the harness to verify it passes**

Run: `cd electron && ./node_modules/.bin/electron smoke_history.js`
Expected: exit 0, all checks `ok`.

- [ ] **Step 7: Confirm no existing smoke regressions**

Run: `cd electron && ./node_modules/.bin/electron smoke_flow.js && ./node_modules/.bin/electron smoke_wardrobe.js && ./node_modules/.bin/electron smoke_combine.js`
Expected: all exit 0 — the three original nav buttons keep their positions and ids, so the pre-existing pins still hold.

- [ ] **Step 8: Commit**

```bash
git add electron/renderer/index.html electron/renderer/renderer.js electron/renderer/styles.css electron/smoke_history.js
git commit -m "feat: History view — browse and prune your outfit journal"
```

---

### Task 3: More tip types (backend)

**Files:**
- Modify: `backend/suggestions.py`
- Test: `tests/test_suggestions.py`

**Interfaces:**
- Consumes: the palette/features dicts `detect_issues` already receives, and the existing `fitcheck_ml.cohesion._is_vivid` helper (saturation ≥ 0.35 and `max(rgb)/255` ≥ 0.40), already imported.
- Produces: two new members of the `ISSUES` tuple — `no_neutral` and `vivid_clutter` — each with a `_TEMPLATES` entry; `detect_issues` flags them; `suggest` maps them to tips. The score formula and the ≤3 tip budget are unchanged.

**Refinement (builder call, within the spec's intent):** the spec says "three or more vivid palette colors" for `vivid_clutter`, but the existing `test_analogous_palette_does_not_clash` contract has exactly three vivid warm colors (red/orange/amber + cream) that are legitimately cohesive — firing there would be a false flag, which the spec's own verification forbids ("no new false flags on the gate photos"). So `vivid_clutter` fires at **4+** vivid palette colors; the tip copy stays verbatim from the spec ("three or more" remains true of four). `no_neutral` stays at "2+ vivid and no neutral."

- [ ] **Step 1: Write the failing tests** (append to `tests/test_suggestions.py`)

```python
def test_no_neutral_fires_on_all_vivid():
    # red/orange are vivid and hue-close (no clash); neither is a neutral.
    feats = {"brightness": 120.0, "saturation": 0.8, "contrast": 0.5,
             "color_count": 2,
             "palette": [(255, 0, 0), (255, 128, 0)]}
    assert detect_issues(feats) == ["no_neutral"]


def test_no_neutral_silent_when_a_neutral_exists():
    feats = {"brightness": 120.0, "saturation": 0.6, "contrast": 0.5,
             "color_count": 3,
             "palette": [(255, 0, 0), (255, 128, 0), (235, 230, 220)]}
    assert detect_issues(feats) == []


def test_vivid_clutter_fires_on_four_plus():
    feats = {"brightness": 120.0, "saturation": 0.8, "contrast": 0.5,
             "color_count": 4,
             "palette": [(255, 0, 0), (0, 255, 0), (255, 255, 0), (0, 0, 255)]}
    assert "vivid_clutter" in detect_issues(feats)


def test_vivid_clutter_silent_on_three_vivid():
    # the analogous-palette contract: three vivid warm colors is cohesive,
    # not clutter (test_analogous_palette_does_not_clash pins the same set).
    feats = {"brightness": 120.0, "saturation": 0.6, "contrast": 0.5,
             "color_count": 4,
             "palette": [(255, 0, 0), (255, 128, 0), (230, 180, 90), (235, 230, 220)]}
    assert "vivid_clutter" not in detect_issues(feats)


def test_new_flags_stay_silent_on_gate_palette():
    # Review Focus #4: images(3) — the dark muted mono palette of the
    # six-photo gate. No new issue may fire on it.
    feats = {"brightness": 89.0, "saturation": 0.28, "contrast": 0.28,
             "color_count": 2,
             "palette": [(80, 80, 80), (80, 80, 48), (112, 112, 112),
                         (48, 48, 48), (16, 48, 48)]}
    assert detect_issues(feats) == []


def test_suggest_maps_new_issues():
    out = suggest(["no_neutral", "vivid_clutter"])
    assert 2 <= len(out) <= 3 and all(s.strip() for s in out)
    assert out == ["Bold colors with no neutral to anchor them — add white, "
                   "black, or denim somewhere.",
                   "Three or more bold colors are competing — pick one hero "
                   "color and let the rest support it."]
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_suggestions.py -v`
Expected: FAIL — `no_neutral` / `vivid_clutter` are not in `ISSUES` yet.

- [ ] **Step 3: Record the six-photo gate BEFORE the change**

The gate photos live in `images/` (`images.jpeg`, `images (1).jpeg` … `images (4).jpeg`). Run on this machine (the pose asset is cached; the pipeline is offline):

```bash
.venv/bin/python -c "
from pathlib import Path
from backend.main import run_pipeline
for p in sorted(Path('images').glob('images*')):
    r = run_pipeline(p.read_bytes())
    print(p.name, r['rating'], r['suggestions'])
" > /private/var/folders/7y/1ns_lb1j4mjg4h_qxpjvg8cm0000gn/T/opencode/fitcheck-gate-before.txt
```

- [ ] **Step 4: Implement in `backend/suggestions.py`**

- Extend `ISSUES` to `("color_clash", "low_contrast", "too_many_colors", "no_neutral", "vivid_clutter")` — the existing three keep their positions (canonical order), the new two append.
- Add `_TEMPLATES` entries (verbatim from the spec):
  - `no_neutral`: `"Bold colors with no neutral to anchor them — add white, black, or denim somewhere."`
  - `vivid_clutter`: `"Three or more bold colors are competing — pick one hero color and let the rest support it."`
- In `detect_issues`, compute the vivid list once — `vivid = [rgb for rgb in features.get("palette") or [] if _is_vivid(rgb)]` — and reuse it for the existing clash check plus the two new flags: `no_neutral` when `len(vivid) >= 2 and len(vivid) == len(features.get("palette") or [])`; `vivid_clutter` when `len(vivid) >= 4`. Do not change `score_cohesion`, any scoring constant, or the `_MAX_COLORS`/`_MIN_CONTRAST`/`_CLASH_HUE` rules.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_suggestions.py tests/test_cohesion.py -v`
Expected: PASS — including the three pre-existing suggestion tests and the cohesion gate tests (no regression).

- [ ] **Step 6: Re-run the gate and diff**

Re-run the Step 3 command into `fitcheck-gate-after.txt` and diff:

```bash
diff /private/var/folders/7y/1ns_lb1j4mjg4h_qxpjvg8cm0000gn/T/opencode/fitcheck-gate-before.txt \
     /private/var/folders/7y/1ns_lb1j4mjg4h_qxpjvg8cm0000gn/T/opencode/fitcheck-gate-after.txt
```

Expected: **ratings identical**; `images (3).jpeg` still shows `Looks cohesive!`; no new flags anywhere. (Scores are structurally untouched — this is the evidence the spec asks for.)

- [ ] **Step 7: Commit**

```bash
git add backend/suggestions.py tests/test_suggestions.py
git commit -m "feat: two more tip types — no_neutral and vivid_clutter"
```

---

### Task 4: Outfit builder backend — category column + migration

**Files:**
- Modify: `backend/wardrobe.py` (schema migration, `category` on upload/list/row-shaping)
- Test: `tests/test_wardrobe.py`, `tests/test_garment_api.py`

**Interfaces:**
- Consumes: the existing garments store and `/garments` routes.
- Produces (Task 5's renderer relies on these shapes):
  - `wardrobe._CATEGORIES = ("top", "bottom", "shoes", "outerwear", "accessory")` — the known set; anything else (or empty) is stored as `None`.
  - `garments.category` column (nullable TEXT), migrated idempotently for existing databases.
  - `_row_to_dict` now includes `"category": row["category"]` (so `add_garment`, `list_garments`, `get_garment` all agree).
  - `add_garment(..., category: str | None = None)` — keyword param appended after `embedding`.
  - `POST /garments` accepts an optional `category` form field.
- **No rating endpoint changes** — `/combine` is untouched; the Outfit view rates through it.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_wardrobe.py`:

```python
def test_category_migration_adds_column_without_data_loss(monkeypatch, tmp_path):
    # Review Focus #3: a pre-existing DB has no category column; init_db must
    # add it and leave existing rows intact.
    import sqlite3
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    db = sqlite3.connect(tmp_path / "fitcheck.db")
    db.execute("""CREATE TABLE garments (
        id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT, photo_path TEXT,
        cutout_path TEXT, palette TEXT, brightness REAL, saturation REAL,
        contrast REAL, color_count INTEGER, embedding BLOB, created_at TEXT)""")
    db.execute("INSERT INTO garments (label, palette, brightness, saturation, "
               "contrast, color_count, created_at) "
               "VALUES ('old tee', '[[200,30,30]]', 1.0, 0.5, 0.4, 1, "
               "'2026-01-01T00:00:00')")
    db.commit(); db.close()
    store.init_db()
    items = store.list_garments()
    assert items[0]["label"] == "old tee"
    assert items[0]["category"] is None


def test_category_validation(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    row = store.add_garment(None, "g.png", _png(), _rgba(), _FEATS, None,
                            category="top")
    assert row["category"] == "top"
    row2 = store.add_garment(None, "h.png", _png(), _rgba(), _FEATS, None,
                             category="hat")   # not in the known set
    assert row2["category"] is None
    row3 = store.add_garment(None, "i.png", _png(), _rgba(), _FEATS, None)
    assert row3["category"] is None
```

Append to `tests/test_garment_api.py` (reuse its `_fake_capture` / `_png`):

```python
def test_upload_with_category_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    _fake_capture(monkeypatch)
    c = TestClient(app)
    r = c.post("/garments", files={"image": ("tee.png", _png(), "image/png")},
               data={"label": "red tee", "category": "top"})
    assert r.status_code == 200
    assert r.json()["item"]["category"] == "top"
    assert c.get("/garments").json()["items"][0]["category"] == "top"


def test_unknown_category_stored_as_none(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    _fake_capture(monkeypatch)
    c = TestClient(app)
    r = c.post("/garments", files={"image": ("tee.png", _png(), "image/png")},
               data={"category": "hat"})   # not in the known set
    assert r.status_code == 200
    assert r.json()["item"]["category"] is None
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_wardrobe.py::test_category_migration_adds_column_without_data_loss tests/test_wardrobe.py::test_category_validation tests/test_garment_api.py::test_upload_with_category_roundtrip tests/test_garment_api.py::test_unknown_category_stored_as_none -v`
Expected: FAIL — no `category` column / not in the row dict yet.

- [ ] **Step 3: Implement the migration + category in `backend/wardrobe.py`**

- Add `_CATEGORIES = ("top", "bottom", "shoes", "outerwear", "accessory")`.
- Add `category TEXT` to `_SCHEMA` (for fresh DBs) **and** an idempotent migration in `init_db()`: after `CREATE TABLE IF NOT EXISTS`, inspect `PRAGMA table_info(garments)`; if `category` is absent, `ALTER TABLE garments ADD COLUMN category TEXT`. This is what makes existing installs upgrade without data loss (Review Focus #3). Both paths are idempotent: a fresh DB gets the column from the schema and skips the ALTER; an old DB gets it from the ALTER.
- `add_garment(...)` gains `category: str | None = None` (after `embedding`); store `category if category in _CATEGORIES else None`; the INSERT gains the column.
- `_row_to_dict` adds `"category": row["category"]`.
- The `/garments` upload route reads `category: str | None = Form(None)` and passes it through (validation/normalization lives in the store, so a bad value never 500s).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_wardrobe.py tests/test_garment_api.py tests/test_combine_api.py -v`
Expected: PASS — new tests + all pre-existing wardrobe/garment/combine tests. (Existing tests assert via key access, not whole-dict equality, so the extra row key is safe — `test_add_list_roundtrip`'s `list_garments() == [row]` still holds because both sides go through `_row_to_dict`.)

- [ ] **Step 5: Commit**

```bash
git add backend/wardrobe.py tests/test_wardrobe.py tests/test_garment_api.py
git commit -m "feat: garments carry a category (with an idempotent migration)"
```

---

### Task 5: Outfit view (frontend) + full-suite verification

**Files:**
- Modify: `electron/renderer/index.html` (nav button + `view-outfit` section + a category selector in the wardrobe toolbar)
- Modify: `electron/renderer/renderer.js` (category on add, badges, outfit grouping + selection + rate)
- Modify: `electron/renderer/styles.css` (minimal token reuse)
- Modify: `README.md` (category note in "Wardrobe & combine")
- Test: `electron/smoke_outfit.js` (new)

**Interfaces:**
- Consumes: Task 4's `GET /garments` items (now with `category`) and the existing `POST /combine` (`{"ids": [int, ...]}`, ≥2).
- Produces (pinned by the smoke harness): element ids `nav-outfit`, `view-outfit`, `outfit-rows`, `outfit-empty`, `outfit-rate`, `outfit-result`, `outfit-ring-fill`, `outfit-rating-value`, `outfit-rating-label`, `outfit-suggestions`, `outfit-note`, `garment-category` (the wardrobe toolbar selector); renderer functions `loadOutfitItems()`, `renderOutfitRows(items)`, `updateOutfitButton()`, `rateOutfit()`; `window.outfitSelection` exposed (mirroring `window.combineSelection`); garment cards show a category badge when set.

**Approach:** The Outfit view renders garments as rows grouped by category (`top`, `bottom`, `shoes`, `outerwear`, `accessory`, then an "Other" row for `category=None`). Each piece is a selectable tile — checkbox semantics like Combine's, but organized by category. "Rate outfit" POSTs `/combine` with the selection and renders through a shared result renderer. The wardrobe toolbar gains a `<select id="garment-category">` whose value rides along on add.

- [ ] **Step 1: Add the markup** to `electron/renderer/index.html`

- In `#view-nav`, after `nav-history`, add `<button id="nav-outfit" data-view="outfit" type="button" aria-pressed="false">Outfit</button>`.
- Add `<section id="view-outfit" class="combine-view" hidden>` containing `<div id="outfit-rows"></div>`, `<p id="outfit-empty" class="garment-empty" hidden>No garments yet — add one in the Wardrobe view first.</p>`, `<button id="outfit-rate" type="button" disabled>Rate outfit</button>`, and a result section mirroring `#combine-result`'s markup with the `outfit-` ids above (ring SVG + rating label + suggestions `<ul>` + note `<p>`).
- In the wardrobe toolbar, add `<select id="garment-category" aria-label="Garment category">` with options for the five categories plus "Unspecified" (value `""`), placed before the `add-garment` button.

- [ ] **Step 2: Write the smoke harness** `electron/smoke_outfit.js`

Follow `smoke_wardrobe.js`/`smoke_combine.js`'s shape (hidden window, relayed fake port, stubbed `window.fetch`, in-page `PAGE_SCRIPT`). Pin at least:

- `#nav-outfit` exists with `aria-pressed` + `data-view="outfit"`; clicking shows `#view-outfit` and hides the others; `aria-pressed` follows.
- With no garments (stubbed empty `/garments`), `#outfit-empty` is visible (not silent).
- Stubbed garments spanning two categories render grouped rows with the category headings; `#garment-category` exists with the five category options + Unspecified.
- Selecting 2 tiles enables `#outfit-rate`; selecting <2 keeps it disabled and the handler refuses without fetching (Review Focus #5); `window.outfitSelection` reflects the checked ids.
- "Rate outfit" with 2 selected stubs a `/combine` response and renders a rating + tips in `#outfit-result`; a failed combine lands in the status as an error and hides the result.

- [ ] **Step 3: Run the harness to verify it fails**

Run: `cd electron && ./node_modules/.bin/electron smoke_outfit.js`
Expected: exit 1 — the view doesn't exist yet.

- [ ] **Step 4: Wire the view** in `electron/renderer/renderer.js`

- Add `outfit` to `viewSections` / `viewButtons` / `viewLoaders` (`outfit: loadOutfitItems`).
- `addGarment` reads `garment-category.value` and appends it to the form when non-empty (the form field name is `category`, matching Task 4's route).
- `renderGarments` shows a category badge on each card when `item.category` is set (small chip, e.g. `<span class="garment-category">top</span>`).
- Extract the combine result renderer into a shared function `renderRatingResult(payload, els)` taking the element bundle (ring fill, rating value, rating label, suggestions list, note, section); `renderCombineResult(payload)` becomes a thin wrapper over it — `window.renderCombineResult`'s export and behavior are unchanged (the smoke pins them).
- Implement `loadOutfitItems()` (fetch `/garments` — same error/status shape as `loadCombineItems`), `renderOutfitRows(items)` (group by category in the fixed order above, "Other" for `None`; cards mirror the combine tile pattern: `<label>` wrapping thumb + label + checkbox, `data-garment-id`; checkbox change → `updateOutfitSelection()` mirroring `updateCombineSelection()`; per-category empty rows are omitted, the whole-view empty state shows when there are no garments), `updateOutfitButton()` (disabled below 2 selections), and `rateOutfit()` (mirror `rateCombine`: busy guard, <2 guard that warns and makes no request, `port === null` → `engineNotReady()`, POST `/combine` with the selected ids, render via `renderRatingResult` with the outfit bundle, status announces the rating, error path hides the result and caps the message).
- Reuse the `thumbGen` thumbnail guard and the blob lifecycle for outfit tiles.

- [ ] **Step 5: Minimal styles** in `electron/renderer/styles.css`

Reuse `.garment-card`/`.garment-thumb`/`.combine-item`-family tokens for the outfit tiles; add at most one class for the category chip (shared with the wardrobe badge) and one for the group headings. No redesign.

- [ ] **Step 6: Run the harness to verify it passes**

Run: `cd electron && ./node_modules/.bin/electron smoke_outfit.js`
Expected: exit 0, all checks `ok`.

- [ ] **Step 7: Full-suite verification (no regressions)**

Run: `.venv/bin/python -m pytest tests/ -v`
Expected: PASS — all backend suites, including the new history/tips/category tests.

Run every smoke harness in `electron/`:

```bash
cd electron
for f in smoke_*.js; do ./node_modules/.bin/electron "$f" || { echo "FAILED: $f"; exit 1; }; done
```

Expected: all exit 0 — `smoke_flow.js`, `smoke_wardrobe.js`, `smoke_combine.js`, `smoke_theme.js`, `smoke_fluid.js`, `smoke_motion.js`, `smoke_ready.js`, `smoke_drop.js`, `smoke_consistency.js`, `smoke_contrast.js`, `smoke_relay.js`, `smoke_relay_wiring.js`, plus the new `smoke_history.js` / `smoke_outfit.js`.

- [ ] **Step 8: README note + commit**

Add one sentence to "Wardrobe & combine": garments can carry an optional category (top/bottom/shoes/outerwear/accessory), and the Outfit view groups the wardrobe by category and rates a selection through the same combine path.

```bash
git add electron/renderer/index.html electron/renderer/renderer.js electron/renderer/styles.css electron/smoke_outfit.js README.md
git commit -m "feat: Outfit view — build and rate a full outfit by category"
```

---

## Notes for the executor

- **Working tree is dirty with unrelated backend-relay work.** Build on top of it; never revert or reformat those files (`backend_lifecycle.js`, `backend_relay.js`, `backend_stream.js`, `smoke_relay*.js`, and the relay edits in `main.js`/`preload.js`/`renderer/*`/smokes). Backend tasks (1, 3, 4) touch only `backend/` + `tests/` + `README.md`, which the relay work does not touch; the frontend tasks edit the same renderer files the relay work modified — read the current file state before editing, and keep the relay edits intact.
- **Nav button order:** the three original buttons (`nav-rate`, `nav-wardrobe`, `nav-combine`) must keep ids 0–2 in the markup; append `nav-history` then `nav-outfit` after them. The smokes pin buttons by id, not position, but keep the original three contiguous and first.
- **The `vivid_clutter` threshold is 4+, not 3** — see Task 3's refinement note. Do not "fix" it back to 3: the existing analogous-palette test (3 vivid warm colors, cohesive) must keep returning `[]`.
- **History photos are never journaled from `/combine`** — worn-photo ratings only, per the spec's non-goals.
- Each task ends green and committed; a reviewer can approve one task while rejecting a neighbor.
