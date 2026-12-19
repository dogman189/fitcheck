# Wardrobe + Combine Rating Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Photograph each garment once into a local wardrobe; combine 2+ garments for a 0–10 rating + tips, with the pair model lighting up once a trained `models/compat.keras` exists.

**Architecture:** New `fitcheck_ml/garment.py` capture pipeline (rembg cutout → GrabCut/whole-photo fallbacks → color features + 128-d embedding) feeds a SQLite-backed wardrobe store and REST surface in `backend/wardrobe.py`. `fitcheck_ml/combine.py` rates selections: deterministic color rules always (reusing the worn-photo math on cutout pixels), pair-model mean of pair scores when a checkpoint exists and loads. The Electron renderer gains Wardrobe and Combine views beside the unchanged Rate-photo view.

**Tech Stack:** Python 3.12 (FastAPI, stdlib `sqlite3`, OpenCV, Pillow, rembg/U²-Net, TensorFlow/Keras), vanilla-JS Electron renderer, pytest + `fastapi.testclient`, Electron smoke harnesses.

**Spec:** `docs/superpowers/specs/2026-12-19-wardrobe-combine-design.md`

## Global Constraints

- Rating formula pinned and unchanged: `max(0, min(10, int(score * 10 + 0.5)))` (`fitcheck_ml/rating.py::to_rating`).
- Runtime fully offline: the only network touches are the two one-time setup downloads (rembg U²-Net model, MobileNetV2 ImageNet weights). Garment photos/cutouts never leave the machine.
- Uploads: JPEG or PNG only (mirror `/rate`); invalid or empty bytes → 4xx.
- Deterministic: identical selections produce identical ratings (locked by tests).
- The worn-photo `/rate` path is unchanged; the existing suite stays green.
- Tests never touch the network: segmentation and embedding are injectable parameters (Task 1); no test downloads the TF backbone or the rembg model.
- Data dir: `~/Library/Application Support/fitcheck` (DB + `garments/`), overridable via `FITCHECK_WARDROBE_DIR` (the `FITCHECK_*` convention from `fitcheck_ml/pose.py::pose_asset_path`).
- Checkpoint path: `models/compat.keras`, overridable via the existing `FITCHECK_MODEL_PATH` env seam.
- Renderer CSP stays unchanged: backend images are fetched as bytes and shown via `blob:` URLs (CSP already allows `connect-src http://127.0.0.1:*` and `img-src ... blob:`; a direct `<img src="http://127.0.0.1:...">` would violate `img-src 'self'`).
- Every UI state updates the status line; no silent hangs. New views respect `theme.js` CSS variables.
- One commit per task.

## Review Focus

1. Corrupt/non-image garment upload → 400 with a detail, never 500. (Task 3)
2. `/combine` naming a deleted/unknown garment → 404 with detail, never 500. (Task 5)
3. Garment photo where segmentation finds no foreground → item still created, whole-photo features, visible note. (Tasks 1, 3)
4. Corrupt `models/compat.keras` on disk → `/combine` still 200 via rules with a visible note. (Task 5)
5. Fewer than 2 garments selected → clear rejection; UI blocks before the request. (Tasks 5, 7)

---

### Task 1: Garment capture pipeline

**Files:**
- Create: `fitcheck_ml/garment.py`
- Create: `tests/test_garment.py`
- Modify: `requirements.txt` (add `rembg`)

**Interfaces:**
- Produces (later tasks rely on these exact names/signatures):
  - `downscale(rgb: np.ndarray, max_edge: int = 1024) -> np.ndarray` — longest edge capped (mirrors `mask.py::_GRABCUT_MAX_EDGE`).
  - `segment_garment(rgb: np.ndarray) -> np.ndarray | None` — uint8 `(H, W)` mask, 1 = garment. Lazy `from rembg import remove, new_session` (module-level cached session); `ImportError` or any failure → `None`. Fallback: GrabCut seeded with a centered rect (5 iterations, degenerate → `None`, mirroring `mask.py` constants).
  - `largest_component(mask: np.ndarray) -> np.ndarray` — `cv2.connectedComponentsWithStats`, keep the largest foreground blob.
  - `embed_garment(rgb: np.ndarray) -> np.ndarray | None` — `(128,) float32` via `fitcheck_ml.embedding.embed`; any exception (TF missing, weights absent) → `None`.
  - `capture_garment(rgb: np.ndarray, segmenter=None, embedder=None) -> dict` with keys:
    - `"pixels"`: `(N, 3)` uint8 garment-pixel cloud (features/combine input)
    - `"cutout_rgba"`: `(H, W, 4)` uint8 (display/storage; background alpha 0)
    - `"features"`: dict from `features.outfit_features([pixels])`
    - `"embedding"`: `(128,) float32` or `None`
    - `"note"`: `str | None` — segmentation fallback ("segmentation unavailable — captured on the whole photo") and/or embedding failure ("embedding unavailable — pair-model scoring off for this item")
  - `segmenter`/`embedder` default to `segment_garment`/`embed_garment` resolved at call time (so monkeypatching the module works and tests inject fakes).

- [ ] **Step 1: Write the failing tests** (`tests/test_garment.py`, all offline — fakes injected, no rembg/TF):

```python
import numpy as np
import fitcheck_ml.garment as garment

def test_downscale_caps_long_edge():
    out = garment.downscale(np.zeros((2048, 1024, 3), np.uint8))
    assert max(out.shape[:2]) == 1024

def test_largest_component_keeps_biggest_blob():
    mask = np.zeros((40, 40), np.uint8)
    mask[5:15, 5:15] = 1      # 100 px
    mask[30:35, 30:35] = 1    # 25 px
    out = garment.largest_component(mask)
    assert out.sum() == 100 and out[10, 10] == 1 and out[32, 32] == 0

def test_capture_uses_segmenter_pixels():
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[:, :32] = (200, 30, 30)   # red left half
    mask = np.zeros((64, 64), np.uint8); mask[:, :32] = 1
    out = garment.capture_garment(rgb, segmenter=lambda im: mask,
                                  embedder=lambda im: np.zeros(128, np.float32))
    assert out["pixels"].shape[0] == out["cutout_rgba"].shape[0] * out["cutout_rgba"].shape[1]
    assert (out["pixels"] == np.array([200, 30, 30])).all()

def test_capture_falls_back_to_whole_photo():
    rgb = np.full((64, 64, 3), (200, 30, 30), np.uint8)
    out = garment.capture_garment(rgb, segmenter=lambda im: None,
                                  embedder=lambda im: np.zeros(128, np.float32))
    assert np.array_equal(out["pixels"], garment.downscale(rgb).reshape(-1, 3))
    assert out["note"] is not None and "segmentation" in out["note"]

def test_embedding_failure_is_soft():
    rgb = np.full((64, 64, 3), (10, 10, 10), np.uint8)
    def boom(im): raise RuntimeError("no backbone")
    out = garment.capture_garment(rgb, segmenter=lambda im: None, embedder=boom)
    assert out["embedding"] is None and "embedding" in out["note"]

def test_capture_is_deterministic():
    rgb = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    emb = lambda im: np.full(128, 0.5, np.float32)
    a = garment.capture_garment(rgb, segmenter=lambda im: None, embedder=emb)
    b = garment.capture_garment(rgb, segmenter=lambda im: None, embedder=emb)
    assert a["features"] == b["features"] and a["embedding"].tobytes() == b["embedding"].tobytes()
```

- [ ] **Step 2: Run to verify failure** — `pytest tests/test_garment.py -v` → FAIL (`module fitcheck_ml.garment` does not exist).

- [ ] **Step 3: Implement `fitcheck_ml/garment.py`** — constants: `_MAX_EDGE = 1024`, `_ALPHA_MIN = 128`, GrabCut mirroring `mask.py` (`_GRABCUT_ITERS = 5`, rect = centered box covering 70% of each edge padded by `_RECT_PAD_FRAC = 0.10` of the garment-span estimate — use the image's 80% center box as the rect). `segment_garment`: lazy rembg import in `try/except ImportError`; cache one `new_session()` at module level; `remove(rgb)` → RGBA → `alpha >= _ALPHA_MIN` mask; on any failure return `None`. `capture_garment`: downscale → `mask = segmenter(small)` (default resolved via module attribute so monkeypatch works) → mask present: pixels from mask, `cutout_rgba` = RGB + alpha 255 inside / 0 outside; no mask: pixels = whole downscaled photo, `cutout_rgba` = full RGB with alpha 255, note set. Features via `features.outfit_features([pixels])`. Embedding: `embedder(cutout_rgb)` (the RGB view of `cutout_rgba`), exception → `None` + note.

- [ ] **Step 4: Run to verify pass** — `pytest tests/test_garment.py -v` → PASS.

- [ ] **Step 5: Add `rembg` to `requirements.txt`** (pin `rembg>=2.0` — it pulls onnxruntime; runtime-local) and commit:

```bash
git add fitcheck_ml/garment.py tests/test_garment.py requirements.txt
git commit -m "feat: garment capture pipeline (rembg cutout + fallbacks)"
```

---

### Task 2: Wardrobe store (SQLite)

**Files:**
- Create: `backend/wardrobe.py` (store functions only; routes arrive in Task 3)
- Create: `tests/test_wardrobe.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces (Task 3 relies on these exact names/signatures):
  - `_data_dir() -> Path` — `FITCHECK_WARDROBE_DIR` env if set, else `~/Library/Application Support/fitcheck`; read at call time (tests monkeypatch the env). DB file: `fitcheck.db` inside the data dir.
  - `init_db() -> None` — mkdir data dir + `garments/`; `CREATE TABLE IF NOT EXISTS garments(id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT, photo_path TEXT, cutout_path TEXT, palette TEXT, brightness REAL, saturation REAL, contrast REAL, color_count INTEGER, embedding BLOB, created_at TEXT)`; idempotent. `palette` stored as JSON text.
  - `add_garment(label: str | None, source_name: str, photo_bytes: bytes, cutout_rgba: np.ndarray, features: dict, embedding: np.ndarray | None) -> dict` — writes `{id}_original.{ext}` / `{id}_cutout.png` into `garments/` (ext from `source_name`, jpeg/png only), inserts the row, returns the API row dict: `{"id": int, "label": str, "has_embedding": bool, "features": dict, "photo_path": str, "cutout_path": str}`. `label=None` → `source_name` filename stem. `cutout_rgba` saved via Pillow (`Image.fromarray(..., "RGBA").save(png)` — Pillow handles RGBA; cv2.imwrite would scramble channels).
  - `list_garments() -> list[dict]` — row dicts ordered by id.
  - `get_garment(id: int) -> dict | None`.
  - `delete_garment(id: int) -> bool` — removes row and both image files; `False` on unknown id.
  - `get_image(id: int, kind: str) -> bytes | None` — `"original"` | `"cutout"`; `None` on unknown id/missing file.
  - `get_embedding(id: int) -> np.ndarray | None` — `np.frombuffer(blob, np.float32)`; `None` when NULL.
  - `set_embedding(id: int, embedding: np.ndarray) -> bool` — stores `np.asarray(embedding, np.float32).tobytes()`.
  - Every public store function calls `init_db()` first (lazy ensure; no startup hook).

- [ ] **Step 1: Write the failing tests** (`tests/test_wardrobe.py`; every test starts with `monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))`):

```python
import io
from pathlib import Path
import numpy as np
from PIL import Image
import backend.wardrobe as store

_FEATS = {"brightness": 1.0, "saturation": 0.5, "contrast": 0.4,
          "color_count": 2, "palette": [[200, 30, 30], [10, 10, 10]]}

def _png():
    buf = io.BytesIO(); Image.new("RGB", (32, 32), (200, 30, 30)).save(buf, "PNG"); return buf.getvalue()

def _rgba():
    img = np.zeros((32, 32, 4), np.uint8)
    img[:16, :, :3] = (200, 30, 30); img[:16, :, 3] = 255
    return img

def test_add_list_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    row = store.add_garment(None, "red_tee.jpg", _png(), _rgba(), _FEATS, None)
    assert row["label"] == "red_tee"                       # label=None -> filename stem
    assert row["has_embedding"] is False
    assert row["features"]["color_count"] == 2
    assert row["features"]["palette"] == [[200, 30, 30], [10, 10, 10]]
    assert store.list_garments() == [row]

def test_delete_removes_row_and_files(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    row = store.add_garment("tee", "t.png", _png(), _rgba(), _FEATS, None)
    assert store.delete_garment(row["id"]) is True
    assert store.list_garments() == []
    assert not Path(row["photo_path"]).exists()
    assert not Path(row["cutout_path"]).exists()
    assert store.delete_garment(999) is False

def test_embedding_roundtrip_and_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    row = store.add_garment(None, "g.png", _png(), _rgba(), _FEATS, None)
    assert store.get_embedding(row["id"]) is None
    vec = np.arange(128, dtype=np.float32)
    assert store.set_embedding(row["id"], vec) is True
    assert np.array_equal(store.get_embedding(row["id"]), vec)

def test_get_image_bytes(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    row = store.add_garment(None, "g.png", _png(), _rgba(), _FEATS, None)
    assert store.get_image(row["id"], "original") == _png()
    assert store.get_image(row["id"], "cutout").startswith(b"\x89PNG")
    assert store.get_image(999, "original") is None

def test_init_db_idempotent(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    store.init_db(); store.init_db()
    assert (tmp_path / "fitcheck.db").exists()
```

- [ ] **Step 2: Run to verify failure** — `pytest tests/test_wardrobe.py -v` → FAIL (`backend.wardrobe` does not exist).

- [ ] **Step 3: Implement `backend/wardrobe.py` store** — per the signatures above. Row dict `features` values: `palette` parsed from the JSON column back to a list of `[r, g, b]` lists (JSON-serializable); floats/ints as stored.

- [ ] **Step 4: Run to verify pass** — `pytest tests/test_wardrobe.py -v` → PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/wardrobe.py tests/test_wardrobe.py
git commit -m "feat: wardrobe store (sqlite, nullable embeddings)"
```

---

### Task 3: Garment endpoints

**Files:**
- Create: `backend/images.py` (shared decode helper — `main.py::_decode` moves here so the wardrobe router and `/rate` share one implementation without a circular import)
- Modify: `backend/main.py` (`_decode` delegates to `backend.images.decode_image`; include the wardrobe router)
- Modify: `backend/wardrobe.py` (add `router = APIRouter()` + the five routes)
- Create: `tests/test_garment_api.py`

**Interfaces:**
- Consumes: Task 1 `garment.capture_garment`, Task 2 store functions.
- Produces:
  - `backend/images.py::decode_image(image_bytes: bytes) -> np.ndarray | None` (RGB uint8; `None` when not decodable — body of the current `main._decode`).
  - Routes (all under the existing CORS middleware):
    - `POST /garments` — multipart `image` (required) + `label` (optional text field). Empty upload → 400 `"empty upload"` (mirror `/rate`). Undecodable → 400 `"upload is not a valid image"`. Otherwise `capture_garment(decoded)` → `add_garment(label or None, filename, bytes, result["cutout_rgba"], result["features"], result["embedding"])` → 200 `{"item": row, "note": result["note"]}`.
    - `GET /garments` → 200 `{"items": [...]}`.
    - `GET /garments/{id}/image?kind=cutout|original` (default `cutout`) → image bytes with `media_type` (`image/png` cutout, `image/jpeg` or `image/png` original by stored ext); 404 unknown id.
    - `DELETE /garments/{id}` → 200 `{"deleted": true}`; 404 unknown id.
    - `POST /garments/{id}/reembed` → decode the stored original, run `embed_garment`, `set_embedding`; 200 `{"item": row, "note": str | None}` (note when still `None`: `"embedding unavailable — check the setup warm-up"`); 404 unknown id.

- [ ] **Step 1: Write the failing tests** (`tests/test_garment_api.py` — monkeypatch `FITCHECK_WARDROBE_DIR` and `fitcheck_ml.garment.capture_garment` to a fake returning fixed cutout/features/embedding so no rembg/TF runs):

```python
def _fake_capture(monkeypatch):
    import fitcheck_ml.garment as g
    def fake(rgb, segmenter=None, embedder=None):
        return {"pixels": np.zeros((4, 3), np.uint8),
                "cutout_rgba": np.zeros((4, 4, 4), np.uint8),
                "features": {"brightness": 1.0, "saturation": 0.5, "contrast": 0.4,
                             "color_count": 1, "palette": [[1, 1, 1]]},
                "embedding": np.full(128, 0.2, np.float32), "note": None}
    monkeypatch.setattr(g, "capture_garment", fake)

def test_add_garment_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path)); _fake_capture(monkeypatch)
    c = TestClient(app)
    r = c.post("/garments", files={"image": ("tee.png", _png(), "image/png")}, data={"label": "red tee"})
    assert r.status_code == 200 and r.json()["item"]["label"] == "red tee"
    assert r.json()["item"]["has_embedding"] is True
    assert len(c.get("/garments").json()["items"]) == 1

def test_corrupt_upload_400():                          # Review Focus #1
    r = TestClient(app).post("/garments", files={"image": ("bad.png", b"not-an-image", "image/png")})
    assert r.status_code == 400

def test_unknown_id_404(monkeypatch, tmp_path):        # Review Focus #2 (store side)
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    c = TestClient(app)
    assert c.get("/garments/999/image").status_code == 404
    assert c.delete("/garments/999").status_code == 404
    assert c.post("/garments/999/reembed").status_code == 404

def test_delete_then_gone(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path)); _fake_capture(monkeypatch)
    c = TestClient(app)
    item = c.post("/garments", files={"image": ("t.png", _png(), "image/png")}).json()["item"]
    assert c.delete(f"/garments/{item['id']}").json() == {"deleted": True}
    assert c.get("/garments").json()["items"] == []

def test_image_serves_cutout_png(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path)); _fake_capture(monkeypatch)
    item = TestClient(app).post("/garments", files={"image": ("t.png", _png(), "image/png")}).json()["item"]
    r = TestClient(app).get(f"/garments/{item['id']}/image?kind=cutout")
    assert r.status_code == 200 and r.content.startswith(b"\x89PNG")

def test_reembed_fills_embedding(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    import fitcheck_ml.garment as g
    monkeypatch.setattr(g, "capture_garment",
                        lambda rgb, segmenter=None, embedder=None:
                        {"pixels": np.zeros((4, 3), np.uint8), "cutout_rgba": np.zeros((4, 4, 4), np.uint8),
                         "features": {"brightness": 1.0, "saturation": 0.5, "contrast": 0.4, "color_count": 1, "palette": [[1, 1, 1]]},
                         "embedding": None, "note": "embedding unavailable"})
    monkeypatch.setattr(g, "embed_garment", lambda rgb: np.full(128, 0.9, np.float32))
    c = TestClient(app)
    item = c.post("/garments", files={"image": ("t.png", _png(), "image/png")}).json()["item"]
    assert item["has_embedding"] is False
    r = c.post(f"/garments/{item['id']}/reembed")
    assert r.status_code == 200 and r.json()["item"]["has_embedding"] is True

def test_capture_note_passes_through(monkeypatch, tmp_path):   # Review Focus #3, endpoint side
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    import fitcheck_ml.garment as g
    monkeypatch.setattr(g, "capture_garment",
                        lambda rgb, segmenter=None, embedder=None:
                        {"pixels": np.zeros((4, 3), np.uint8), "cutout_rgba": np.zeros((4, 4, 4), np.uint8),
                         "features": {"brightness": 1.0, "saturation": 0.5, "contrast": 0.4, "color_count": 1, "palette": [[1, 1, 1]]},
                         "embedding": None,
                         "note": "segmentation unavailable — captured on the whole photo"})
    r = TestClient(app).post("/garments", files={"image": ("t.png", _png(), "image/png")})
    assert r.status_code == 200
    assert r.json()["note"] == "segmentation unavailable — captured on the whole photo"
```

- [ ] **Step 2: Run to verify failure** — `pytest tests/test_garment_api.py -v` → FAIL (routes do not exist).

- [ ] **Step 3: Implement** — `backend/images.py` with the moved `_decode` body; `main.py::_decode` becomes `from backend.images import decode_image` + thin wrapper (or replace call sites — one call site exists); `wardrobe.py` router per the routes above; `main.py` does `from backend.wardrobe import router` + `app.include_router(router)`.

- [ ] **Step 4: Run to verify pass** — `pytest tests/test_garment_api.py tests/test_backend.py -v` → PASS (both: `/rate` untouched, new routes live).

- [ ] **Step 5: Commit**

```bash
git add backend/images.py backend/main.py backend/wardrobe.py tests/test_garment_api.py
git commit -m "feat: garment capture/list/delete/image/reembed endpoints"
```

---

### Task 4: Combine scoring module

**Files:**
- Create: `fitcheck_ml/combine.py`
- Create: `tests/test_combine.py`

**Interfaces:**
- Consumes: `features.outfit_features`, `cohesion.score_cohesion`, `rating.to_rating`, `suggestions.detect_issues/suggest`, `model.build_model/score_pair` (stub-checkpoint tests), `embedding` conventions.
- Produces (Task 5 relies on these):
  - `load_cutout_pixels(path: str) -> np.ndarray` — `(N, 3)` uint8; Pillow-open the RGBA PNG, keep rows with `alpha >= 128`.
  - `load_compat_model(path: str | None = None)` — `None` when the file is missing; path default: `FITCHECK_MODEL_PATH` env if set, else `models/compat.keras` resolved relative to the repo root (the `pose.py::_DEFAULT_ASSET` pattern); raises on a corrupt/unloadable file (the endpoint catches and degrades).
  - `combine_rules(pixels: list[np.ndarray]) -> dict` — `{"score", "rating", "suggestions", "engine": "rules"}`: `outfit_features(pixels)` → `score_cohesion` → `to_rating`; `detect_issues` → `suggest`.
  - `rate_combine(items: list[dict], model=None) -> dict` — items are `{"label": str, "cutout_path": str, "embedding": np.ndarray | None}`:
    - model present AND every item has an embedding → headline = `to_rating(mean of all pairwise score_pair)`, `engine: "model"`, suggestions = rule-based tips (from the same merged features) with a weakest-pair tip first (`"Weakest pair: {label_a} x {label_b}."`), capped at 3.
    - otherwise → rules result; when the model was expected but some embedding is missing, `note`: `"{n} garment(s) lack embeddings — rated with color rules."`; `engine: "rules"`.
    - Always deterministic; never raises on a fallback path.

- [ ] **Step 1: Write the failing tests** (`tests/test_combine.py` — synthetic cutouts written as temp RGBA PNGs; the model path passes a real `build_model(128)` stub object straight to `rate_combine` (no export file needed, no network); exact ratings asserted by recomputation from the same public functions, never magic numbers):

```python
import numpy as np
from PIL import Image
import fitcheck_ml.combine as combine
import fitcheck_ml.features as features
import fitcheck_ml.cohesion as cohesion
import fitcheck_ml.suggestions as suggestions
import fitcheck_ml.rating as rating
from fitcheck_ml.model import build_model, score_pair

_FEATS = None  # not needed; combine recomputes from pixels

def _cutout(tmp_path, name, color):
    img = np.zeros((32, 32, 4), np.uint8)
    img[:, :, :3] = color; img[:, :, 3] = 255
    p = tmp_path / name
    Image.fromarray(img).save(p, "PNG")
    return str(p)

def _items(tmp_path):
    return [
        {"label": "tee", "cutout_path": _cutout(tmp_path, "a.png", (235, 235, 230)), "embedding": None},
        {"label": "jeans", "cutout_path": _cutout(tmp_path, "b.png", (60, 60, 60)), "embedding": None},
    ]

def test_rules_path_matches_worn_photo_math(tmp_path):
    items = _items(tmp_path)
    out = combine.rate_combine(items, None)
    expected = rating.to_rating(cohesion.score_cohesion(
        features.outfit_features([combine.load_cutout_pixels(items[0]["cutout_path"]),
                                  combine.load_cutout_pixels(items[1]["cutout_path"])])))
    assert out["engine"] == "rules"
    assert out["rating"] == expected
    assert out["suggestions"]  # non-empty, from the template bank

def test_model_path_is_mean_of_pairs(tmp_path):
    model = build_model(128)
    items = _items(tmp_path)
    items[0]["embedding"] = np.full(128, 0.5, np.float32)
    items[1]["embedding"] = np.full(128, 0.5, np.float32)
    out = combine.rate_combine(items, model)
    s = score_pair(model, items[0]["embedding"], items[1]["embedding"])
    assert out["engine"] == "model"
    assert out["rating"] == rating.to_rating(s)   # one pair: mean == that pair
    assert out["suggestions"][0].startswith("Weakest pair")
    assert "tee" in out["suggestions"][0] and "jeans" in out["suggestions"][0]
    assert len(out["suggestions"]) <= 3

def test_missing_embedding_falls_back_with_note(tmp_path):
    model = build_model(128)
    items = _items(tmp_path)
    items[0]["embedding"] = np.full(128, 0.5, np.float32)   # items[1] stays None
    out = combine.rate_combine(items, model)
    assert out["engine"] == "rules"
    assert out["note"] is not None and "embedding" in out["note"]

def test_no_model_is_rules(tmp_path):
    out = combine.rate_combine(_items(tmp_path), None)
    assert out["engine"] == "rules" and out["note"] is None

def test_deterministic(tmp_path):
    items = _items(tmp_path)
    assert combine.rate_combine(items, None) == combine.rate_combine(items, None)
```

- [ ] **Step 2: Run to verify failure** — `pytest tests/test_combine.py -v` → FAIL.

- [ ] **Step 3: Implement `fitcheck_ml/combine.py`** per the signatures. Pair scoring: `itertools.combinations(range(n), 2)` → `model.score_pair(model, emb_a, emb_b)` → mean; weakest = lowest pair score (first in canonical order on ties).

- [ ] **Step 4: Run to verify pass** — `pytest tests/test_combine.py -v` → PASS.

- [ ] **Step 5: Commit**

```bash
git add fitcheck_ml/combine.py tests/test_combine.py
git commit -m "feat: combine scoring (rules + pair-model mean with fallbacks)"
```

---

### Task 5: `/combine` endpoint

**Files:**
- Modify: `backend/wardrobe.py` (add the route)
- Create: `tests/test_combine_api.py`

**Interfaces:**
- Consumes: Task 4 `combine.rate_combine`, `combine.load_cutout_pixels`, `combine.load_compat_model`; Task 2 `get_garment`, `get_embedding`.
- Produces: `POST /combine` — body `{"ids": [int, ...]}`:
  - fewer than 2 ids → 400 `"select at least 2 garments"` (Review Focus #5)
  - unknown id → 404 `"garment {id} not found"` (Review Focus #2)
  - otherwise: items from the store (`label`, `cutout_path`, `get_embedding`), `model = load_compat_model()` wrapped in `try/except Exception` → `None` + note `"pair model unavailable ({error}); rated with color rules."` (Review Focus #4), `rate_combine(items, model)` → 200 `{"score", "rating", "suggestions", "engine", "note"}`.

- [ ] **Step 1: Write the failing tests** (`tests/test_combine_api.py` — seed the store through `POST /garments` with a faked capture, same pattern as Task 3):

```python
import io
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
import fitcheck_ml.garment as garment
from backend.main import app

def _png():
    buf = io.BytesIO(); Image.new("RGB", (32, 32), (200, 30, 30)).save(buf, "PNG"); return buf.getvalue()

def _fake_capture(embedding=None):
    def fake(rgb, segmenter=None, embedder=None):
        return {"pixels": np.zeros((4, 3), np.uint8),
                "cutout_rgba": np.zeros((32, 32, 4), np.uint8),
                "features": {"brightness": 1.0, "saturation": 0.5, "contrast": 0.4,
                             "color_count": 1, "palette": [[1, 1, 1]]},
                "embedding": embedding, "note": None}
    return fake

def _seed_two(monkeypatch, tmp_path, embedding=None):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    monkeypatch.setattr(garment, "capture_garment", _fake_capture(embedding))
    c = TestClient(app)
    ids = []
    for name in ("a.png", "b.png"):
        item = c.post("/garments", files={"image": (name, _png(), "image/png")}).json()["item"]
        ids.append(item["id"])
    return c, ids

def test_combine_two_items(monkeypatch, tmp_path):
    c, ids = _seed_two(monkeypatch, tmp_path)
    r = c.post("/combine", json={"ids": ids})
    assert r.status_code == 200
    assert 0 <= r.json()["rating"] <= 10
    assert r.json()["suggestions"]

def test_combine_fewer_than_two_400(monkeypatch, tmp_path):        # Review Focus #5
    c, ids = _seed_two(monkeypatch, tmp_path)
    assert c.post("/combine", json={"ids": ids[:1]}).status_code == 400
    assert c.post("/combine", json={"ids": []}).status_code == 400

def test_combine_unknown_id_404(monkeypatch, tmp_path):            # Review Focus #2
    c, ids = _seed_two(monkeypatch, tmp_path)
    assert c.post("/combine", json={"ids": ids + [999]}).status_code == 404

def test_combine_corrupt_checkpoint_degrades(monkeypatch, tmp_path):  # Review Focus #4
    (tmp_path / "garbage.keras").write_bytes(b"not-a-model")
    monkeypatch.setenv("FITCHECK_MODEL_PATH", str(tmp_path / "garbage.keras"))
    c, ids = _seed_two(monkeypatch, tmp_path)
    r = c.post("/combine", json={"ids": ids})
    assert r.status_code == 200
    assert r.json()["engine"] == "rules"
    assert "pair model" in r.json()["note"]

def test_combine_missing_embedding_rules_note(monkeypatch, tmp_path):
    c, ids = _seed_two(monkeypatch, tmp_path, embedding=None)
    r = c.post("/combine", json={"ids": ids})
    assert r.status_code == 200
    assert r.json()["engine"] == "rules"
    assert "embedding" in r.json()["note"]

def test_combine_deterministic(monkeypatch, tmp_path):
    c, ids = _seed_two(monkeypatch, tmp_path)
    assert c.post("/combine", json={"ids": ids}).json()["rating"] == \
           c.post("/combine", json={"ids": ids}).json()["rating"]
```

(Note: with the fake capture the cutout PNG stored is all-zero RGB with alpha 0 — `load_cutout_pixels` on it yields an empty cloud, so these tests pin the *endpoint contract* (status codes, engine, notes), not rating quality; rating quality is pinned in Task 4's tests with real pixel fixtures.)

- [ ] **Step 2: Run to verify failure** — `pytest tests/test_combine_api.py -v` → FAIL.

- [ ] **Step 3: Implement the route** per the interface above.

- [ ] **Step 4: Run to verify pass** — `pytest tests/test_combine_api.py -v` → PASS.

- [ ] **Step 5: Full backend suite** — `pytest tests/ -v` → all green. Commit:

```bash
git add backend/wardrobe.py tests/test_combine_api.py
git commit -m "feat: POST /combine endpoint with model/rule degradation"
```

---

### Task 6: UI — nav + Wardrobe view

**Files:**
- Modify: `electron/renderer/index.html` (nav bar; wrap the existing panel in `#view-rate`; add `#view-wardrobe` and an empty `#view-combine` section for Task 7)
- Modify: `electron/renderer/renderer.js` (view switching; wardrobe load/add/delete)
- Modify: `electron/renderer/styles.css` (nav + garment grid, theme variables only — no new colors)
- Create: `electron/smoke_wardrobe.js`

**Interfaces:**
- Consumes: backend `GET /garments`, `POST /garments`, `DELETE /garments/{id}`, `GET /garments/{id}/image?kind=cutout` (via `fetch` → `blob:` URL for `<img>` — CSP constraint).
- Produces (Task 7 relies on): `window.switchView(name)` global (the smoke harness pins globals the way `window.syncThemeToggle` does); `#view-nav` buttons `#view-rate`, `#view-wardrobe`, `#view-combine` with `aria-pressed`; `#garment-grid`, `#garment-empty`, `#add-garment` button, hidden `#garment-input` (accept jpeg/png); item cards carry `data-garment-id`.

**Behavior (mirrors existing patterns):**
- Nav click toggles section `hidden` + `aria-pressed`; switching to Wardrobe loads the list; backend error → status line error state (never silent).
- Add garment: pick file → validate `image/jpeg|png` → `POST /garments` (FormData `image` + optional `label` text input) → busy pulse on status (reuse the `.busy` class pattern) → refresh grid → status names the new item.
- Delete: per-card button → `confirm()` → `DELETE` → refresh → status confirms.
- Thumbnails: `fetch(url)` → `blob` → `URL.createObjectURL` → `<img>`; revoke old URLs on re-render.

- [ ] **Step 1: Write the failing smoke test** (`electron/smoke_wardrobe.js`, same harness shape as `smoke_drop.js`: hidden `BrowserWindow`, real page + preload, `executeJavaScript` checks, exit 0/1):

```js
// checks: nav buttons exist with aria-pressed; wardrobe hidden initially;
// clicking #view-wardrobe shows #view-wardrobe and hides #view-rate;
// empty-state message visible with no garments; #add-garment + hidden #garment-input exist;
// window.switchView is exposed (smoke can pin it like syncThemeToggle)
```

- [ ] **Step 2: Run to verify failure** — `cd electron && ./node_modules/.bin/electron smoke_wardrobe.js` → FAIL.

- [ ] **Step 3: Implement** the markup/JS/CSS per the behavior list. Keep the existing dropzone flow untouched (drops still go to `rateFile`).

- [ ] **Step 4: Run to verify pass** — `./node_modules/.bin/electron smoke_wardrobe.js` → exit 0; also re-run `./node_modules/.bin/electron smoke_drop.js` (drop regression guard) → exit 0.

- [ ] **Step 5: Commit**

```bash
git add electron/renderer electron/smoke_wardrobe.js
git commit -m "feat: wardrobe view (nav, grid, add, delete)"
```

---

### Task 7: UI — Combine view

**Files:**
- Modify: `electron/renderer/index.html` (fill `#view-combine`: item checkboxes, `#combine-rate` button, `#combine-result` panel with its own ring svg ids)
- Modify: `electron/renderer/renderer.js` (selection state; rating gate; result render)
- Modify: `electron/renderer/styles.css` (combine selections)
- Create: `electron/smoke_combine.js`

**Interfaces:**
- Consumes: `window.switchView` (Task 6), wardrobe list rendering (Task 6), `POST /combine`, `renderRating` (existing — parameterize or duplicate the ring fill for the combine panel's own ids; prefer extracting a `renderRing(el, r)` helper both views call).
- Produces (smoke-pinnable): `window.renderCombineResult(payload)` global for the harness; `#combine-rate` disabled state until >= 2 checked; selection stored as a `Set` of garment ids.

**Behavior:**
- Switching to Combine loads the wardrobe list into checkboxes.
- Rate button: < 2 selected → status warns `"Select at least 2 garments."`, no request (Review Focus #5, UI side). >= 2 → `POST /combine` → render ring + suggestions + engine note (when `note` is present, show it under the tips) → status announces rating; backend error → one-line capped status (existing pattern in `rateFile`).
- Determinism is the backend's job; the UI just renders.

- [ ] **Step 1: Write the failing smoke test** (`electron/smoke_combine.js`): checks — combine section hidden initially; switching to it shows checkboxes; with < 2 selected the rate button is disabled / status warns; `window.renderCombineResult` exists and, given a fixed payload, paints the ring value and suggestions list (DOM-level, no backend needed).

- [ ] **Step 2: Run to verify failure** — `./node_modules/.bin/electron smoke_combine.js` → FAIL.

- [ ] **Step 3: Implement** per the behavior list.

- [ ] **Step 4: Run to verify pass** — `./node_modules/.bin/electron smoke_combine.js && ./node_modules/.bin/electron smoke_wardrobe.js && ./node_modules/.bin/electron smoke_drop.js` → all exit 0.

- [ ] **Step 5: Commit**

```bash
git add electron/renderer electron/smoke_combine.js
git commit -m "feat: combine view (select garments, rate, tips)"
```

---

### Task 8: Setup, warm-up, and docs

**Files:**
- Modify: `run.sh` (note lines, not hard failures — mirror the mediapipe note)
- Modify: `README.md` (setup warm-up step; Wardrobe section; privacy wording; stub move-aside)

**Interfaces:**
- Consumes: Task 1's rembg dependency; the `FITCHECK_*` seams.
- Produces: documented one-time setup that makes the runtime promise true everywhere.

- [ ] **Step 1: `run.sh` notes** — after the existing mediapipe check, add: if `import rembg` fails → note that garment cutouts fall back to GrabCut/whole-photo and point at `pip install -r requirements.txt`; no hard failure (garment capture degrades by design).

- [ ] **Step 2: README setup step** — extend the one-time warm-up (step 3) to fetch all three assets, each with its exact command:
  1. pose asset (existing line, unchanged),
  2. rembg model: `.venv/bin/python -c "from rembg import new_session; new_session('u2net')"`,
  3. TF backbone: `.venv/bin/python -c "import numpy as np; from fitcheck_ml.embedding import embed; embed(np.zeros((224, 224, 3), np.uint8))"`.
  Add the stub move-aside as an explicit, reversible setup line for machines that ran the README's stub smoke test: `mv models/compat.keras models/compat.stub.keras` (only if `models/compat.keras` exists; explain that an untrained stub would otherwise make every combine read 0, and that a trained checkpoint exported to `models/compat.keras` lights up the model path automatically).

- [ ] **Step 3: README Wardrobe section** — what the feature does (add garment photos → wardrobe; combine 2+ → rating + tips; pair model when a trained checkpoint exists), the endpoints at a glance, and the privacy line: photos/cutouts stay on the machine; the only network touches are the two one-time setup downloads.

- [ ] **Step 4: Privacy section** — update "Rating a photo talks only to 127.0.0.1" to cover the wardrobe endpoints too.

- [ ] **Step 5: Verify everything** — `pytest tests/ -v` green; `cd electron && ./node_modules/.bin/electron smoke_wardrobe.js && ./node_modules/.bin/electron smoke_combine.js && ./node_modules/.bin/electron smoke_drop.js` all exit 0. Commit:

```bash
git add run.sh README.md
git commit -m "docs: wardrobe setup (warm-up both models, stub move-aside) + privacy"
```

---

## Self-Review Notes (writer's)

- Spec coverage: capture pipeline (T1), storage (T2), all five endpoints incl. `reembed` (T3), rules+model combine with every fallback (T4/T5), three-view UI (T6/T7), setup/privacy/stub docs (T8). Success criteria map to T1–T8 tests.
- Env seams follow the existing `FITCHECK_*` convention (`pose.py`); checkpoint reuses `FITCHECK_MODEL_PATH` (already used in `tests/test_backend.py`).
- No test downloads anything: segmentation/embedding injectable; model-path tests use the stub export (README Option A command), which needs no network.