"""Wardrobe store: stdlib SQLite persistence for captured garments.

Each garment is a row plus two files in `<data dir>/garments/`: the original
photo bytes (extension from the source name, jpeg/png only) and the RGBA
cutout saved through Pillow (cv2.imwrite would scramble RGBA channel order).
Color features live in dedicated columns with the palette as JSON text; the
pair-model embedding is a nullable float32 BLOB, so garments captured before
the backbone exists still rate via the color rules. Garments carry an
optional category (one of _CATEGORIES, else None) for the Outfit builder;
pre-existing databases gain the column through init_db's idempotent
migration.

The data dir is `~/Library/Application Support/fitcheck`, overridable via
FITCHECK_WARDROBE_DIR (the FITCHECK_* env convention from pose.py), read at
call time so tests can monkeypatch the env per test. Every public function
calls init_db() first — lazy ensure, no startup hook — and the schema is
CREATE TABLE IF NOT EXISTS, so repeated inits are idempotent.

The REST surface lives here too (router, included by backend.main): upload,
list, delete, image, reembed, and combine for garments. Upload validation is
the endpoint's job: the store's boundary ValueErrors (jpeg/png contract,
image kind) map to 400s here, so no bad input becomes a 500.
"""

import contextlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Body, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image

from backend import images
from fitcheck_ml import combine as combine_mod
from fitcheck_ml import garment as garment_mod

_DEFAULT_DATA_DIR = Path.home() / "Library" / "Application Support" / "fitcheck"
_IMAGE_EXTS = ("jpg", "jpeg", "png")  # uploads are jpeg/png only (mirrors /rate)
_CATEGORIES = ("top", "bottom", "shoes", "outerwear", "accessory")  # known garment kinds; anything else (or empty) stores None

_SCHEMA = """
CREATE TABLE IF NOT EXISTS garments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT,
    photo_path TEXT,
    cutout_path TEXT,
    palette TEXT,
    brightness REAL,
    saturation REAL,
    contrast REAL,
    color_count INTEGER,
    embedding BLOB,
    created_at TEXT,
    category TEXT
)
"""


def _data_dir() -> Path:
    """Where the wardrobe lives; FITCHECK_WARDROBE_DIR overrides.

    Read at call time (not import time) so tests monkeypatch the env and
    every call lands in a fresh temp dir. An empty override falls back to
    the default: Path("") would silently target the cwd.
    """
    override = os.environ.get("FITCHECK_WARDROBE_DIR")
    if override:
        return Path(override)
    return _DEFAULT_DATA_DIR


def _db_path() -> Path:
    return _data_dir() / "fitcheck.db"


@contextlib.contextmanager
def _connect():
    """A fresh connection per call (the env seam may move between calls):
    commits on success, rolls back on error, always closes."""
    db = sqlite3.connect(_db_path())
    db.row_factory = sqlite3.Row
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _row_to_dict(row: sqlite3.Row) -> dict:
    """DB row -> API dict. Palette comes back as JSON-parsed [r, g, b] lists;
    floats/ints as stored. The single row-shaping point, so add_garment's
    return value and list_garments/get_garment agree exactly."""
    return {
        "id": row["id"],
        "label": row["label"],
        "category": row["category"],
        "has_embedding": row["embedding"] is not None,
        "features": {
            "brightness": row["brightness"],
            "saturation": row["saturation"],
            "contrast": row["contrast"],
            "color_count": row["color_count"],
            "palette": json.loads(row["palette"]),
        },
        "photo_path": row["photo_path"],
        "cutout_path": row["cutout_path"],
    }


def init_db() -> None:
    """Create the data dir, garments/, and the garments table. Idempotent.

    A pre-existing database predates the category column: PRAGMA table_info
    gates the ALTER, so fresh DBs (column from the schema) and old DBs
    (column from the ALTER) both land here without data loss — the migration
    that upgrades existing installs (Review Focus #3).
    """
    (_data_dir() / "garments").mkdir(parents=True, exist_ok=True)
    with _connect() as db:
        db.execute(_SCHEMA)
        cols = {row["name"] for row in db.execute("PRAGMA table_info(garments)")}
        if "category" not in cols:
            db.execute("ALTER TABLE garments ADD COLUMN category TEXT")


def add_garment(
    label: str | None,
    source_name: str,
    photo_bytes: bytes,
    cutout_rgba: np.ndarray,
    features: dict,
    embedding: np.ndarray | None,
    category: str | None = None,
) -> dict:
    """Store one captured garment; return the API row dict.

    Files land as `{id}_original.{ext}` / `{id}_cutout.png` in garments/ —
    the id comes from the AUTOINCREMENT insert, so the row goes in first and
    the paths are filled by a follow-up UPDATE. The cutout is saved through
    Pillow (Image.fromarray(..., "RGBA")); cv2.imwrite would scramble the
    RGBA channel order. label=None falls back to the source filename stem.
    A source_name outside the jpeg/png contract raises ValueError — upload
    validation (4xx) is the endpoint's job (Task 3), this is the store's
    own boundary check. category is stored only when it is in _CATEGORIES;
    anything else (or missing) lands as None.
    """
    init_db()
    src = Path(source_name)
    ext = src.suffix.lstrip(".").lower()
    if ext not in _IMAGE_EXTS:
        raise ValueError(f"garment photo must be jpeg or png, got {source_name!r}")
    garments_dir = _data_dir() / "garments"
    with _connect() as db:
        cur = db.execute(
            "INSERT INTO garments (label, photo_path, cutout_path, palette, "
            "brightness, saturation, contrast, color_count, embedding, "
            "created_at, category) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                label if label is not None else src.stem,
                None, None,
                json.dumps(features["palette"]),
                float(features["brightness"]),
                float(features["saturation"]),
                float(features["contrast"]),
                int(features["color_count"]),
                None if embedding is None else np.asarray(embedding, np.float32).tobytes(),
                datetime.now(timezone.utc).isoformat(),
                category if category in _CATEGORIES else None,
            ),
        )
        gid = cur.lastrowid
        photo_path = garments_dir / f"{gid}_original.{ext}"
        cutout_path = garments_dir / f"{gid}_cutout.png"
        photo_path.write_bytes(photo_bytes)
        Image.fromarray(cutout_rgba, "RGBA").save(cutout_path, format="PNG")
        db.execute(
            "UPDATE garments SET photo_path = ?, cutout_path = ? WHERE id = ?",
            (str(photo_path), str(cutout_path), gid),
        )
        row = db.execute("SELECT * FROM garments WHERE id = ?", (gid,)).fetchone()
    return _row_to_dict(row)


def list_garments() -> list[dict]:
    """All garments as API row dicts, ordered by id."""
    init_db()
    with _connect() as db:
        rows = db.execute("SELECT * FROM garments ORDER BY id").fetchall()
    return [_row_to_dict(r) for r in rows]


def get_garment(id: int) -> dict | None:
    """One garment as an API row dict, or None when the id is unknown."""
    init_db()
    with _connect() as db:
        row = db.execute("SELECT * FROM garments WHERE id = ?", (id,)).fetchone()
    return None if row is None else _row_to_dict(row)


def delete_garment(id: int) -> bool:
    """Remove the row and both image files; False on unknown id."""
    init_db()
    with _connect() as db:
        row = db.execute(
            "SELECT photo_path, cutout_path FROM garments WHERE id = ?", (id,)
        ).fetchone()
        if row is None:
            return False
        db.execute("DELETE FROM garments WHERE id = ?", (id,))
    for path in (row["photo_path"], row["cutout_path"]):
        Path(path).unlink(missing_ok=True)
    return True


def get_image(id: int, kind: str) -> bytes | None:
    """Stored photo bytes for "original" or "cutout"; None on unknown id or
    a missing file (a deleted file never 500s the reader)."""
    init_db()
    if kind not in ("original", "cutout"):
        raise ValueError(f"kind must be 'original' or 'cutout', got {kind!r}")
    with _connect() as db:
        row = db.execute(
            "SELECT photo_path, cutout_path FROM garments WHERE id = ?", (id,)
        ).fetchone()
    if row is None:
        return None
    raw = row["photo_path"] if kind == "original" else row["cutout_path"]
    path = Path(raw)
    if not path.exists():
        return None
    return path.read_bytes()


def get_embedding(id: int) -> np.ndarray | None:
    """The float32 embedding as (128,)-shaped ndarray, or None when the
    garment has no embedding (or the id is unknown)."""
    init_db()
    with _connect() as db:
        row = db.execute("SELECT embedding FROM garments WHERE id = ?", (id,)).fetchone()
    if row is None or row["embedding"] is None:
        return None
    return np.frombuffer(row["embedding"], np.float32)


def set_embedding(id: int, embedding: np.ndarray) -> bool:
    """Store the embedding as float32 bytes; False on unknown id."""
    init_db()
    blob = np.asarray(embedding, np.float32).tobytes()
    with _connect() as db:
        cur = db.execute("UPDATE garments SET embedding = ? WHERE id = ?", (blob, id))
        return cur.rowcount == 1


# --- REST surface (included by backend.main) ---------------------------------

router = APIRouter()

_NOT_FOUND = "garment not found"


@router.post("/garments")
async def upload_garment(image: UploadFile = File(...), label: str | None = Form(None),
                         category: str | None = Form(None)):
    """Capture one garment photo into the wardrobe.

    Multipart `image` (required) + optional `label` and `category` text
    fields (an unknown category is stored as None — the store normalizes,
    so a bad value never 500s). Empty upload
    -> 400 "empty upload" (mirrors /rate); undecodable -> 400 "upload is not
    a valid image"; a missing filename -> 400 "upload must include a filename";
    a source name outside the jpeg/png contract raises in the store and maps
    to 400 here (never 500). capture_garment degrades softly
    (segmentation/embedding fallbacks); any note passes through to the caller.
    """
    data = await image.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty upload")
    rgb = images.decode_image(data)
    if rgb is None:
        raise HTTPException(status_code=400, detail="upload is not a valid image")
    if image.filename is None:
        raise HTTPException(status_code=400, detail="upload must include a filename")
    result = garment_mod.capture_garment(rgb)
    try:
        row = add_garment(
            label or None, image.filename, data,
            result["cutout_rgba"], result["features"], result["embedding"],
            category=category,
        )
    except ValueError as exc:  # the store's jpeg/png contract
        raise HTTPException(status_code=400, detail=str(exc))
    return {"item": row, "note": result["note"]}


@router.get("/garments")
def get_garments() -> dict:
    """All garments as API row dicts."""
    return {"items": list_garments()}


@router.get("/garments/{item_id}/image")
def garment_image(item_id: int, kind: str = "cutout") -> Response:
    """Serve the stored cutout (PNG) or original photo bytes.

    Unknown id -> 404; a bad kind raises in the store and maps to 400 here
    (never 500). The original's media type follows its stored extension —
    the store keeps jpeg/png only.
    """
    row = get_garment(item_id)
    if row is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    try:
        raw = get_image(item_id, kind)
    except ValueError as exc:  # kind must be 'original' or 'cutout'
        raise HTTPException(status_code=400, detail=str(exc))
    if raw is None:
        raise HTTPException(status_code=404, detail="image file is missing")
    media_type = "image/png" if kind == "cutout" else _original_media_type(row)
    return Response(content=raw, media_type=media_type)


def _original_media_type(row: dict) -> str:
    """MIME type for the stored original, by its extension (jpeg/png only)."""
    suffix = Path(row["photo_path"]).suffix.lower()
    return "image/png" if suffix == ".png" else "image/jpeg"


@router.delete("/garments/{item_id}")
def remove_garment(item_id: int) -> dict:
    """Delete the garment row and both image files; unknown id -> 404."""
    if not delete_garment(item_id):
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return {"deleted": True}


@router.post("/garments/{item_id}/reembed")
def reembed_garment(item_id: int) -> dict:
    """Re-run the pair-model embedder on the stored original.

    Unknown id -> 404. When the embedding still comes back None (backbone
    unavailable, or the stored file no longer decodes), the item is returned
    with a visible note instead of failing.
    """
    row = get_garment(item_id)
    if row is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    raw = get_image(item_id, "original")
    if raw is None:
        raise HTTPException(status_code=404, detail="image file is missing")
    rgb = images.decode_image(raw)
    embedding = garment_mod.embed_garment(rgb) if rgb is not None else None
    if embedding is not None:
        set_embedding(item_id, embedding)
    row = get_garment(item_id)
    note = None if row["has_embedding"] else "embedding unavailable — check the setup warm-up"
    return {"item": row, "note": note}


@router.post("/combine")
def combine(ids: list[int] = Body(..., embed=True)) -> dict:
    """Rate a selection of garments: 0-10 rating + tips.

    Body {"ids": [int, ...]}: fewer than 2 ids -> 400 "select at least 2
    garments" (Review Focus #5); an unknown id -> 404 "garment {id} not
    found" (Review Focus #2). Otherwise the selection's stored cutouts feed
    the color rules, and the pair model joins only when its checkpoint
    loads: a corrupt or unloadable file degrades to rules with a visible
    note (Review Focus #4), never a 500. Note precedence: a model-load
    failure replaces the response note with the pair-model-unavailable
    note; otherwise rate_combine's own note passes through verbatim (it
    may be None, or the missing-embeddings note).
    """
    if len(ids) < 2:
        raise HTTPException(status_code=400, detail="select at least 2 garments")
    items = []
    for gid in ids:
        row = get_garment(gid)
        if row is None:
            raise HTTPException(status_code=404, detail=f"garment {gid} not found")
        items.append({
            "label": row["label"],
            "cutout_path": row["cutout_path"],
            "embedding": get_embedding(gid),
        })
    model = None
    note = None
    try:
        model = combine_mod.load_compat_model()
    except Exception as exc:  # corrupt/unloadable checkpoint: rules still rate
        note = f"pair model unavailable ({exc}); rated with color rules."
    result = combine_mod.rate_combine(items, model)
    if note is not None:
        result["note"] = note  # load failure outranks rate_combine's note
    return result
