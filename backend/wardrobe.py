"""Wardrobe store: stdlib SQLite persistence for captured garments.

Each garment is a row plus two files in `<data dir>/garments/`: the original
photo bytes (extension from the source name, jpeg/png only) and the RGBA
cutout saved through Pillow (cv2.imwrite would scramble RGBA channel order).
Color features live in dedicated columns with the palette as JSON text; the
pair-model embedding is a nullable float32 BLOB, so garments captured before
the backbone exists still rate via the color rules.

The data dir is `~/Library/Application Support/fitcheck`, overridable via
FITCHECK_WARDROBE_DIR (the FITCHECK_* env convention from pose.py), read at
call time so tests can monkeypatch the env per test. Every public function
calls init_db() first — lazy ensure, no startup hook — and the schema is
CREATE TABLE IF NOT EXISTS, so repeated inits are idempotent.
"""

import contextlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

_DEFAULT_DATA_DIR = Path.home() / "Library" / "Application Support" / "fitcheck"
_IMAGE_EXTS = ("jpg", "jpeg", "png")  # uploads are jpeg/png only (mirrors /rate)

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
    created_at TEXT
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
    """Create the data dir, garments/, and the garments table. Idempotent."""
    (_data_dir() / "garments").mkdir(parents=True, exist_ok=True)
    with _connect() as db:
        db.execute(_SCHEMA)


def add_garment(
    label: str | None,
    source_name: str,
    photo_bytes: bytes,
    cutout_rgba: np.ndarray,
    features: dict,
    embedding: np.ndarray | None,
) -> dict:
    """Store one captured garment; return the API row dict.

    Files land as `{id}_original.{ext}` / `{id}_cutout.png` in garments/ —
    the id comes from the AUTOINCREMENT insert, so the row goes in first and
    the paths are filled by a follow-up UPDATE. The cutout is saved through
    Pillow (Image.fromarray(..., "RGBA")); cv2.imwrite would scramble the
    RGBA channel order. label=None falls back to the source filename stem.
    A source_name outside the jpeg/png contract raises ValueError — upload
    validation (4xx) is the endpoint's job (Task 3), this is the store's
    own boundary check.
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
            "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
