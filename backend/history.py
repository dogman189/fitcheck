"""History journal: stdlib SQLite persistence for rated outfit photos.

Every worn-photo rating is one row in the shared fitcheck.db plus the
original photo bytes in `<data dir>/history/` — the same storage pattern as
the wardrobe (same `_connect` seam, same lazy init_db, same per-call
connection, same insert-then-fill-file-path dance), so one env override
(`FITCHECK_WARDROBE_DIR`) moves the whole journal.

The journal is written best-effort: backend.main calls save_rating after a
successful rating and swallows any failure — the rating is the primary
output, and a disk hiccup must never fail it. Photos never leave the
machine (the privacy promise is intact: this module is pure local storage).
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from backend.wardrobe import _connect, _data_dir

_IMAGE_EXTS = ("jpg", "jpeg", "png")  # mirrors the wardrobe's jpeg/png contract

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ratings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_path TEXT,
    score REAL,
    rating INTEGER,
    suggestions TEXT,
    created_at TEXT
)
"""


def init_db() -> None:
    """Create the data dir, history/, and the ratings table. Idempotent."""
    (_data_dir() / "history").mkdir(parents=True, exist_ok=True)
    with _connect() as db:
        db.execute(_SCHEMA)


def _row_to_dict(row: sqlite3.Row) -> dict:
    """DB row -> API dict. Suggestions come back as a JSON-parsed list;
    has_photo is an existence check, not just a non-null path — the same
    never-500 honesty get_image applies to file reads."""
    photo_path = row["photo_path"]
    return {
        "id": row["id"],
        "rating": row["rating"],
        "suggestions": json.loads(row["suggestions"]) if row["suggestions"] else [],
        "created_at": row["created_at"],
        "has_photo": photo_path is not None and Path(photo_path).exists(),
    }


def save_rating(photo_bytes: bytes, source_name: str | None, result: dict) -> dict:
    """Store one rated photo + result; return the API row dict.

    Files land as `{id}_original.{ext}` in history/ — the id comes from the
    AUTOINCREMENT insert, so the row goes in first and the path is filled by
    a follow-up UPDATE (same pattern as wardrobe.add_garment). The extension
    comes from the source name when it is jpeg/png, else jpg: the /rate UI
    only offers jpeg/png, and this keeps the route total. Raises on failure —
    the caller (the /rate handler) catches, so a save failure never fails
    the rating.
    """
    init_db()
    ext = Path(source_name).suffix.lstrip(".").lower() if source_name else "jpg"
    if ext not in _IMAGE_EXTS:
        ext = "jpg"
    history_dir = _data_dir() / "history"
    with _connect() as db:
        cur = db.execute(
            "INSERT INTO ratings (photo_path, score, rating, suggestions, "
            "created_at) VALUES (?, ?, ?, ?, ?)",
            (
                None,
                float(result["score"]),
                int(result["rating"]),
                json.dumps(result["suggestions"]),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        rid = cur.lastrowid
        photo_path = history_dir / f"{rid}_original.{ext}"
        photo_path.write_bytes(photo_bytes)
        db.execute(
            "UPDATE ratings SET photo_path = ? WHERE id = ?",
            (str(photo_path), rid),
        )
        row = db.execute("SELECT * FROM ratings WHERE id = ?", (rid,)).fetchone()
    return _row_to_dict(row)


def list_history() -> list[dict]:
    """All journal entries as API row dicts, newest first."""
    init_db()
    with _connect() as db:
        rows = db.execute("SELECT * FROM ratings ORDER BY id DESC").fetchall()
    return [_row_to_dict(r) for r in rows]


def get_image(id: int) -> bytes | None:
    """Stored photo bytes; None on unknown id or a missing file (a deleted
    file never 500s the reader — the same contract as the wardrobe's)."""
    init_db()
    with _connect() as db:
        row = db.execute(
            "SELECT photo_path FROM ratings WHERE id = ?", (id,)
        ).fetchone()
    if row is None or row["photo_path"] is None:
        return None
    path = Path(row["photo_path"])
    if not path.exists():
        return None
    return path.read_bytes()


def delete_history(id: int) -> bool:
    """Remove the row and its photo file; False on unknown id."""
    init_db()
    with _connect() as db:
        row = db.execute(
            "SELECT photo_path FROM ratings WHERE id = ?", (id,)
        ).fetchone()
        if row is None:
            return False
        db.execute("DELETE FROM ratings WHERE id = ?", (id,))
    if row["photo_path"] is not None:
        Path(row["photo_path"]).unlink(missing_ok=True)
    return True


# --- REST surface (included by backend.main) ---------------------------------

router = APIRouter()

_NOT_FOUND = "history entry not found"


@router.get("/history")
def get_history() -> dict:
    """Journal entries, newest first."""
    return {"items": list_history()}


@router.get("/history/{item_id}/image")
def history_image(item_id: int) -> Response:
    """Serve the stored photo bytes.

    Unknown id -> 404; a missing file -> 404 (never 500). The media type
    follows the stored extension — the store keeps jpeg/png only, so the
    same _original_media_type rule as the wardrobe applies.
    """
    init_db()
    with _connect() as db:
        row = db.execute(
            "SELECT photo_path FROM ratings WHERE id = ?", (item_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    raw = get_image(item_id)
    if raw is None:
        raise HTTPException(status_code=404, detail="image file is missing")
    suffix = Path(row["photo_path"]).suffix.lower()
    media_type = "image/png" if suffix == ".png" else "image/jpeg"
    return Response(content=raw, media_type=media_type)


@router.delete("/history/{item_id}")
def remove_history(item_id: int) -> dict:
    """Delete the journal row and its photo file; unknown id -> 404."""
    if not delete_history(item_id):
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return {"deleted": True}
