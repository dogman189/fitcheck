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
