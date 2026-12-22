"""History journal store: save/list/image/delete + the /rate journal hook.

Mirror of tests/test_wardrobe.py's shape (FITCHECK_WARDROBE_DIR monkeypatched
to a tmp dir per test) plus tests/test_backend.py's _no_pose helper for the
/rate tests: pose fails fast offline, so the whole rating path runs end-to-end
without network.
"""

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
