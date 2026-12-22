"""Garment REST surface: upload/list/delete/image/reembed through TestClient.

capture_garment is monkeypatched to a fixed fake everywhere, so no test loads
rembg or TensorFlow; FITCHECK_WARDROBE_DIR points at a tmp dir per test.
"""

import io

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from backend.main import app


def _png():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (120, 60, 30)).save(buf, "PNG")
    return buf.getvalue()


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
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    _fake_capture(monkeypatch)
    c = TestClient(app)
    r = c.post("/garments", files={"image": ("tee.png", _png(), "image/png")},
               data={"label": "red tee"})
    assert r.status_code == 200 and r.json()["item"]["label"] == "red tee"
    assert r.json()["item"]["has_embedding"] is True
    assert len(c.get("/garments").json()["items"]) == 1


def test_empty_upload_400(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    r = TestClient(app).post("/garments", files={"image": ("t.png", b"", "image/png")})
    assert r.status_code == 400 and r.json()["detail"] == "empty upload"


def test_missing_filename_returns_4xx(monkeypatch, tmp_path):
    # A filename-less part never becomes an UploadFile in this stack: the form
    # parser delivers it as a plain field and FastAPI rejects it before the
    # route runs (422). The route also guards image.filename is None -> 400
    # "upload must include a filename". Either way: 4xx, never 500 — the
    # same assertion shape as test_backend.py's invalid-upload test.
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    r = TestClient(app).post("/garments", files={"image": (None, _png(), "image/png")})
    assert 400 <= r.status_code < 500


def test_corrupt_upload_400():                          # Review Focus #1
    r = TestClient(app).post("/garments", files={"image": ("bad.png", b"not-an-image", "image/png")})
    assert r.status_code == 400 and r.json()["detail"] == "upload is not a valid image"


def test_bad_extension_400(monkeypatch, tmp_path):
    # The store's jpeg/png contract raises ValueError; the route maps it to
    # 400, never 500.
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    _fake_capture(monkeypatch)
    r = TestClient(app).post("/garments", files={"image": ("bad.txt", _png(), "image/png")})
    assert r.status_code == 400


def test_bad_kind_400(monkeypatch, tmp_path):
    # The store's get_image raises ValueError for a bad kind; the route maps
    # it to 400, never 500.
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    _fake_capture(monkeypatch)
    item = TestClient(app).post("/garments", files={"image": ("t.png", _png(), "image/png")}).json()["item"]
    r = TestClient(app).get(f"/garments/{item['id']}/image?kind=bogus")
    assert r.status_code == 400


def test_unknown_id_404(monkeypatch, tmp_path):        # Review Focus #2 (store side)
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    c = TestClient(app)
    assert c.get("/garments/999/image").status_code == 404
    assert c.delete("/garments/999").status_code == 404
    assert c.post("/garments/999/reembed").status_code == 404


def test_delete_then_gone(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    _fake_capture(monkeypatch)
    c = TestClient(app)
    item = c.post("/garments", files={"image": ("t.png", _png(), "image/png")}).json()["item"]
    assert c.delete(f"/garments/{item['id']}").json() == {"deleted": True}
    assert c.get("/garments").json()["items"] == []


def test_image_serves_cutout_png(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))
    _fake_capture(monkeypatch)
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
