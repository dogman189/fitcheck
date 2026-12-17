import io
from PIL import Image
from fastapi.testclient import TestClient

import fitcheck_ml.pose as pose
from backend.main import app


def _png_bytes():
    buf = io.BytesIO(); Image.new("RGB", (64, 64), (120, 60, 30)).save(buf, "PNG"); return buf.getvalue()


def _no_pose(monkeypatch):
    # Pose fails fast offline: tests never download the pose asset.
    # person_bands -> None -> garment_bands falls back to strip+segment,
    # proving the whole rating path end-to-end without network.
    def boom():
        raise RuntimeError("pose unavailable in tests")
    monkeypatch.setattr(pose, "_get_landmarker", boom)


def test_rate_returns_score_rating_suggestions(monkeypatch):
    _no_pose(monkeypatch)
    r = TestClient(app).post("/rate", files={"image": ("o.png", _png_bytes(), "image/png")})
    assert r.status_code == 200
    b = r.json()
    assert 0.0 <= b["score"] <= 1.0 and 0 <= b["rating"] <= 10
    assert isinstance(b["suggestions"], list) and len(b["suggestions"]) >= 1


def test_rate_works_without_model_file(monkeypatch, tmp_path):
    # The pair model is out of the runtime path: /rate must not depend on a
    # model file at all (the old 503-on-missing-model behavior is obsolete).
    monkeypatch.setenv("FITCHECK_MODEL_PATH", str(tmp_path / "nope.keras"))
    _no_pose(monkeypatch)
    r = TestClient(app).post("/rate", files={"image": ("o.png", _png_bytes(), "image/png")})
    assert r.status_code == 200


def test_rate_response_allows_cross_origin(monkeypatch):
    # The Electron renderer loads from a file:// origin; without CORS headers
    # the browser blocks the renderer from reading the /rate response.
    _no_pose(monkeypatch)
    r = TestClient(app, headers={"Origin": "file://"}).post(
        "/rate", files={"image": ("o.png", _png_bytes(), "image/png")}
    )
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == "*"


def test_invalid_upload_returns_4xx():              # Review Focus #1
    r = TestClient(app).post("/rate", files={"image": ("bad.png", b"not-an-image", "image/png")})
    assert 400 <= r.status_code < 500
