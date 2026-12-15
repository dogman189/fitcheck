import io
from PIL import Image
from fastapi.testclient import TestClient
from backend.main import app
from fitcheck_ml.model import build_model
from fitcheck_ml.export import export_model

def _png_bytes():
    buf = io.BytesIO(); Image.new("RGB", (64, 64), (120, 60, 30)).save(buf, "PNG"); return buf.getvalue()

def test_rate_returns_score_rating_suggestions(monkeypatch, tmp_path):
    # stub model: untrained build_model exported to a tmp path, before Colab training
    p = export_model(build_model(embedding_dim=128), str(tmp_path / "compat"))
    monkeypatch.setenv("FITCHECK_MODEL_PATH", p)
    r = TestClient(app).post("/rate", files={"image": ("o.png", _png_bytes(), "image/png")})
    assert r.status_code == 200
    b = r.json()
    assert 0.0 <= b["score"] <= 1.0 and 0 <= b["rating"] <= 10
    assert isinstance(b["suggestions"], list) and len(b["suggestions"]) >= 1

def test_invalid_upload_returns_4xx():              # Review Focus #1
    r = TestClient(app).post("/rate", files={"image": ("bad.png", b"not-an-image", "image/png")})
    assert 400 <= r.status_code < 500

def test_missing_model_reports_unavailable(monkeypatch, tmp_path):   # Review Focus #3
    monkeypatch.setenv("FITCHECK_MODEL_PATH", str(tmp_path / "nope.keras"))
    r = TestClient(app).post("/rate", files={"image": ("o.png", _png_bytes(), "image/png")})
    assert r.status_code == 503
    assert "model" in r.json()["detail"].lower()

def test_rate_response_allows_cross_origin(monkeypatch, tmp_path):
    # The Electron renderer loads from a file:// origin; without CORS headers
    # the browser blocks the renderer from reading the /rate response.
    p = export_model(build_model(embedding_dim=128), str(tmp_path / "compat"))
    monkeypatch.setenv("FITCHECK_MODEL_PATH", p)
    r = TestClient(app, headers={"Origin": "file://"}).post(
        "/rate", files={"image": ("o.png", _png_bytes(), "image/png")}
    )
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == "*"

def test_corrupt_model_reports_unavailable(monkeypatch, tmp_path):
    # Review Focus #3 (corrupt variant, final-review I1): a garbage or
    # truncated model file must surface as a clear model-unavailable 503,
    # never blame the user's photo with a 400.
    bad = tmp_path / "compat.keras"
    bad.write_bytes(b"this is not a keras model")
    monkeypatch.setenv("FITCHECK_MODEL_PATH", str(bad))
    r = TestClient(app).post("/rate", files={"image": ("o.png", _png_bytes(), "image/png")})
    assert r.status_code == 503
    assert "model" in r.json()["detail"].lower()
