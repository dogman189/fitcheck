import io
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

import fitcheck_ml.pose as pose
from backend.main import app


def _png_bytes():
    buf = io.BytesIO(); Image.new("RGB", (64, 64), (120, 60, 30)).save(buf, "PNG"); return buf.getvalue()


def _no_pose(monkeypatch):
    # Pose fails fast offline: tests never download the pose asset.
    # _get_landmarker raising inside _detect (which person_masked_bands
    # calls) degrades to None -> garment_bands falls back to strip+segment,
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


def test_rate_uses_masked_person_pixels(monkeypatch):
    # masked path yields two muted clouds (white / dark, light-vs-dark contrast
    # so low_contrast cannot fire): cohesive, no issue flags
    rng = np.random.default_rng(5)

    def _band(base):
        b = np.tile(np.array(base, dtype=np.float32), (120, 80, 1))
        b += rng.normal(0.0, 6.0, b.shape)
        return np.clip(b, 0, 255).astype(np.uint8).reshape(-1, 3)

    clouds = [_band((235, 235, 230)), _band((60, 60, 60))]
    monkeypatch.setattr(pose, "person_masked_bands",
                        lambda rgb, landmarker=None: clouds)
    r = TestClient(app).post("/rate", files={"image": ("o.png", _png_bytes(), "image/png")})
    assert r.status_code == 200
    b = r.json()
    assert b["suggestions"] == ["Looks cohesive!"]
    assert b["rating"] >= 8


_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_backend_boots_without_tensorflow():
    # The shipped release bundles no TensorFlow. The rating chain
    # backend.main -> fitcheck_ml.bands -> perception must not pull it in:
    # sys.modules['tensorflow'] = None makes `import tensorflow` raise
    # ImportError, exactly as an absent package would.
    code = (
        "import sys; sys.modules['tensorflow'] = None;"
        "import backend.main;"
        "print('ok')"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert "ok" in r.stdout
