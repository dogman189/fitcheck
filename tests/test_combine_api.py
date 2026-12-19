"""POST /combine endpoint contract: status codes, engine, notes via TestClient.

capture_garment is monkeypatched to a fixed fake (same pattern as
test_garment_api.py), so no test loads rembg for capture. The fake cutout is
all-zero RGBA (alpha 0), so load_cutout_pixels yields an empty pixel cloud
and the rules score degenerate stats — these tests pin the *endpoint
contract* (status codes, engine, notes), not rating quality; Task 4's tests
pin that with real pixel fixtures. No test depends on the repo's
models/compat.keras stub (controller Ruling 2): the corrupt case points
FITCHECK_MODEL_PATH at a garbage file, and the missing-embedding case
exports a real build_model(128) to a temp path (the test_combine.py
pattern) — the missing-embeddings note only appears when a model loads, and
this worktree carries no checkpoint at the default path.
"""

import io

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

import fitcheck_ml.garment as garment
from fitcheck_ml.export import export_model
from fitcheck_ml.model import build_model
from backend.main import app


def _png():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (200, 30, 30)).save(buf, "PNG")
    return buf.getvalue()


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
    # The missing-embeddings note only appears when a checkpoint loads
    # (rate_combine's contract). The repo stub is off-limits (Ruling 2) and
    # this worktree has no checkpoint at the default path, so a real
    # build_model(128) is exported to a temp path — local Keras save/load,
    # offline, the test_combine.py pattern.
    p = export_model(build_model(128), str(tmp_path / "stub.keras"))
    monkeypatch.setenv("FITCHECK_MODEL_PATH", p)
    c, ids = _seed_two(monkeypatch, tmp_path, embedding=None)
    r = c.post("/combine", json={"ids": ids})
    assert r.status_code == 200
    assert r.json()["engine"] == "rules"
    assert "embedding" in r.json()["note"]


def test_combine_deterministic(monkeypatch, tmp_path):
    c, ids = _seed_two(monkeypatch, tmp_path)
    assert c.post("/combine", json={"ids": ids}).json()["rating"] == \
           c.post("/combine", json={"ids": ids}).json()["rating"]
