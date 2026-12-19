"""Combine scoring tests: offline, synthetic fixtures, recomputed expectations.

Synthetic cutouts are temp RGBA PNGs written with Pillow; the model path
passes a real build_model(128) object straight to rate_combine — no
checkpoint file, no network. Exact ratings and tips are asserted by
recomputation from the same public functions combine consumes, never magic
numbers. (The plan's test block imports fitcheck_ml.suggestions, which does
not exist in this repo — the template bank lives at backend.suggestions.)
"""

import numpy as np
import pytest
from PIL import Image

import fitcheck_ml.combine as combine
import fitcheck_ml.features as features
import fitcheck_ml.cohesion as cohesion
import fitcheck_ml.rating as rating
from backend import suggestions
from fitcheck_ml.model import build_model, score_pair
from fitcheck_ml.export import export_model


def _cutout(tmp_path, name, color):
    img = np.zeros((32, 32, 4), np.uint8)
    img[:, :, :3] = color
    img[:, :, 3] = 255
    p = tmp_path / name
    Image.fromarray(img).save(p, "PNG")
    return str(p)


def _items(tmp_path):
    return [
        {"label": "tee", "cutout_path": _cutout(tmp_path, "a.png", (235, 235, 230)), "embedding": None},
        {"label": "jeans", "cutout_path": _cutout(tmp_path, "b.png", (60, 60, 60)), "embedding": None},
    ]


def test_rules_path_matches_worn_photo_math(tmp_path):
    items = _items(tmp_path)
    out = combine.rate_combine(items, None)
    feats = features.outfit_features([
        combine.load_cutout_pixels(items[0]["cutout_path"]),
        combine.load_cutout_pixels(items[1]["cutout_path"]),
    ])
    expected = rating.to_rating(cohesion.score_cohesion(feats))
    assert out["engine"] == "rules"
    assert out["rating"] == expected
    assert out["suggestions"] == suggestions.suggest(suggestions.detect_issues(feats))
    assert out["suggestions"]  # non-empty, from the template bank


def test_model_path_is_mean_of_pairs(tmp_path):
    model = build_model(128)
    items = _items(tmp_path)
    items[0]["embedding"] = np.full(128, 0.5, np.float32)
    items[1]["embedding"] = np.full(128, 0.5, np.float32)
    out = combine.rate_combine(items, model)
    s = score_pair(model, items[0]["embedding"], items[1]["embedding"])
    assert out["engine"] == "model"
    assert out["rating"] == rating.to_rating(s)   # one pair: mean == that pair
    assert out["suggestions"][0].startswith("Weakest pair")
    assert "tee" in out["suggestions"][0] and "jeans" in out["suggestions"][0]
    assert len(out["suggestions"]) <= 3


def test_missing_embedding_falls_back_with_note(tmp_path):
    model = build_model(128)
    items = _items(tmp_path)
    items[0]["embedding"] = np.full(128, 0.5, np.float32)   # items[1] stays None
    out = combine.rate_combine(items, model)
    assert out["engine"] == "rules"
    assert out["note"] is not None and "embedding" in out["note"]


def test_no_model_is_rules(tmp_path):
    out = combine.rate_combine(_items(tmp_path), None)
    assert out["engine"] == "rules" and out["note"] is None


def test_deterministic(tmp_path):
    items = _items(tmp_path)
    assert combine.rate_combine(items, None) == combine.rate_combine(items, None)


def test_load_cutout_pixels_keeps_opaque_only(tmp_path):
    # The cutout contract: Pillow-open the RGBA PNG, keep alpha >= 128.
    img = np.zeros((4, 4, 4), np.uint8)
    img[0:2, :, :3] = 200
    img[0:2, :, 3] = 255
    img[2:4, :, 3] = 100  # below the threshold: background
    p = tmp_path / "half.png"
    Image.fromarray(img).save(p, "PNG")
    px = combine.load_cutout_pixels(str(p))
    assert px.shape == (8, 3) and px.dtype == np.uint8


def test_load_compat_model_missing_returns_none(tmp_path):
    assert combine.load_compat_model(str(tmp_path / "nope.keras")) is None


def test_load_compat_model_env_override_loads_exported_stub(tmp_path, monkeypatch):
    # Real build_model(128) exported to a temp path (the design doc's smoke
    # pattern): local Keras save/load, no repo checkpoint, no network.
    p = export_model(build_model(128), str(tmp_path / "stub"))
    monkeypatch.setenv("FITCHECK_MODEL_PATH", p)
    m = combine.load_compat_model(None)
    assert m is not None
    assert 0.0 <= score_pair(m, np.zeros(128, np.float32), np.zeros(128, np.float32)) <= 1.0


def test_load_compat_model_corrupt_raises(tmp_path, monkeypatch):
    # Corrupt/unloadable raises — the /combine endpoint (Task 5) catches it
    # and degrades to rules with a visible note; this module never swallows.
    bad = tmp_path / "bad.keras"
    bad.write_bytes(b"this is not a keras checkpoint")
    monkeypatch.setenv("FITCHECK_MODEL_PATH", str(bad))
    with pytest.raises(Exception):
        combine.load_compat_model(None)
