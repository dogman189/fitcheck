"""Combine scoring: wardrobe selections -> 0-10 rating + tips.

Two engines, one interface. The color rules reuse the exact worn-photo
/rate math (features.outfit_features -> cohesion.score_cohesion ->
rating.to_rating) on garment-cutout pixels, so the calibrated constants
stay valid and the template bank (backend.suggestions) keeps producing
deterministic tips from the merged palette. When the pair model is
loaded AND every selected garment carries an embedding, the mean of all
pairwise model scores becomes the headline rating while the rules keep
producing tips, weakest pair first.

load_compat_model degrades the other way: a missing checkpoint is None
(day one is rules-only), a corrupt or unloadable file raises — the
/combine endpoint catches that and degrades to rules with a visible note
(never a crash). Everything is deterministic and offline. The caller
guarantees 2+ items: the endpoint rejects fewer with a 400 and the UI
blocks the request before it is sent.
"""

import itertools
import os

import numpy as np
from PIL import Image

from . import cohesion, features, model as model_mod, rating
# The template bank lives in the app layer; both packages' __init__ files
# are empty, so this library -> backend import cannot cycle.
from backend import suggestions

_ALPHA_MIN = 128  # cutout alpha at/above which a pixel counts as garment
                  # (mirrors garment.py::_ALPHA_MIN)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_CHECKPOINT = os.path.join(_REPO_ROOT, "models", "compat.keras")
_MAX_TIPS = 3     # the tip budget every engine path respects


def load_cutout_pixels(path: str) -> np.ndarray:
    """(N, 3) uint8 garment pixels from a stored RGBA cutout PNG.

    Pillow opens the file (wardrobe.py saves cutouts through Pillow;
    cv2.imread would scramble the RGBA channel order) and only pixels at
    or above _ALPHA_MIN survive — the same garment threshold the capture
    pipeline's segmenter uses.
    """
    with Image.open(path) as opened:
        rgba = np.asarray(opened.convert("RGBA"))
    return rgba[rgba[:, :, 3] >= _ALPHA_MIN, :3]


def load_compat_model(path: str | None = None):
    """The pair-model checkpoint as a loaded Keras model, or None.

    Path resolution mirrors pose.py's asset seam: an explicit path wins,
    else FITCHECK_MODEL_PATH, else models/compat.keras relative to the
    repo root (the _REPO_ROOT/_DEFAULT_ASSET pattern). A missing file
    returns None — day one is rules-only — while a corrupt or unloadable
    file raises: catching that and degrading to rules with a visible note
    is the /combine endpoint's job, so the exception is this module's
    contract, not something to swallow here.
    """
    target = path or os.environ.get("FITCHECK_MODEL_PATH") or _DEFAULT_CHECKPOINT
    if not os.path.exists(target):
        return None
    # Lazy import (garment.py precedent): keras is pulled in only when a
    # checkpoint actually needs loading, so this module — and the whole
    # startup chain — stays importable without TensorFlow installed.
    from keras import models
    return models.load_model(target)


def combine_rules(pixels: list[np.ndarray]) -> dict:
    """Deterministic color-rules rating for a selection's pixel clouds.

    The worn-photo /rate math on garment pixels instead of a photo:
    outfit_features over the bands -> score_cohesion -> to_rating, with
    detect_issues -> suggest for the tips. Same functions, same constants,
    same outputs as the single-photo path.
    """
    feats = features.outfit_features(pixels)
    score = cohesion.score_cohesion(feats)
    return {
        "score": score,
        "rating": rating.to_rating(score),
        "suggestions": suggestions.suggest(suggestions.detect_issues(feats)),
        "engine": "rules",
    }


def _pair_scores(items: list[dict], model) -> list[tuple[int, int, float]]:
    """(i, j, score) per pair, in canonical itertools.combinations order.

    Deterministic: the same items and model always give the same list in
    the same order — which is also what makes the weakest pair resolve to
    the first pair in this order on ties (min keeps the first minimum).
    """
    return [
        (i, j, model_mod.score_pair(model, items[i]["embedding"], items[j]["embedding"]))
        for i, j in itertools.combinations(range(len(items)), 2)
    ]


def rate_combine(items: list[dict], model=None) -> dict:
    """Rate a selection of 2+ garments; never raises on a fallback path.

    items: {"label": str, "cutout_path": str, "embedding": np.ndarray | None}
    per garment.

    Model path (model present AND every item embedded): headline =
    to_rating(mean of all pairwise score_pair), engine "model", tips =
    the rule-based tips with the weakest pair first, capped at 3.
    Otherwise the rules result — with a visible note when the model was
    expected but some garment lacks an embedding (never silently dropped,
    never a 4xx).
    """
    pixels = [load_cutout_pixels(item["cutout_path"]) for item in items]
    result = combine_rules(pixels)
    missing = sum(1 for item in items if item["embedding"] is None)
    if model is not None and missing == 0:
        pairs = _pair_scores(items, model)
        mean = float(np.mean([score for _, _, score in pairs]))
        result["score"] = mean
        result["rating"] = rating.to_rating(mean)
        result["engine"] = "model"
        i, j, _ = min(pairs, key=lambda pair: pair[2])  # first minimum wins ties
        result["suggestions"] = (
            [f"Weakest pair: {items[i]['label']} x {items[j]['label']}."]
            + result["suggestions"]
        )[:_MAX_TIPS]
        result["note"] = None
    elif model is not None and missing > 0:
        result["note"] = f"{missing} garment(s) lack embeddings — rated with color rules."
    else:
        result["note"] = None
    return result
