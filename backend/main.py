"""Fitcheck backend: POST /rate — worn outfit photo -> coordination rating + suggestions.

Pipeline: decode -> garment regions -> embeddings -> pairwise compatibility
scores -> aggregate to 0-1 -> map to 0-10 rating; photo features + pair
scores -> issue detection -> template-bank suggestions. Everything runs
locally/offline once the exported model is in place.
"""

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend import model_loader, suggestions
from fitcheck_ml import aggregate, features, perception, rating
from fitcheck_ml.model import score_pair

class InvalidUploadError(Exception):
    """The uploaded bytes are not a decodable image."""


app = FastAPI(title="fitcheck")

# The Electron renderer loads from a file:// origin; without CORS headers the
# renderer cannot read API responses. The backend binds to 127.0.0.1 only,
# so a wildcard origin here stays a local-only surface.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_model_cache: dict = {}


def _get_model():
    """Load (and cache per path) the exported model; 503 if missing/corrupt."""
    path = model_loader.model_path()
    if path not in _model_cache:
        try:
            loaded = model_loader.load_model(path)
        except model_loader.ModelLoadError:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"model unavailable: the model at {path} could not be "
                    "loaded — re-export from Colab and replace the file."
                ),
            )
        if loaded is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"model unavailable: no exported model at {path}. Train on "
                    "Colab (training/fitcheck_train.ipynb) and place the model "
                    "at that path."
                ),
            )
        _model_cache[path] = loaded
    return _model_cache[path]


def _decode(image_bytes: bytes):
    """Decode upload bytes to an RGB ndarray, or None if not an image."""
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def run_pipeline(image_bytes: bytes) -> dict:
    """Rate one outfit photo: perceive -> score pairs -> aggregate -> rating + tips."""
    rgb = _decode(image_bytes)
    if rgb is None:
        raise InvalidUploadError("upload is not a valid image")

    model = _get_model()
    embeddings = perception.embed_outfit(rgb)
    pair_scores = [
        score_pair(model, embeddings[i], embeddings[j])
        for i in range(len(embeddings))
        for j in range(i + 1, len(embeddings))
    ]

    score = aggregate.aggregate(pair_scores)
    feats = features.extract_features(rgb)
    issues = suggestions.detect_issues(feats)  # pair scores gone from this path in Task 7

    return {
        "score": score,
        "rating": rating.to_rating(score),
        "suggestions": suggestions.suggest(issues),
    }


@app.post("/rate")
async def rate(image: UploadFile = File(...)):
    """Accept a multipart image upload; return score/rating/suggestions.

    Invalid or corrupt uploads -> 400 (Review Focus #1);
    missing or unreadable exported model -> 503 (Review Focus #3).
    """
    data = await image.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty upload")
    try:
        return run_pipeline(data)
    except InvalidUploadError:
        raise HTTPException(status_code=400, detail="upload is not a valid image")
