"""Fitcheck backend: POST /rate — worn outfit photo -> coordination rating + suggestions.

Pipeline: decode -> garment bands (person-masked pose pixels via GrabCut, with
a border-bar-strip + color-jump fallback) -> color features on the bands ->
deterministic cohesion score -> 0-10 rating; band features -> issue detection
-> template-bank suggestions. Everything runs locally/offline: the pose asset
is cached on first use, and the pairwise compatibility model is out of the
runtime path (its scores on worn photos track background texture, not garments
— see docs/superpowers/specs/2026-12-16-feature-based-rating-design.md).
"""

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend import history, suggestions
from backend.images import decode_image
from backend.wardrobe import router
from fitcheck_ml import bands as bands_mod, cohesion, features, pose, rating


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

# Wardrobe capture/list/delete/image/reembed routes live in backend.wardrobe.
# History journal routes (list/image/delete) live in backend.history.
app.include_router(router)
app.include_router(history.router)


def run_pipeline(image_bytes: bytes) -> dict:
    """Rate one outfit photo: bands -> features -> cohesion -> rating + tips."""
    rgb = decode_image(image_bytes)
    if rgb is None:
        raise InvalidUploadError("upload is not a valid image")

    garment_bands = bands_mod.garment_bands(rgb, pose_provider=pose.person_masked_bands)
    feats = features.outfit_features(garment_bands)
    score = cohesion.score_cohesion(feats)
    issues = suggestions.detect_issues(feats)

    return {
        "score": score,
        "rating": rating.to_rating(score),
        "suggestions": suggestions.suggest(issues),
    }


@app.post("/rate")
async def rate(image: UploadFile = File(...)):
    """Accept a multipart image upload; return score/rating/suggestions.

    Invalid or corrupt uploads -> 400 (Review Focus #1). No model file is
    required: the rating path is deterministic color analysis on garment
    bands, with a pose-asset cache that degrades to the band fallback
    offline. Successful ratings are journaled to the local history store
    (best-effort: a save failure never fails the request).
    """
    data = await image.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty upload")
    try:
        result = run_pipeline(data)
    except InvalidUploadError:
        raise HTTPException(status_code=400, detail="upload is not a valid image")
    try:
        # Journal the rating (photo bytes + result) after a successful rating.
        # Best-effort: a disk failure must never fail the rating — the rating
        # is the primary output, the journal is the convenience.
        history.save_rating(data, image.filename, result)
    except Exception:
        pass
    return result
