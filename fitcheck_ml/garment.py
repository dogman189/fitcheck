"""Garment capture pipeline: one photo in, wardrobe-ready record out.

A wardrobe photo is a garment shot close-up on a plain background — far
simpler than the worn-photo /rate path, which has to carve a person out of
street scenery. This module turns one RGB photo into everything the wardrobe
store and the combine pipeline consume:

  pixels       (N, 3) uint8 garment-pixel cloud — the color features and
               combine rules score exactly these pixels
  cutout_rgba  (H, W, 4) uint8 — the display/storage cutout (RGB plus alpha
               255 inside the garment, 0 outside), cropped to the mask's
               bounding box
  features     color statistics over the garment pixels (features.py)
  embedding    (128,) float32 pair-model input, when the backbone loads
  note         visible explanation of any degraded stage, else None

Segmentation degrades in three steps, each injectable for tests: rembg's
U²-Net cutout first, GrabCut seeded with a centered rect second (mirroring
mask.py), and the whole photo last — with a note telling the caller what
fell back. Embedding degrades to None + note when TensorFlow or the
ImageNet weights are missing. Everything is deterministic and offline: the
only network touches are the one-time setup downloads (rembg's U²-Net
weights, the embedding backbone's weights); tests inject fakes for both.
"""

import cv2
import numpy as np

from . import features

_MAX_EDGE = 1024       # longest edge the pipeline runs on (mirrors mask.py's
                       # _GRABCUT_MAX_EDGE): a 12 MP phone photo costs seconds
                       # at native resolution and the features don't need it
_ALPHA_MIN = 128       # rembg alpha at/above which a pixel counts as garment
_GRABCUT_ITERS = 5     # same iteration count as mask.py: enough to lock onto
                       # a sharp blob, few enough to stay fast
_FG_MIN = 0.10         # foreground fraction of the rect below this: the mask
                       # learned nothing (mask.py's degeneracy bounds)
_FG_MAX = 0.95         # above this: GrabCut collapsed to rect-everything
_RECT_FRAC = 0.80      # GrabCut rect: the centered box covering this fraction
                       # of each edge. A wardrobe photo frames the garment
                       # close-up, so the rect assumes the garment spans most
                       # of the frame and GrabCut refines the boundary from
                       # there (mask.py pads a pose-landmark span instead;
                       # there are no landmarks here).

_session = None  # one rembg session per process: new_session() loads the
                 # U²-Net weights, which dominates the first capture


def downscale(rgb: np.ndarray, max_edge: int = _MAX_EDGE) -> np.ndarray:
    """Cap the longest edge at max_edge (INTER_AREA), mirroring mask.py's
    GrabCut downscale. Photos already within bounds pass through unchanged.
    Deterministic: fixed scale, fixed interpolation."""
    h, w = rgb.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_edge:
        return rgb
    scale = max_edge / long_edge
    sw = max(1, int(round(w * scale)))
    sh = max(1, int(round(h * scale)))
    return cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Binary mask with only the largest foreground blob kept (uint8 0/1).

    cv2.connectedComponentsWithStats labels every blob; the largest by area
    survives, everything else becomes background. Ties resolve to the lowest
    label, so the same mask always gives the same output.
    """
    nlabels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    out = np.zeros(mask.shape, np.uint8)
    if nlabels > 1:
        keep = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1  # label 0 is background
        out[labels == keep] = 1
    return out


def _rembg_session():
    """One rembg session per process: new_session() loads the U²-Net weights
    (the one-time setup download) and the session reuses them for every
    capture. The model is pinned to u2net — rembg's newer default (bria-rmbg)
    is a gigabyte-scale download outside this app's setup budget."""
    global _session
    if _session is None:
        from rembg import new_session
        _session = new_session("u2net")
    return _session


def segment_garment(rgb: np.ndarray) -> np.ndarray | None:
    """uint8 (H, W) mask, 1 = garment, 0 = background; None when segmentation
    cannot produce a usable mask (capture_garment then falls back to the
    whole photo).

    Primary: rembg's U²-Net cutout — imported lazily (ImportError when rembg
    is not installed), one cached session per process. Any failure — missing
    package, runtime error, empty foreground — degrades to the GrabCut
    fallback below. Offline once the U²-Net weights are local.
    """
    try:
        from rembg import remove
        rgba = np.asarray(remove(rgb, session=_rembg_session()))
        alpha = rgba[..., 3]
        fg = alpha >= _ALPHA_MIN
        if fg.any():
            return fg.astype(np.uint8)
    except Exception:
        pass
    return _grabcut_mask(rgb)


def _grabcut_mask(rgb: np.ndarray) -> np.ndarray | None:
    """GrabCut fallback seeded with a centered rect, mirroring mask.py:
    GrabCut runs on a copy downscaled to _MAX_EDGE (bounded cost on big
    photos), the mask is upsampled back to input resolution, and degenerate
    results are rejected (foreground fraction outside [_FG_MIN, _FG_MAX] —
    the mask learned nothing, or GrabCut collapsed to rect-everything).
    Any failure returns None, so capture_garment falls back to the whole
    photo. Deterministic: rect init, fixed interpolation."""
    try:
        h, w = rgb.shape[:2]
        long_edge = max(h, w)
        scale = _MAX_EDGE / long_edge
        if scale < 1.0:
            sw = max(1, int(round(w * scale)))
            sh = max(1, int(round(h * scale)))
            small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            small, sw, sh = rgb, w, h
        # Centered rect assuming the garment spans _RECT_FRAC of each edge;
        # GrabCut refines the boundary from there.
        rw = max(1, int(sw * _RECT_FRAC))
        rh = max(1, int(sh * _RECT_FRAC))
        rx0 = (sw - rw) // 2
        ry0 = (sh - rh) // 2
        rx1, ry1 = rx0 + rw, ry0 + rh
        rect = (rx0, ry0, rw, rh)
        mask = np.zeros((sh, sw), np.uint8)  # all GC_BGD; rect init marks inside as PR_BGD
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(small, mask, rect, bgd, fgd, _GRABCUT_ITERS, cv2.GC_INIT_WITH_RECT)
        fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
        if not (_FG_MIN <= fg[ry0:ry1, rx0:rx1].mean() <= _FG_MAX):
            return None
        if (sw, sh) != (h, w):
            fg = cv2.resize(fg.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        return fg.astype(np.uint8)
    except Exception:
        return None


def embed_garment(rgb: np.ndarray) -> np.ndarray | None:
    """(128,) float32 embedding via embedding.embed, or None when the
    backbone is unavailable — TensorFlow missing, ImageNet weights absent,
    or any runtime failure. The import is lazy so this module (and the whole
    capture pipeline) stays importable and usable without TensorFlow."""
    try:
        from . import embedding
        return embedding.embed(rgb)
    except Exception:
        return None


def capture_garment(rgb: np.ndarray, segmenter=None, embedder=None) -> dict:
    """Photograph one garment: pixels + cutout + color features + embedding.

    Every stage degrades softly — this never raises on a bad photo:

      no mask (or an empty one) -> the whole downscaled photo becomes the
      capture, with a segmentation note;
      embedding failure         -> embedding None, with an embedding note.

    Keys (the wardrobe store and combine pipeline consume these):
      pixels       (N, 3) uint8 garment-pixel cloud — what features and the
                   combine rules score, cropped to the mask's bounding box;
      cutout_rgba  (H, W, 4) uint8 — display/storage cutout: RGB plus alpha
                   255 inside the garment mask, 0 outside, also cropped to
                   the bounding box (pixel count == cutout area);
      features     features.outfit_features([pixels]);
      embedding    (128,) float32 or None;
      note         str | None — any fallbacks, "; "-joined; None when both
                   stages succeeded.

    segmenter/embedder default to segment_garment/embed_garment resolved at
    call time from the module namespace — monkeypatching the module redirects
    them, and tests inject fakes.
    """
    small = downscale(rgb)
    seg = segmenter if segmenter is not None else segment_garment
    emb = embedder if embedder is not None else embed_garment
    mask = seg(small)

    notes: list[str] = []
    if mask is None or not np.any(mask):
        # No foreground anywhere: the photo itself is the capture.
        pixels = small.reshape(-1, 3)
        cutout = np.dstack([small, np.full(small.shape[:2], 255, np.uint8)])
        notes.append("segmentation unavailable — captured on the whole photo")
    else:
        # Crop to the garment's bounding box: pixels and cutout stay the same
        # size, and the stored cutout is just the garment, not the frame
        # around it.
        ys, xs = np.where(mask != 0)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = small[y0:y1, x0:x1]
        crop_mask = mask[y0:y1, x0:x1]
        pixels = crop[crop_mask != 0]
        cutout = np.dstack([crop, (crop_mask != 0).astype(np.uint8) * 255])

    feats = features.outfit_features([pixels])
    try:
        embedding = emb(cutout[..., :3])  # RGB view of the cutout
    except Exception:
        embedding = None
    if embedding is None:
        notes.append("embedding unavailable — pair-model scoring off for this item")

    return {
        "pixels": pixels,
        "cutout_rgba": cutout,
        "features": feats,
        "embedding": embedding,
        "note": "; ".join(notes) if notes else None,
    }
