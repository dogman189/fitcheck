"""GrabCut person mask for garment bands.

Pose band crops are column spans: on street photos the wall, chair, and brick
inside the span end up in the color features and the rating scores the scenery.
This module carves the person out: GrabCut seeded with a rectangle from the
pose-landmark span, foreground blob kept, degenerate results rejected so the
caller falls back to unmasked crops. Deterministic and offline: cv2.grabCut
with rect init, no network, no weights beyond OpenCV's bundled.
"""

import cv2
import numpy as np

_RECT_PAD_FRAC = 0.10     # pad added to each side of the rect, relative to the landmark span
_GRABCUT_ITERS = 5        # iterations: enough to lock onto a sharp blob, few enough to stay fast
_FG_MIN = 0.10            # foreground fraction of the rect below this: the mask learned nothing
_FG_MAX = 0.95            # above this: GrabCut collapsed to rect-everything (person + background)
_GRABCUT_MAX_EDGE = 1024  # longest edge GrabCut runs on: a 12 MP phone photo costs
                          # ~4 s at native resolution and /rate blocks the event
                          # loop; the mask only has to be good enough for band-row
                          # segmentation, so big photos are downscaled, segmented,
                          # and the mask is upsampled back to input resolution.


def person_mask(rgb: np.ndarray, landmarks: list) -> np.ndarray | None:
    """uint8 (H,W) mask, 1 = person, 0 = background/unknown; None on any failure.

    `landmarks`: normalized (x, y) tuples in pose.py's convention. Every
    failure mode — degenerate geometry, grabCut raising, an unlearnable mask —
    degrades to None so bands.garment_bands falls back cleanly. Output shape
    always equals rgb.shape[:2]: GrabCut runs on a downscaled copy (longest
    edge <= _GRABCUT_MAX_EDGE) and the binary mask is upsampled back, so
    callers intersect it with full-resolution bands unchanged.
    """
    try:
        h, w = rgb.shape[:2]
        # Downscale first: bounding the longest edge caps GrabCut's cost on
        # large uploads (mask quality stays ample for band-row segmentation).
        # Deterministic: fixed scale, fixed interpolation, rect init — the
        # same input gives a byte-identical mask.
        long_edge = max(h, w)
        scale = _GRABCUT_MAX_EDGE / long_edge
        if scale < 1.0:
            sw = max(1, int(round(w * scale)))
            sh = max(1, int(round(h * scale)))
            small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            small, sw, sh = rgb, w, h
        ys = np.array([p[1] for p in landmarks]) * sh
        xs = np.array([p[0] for p in landmarks]) * sw
        pad_x = int(_RECT_PAD_FRAC * (xs.max() - xs.min() + 1))
        pad_y = int(_RECT_PAD_FRAC * (ys.max() - ys.min() + 1))
        rx0 = int(max(0, xs.min() - pad_x))
        rx1 = int(min(sw, xs.max() + pad_x + 1))
        ry0 = int(max(0, ys.min() - pad_y))
        ry1 = int(min(sh, ys.max() + pad_y + 1))
        if rx1 - rx0 < 1 or ry1 - ry0 < 1:
            return None
        rect = (rx0, ry0, rx1 - rx0, ry1 - ry0)
        mask = np.zeros((sh, sw), np.uint8)  # all GC_BGD; rect init marks inside as PR_BGD
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(small, mask, rect, bgd, fgd, _GRABCUT_ITERS, cv2.GC_INIT_WITH_RECT)
        fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
        if not (_FG_MIN <= fg[ry0:ry1, rx0:rx1].mean() <= _FG_MAX):
            return None
        if (sw, sh) != (w, h):
            fg = cv2.resize(fg.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        return fg.astype(np.uint8)
    except Exception:
        return None
