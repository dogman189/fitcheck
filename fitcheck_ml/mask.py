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


def person_mask(rgb: np.ndarray, landmarks: list) -> np.ndarray | None:
    """uint8 (H,W) mask, 1 = person, 0 = background/unknown; None on any failure.

    `landmarks`: normalized (x, y) tuples in pose.py's convention. Every
    failure mode — degenerate geometry, grabCut raising, an unlearnable mask —
    degrades to None so bands.garment_bands falls back cleanly.
    """
    try:
        h, w = rgb.shape[:2]
        ys = np.array([p[1] for p in landmarks]) * h
        xs = np.array([p[0] for p in landmarks]) * w
        pad_x = int(_RECT_PAD_FRAC * (xs.max() - xs.min() + 1))
        pad_y = int(_RECT_PAD_FRAC * (ys.max() - ys.min() + 1))
        rx0 = int(max(0, xs.min() - pad_x))
        rx1 = int(min(w, xs.max() + pad_x + 1))
        ry0 = int(max(0, ys.min() - pad_y))
        ry1 = int(min(h, ys.max() + pad_y + 1))
        if rx1 - rx0 < 1 or ry1 - ry0 < 1:
            return None
        rect = (rx0, ry0, rx1 - rx0, ry1 - ry0)
        mask = np.zeros((h, w), np.uint8)  # all GC_BGD; rect init marks inside as PR_BGD
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(rgb, mask, rect, bgd, fgd, _GRABCUT_ITERS, cv2.GC_INIT_WITH_RECT)
        fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
        if not (_FG_MIN <= fg[ry0:ry1, rx0:rx1].mean() <= _FG_MAX):
            return None
        return fg.astype(np.uint8)
    except Exception:
        return None
