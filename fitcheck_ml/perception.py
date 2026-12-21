"""Rough garment perception for worn-outfit photos (learning MVP).

A worn photo is one image; the coordination rating needs item-to-item
comparison, so we split the photo into horizontal garment bands by finding
rows where the mean color changes sharply (top garment vs bottom garment,
roughly). This is deliberately crude: real garment segmentation/ parsing is
out of scope for the MVP. Guaranteed: >= 1 region for ANY input, including
blank or solid-color images (Review Focus #2).
"""

import cv2
import numpy as np

_MAX_REGIONS = 4
_BOUNDARY_THRESHOLD = 20.0
# Minimum grayscale std for the midpoint fallback: below this the image is
# effectively uniform (blank/solid) and must stay a single region
# (Review Focus #2); above it, a "no boundary found" result is a low-contrast
# outfit rather than an empty photo (final review I4).
_MIN_CONTENT_STD = 1.0


def _to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return image
    return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)


def segment_garments(image: np.ndarray) -> list[np.ndarray]:
    """Split an RGB photo into horizontal garment-band crops (>= 1 region).

    Boundaries are rows whose mean color jumps sharply relative to the row
    above. Strongest jumps win; candidates too close together are suppressed;
    at most _MAX_REGIONS bands are returned. Blank/solid images yield one
    region (the whole image).

    Fallback: if no jump cleared the threshold but the photo clearly has
    content (grayscale std >= _MIN_CONTENT_STD), split at the midpoint so a
    dark-on-dark outfit still yields a pair for the compatibility model
    instead of a forced 0/10 that no amount of training can fix (I4).
    """
    rgb = _to_rgb(image)
    h = rgb.shape[0]
    if h < 2 or rgb.shape[1] < 2:
        return [rgb]

    row_means = rgb.reshape(h, rgb.shape[1], 3).mean(axis=1)  # (h, 3) mean RGB per row
    jumps = np.linalg.norm(np.diff(row_means, axis=0), axis=1)
    min_gap = max(8, h // 10)

    picked: list[int] = []
    for i in np.argsort(jumps, kind="stable")[::-1]:
        if jumps[i] < _BOUNDARY_THRESHOLD:
            break
        if any(abs(i - p) < min_gap for p in picked):
            continue
        picked.append(int(i))
        if len(picked) >= _MAX_REGIONS - 1:
            break

    if not picked and h >= 4 and cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).std() > _MIN_CONTENT_STD:
        picked.append(h // 2)

    edges = [0] + [p + 1 for p in sorted(picked)] + [h]
    return [rgb[edges[i]:edges[i + 1]] for i in range(len(edges) - 1)]


def embed_outfit(image: np.ndarray) -> list[np.ndarray]:
    """Embed each garment band of an RGB photo (one 128-d vector per band)."""
    # Lazy: the shipped release bundles no TensorFlow (see
    # docs/superpowers/specs/2026-12-20-release-dmg-design.md).
    from . import embedding
    return [embedding.embed(region) for region in segment_garments(image)]
