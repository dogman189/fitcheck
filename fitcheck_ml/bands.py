"""Garment-band extraction: pose-first, uniform-bar fallback.

Street photos carry watermark bars, letterboxing, and background scenery that
poison both the color-jump segmenter and the color features. This module
decides *which* bands the rating pipeline sees:

1. a pose provider (shoulder/hip/ankle landmarks) if one is supplied and
   returns bands — the accurate path;
2. otherwise: strip uniform border bars (near-monochrome dark/light edge
   lines), then the existing color-jump `segment_garments` on what remains.

Deterministic, no network, no mediapipe import here. Blank/solid images
survive the whole chain with >= 1 region (Review Focus #2).
"""

import cv2
import numpy as np

from . import perception

_STRIP_STD_MAX = 20.0      # a line this uniform is bar material, not garment texture
_STRIP_MEAN_DARK = 40.0    # near-black bar ceiling (grayscale mean)
_STRIP_MEAN_LIGHT = 215.0  # near-white bar floor (grayscale mean)
_MAX_STRIP_FRAC = 0.5      # never peel more than half an edge: bars run tall,
                           # the cap is what stops garment-eating
_MIN_STRIP_ROWS = 8        # a peeled run shorter than this is content, not a bar


def _to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return image
    return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)


def _line_is_bar(line: np.ndarray) -> bool:
    """One row/column of pixels: near-uniform AND extreme brightness -> bar.

    Watermark strips and letterbox bars are flat dark or light bands; garment
    rows carry texture and mid-tone brightness. Per-line test, so a bar's
    internal text rows cannot drag a strip-level average into lying.
    """
    gray = cv2.cvtColor(line.reshape(1, -1, 3), cv2.COLOR_RGB2GRAY).ravel()
    return (
        float(np.std(gray)) <= _STRIP_STD_MAX
        and (float(np.mean(gray)) <= _STRIP_MEAN_DARK
             or float(np.mean(gray)) >= _STRIP_MEAN_LIGHT)
    )


def _is_uniform(image: np.ndarray) -> bool:
    """True when every pixel is the same color — nothing to strip.

    Equality against the first pixel is O(N); np.unique(axis=0) sorts rows
    (O(N log N)) and ran on every fallback-path call — review M3.
    """
    return bool(np.all(image == image.reshape(-1, 3)[0]))


def _peel_lines(arr: np.ndarray, axis: int, from_end: bool) -> np.ndarray:
    """Peel bar-like lines from one edge of `arr` along `axis` (capped)."""
    a = np.moveaxis(arr, axis, 0)
    n = a.shape[0]
    limit = int(n * _MAX_STRIP_FRAC)
    idxs = range(n - 1, -1, -1) if from_end else range(n)
    k = 0
    for i in idxs:
        if k >= limit or not _line_is_bar(a[i]):
            break
        k += 1
    if 0 < k < _MIN_STRIP_ROWS:
        return arr
    if from_end:
        a = a[: n - k]
    else:
        a = a[k:]
    return np.moveaxis(a, 0, axis)


def strip_border_bars(image: np.ndarray) -> np.ndarray:
    """Remove uniform border bars (watermarks, letterboxing) from all edges.

    Peels top/bottom rows then left/right columns, each capped at half the
    edge. A whole-image-uniform photo (blank/solid test fixtures) is returned
    untouched; if peeling would leave a degenerate sliver, the original is
    returned instead.
    """
    rgb = _to_rgb(image)
    if rgb.shape[0] < 2 or rgb.shape[1] < 2 or _is_uniform(rgb):
        return rgb
    rgb = _peel_lines(rgb, 0, False)  # top
    rgb = _peel_lines(rgb, 0, True)   # bottom
    rgb = _peel_lines(rgb, 1, False)  # left
    rgb = _peel_lines(rgb, 1, True)   # right
    if rgb.shape[0] < 8 or rgb.shape[1] < 8 or rgb.size == 0:
        return _to_rgb(image)
    return rgb


def garment_bands(image: np.ndarray, pose_provider=None) -> list[np.ndarray]:
    """Garment bands for the rating pipeline.

    `pose_provider` (callable: RGB image -> list of bands or None) wins when
    it exists and returns bands; a provider that raises or returns nothing
    falls through to strip-then-segment. Guarantees >= 1 region for any
    input: segment_garments already does, and the pose path returns >= 2.
    """
    rgb = _to_rgb(image)
    if pose_provider is not None:
        try:
            out = pose_provider(rgb)
        except Exception:
            out = None
        if out:
            return list(out)
    return perception.segment_garments(strip_border_bars(rgb))
