"""Classical color features for outfit photos.

All images are RGB uint8 arrays (H, W, 3) — the convention used across
fitcheck_ml (OpenCV loads BGR; callers convert to RGB before calling in).
"""

import cv2
import numpy as np

_BIN = 32  # quantization bin size for palette / color counting
_MAX_PALETTE = 5
_MIN_BIN_FRAC = 0.01  # bins holding < this fraction of pixels are noise, not colors
_MERGE_DIST = 40.0    # bin RGB centers within this distance are the same color


def _distinct_color_count(counts: np.ndarray) -> int:
    """Count perceptually distinct colors that carry meaningful pixel mass.

    Raw occupied-bin counts overcount: photo noise (JPEG artifacts, lighting,
    fabric texture) splits one muted color across many adjacent quantization
    bins, so a cohesive muted colorway can report dozens of "colors". Instead we
    (1) drop bins holding < _MIN_BIN_FRAC of the image — noise, not a color —
    and (2) merge the survivors whose RGB centers lie within _MERGE_DIST of each
    other, so a single color spread over neighboring bins counts once. Union-find
    gives the transitive closure of "same color".
    """
    total = int(counts.sum())
    if total == 0:
        return 0
    sig = np.flatnonzero(counts >= _MIN_BIN_FRAC * total)
    if sig.size == 0 and total > 0:
        # No bin carries enough pixel mass (complex scene or heavy noise):
        # falling back to "one color" here silently disables the color_clash
        # gate on exactly the photos it exists for. Rescue by merging the top
        # 8 occupied bins instead — bounded work, and distinct colors stay
        # distinct unless noise chain-merges them (heavy noise around a
        # single color can still collapse to 1; that is the honest answer).
        occupied = np.flatnonzero(counts > 0)
        sig = occupied[np.argsort(-counts[occupied])[:8]]
    # RGB center of each significant bin (same decode used for palette below).
    r = ((sig >> 10) & 31) * _BIN + _BIN // 2
    g = ((sig >> 5) & 31) * _BIN + _BIN // 2
    b = (sig & 31) * _BIN + _BIN // 2
    pts = np.stack((r, g, b), axis=1).astype(np.float64)
    n = pts.shape[0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Significant bins hold >= 1% of pixels on the normal path (n <= 100);
    # the rescue path caps n at 8. Either way this pairwise pass stays small.
    dist = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    for i in range(n):
        for j in range(i + 1, n):
            if dist[i, j] < _MERGE_DIST:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[ra] = rb
    return len({find(i) for i in range(n)})


def _as_rgb(image: np.ndarray) -> np.ndarray:
    """Grayscale (H, W) -> RGB (H, W, 3); RGB passes through unchanged."""
    if image.ndim == 3:
        return image
    return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)


def _pixel_stats(pixels: np.ndarray) -> dict:
    """Color statistics over (N, 3) uint8 pixels — the shared core of both
    entry points below, so band-level and whole-photo features agree."""
    img = pixels.reshape(1, -1, 3)  # cv2 needs (H, W, C)

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    brightness = float(np.mean(hsv[:, :, 2]))
    saturation = float(np.mean(hsv[:, :, 1]) / 255.0)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    contrast = float(np.clip(np.std(gray) / 127.5, 0.0, 1.0))

    # Quantize each channel into 8 bins; pack (r, g, b) bin indices into one int.
    quant = pixels // _BIN
    packed = (
        quant[:, 0].astype(np.int32) << 10
        | quant[:, 1].astype(np.int32) << 5
        | quant[:, 2].astype(np.int32)
    )
    counts = np.bincount(packed.ravel())
    color_count = _distinct_color_count(counts)

    order = np.argsort(-counts, kind="stable")  # most common bin first
    palette = []
    for idx in order:
        if counts[idx] == 0:
            break
        if len(palette) >= _MAX_PALETTE:
            break
        b = int(idx)
        palette.append(
            (
                (b >> 10) * _BIN + _BIN // 2,
                ((b >> 5) & 31) * _BIN + _BIN // 2,
                (b & 31) * _BIN + _BIN // 2,
            )
        )

    return {
        "brightness": brightness,
        "saturation": saturation,
        "contrast": contrast,
        "color_count": color_count,
        "palette": palette,
    }


def extract_features(image: np.ndarray) -> dict:
    """Extract color statistics from an RGB image.

    Returns keys:
      brightness: float 0-255 (mean HSV value channel)
      saturation: float 0-1  (mean HSV saturation channel)
      contrast:   float 0-1  (std-dev of grayscale, normalized)
      color_count:int      (number of distinct colors with meaningful pixel mass)
      palette:    list of up to 5 (r, g, b) tuples, most common first
    """
    return _pixel_stats(_as_rgb(image).reshape(-1, 3))


def outfit_features(bands: list[np.ndarray]) -> dict:
    """Same keys as extract_features, computed over the pixels of all bands.

    Garment bands (not the whole photo) keep background texture out of the
    color statistics: color_count stops over-counting scenery and stops
    collapsing to 1 on complex scenes. Bands may be (H,W,3) crops, (H,W)
    grayscale, or (N,3) uint8 pixel clouds from the masked pose path. Empty
    bands -> degenerate single-black-pixel stats, never a crash.
    """
    if not bands:
        return extract_features(np.zeros((1, 1, 3), dtype=np.uint8))
    pixels = np.concatenate([
        b if b.ndim == 2 and b.shape[1] == 3 else _as_rgb(b).reshape(-1, 3)
        for b in bands
    ])
    return _pixel_stats(pixels)
