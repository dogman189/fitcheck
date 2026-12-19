"""Classical color features for outfit photos.

All images are RGB uint8 arrays (H, W, 3) — the convention used across
fitcheck_ml (OpenCV loads BGR; callers convert to RGB before calling in).
"""

import cv2
import numpy as np

_BIN = 32  # quantization bin size for palette / color counting
_MAX_PALETTE = 5
_MIN_BIN_FRAC = 0.01  # bins holding < this fraction of pixels are noise, not colors
_MERGE_DIST = 40.0    # rescue path: bin RGB centers within this distance are the same color
_NEUTRAL_S = 0.12     # saturation below which a color reads as a dark neutral
                      # (black / shadow grey); white never qualifies — its
                      # value (~0.95) fails _NEUTRAL_V and the highlight
                      # clause is what folds near-white into a garment color.
_NEUTRAL_V = 0.12     # value below which a color reads as dark
_MERGE_HUE = 25.0     # hue distance (degrees) within which two colors are one family
_MERGE_S = 0.15       # saturation difference tolerated inside one family
_MERGE_V = 0.30       # value difference tolerated inside one family (lighting shading)
# Highlight clause: a garment's near-white highlights (saturation at or below
# _HL_S) are the same garment color as its hue-adjacent body at nearly the
# same value (images(4): white shirt highlight, sat 0.13, vs light-blue shirt
# — hue 20-40 deg apart, value identical). Hue stays under _HL_HUE so navy
# (60 deg from white) never folds in; value stays under _HL_V so the baguette
# photo's pale-yellow shading bins (value >=0.125 from every warm bin) stay put.
_HL_S = 0.20          # saturation at or below which a bin reads as a highlight
_HL_HUE = 45.0        # hue window for the highlight fold
_HL_V = 0.06          # value window for the highlight fold
# Accessory clause: one accessory colorway can span a big saturation gap at
# close value — bright yellow suspenders next to a muted gold tie base
# (images(4): hue 28-50 deg apart, sat 0.46 vs 0.92, value identical). Hue is
# strictly outside the shading window (_MERGE_HUE): skin tones and their
# shading are hue-adjacent (baguette warm pairs <=10 deg), accessories are
# hue-shifted. The saturation floor (_ACC_S) keeps baguette's skin<->orange
# bins (0.40 apart) apart; the value cap (_ACC_V) keeps its pale-yellow
# shading (0.125-0.251 from warm bins) out of the fold.
_ACC_HUE_MAX = 60.0   # hue window cap for the accessory fold
_ACC_S = 0.45         # saturation gap that marks same accessory, different shade
_ACC_V = 0.10         # value window for the accessory fold


def _bin_centers(sig: np.ndarray) -> np.ndarray:
    """RGB center of each packed quantization bin, uint8 (n, 3)."""
    r = ((sig >> 10) & 31) * _BIN + _BIN // 2
    g = ((sig >> 5) & 31) * _BIN + _BIN // 2
    b = (sig & 31) * _BIN + _BIN // 2
    return np.stack((r, g, b), axis=1).astype(np.uint8)


def _union_groups(n: int, same) -> list[list[int]]:
    """Transitive closure of same(i, j) over range(n), as member-index lists.

    Union-find with path halving. n is the number of significant bins on the
    normal path (<= ~100) or 8 on the rescue path, so the pairwise pass stays
    small either way.
    """
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if same(i, j):
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[ra] = rb
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _family_summary(groups: list[list[int]], pts: np.ndarray,
                    sig: np.ndarray, counts: np.ndarray) -> list[tuple[int, tuple[int, int, int]]]:
    """(mass, representative RGB) per group.

    Representative = mass-weighted mean of the member bin centers, rounded to
    int — the color a viewer would name for the family, not one bin's center.
    """
    out = []
    for members in groups:
        mass = int(counts[sig[members]].sum())
        w = counts[sig[members]].astype(np.float64)
        rep = np.round((pts[members].astype(np.float64) * w[:, None]).sum(axis=0) / mass).astype(int)
        out.append((mass, (int(rep[0]), int(rep[1]), int(rep[2]))))
    return out


def _hsv_families(sig: np.ndarray, counts: np.ndarray) -> list[tuple[int, tuple[int, int, int]]]:
    """Merge significant bins into color families.

    Two bins share a family when their RGB centers lie within _MERGE_DIST
    (the chain rule the pre-family pipeline used: adjacent bins of one shaded
    color are near-neighbors no matter what hue says — 32-wide bin centers
    scatter up to 300 degrees of hue for a single garment color), when both
    read as neutrals at nearby value, or when hue is within _MERGE_HUE degrees
    and saturation/value within _MERGE_S/_MERGE_V — the last rule is what
    folds a skin-toned bin into a white tank (RGB 45 apart, hue identical) —
    or when one side is a near-white highlight (_HL_S) at hue within _HL_HUE
    degrees and value within _HL_V of the other: a garment's highlights are
    its color, not a second color. Or when hue is strictly outside the shading
    window (_MERGE_HUE) but within _ACC_HUE_MAX while the saturation gap is at
    least _ACC_S and value within _ACC_V: one accessory colorway in a bright
    and a muted shade (yellow suspenders, gold tie base).
    Hue distance is circular (reds meet across the 0/360 seam).
    """
    pts = _bin_centers(sig)
    hsv = cv2.cvtColor(pts.reshape(1, -1, 3), cv2.COLOR_RGB2HSV)[0].astype(np.float64)
    h, s, v = hsv[:, 0], hsv[:, 1] / 255.0, hsv[:, 2] / 255.0
    neutral = (s < _NEUTRAL_S) & (v < _NEUTRAL_V)
    dist = np.linalg.norm(pts[:, None, :].astype(np.float64) - pts[None, :, :], axis=2)

    def same(i, j):
        if dist[i, j] < _MERGE_DIST:
            return True
        dh = abs(h[i] - h[j])
        dh = min(dh, 180 - dh) * 2.0  # OpenCV hue units are half-degrees
        if neutral[i] and neutral[j]:
            # both sides passed the neutral test (s, v < 0.12), so
            # |v_i - v_j| <= _NEUTRAL_V is always true — vacuous by
            # construction; dark neutrals merge unconditionally.
            return abs(v[i] - v[j]) <= _NEUTRAL_V
        if (min(s[i], s[j]) <= _HL_S and dh <= _HL_HUE
                and abs(v[i] - v[j]) <= _HL_V):
            return True
        if (_MERGE_HUE < dh <= _ACC_HUE_MAX and abs(s[i] - s[j]) >= _ACC_S
                and abs(v[i] - v[j]) <= _ACC_V):
            return True
        return (dh <= _MERGE_HUE and abs(s[i] - s[j]) <= _MERGE_S
                and abs(v[i] - v[j]) <= _MERGE_V)

    return _family_summary(_union_groups(pts.shape[0], same), pts, sig, counts)


def _rgb_groups(sig: np.ndarray, counts: np.ndarray) -> list[list[int]]:
    """Rescue-path merge, unchanged: bins whose RGB centers lie within
    _MERGE_DIST are the same color."""
    pts = _bin_centers(sig)
    dist = np.linalg.norm(pts[:, None, :].astype(np.float64) - pts[None, :, :], axis=2)
    return _union_groups(pts.shape[0], lambda i, j: dist[i, j] < _MERGE_DIST)


def _raw_palette(counts: np.ndarray) -> list[tuple[int, int, int]]:
    """Rescue-path palette, unchanged: the most-occupied bins' centers."""
    order = np.argsort(-counts, kind="stable")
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
    return palette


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
    total = int(counts.sum())

    if total == 0:
        color_count, palette = 0, []
    else:
        sig = np.flatnonzero(counts >= _MIN_BIN_FRAC * total)
        if sig.size == 0:
            # No bin carries enough pixel mass (complex scene or heavy noise):
            # falling back to "one color" here silently disables the color_clash
            # gate on exactly the photos it exists for. Rescue by merging the top
            # 8 occupied bins instead — bounded work, and distinct colors stay
            # distinct unless noise chain-merges them (heavy noise around a
            # single color can still collapse to 1; that is the honest answer).
            occupied = np.flatnonzero(counts > 0)
            sig = occupied[np.argsort(-counts[occupied])[:8]]
            color_count = len(_rgb_groups(sig, counts))
            palette = _raw_palette(counts)
        else:
            families = _hsv_families(sig, counts)
            color_count = sum(1 for mass, _ in families if mass >= _MIN_BIN_FRAC * total)
            families.sort(key=lambda f: -f[0])  # most-mass family first
            palette = [rep for _, rep in families[:_MAX_PALETTE]]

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
    or pixel-empty bands -> degenerate single-black-pixel stats, never a
    crash.
    """
    if not bands:
        return extract_features(np.zeros((1, 1, 3), dtype=np.uint8))
    pixels = np.concatenate([
        b if b.ndim == 2 and b.shape[1] == 3 else _as_rgb(b).reshape(-1, 3)
        for b in bands
    ])
    # Bands present but carrying no pixels (combine hands rate_combine's
    # cutouts here, and an all-background cutout yields an empty cloud):
    # same degenerate fallback — cv2 asserts on empty images, and the
    # contract above promises stats, never a crash.
    if pixels.shape[0] == 0:
        return extract_features(np.zeros((1, 1, 3), dtype=np.uint8))
    return _pixel_stats(pixels)
