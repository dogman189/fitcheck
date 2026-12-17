"""Deterministic color-cohesion scoring for outfit bands.

Why not the pair model: on worn/street photos its scores are driven by
background texture in the crop, not garment compatibility (spike evidence:
the same garment pair scored 0.349 / 0.473 / 0.872 under crop-width changes
alone). This module scores what a viewer actually sees — palette hue
harmony, color count, and lightness contrast — deterministically and
explainably. Structure is pinned by the design doc; the numeric constants
are calibration targets (tuned on the six-photo gate, locked by tests).
"""

import cv2
import numpy as np

_SAT_MIN = 0.35          # HSV saturation (0-1) at/above which a color counts as saturated
_VAL_MIN = 0.40          # HSV value floor: dark colors are earth tones, not vivid ones.
                         # Saturation is a ratio (max-min)/max, so RGB(16,48,48)
                         # reports 0.67 while looking muted — the floor keeps dark
                         # colors out of the saturated set (six-photo gate lesson).
_HUE_FREE = 60.0         # pairwise hue distance (deg) within which colors harmonize
_HUE_SPAN = 90.0         # excess degrees over _HUE_FREE that maps harmony 1.0 -> 0.0
_COUNT_FREE = 3          # distinct colors at/below this count are free
_COUNT_STEP = 0.25       # cohesion lost per extra color beyond _COUNT_FREE
_CONTRAST_FLOOR = 0.30   # grayscale contrast at/above this earns full contrast score
_W_HUE, _W_COUNT, _W_CONTRAST = 0.5, 0.3, 0.2


def _hsv(rgb) -> tuple:
    """(r, g, b) -> (hue degrees 0-360, saturation 0-1) via OpenCV uint8 HSV.

    OpenCV uint8 hue is 0-179 (half degrees); *2 restores the degree scale.
    """
    arr = np.array(rgb, dtype=np.uint8).reshape(1, 1, 3)
    h, s, _ = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)[0, 0]
    return float(h) * 2.0, float(s) / 255.0


def _hue_deg(rgb) -> float:
    return _hsv(rgb)[0]


def _sat(rgb) -> float:
    return _hsv(rgb)[1]


def _is_vivid(rgb) -> bool:
    """True when a palette color counts as a saturated color for clash/harmony.

    Saturated AND not dark: both gates are needed, since HSV saturation alone
    flags dark muted colors (see _VAL_MIN).
    """
    return _sat(rgb) >= _SAT_MIN and max(rgb) / 255.0 >= _VAL_MIN


def _circular_hue_distance(h1: float, h2: float) -> float:
    """Shortest arc between two hues on the wheel, in degrees [0, 180]."""
    d = abs(h1 - h2)
    return min(d, 360.0 - d)


def _hue_harmony(palette: list) -> float:
    """1.0 when at most one saturated color; else falls to 0.0 as the worst
    pairwise hue distance runs _HUE_SPAN degrees past _HUE_FREE."""
    saturated = [_hue_deg(rgb) for rgb in palette if _is_vivid(rgb)]
    if len(saturated) < 2:
        return 1.0
    worst = max(
        _circular_hue_distance(saturated[i], saturated[j])
        for i in range(len(saturated))
        for j in range(i + 1, len(saturated))
    )
    excess = max(0.0, worst - _HUE_FREE)
    return 1.0 - min(1.0, excess / _HUE_SPAN)


def _count_score(color_count: int) -> float:
    if color_count <= _COUNT_FREE:
        return 1.0
    return max(0.0, 1.0 - _COUNT_STEP * (color_count - _COUNT_FREE))


def _contrast_score(contrast: float) -> float:
    return float(np.clip(contrast / _CONTRAST_FLOOR, 0.0, 1.0))


def score_cohesion(feats: dict) -> float:
    """One 0-1 cohesion score from outfit features (palette/color_count/contrast).

    Weighted blend of hue harmony, color count, and contrast; clamped to
    [0, 1]. Deterministic: same feats in, same float out.
    """
    harmony = _hue_harmony(feats.get("palette") or [])
    count = _count_score(feats["color_count"])
    contrast = _contrast_score(feats["contrast"])
    return float(np.clip(
        _W_HUE * harmony + _W_COUNT * count + _W_CONTRAST * contrast, 0.0, 1.0
    ))
