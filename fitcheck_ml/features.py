"""Classical color features for outfit photos.

All images are RGB uint8 arrays (H, W, 3) — the convention used across
fitcheck_ml (OpenCV loads BGR; callers convert to RGB before calling in).
"""

import cv2
import numpy as np

_BIN = 32  # quantization bin size for palette / color counting
_MAX_PALETTE = 5


def extract_features(image: np.ndarray) -> dict:
    """Extract color statistics from an RGB image.

    Returns keys:
      brightness: float 0-255 (mean HSV value channel)
      saturation: float 0-1  (mean HSV saturation channel)
      contrast:   float 0-1  (std-dev of grayscale, normalized)
      color_count:int      (number of occupied quantization bins)
      palette:    list of up to 5 (r, g, b) tuples, most common first
    """
    rgb = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    brightness = float(np.mean(hsv[:, :, 2]))
    saturation = float(np.mean(hsv[:, :, 1]) / 255.0)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    contrast = float(np.clip(np.std(gray) / 127.5, 0.0, 1.0))

    # Quantize each channel into 8 bins; pack (r, g, b) bin indices into one int.
    quant = rgb // _BIN
    packed = (
        quant[:, :, 0].astype(np.int32) << 10
        | quant[:, :, 1].astype(np.int32) << 5
        | quant[:, :, 2].astype(np.int32)
    )
    counts = np.bincount(packed.ravel())
    color_count = int(np.count_nonzero(counts))

    order = np.argsort(counts, kind="stable")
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
