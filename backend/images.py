"""Shared image decode for the backend's upload paths.

One implementation behind /rate and the wardrobe router: upload bytes in,
RGB ndarray out, None when the bytes are not a decodable image (callers map
that to 400). It lives in its own module so backend.wardrobe can use it
without importing backend.main — main imports the wardrobe router, so the
cycle would break both imports.
"""

import cv2
import numpy as np


def decode_image(image_bytes: bytes) -> np.ndarray | None:
    """Decode upload bytes to an RGB ndarray, or None if not an image."""
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
