import numpy as np
from fitcheck_ml.features import extract_features

def _solid(h, w, rgb):
    img = np.zeros((h, w, 3), dtype=np.uint8); img[:, :] = rgb; return img

def test_extract_features_keys_and_ranges():
    f = extract_features(_solid(200, 200, (120, 60, 30)))
    assert set(f) >= {"brightness", "saturation", "contrast", "color_count", "palette"}
    assert 0.0 <= f["brightness"] <= 255.0
    assert 0.0 <= f["saturation"] <= 1.0
    assert 0.0 <= f["contrast"] <= 1.0
    assert isinstance(f["color_count"], int) and f["color_count"] >= 1
    assert isinstance(f["palette"], list)

def test_solid_color_has_low_color_count():
    assert extract_features(_solid(100, 100, (255, 255, 255)))["color_count"] <= 3
