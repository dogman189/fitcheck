import numpy as np
import pytest
from fitcheck_ml.cohesion import score_cohesion


def _feats(palette, color_count, contrast=0.5):
    return {"brightness": 128.0, "saturation": 0.5, "contrast": contrast,
            "color_count": color_count, "palette": palette}


def test_solid_muted_band_rates_high():
    # beige: low saturation, one color, no contrast — a cohesive mono colorway
    f = score_cohesion(_feats([(210, 200, 185)], 1, contrast=0.0))
    assert f >= 0.7


def test_six_saturated_colors_rate_low():
    palette = [(255, 0, 0), (0, 255, 0), (0, 0, 255),
               (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    assert score_cohesion(_feats(palette, 6)) <= 0.5


def test_analogous_beats_complementary():
    # identical other inputs; only hue distance differs (30 deg vs 120 deg)
    analog = score_cohesion(_feats([(255, 0, 0), (255, 128, 0)], 2))
    comple = score_cohesion(_feats([(255, 0, 0), (0, 255, 0)], 2))
    assert analog > comple


def test_output_always_in_unit_interval():
    assert 0.0 <= score_cohesion(_feats([], 0)) <= 1.0
    rng = np.random.default_rng(1)
    for _ in range(20):
        palette = [tuple(int(c) for c in rng.integers(0, 256, 3))]
        assert 0.0 <= score_cohesion(_feats(palette, 1)) <= 1.0


def test_empty_palette_treats_as_harmonious():
    # nothing to clash with: still rates high, and never crashes
    assert score_cohesion(_feats([], 0, contrast=0.0)) >= 0.7


def test_deterministic():
    f = _feats([(255, 0, 0), (0, 255, 0), (210, 200, 185)], 4)
    assert score_cohesion(f) == score_cohesion(f)


def test_dark_muted_colors_stay_harmonious():
    # images(3) lesson: dark teal (16,48,48) reports HSV saturation 0.67 but
    # looks muted — saturation is a ratio, dark colors inflate it. With the
    # value floor these earth tones leave the saturated set -> harmony 1.0.
    palette = [(80, 80, 80), (80, 80, 48), (112, 112, 112), (48, 48, 48), (16, 48, 48)]
    assert score_cohesion(_feats(palette, 2, contrast=0.28)) >= 0.9
