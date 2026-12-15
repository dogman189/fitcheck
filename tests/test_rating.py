from fitcheck_ml.rating import to_rating

def test_to_rating_exact_and_clamped():
    assert to_rating(0.0) == 0
    assert to_rating(1.0) == 10
    assert to_rating(0.5) == 5
    assert to_rating(0.85) == 9
    assert to_rating(1.5) == 10     # Review Focus #4 (clamp high)
    assert to_rating(-0.1) == 0     # clamp low
