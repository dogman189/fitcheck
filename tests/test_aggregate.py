from fitcheck_ml.aggregate import aggregate

def test_aggregate_in_range_and_empty_safe():
    assert 0.0 <= aggregate([0.9, 0.2, 0.7]) <= 1.0
    assert aggregate([]) == 0.0
