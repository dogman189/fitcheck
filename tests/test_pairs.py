from fitcheck_ml.pairs import generate_pairs

def test_generate_pairs_positive_and_negative():
    outfits = {"o1": ["a", "b"], "o2": ["c", "d"]}
    pos, neg = generate_pairs(outfits)
    assert ("a", "b") in pos or ("b", "a") in pos
    assert ("a", "c") in neg or ("c", "a") in neg
    assert len(pos) >= 1 and len(neg) >= 1
