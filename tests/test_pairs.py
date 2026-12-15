from fitcheck_ml.pairs import generate_pairs

def test_generate_pairs_positive_and_negative():
    outfits = {"o1": ["a", "b"], "o2": ["c", "d"]}
    pos, neg = generate_pairs(outfits)
    assert ("a", "b") in pos or ("b", "a") in pos
    assert ("a", "c") in neg or ("c", "a") in neg
    assert len(pos) >= 1 and len(neg) >= 1

def test_load_polyvore_passes_a_config(monkeypatch):
    # The Hub dataset ships two configs (nondisjoint/disjoint) and
    # load_dataset raises ValueError: Config name is missing without one —
    # hit on the first real Colab run. The dataset is gated, so the real
    # download can't run locally; stub load_dataset to pin the contract:
    # a config is passed AND the outfit parsing still works.
    import datasets
    import fitcheck_ml.pairs as pairs

    seen = {}

    class FakeRows:
        column_names = ["set_id", "items"]
        def __iter__(self):
            yield {"set_id": "o1", "items": [{"item_id": "a"}, {"item_id": "b"}]}

    class FakeDS:
        def __init__(self, *args, **kwargs):
            seen["args"] = args
            seen["kwargs"] = kwargs
        def __iter__(self):
            return iter(["train"])
        def __getitem__(self, key):
            return FakeRows()

    monkeypatch.setattr(datasets, "load_dataset", FakeDS)
    outfits = pairs.load_polyvore("/tmp/unused-cache")
    assert outfits == {"o1": ["a", "b"]}
    assert "nondisjoint" in seen["args"] or seen["kwargs"].get("config") == "nondisjoint"
