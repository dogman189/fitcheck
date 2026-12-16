import numpy as np

from fitcheck_ml.hardneg import mine_hard_negatives


def _fixtures():
    """Two orthogonal clusters: t1-t4 near u, p1-p4 near v (jittered).

    o1/o2 hold the t-items, o3/o4 the p-items — so the genuinely hard
    negatives are cross-outfit pairs INSIDE a cluster (t* with t*, p* with p*),
    which is exactly what mining must find and random negatives never do.
    """
    rng = np.random.default_rng(7)
    u = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
    v = np.array([0.0, 1.0, 0.0, 0.0], np.float32)

    def jitter(vec):
        x = vec + 0.05 * rng.normal(size=4).astype(np.float32)
        return (x / np.linalg.norm(x)).astype(np.float32)

    embs = {
        "t1": jitter(u), "t2": jitter(u), "t3": jitter(u), "t4": jitter(u),
        "p1": jitter(v), "p2": jitter(v), "p3": jitter(v), "p4": jitter(v),
    }
    outfits = {"o1": ["t1", "t2"], "o2": ["t3", "t4"],
               "o3": ["p1", "p2"], "o4": ["p3", "p4"]}
    return embs, outfits


def test_hardneg_prefers_similar_cross_outfit():
    embs, outfits = _fixtures()
    owner = {it: o for o, items in outfits.items() for it in items}
    mined = mine_hard_negatives(embs, outfits, k=2, cap=100, seed=0)
    assert mined, "cluster structure must yield hard negatives"
    for a, b in mined:
        assert owner[a] != owner[b]          # never same outfit
        assert a[0] == b[0]                  # stays inside a cluster


def test_hardneg_is_deterministic():
    embs, outfits = _fixtures()
    assert mine_hard_negatives(embs, outfits, k=2, cap=100, seed=0) == \
           mine_hard_negatives(embs, outfits, k=2, cap=100, seed=0)


def test_hardneg_respects_cap():
    embs, outfits = _fixtures()
    assert len(mine_hard_negatives(embs, outfits, k=2, cap=4, seed=0)) <= 4


def test_hardneg_skips_items_missing_embeddings():
    # Review Focus #1: partial cache after an interrupt must not crash mining.
    embs, outfits = _fixtures()
    partial = {k: v for k, v in embs.items() if k != "t4"}
    mined = mine_hard_negatives(partial, outfits, k=2, cap=100, seed=0)
    assert all("t4" not in (a, b) for a, b in mined)


def test_hardneg_restricted_view_stays_inside():
    # Review Focus #4: held-out mining gets a restricted outfits view and must
    # never pull train items in as partners (nondisjoint item reuse).
    embs, outfits = _fixtures()
    held = {"o3": ["p1", "p2"], "o4": ["p3", "p4"]}
    mined = mine_hard_negatives(embs, held, k=2, cap=100, seed=0)
    assert all(a in ("p1", "p2", "p3", "p4") and b in ("p1", "p2", "p3", "p4")
               for a, b in mined)
    owner = {"p1": "o3", "p2": "o3", "p3": "o4", "p4": "o4"}
    assert all(owner[a] != owner[b] for a, b in mined)


def test_hardneg_empty_inputs():
    assert mine_hard_negatives({}, {}, k=3, cap=50, seed=0) == []
    embs, _ = _fixtures()
    assert mine_hard_negatives(embs, {}, k=3, cap=50, seed=0) == []
