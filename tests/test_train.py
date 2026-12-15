import numpy as np
from fitcheck_ml.model import build_model, score_pair
from fitcheck_ml.train import train


def _synthetic(n=16):
    rng = np.random.default_rng(0)
    items = {f"i{k}": rng.normal(size=128).astype(np.float32) for k in range(n)}
    pos = [(f"i{k}", f"i{(k + 1) % n}") for k in range(n)]
    neg = [(f"i{k}", f"i{(k + 7) % n}") for k in range(n)]
    return items, pos, neg


def test_train_does_not_reset_optimizer_between_calls():
    # The Colab notebook checkpoints every epoch by calling train() once per
    # epoch; recompiling on each call would silently reset Adam's momentum/
    # variance state between epochs (final review I2).
    items, pos, neg = _synthetic()
    m = build_model(embedding_dim=128)
    m1 = train(m, pos, neg, items, epochs=1, batch_size=8)
    opt1 = m1.optimizer
    m2 = train(m1, pos, neg, items, epochs=1, batch_size=8)
    assert m2.optimizer is opt1


def test_train_smoke_runs_and_scores_in_range():
    # 1-epoch synthetic smoke (final-review recommendation): pins the
    # training plumbing without the gated dataset.
    items, pos, neg = _synthetic(n=12)
    m = train(build_model(embedding_dim=128), pos, neg, items, epochs=1, batch_size=6)
    s = score_pair(m, items["i0"], items["i1"])
    assert 0.0 <= s <= 1.0
