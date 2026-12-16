import numpy as np
import pytest

from fitcheck_ml.eval import auc, evaluate, pair_scores


def test_auc_perfect_separation():
    assert auc(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 1.0


def test_auc_inverted():
    assert auc(np.array([0.1, 0.2]), np.array([0.9, 0.8])) == 0.0


def test_auc_ties_are_half():
    # Review Focus #2: identical scores (blank/solid bands embed alike) must
    # report 0.5, not garbage.
    assert auc(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 0.5
    assert auc(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == 0.5


class _StubModel:
    """Stands in for the Keras model: 'score' = mean of the first embedding."""
    def __call__(self, inputs, training=False):
        return np.asarray(inputs[0]).mean(axis=1, keepdims=True)


def test_pair_scores_returns_one_score_per_pair_in_order():
    # The stub scores a pair by the mean of its FIRST embedding, so ("a","b")
    # and ("b","a") score differently: one small batch exercises the real
    # call shape model([A, B], training=False), and the result must be
    # [0.9, 0.1] — in order, not sorted, not de-duplicated.
    # (Plan fix: the planned fixed-array stub contradicted its own note and
    # took no constructor args; asymmetric embeddings keep the assertions.)
    embs = {"a": np.array([0.9, 0.9], np.float32),
            "b": np.array([0.1, 0.1], np.float32)}
    scores = pair_scores(_StubModel(), embs, [("a", "b"), ("b", "a")])
    # approx, not ==: embeddings are float32 (as in the real pipeline) and
    # float32(0.9) != 0.9; the test is about order, not bit-exactness.
    assert scores.tolist() == pytest.approx([0.9, 0.1])


def test_evaluate_reports_auc_and_means():
    embs = {
        "x": np.array([0.9, 0.9], np.float32),
        "y": np.array([0.1, 0.1], np.float32),
        "z": np.array([0.8, 0.8], np.float32),
        "w": np.array([0.2, 0.2], np.float32),
    }
    res = evaluate(_StubModel(), embs,
                   [("x", "y"), ("z", "w")],   # scores 0.9, 0.8
                   [("y", "x"), ("w", "z")])   # scores 0.1, 0.2
    assert res["auc"] == 1.0
    assert res["mean_pos"] == pytest.approx(0.85)
    assert res["mean_neg"] == pytest.approx(0.15)
    assert res["n_pos"] == 2 and res["n_neg"] == 2


def test_evaluate_empty_raises():
    embs = {"x": np.array([0.5, 0.5], np.float32)}
    with pytest.raises(ValueError, match="non-empty"):
        evaluate(_StubModel(), embs, [], [("x", "x")])


def test_pair_scores_empty_pairs_returns_empty():
    # Review follow-up (Minor): pair_scores is public API — unlike
    # generate_pairs/mine_hard_negatives it shouldn't crash on empty input
    # with a bare numpy.concatenate ValueError.
    embs = {"a": np.array([0.5, 0.5], np.float32)}
    assert pair_scores(_StubModel(), embs, []).size == 0
