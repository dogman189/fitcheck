"""Held-out evaluation of the outfit compatibility model (numpy only).

This is the leniency gauge: score positive vs negative pairs from outfits
the model never trained on (valid/test splits). Leniency — "everything
looks compatible" — shows up as `mean_neg` sitting high and a narrow
`mean_pos - mean_neg` gap; a healthy model separates the two halves,
which `auc` measures. Used by training/train_local.py after training
(`--eval-only` baselines an existing model without retraining).

Contract:
- `model`: anything callable as `model([emb_a, emb_b], training=False)`
  returning an (N, 1) score array in [0, 1] (the models/compat.keras
  contract — no other assumptions).
- `item_embeddings`: {item_id: vector}, the embedding.embed contract.
- pairs: lists of (item_a, item_b) tuples; scores come back in order.
"""

import numpy as np

_BATCH = 8192


def pair_scores(model, item_embeddings: dict, pairs: list) -> np.ndarray:
    """Score (item_a, item_b) pairs; one score per pair, in order."""
    if not pairs:
        return np.empty(0)  # public-API parity: empty in, empty out
    chunks = []
    for i in range(0, len(pairs), _BATCH):
        chunk = pairs[i:i + _BATCH]
        A = np.stack([item_embeddings[a] for a, _ in chunk])
        B = np.stack([item_embeddings[b] for _, b in chunk])
        s = np.asarray(model([A, B], training=False)).ravel()
        chunks.append(s[:len(chunk)])  # defensive: keep batch length
    return np.concatenate(chunks)


def auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Mann-Whitney U AUC with tie-averaged ranks (no scipy).

    1.0 = every positive scores above every negative, 0.0 = fully
    inverted, 0.5 = indistinguishable (ties included).
    """
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    n_pos, n_neg = pos.size, neg.size
    all_scores = np.concatenate([pos, neg])
    _, inverse, counts = np.unique(all_scores,
                                   return_inverse=True, return_counts=True)
    # Average 1-based rank per unique value: ties share the mean of the
    # ranks they span (cum_counts - (counts - 1) / 2).
    avg_rank = np.cumsum(counts) - (counts - 1) / 2
    ranks = avg_rank[inverse]
    rank_sum_pos = ranks[:n_pos].sum()  # pos scores come first
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def evaluate(model, item_embeddings: dict, pos_pairs: list, neg_pairs: list) -> dict:
    """Score held-out pairs; return the leniency gauge.

    Keys exactly: "auc" (float), "mean_pos", "mean_neg" (floats),
    "n_pos", "n_neg" (ints) — cast off numpy scalars so the dict is
    JSON-clean for cache/eval_metrics.json.
    """
    if not pos_pairs or not neg_pairs:
        raise ValueError("pos_pairs and neg_pairs must both be non-empty")
    pos = pair_scores(model, item_embeddings, pos_pairs)
    neg = pair_scores(model, item_embeddings, neg_pairs)
    return {
        "auc": float(auc(pos, neg)),
        "mean_pos": float(pos.mean()),
        "mean_neg": float(neg.mean()),
        "n_pos": int(pos.size),
        "n_neg": int(neg.size),
    }
