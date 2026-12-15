"""Training loop for the pairwise compatibility model.

Binary cross-entropy: positive pairs (same Polyvore outfit) -> label 1,
negative pairs (different outfits) -> label 0. Runs on Colab; CPU-smoke-
testable on a tiny subset (validates plumbing, not model quality).

`item_embeddings` maps item_id -> 128-d embedding vector (from
embedding.embed). Pairs whose items lack embeddings are skipped and counted.
"""

import numpy as np


def train(
    model,
    pairs_pos,
    pairs_neg,
    item_embeddings: dict,
    epochs: int = 1,
    batch_size: int = 32,
    seed: int = 0,
):
    """Fit the compatibility model on pos/neg pairs; returns the model."""
    rows_a, rows_b, labels = [], [], []
    skipped = 0

    for a, b in pairs_pos:
        if a in item_embeddings and b in item_embeddings:
            rows_a.append(item_embeddings[a])
            rows_b.append(item_embeddings[b])
            labels.append(1.0)
        else:
            skipped += 1

    for a, b in pairs_neg:
        if a in item_embeddings and b in item_embeddings:
            rows_a.append(item_embeddings[a])
            rows_b.append(item_embeddings[b])
            labels.append(0.0)
        else:
            skipped += 1

    if not rows_a:
        raise ValueError(
            "no usable pairs: item_embeddings is empty or shares no ids with "
            f"the {len(pairs_pos)} positive / {len(pairs_neg)} negative pairs"
        )

    X_a = np.asarray(rows_a, dtype=np.float32)
    X_b = np.asarray(rows_b, dtype=np.float32)
    y = np.asarray(labels, dtype=np.float32)

    # Guard: the Colab notebook calls train() once per epoch for Drive
    # checkpoints; recompiling on every call would reset the optimizer's
    # momentum/variance state between epochs (final review I2).
    if not getattr(model, "compiled", False):
        model.compile(optimizer="adam", loss="binary_crossentropy")

    rng = np.random.default_rng(seed)
    n = len(y)
    for epoch in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            model.train_on_batch([X_a[idx], X_b[idx]], y[idx])

    return model
