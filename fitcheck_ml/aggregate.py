"""Combine pairwise compatibility scores into one 0-1 coordination score.

MVP: plain mean of the garment-pair scores (the design doc allows a weighted
mean later). Empty input -> 0.0 so the pipeline never crashes on a photo with
no detectable garments.
"""


def aggregate(pair_scores: list) -> float:
    """Mean of pair scores in [0,1]; empty list -> 0.0; result clamped to [0,1]."""
    if not pair_scores:
        return 0.0
    return float(min(1.0, max(0.0, sum(pair_scores) / len(pair_scores))))
