import numpy as np
from fitcheck_ml.model import build_model, score_pair

def test_score_pair_in_range_untrained():
    m = build_model(embedding_dim=128)
    rng = np.random.default_rng(0)
    a = rng.normal(size=128).astype(np.float32); a /= np.linalg.norm(a)
    b = rng.normal(size=128).astype(np.float32); b /= np.linalg.norm(b)
    s = score_pair(m, a, b)
    assert isinstance(s, float) and 0.0 <= s <= 1.0
