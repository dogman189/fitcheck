import numpy as np
from fitcheck_ml.embedding import embed

def test_embed_normalized_and_fixed_dim():
    img = np.random.default_rng(0).integers(0, 256, (200, 200, 3)).astype(np.uint8)
    e = embed(img)
    assert e.ndim == 1 and e.shape[0] == 128
    assert abs(np.linalg.norm(e) - 1.0) < 1e-3
