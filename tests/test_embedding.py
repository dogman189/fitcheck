import numpy as np
from fitcheck_ml.embedding import embed

def test_embed_normalized_and_fixed_dim():
    img = np.random.default_rng(0).integers(0, 256, (200, 200, 3)).astype(np.uint8)
    e = embed(img)
    assert e.ndim == 1 and e.shape[0] == 128
    assert abs(np.linalg.norm(e) - 1.0) < 1e-3

def test_embed_batch_matches_embed():
    # The Windows training script batches item images for speed. Batched
    # extraction must yield the SAME vectors as one-at-a-time embed()
    # (identical preprocessing + fixed-seed projection), or the compatibility
    # model would train on inputs that differ from local inference.
    from fitcheck_ml.embedding import embed_batch

    rng = np.random.default_rng(1)
    imgs = [
        rng.integers(0, 256, (180, 240, 3)).astype(np.uint8),  # RGB, non-224
        rng.integers(0, 256, (90, 90, 3)).astype(np.uint8),    # RGB, other size
    ]
    batched = embed_batch(imgs)
    assert batched.shape == (2, 128)
    for img, vec in zip(imgs, batched):
        assert np.allclose(vec, embed(img), atol=1e-5)
    assert np.allclose(np.linalg.norm(batched, axis=1), 1.0, atol=1e-3)
