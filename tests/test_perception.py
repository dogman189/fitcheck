import numpy as np
from fitcheck_ml.perception import segment_garments, embed_outfit

def _two_band():
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[:100, :, :] = (200, 50, 50); img[100:, :, :] = (40, 40, 120); return img

def test_segment_returns_regions():
    assert len(segment_garments(_two_band())) >= 1

def test_embed_outfit_returns_128d_embeddings():
    for e in embed_outfit(_two_band()):
        assert e.shape[0] == 128

def test_blank_image_does_not_crash():          # Review Focus #2
    embs = embed_outfit(np.zeros((200, 200, 3), dtype=np.uint8))
    assert isinstance(embs, list) and len(embs) >= 1

def test_dark_on_dark_outfit_still_splits():
    # Final review I4: a valid outfit with low color contrast between pieces
    # (dark top + dark jeans) used to produce zero garment boundaries ->
    # no pairs -> a forced 0/10 "pieces fight each other" that no amount of
    # training could fix. The variance-gated midpoint fallback guarantees
    # the compatibility model always gets a pair to score.
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[:100] = (25, 25, 25)    # dark top — boundary jump below threshold
    img[100:] = (35, 32, 38)   # dark jeans — subtle difference
    assert len(segment_garments(img)) >= 2
