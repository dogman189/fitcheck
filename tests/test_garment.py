import numpy as np
import fitcheck_ml.garment as garment

def test_downscale_caps_long_edge():
    out = garment.downscale(np.zeros((2048, 1024, 3), np.uint8))
    assert max(out.shape[:2]) == 1024

def test_largest_component_keeps_biggest_blob():
    mask = np.zeros((40, 40), np.uint8)
    mask[5:15, 5:15] = 1      # 100 px
    mask[30:35, 30:35] = 1    # 25 px
    out = garment.largest_component(mask)
    assert out.sum() == 100 and out[10, 10] == 1 and out[32, 32] == 0

def test_capture_uses_segmenter_pixels():
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[:, :32] = (200, 30, 30)   # red left half
    mask = np.zeros((64, 64), np.uint8); mask[:, :32] = 1
    out = garment.capture_garment(rgb, segmenter=lambda im: mask,
                                  embedder=lambda im: np.zeros(128, np.float32))
    assert out["pixels"].shape[0] == out["cutout_rgba"].shape[0] * out["cutout_rgba"].shape[1]
    assert (out["pixels"] == np.array([200, 30, 30])).all()

def test_capture_falls_back_to_whole_photo():
    rgb = np.full((64, 64, 3), (200, 30, 30), np.uint8)
    out = garment.capture_garment(rgb, segmenter=lambda im: None,
                                  embedder=lambda im: np.zeros(128, np.float32))
    assert np.array_equal(out["pixels"], garment.downscale(rgb).reshape(-1, 3))
    assert out["note"] is not None and "segmentation" in out["note"]

def test_embedding_failure_is_soft():
    rgb = np.full((64, 64, 3), (10, 10, 10), np.uint8)
    def boom(im): raise RuntimeError("no backbone")
    out = garment.capture_garment(rgb, segmenter=lambda im: None, embedder=boom)
    assert out["embedding"] is None and "embedding" in out["note"]

def test_capture_is_deterministic():
    rgb = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    emb = lambda im: np.full(128, 0.5, np.float32)
    a = garment.capture_garment(rgb, segmenter=lambda im: None, embedder=emb)
    b = garment.capture_garment(rgb, segmenter=lambda im: None, embedder=emb)
    assert a["features"] == b["features"] and a["embedding"].tobytes() == b["embedding"].tobytes()
