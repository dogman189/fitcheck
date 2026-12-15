"""Frozen pretrained backbone embedding for garment images.

Contract: RGB uint8 image (H, W, 3) -> 128-d L2-normalized float32 vector.

The backbone is MobileNetV2 (ImageNet, avg-pooled, fully frozen). Its 1280-d
output is projected to 128-d with a FIXED-seed random matrix, so embeddings
are reproducible across machines and runs — critical because the same
embed() is used to extract Polyvore item embeddings on Colab (training) and
garment embeddings locally (inference); a non-deterministic projection would
make the two incompatible.
"""

import cv2
import numpy as np
import tensorflow as tf

_INPUT_SIZE = 224
_EMBED_DIM = 128
_PROJ_SEED = 0

_backbone = None
_kernel = None


def _load_backbone():
    """Lazily build the frozen backbone + deterministic projection (once per process)."""
    global _backbone, _kernel
    if _backbone is None:
        from keras import applications

        net = applications.MobileNetV2(
            weights="imagenet",
            include_top=False,
            pooling="avg",
            input_shape=(_INPUT_SIZE, _INPUT_SIZE, 3),
        )
        net.trainable = False
        _backbone = net
        dim = int(net.output_shape[-1])  # 1280 for MobileNetV2 avg-pooled
        rng = np.random.default_rng(_PROJ_SEED)
        _kernel = (rng.normal(0.0, 1.0, (dim, _EMBED_DIM)) * 0.1).astype(np.float32)
    return _backbone, _kernel


def _to_rgb(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)


def embed(image: np.ndarray) -> np.ndarray:
    """Embed an RGB image into a 128-d L2-normalized vector."""
    rgb = _to_rgb(image)
    small = cv2.resize(rgb, (_INPUT_SIZE, _INPUT_SIZE), interpolation=cv2.INTER_AREA)
    x = ((small.astype(np.float32) / 127.5) - 1.0)[np.newaxis, ...]

    net, kernel = _load_backbone()
    feats = np.asarray(net(x, training=False))  # (1, dim)
    e = (feats[0] @ kernel).astype(np.float32).ravel()

    norm = float(np.linalg.norm(e))
    return e / max(norm, 1e-8)


def embed_batch(images: list[np.ndarray]) -> np.ndarray:
    """Embed a list of RGB images -> (N, 128) L2-normalized float32 vectors.

    Identical vectors to calling embed() per image (same resize, scaling,
    frozen backbone, and fixed-seed projection); batching only pushes many
    images through the network per call. This is what makes extracting
    embeddings for ~261k dataset images practical on a local machine.
    """
    small = np.stack(
        [
            cv2.resize(_to_rgb(im), (_INPUT_SIZE, _INPUT_SIZE), interpolation=cv2.INTER_AREA)
            for im in images
        ]
    )
    x = ((small.astype(np.float32) / 127.5) - 1.0)

    net, kernel = _load_backbone()
    feats = np.asarray(net(x, training=False))  # (N, dim)
    e = (feats @ kernel).astype(np.float32)     # (N, 128)

    norms = np.linalg.norm(e, axis=1, keepdims=True)
    return e / np.maximum(norms, 1e-8)
