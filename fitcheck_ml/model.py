"""Pairwise garment compatibility model (custom Keras, trained on Colab).

Takes two garment embeddings (128-d, from embedding.embed) and outputs a
compatibility score in [0, 1]: how well the two pieces go together.
Trained on Polyvore positive/negative item pairs (Task 6). Small by design:
two inputs of 128-d, one 64-unit hidden layer, one sigmoid output.

Uses native Keras 3 (`keras`), which is the backend TF 2.22 wraps as
`tf.keras` — same model classes, full layer set, saves/loads interchangeably.
"""

from __future__ import annotations

import numpy as np


def build_model(embedding_dim: int = 128) -> keras.Model:
    """Build the untrained compatibility model (two embeddings -> score in [0,1])."""
    # Lazy import (garment.py precedent): the `keras.Model` annotations above
    # and below are unevaluated strings under `from __future__ import
    # annotations`, so this module — and the whole startup chain — stays
    # importable without TensorFlow; keras is only needed when a model is
    # actually built.
    import keras

    emb_a = keras.Input(shape=(embedding_dim,), name="emb_a")
    emb_b = keras.Input(shape=(embedding_dim,), name="emb_b")

    # Interaction features: raw embeddings + elementwise agreement (product)
    # + disagreement (squared difference).
    prod = keras.layers.Multiply()([emb_a, emb_b])
    # Keras 3 functional graphs accept ops directly (no abs-difference layer
    # exists in keras.layers; verified this roundtrips through save/load).
    diff = keras.ops.absolute(keras.ops.subtract(emb_a, emb_b))
    x = keras.layers.Concatenate()([emb_a, emb_b, prod, diff])

    x = keras.layers.Dense(64, activation="relu")(x)
    out = keras.layers.Dense(1, activation="sigmoid")(x)

    return keras.Model(inputs=[emb_a, emb_b], outputs=out)


def score_pair(model: keras.Model, emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Score one garment pair; returns a float in [0, 1]."""
    a = np.asarray(emb_a, dtype=np.float32).reshape(1, -1)
    b = np.asarray(emb_b, dtype=np.float32).reshape(1, -1)
    s = np.asarray(model([a, b], training=False)).ravel()[0]
    return float(np.clip(float(s), 0.0, 1.0))
