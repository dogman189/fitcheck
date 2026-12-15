"""Export the trained compatibility model for local inference.

Saves in Keras 3 native `.keras` format (portable, single file); the returned
path loads with `tf.keras.models.load_model` / `keras.models.load_model`.
"""

import os

import tensorflow as tf


def export_model(model: tf.keras.Model, path: str) -> str:
    """Save `model` and return a loadable path.

    If `path` has no extension, `.keras` is appended (native single-file
    format). A directory path is saved as a SavedModel directory instead.
    """
    if not os.path.splitext(path)[1]:
        path = path + ".keras"
    model.save(path)
    return path
