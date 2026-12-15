"""Load the exported compatibility model for local inference.

The model is produced by Colab training (training/fitcheck_train.ipynb) and
placed at models/compat.keras (git-ignored). Missing model -> None, so the
backend can report "model unavailable" clearly instead of crashing
(Review Focus #3). FITCHECK_MODEL_PATH overrides the default location.
"""

import os

import keras

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(_REPO_ROOT, "models", "compat.keras")


def model_path() -> str:
    """Where the backend looks for the exported model."""
    return os.environ.get("FITCHECK_MODEL_PATH", DEFAULT_MODEL_PATH)


def load_model(path: str):
    """Load the exported model; returns None if the file is missing."""
    if not os.path.exists(path):
        return None
    return keras.models.load_model(path)
