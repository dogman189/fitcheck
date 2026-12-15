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


class ModelLoadError(Exception):
    """The model file exists but could not be loaded (corrupt/truncated)."""


def model_path() -> str:
    """Where the backend looks for the exported model."""
    return os.environ.get("FITCHECK_MODEL_PATH", DEFAULT_MODEL_PATH)


def load_model(path: str):
    """Load the exported model; returns None if the file is missing.

    Raises ModelLoadError if the file exists but fails to load (e.g. a
    truncated Drive download), so callers report "model unavailable"
    instead of blaming the user's upload (Review Focus #3).
    """
    if not os.path.exists(path):
        return None
    try:
        return keras.models.load_model(path)
    except Exception as exc:
        raise ModelLoadError(f"{path}: {exc}") from exc
