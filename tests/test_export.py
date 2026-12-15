import tensorflow as tf
from fitcheck_ml.model import build_model
from fitcheck_ml.export import export_model

def test_export_roundtrip_loadable(tmp_path):
    p = export_model(build_model(embedding_dim=128), str(tmp_path / "compat"))
    assert tf.keras.models.load_model(p) is not None
