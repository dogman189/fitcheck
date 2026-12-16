import importlib.util
import keras
import numpy as np
from pathlib import Path

from fitcheck_ml.model import score_pair

REPO = Path(__file__).resolve().parents[1]
TRAINER = REPO / "training" / "train_local.py"


def _load_trainer():
    spec = importlib.util.spec_from_file_location("train_local", TRAINER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_embeddings(n=12, dim=128):
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(n, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return {f"item{k}": vecs[k] for k in range(n)}


def _pairs(embs):
    items = list(embs)
    pos = [(items[k], items[(k + 1) % len(items)]) for k in range(len(items))]
    neg = [(items[k], items[(k + 7) % len(items)]) for k in range(len(items))]
    return pos, neg


def test_checkpoint_roundtrip(tmp_path):
    mod = _load_trainer()
    embs = _fake_embeddings(5)
    path = tmp_path / "item_embeddings.npz"
    mod.save_checkpoint(embs, path)
    loaded = mod.load_checkpoint(path)
    assert loaded.keys() == embs.keys()
    for k in embs:
        assert np.allclose(loaded[k], embs[k])


def test_load_checkpoint_missing_returns_empty(tmp_path):
    mod = _load_trainer()
    assert mod.load_checkpoint(tmp_path / "nope.npz") == {}


def test_load_dataset_rows_passes_config_and_unions_splits(monkeypatch):
    # The Hub dataset ships two configs (nondisjoint/disjoint) and
    # load_dataset raises "Config name is missing" without one — hit on the
    # first Colab run (4400927 fixed pairs.py + the notebook). The Windows
    # trainer loads the dataset directly for embeddings; it must pass the
    # config too. It must ALSO union every split: outfits come from all
    # nondisjoint/*.json (train/valid/test — see pairs.load_polyvore), and
    # the nondisjoint splits share items, so embedding only the train parquet
    # would leave valid/test outfit items without embeddings (train() would
    # silently skip those pairs).
    import datasets

    mod = _load_trainer()

    seen = {}

    class FakeImageFeature:
        id = "Image"

    class FakeValueFeature:
        id = "Value"

    class FakeRows:
        column_names = ["item_id", "image"]
        features = {"item_id": FakeValueFeature(), "image": FakeImageFeature()}

        def __init__(self, tag):
            self.tag = tag

        def __iter__(self):
            return iter([{"item_id": f"{self.tag}1"}, {"item_id": f"{self.tag}2"}])

    class FakeDS:
        def __init__(self, *args, **kwargs):
            seen["args"] = args

        def __iter__(self):
            return iter(["train", "validation", "test"])

        def __getitem__(self, key):
            return FakeRows(key)

    monkeypatch.setattr(datasets, "load_dataset", FakeDS)
    rows = mod._load_dataset_rows("/tmp/unused-cache")
    assert seen["args"][1] == "nondisjoint"
    assert rows.column_names == ["item_id", "image"]
    assert [r["item_id"] for r in rows] == [
        "train1",
        "train2",
        "validation1",
        "validation2",
        "test1",
        "test2",
    ]


def test_image_column_detects_raw_parquet_struct_feature():
    # The local run's load_dataset returns the image column as the raw parquet
    # struct {'bytes': binary, 'path': string} — not a datasets Image feature
    # (the RuntimeError from /home/dogman showed exactly this schema). The
    # Colab notebook only ever saw the auto-decoded Image feature, so its
    # id == "Image" detection misses this one.
    import datasets

    mod = _load_trainer()
    features = {
        "item_id": datasets.Value("string"),
        "image": {"bytes": datasets.Value("binary"), "path": datasets.Value("string")},
    }
    assert mod._image_column(features) == "image"


def test_image_column_still_detects_image_feature():
    # Guard the other schema: datasets' Image feature (the Colab path), where
    # row values arrive already decoded as PIL images.
    import datasets

    mod = _load_trainer()
    features = {"item_id": datasets.Value("string"), "image": datasets.Image()}
    assert mod._image_column(features) == "image"


def test_row_image_struct_bytes_decode_to_rgb_array():
    # Struct rows carry {'bytes': <encoded image>, 'path': ...}; embed_batch
    # needs an RGB uint8 (H, W, 3) array, so the bytes must be decoded.
    import io

    from PIL import Image

    mod = _load_trainer()
    buf = io.BytesIO()
    Image.new("RGB", (4, 3), (200, 30, 30)).save(buf, format="PNG")
    arr = mod._row_image_to_array({"bytes": buf.getvalue(), "path": "x.png"})
    assert arr.dtype == np.uint8
    assert arr.shape == (3, 4, 3)
    assert (arr[0, 0] == [200, 30, 30]).all()  # PNG is lossless — exact


def test_row_image_pil_value_converts_to_rgb_array():
    # datasets Image feature path: the row value is already a PIL image
    # (possibly grayscale — convert("RGB") must normalize it).
    from PIL import Image

    mod = _load_trainer()
    arr = mod._row_image_to_array(Image.new("RGB", (2, 2), (10, 20, 30)))
    assert arr.dtype == np.uint8
    assert (arr[0, 0] == [10, 20, 30]).all()
    gray = mod._row_image_to_array(Image.new("L", (2, 2), 128))
    assert gray.shape == (2, 2, 3)
    assert (gray[0, 0] == [128, 128, 128]).all()


def test_hf_token_prefers_env_var(monkeypatch):
    # Pin: HF_TOKEN env var wins over a stored token, so CI/automation can
    # override the machine's saved key.
    import huggingface_hub

    mod = _load_trainer()
    monkeypatch.setenv("HF_TOKEN", "env-token")
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "saved-token")
    assert mod._hf_token() == "env-token"


def test_hf_token_reuses_stored_token_without_prompt(monkeypatch):
    # login() persists the token to ~/.cache/huggingface/token; the trainer
    # must read it back instead of prompting on every run. Without the
    # stored-token check this falls through to the getpass prompt.
    import getpass
    import huggingface_hub

    mod = _load_trainer()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "saved-token")
    monkeypatch.setattr(getpass, "getpass", lambda *a, **k: "prompted-token")
    assert mod._hf_token() == "saved-token"


def test_hf_token_prompts_when_no_env_or_stored_token(monkeypatch):
    import getpass
    import huggingface_hub

    mod = _load_trainer()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)
    monkeypatch.setattr(getpass, "getpass", lambda *a, **k: "prompted-token")
    assert mod._hf_token() == "prompted-token"


def test_load_dataset_rows_view_supports_image_column_lookup(monkeypatch):
    # main() locates the image column via rows.features[c].id == "Image".
    # The _AllSplitsRows union wrapper must forward features from the
    # underlying splits too — without it the lookup crashes with
    # AttributeError: '_AllSplitsRows' object has no attribute 'features'
    # (hit running train_local.py on /home/dogman).
    import datasets

    mod = _load_trainer()

    class FakeRows:
        column_names = ["item_id", "image"]
        features = {"item_id": datasets.Value("string"), "image": datasets.Image()}

    class FakeDS:
        def __init__(self, *args, **kwargs):
            pass

        def __iter__(self):
            return iter(["train"])

        def __getitem__(self, key):
            return FakeRows()

    monkeypatch.setattr(datasets, "load_dataset", FakeDS)
    rows = mod._load_dataset_rows("/tmp/unused-cache")
    assert mod._image_column(rows.features) == "image"


def test_train_and_export_synthetic(tmp_path):
    # 1-epoch synthetic run pins the trainer's train/export plumbing AND the
    # resume branch (second call to the same out_base must load the epoch
    # checkpoint instead of rebuilding). The dataset-bound part mirrors the
    # verified Colab notebook and cannot run locally (gated HF dataset).
    mod = _load_trainer()
    embs = _fake_embeddings()
    pos, neg = _pairs(embs)
    out = tmp_path / "compat"
    f1 = mod.train_and_export(embs, pos, neg, out, epochs=1, batch_size=6)
    assert Path(f1).exists()
    f2 = mod.train_and_export(embs, pos, neg, out, epochs=1, batch_size=6)
    assert Path(f2).exists()
    m = keras.models.load_model(f2)
    s = score_pair(m, embs["item0"], embs["item1"])
    assert 0.0 <= s <= 1.0