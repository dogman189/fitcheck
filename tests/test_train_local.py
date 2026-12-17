import importlib.util
import json
import keras
import numpy as np
import pytest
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


def test_held_out_excludes_train_outfits():
    mod = _load_trainer()
    outfits = {"o1": ["a", "b"], "o2": ["c"], "o3": ["d", "e"]}
    split_of = {"o1": "train", "o2": "valid", "o3": "test"}
    assert mod._held_out(outfits, split_of) == {"o2": ["c"], "o3": ["d", "e"]}


def test_dedupe_pairs_keeps_first_order():
    mod = _load_trainer()
    assert mod._dedupe_pairs([("a", "b"), ("b", "a"), ("c", "d")]) == [("a", "b"), ("c", "d")]


def test_full_run_trains_evaluates_and_saves_metrics(monkeypatch, tmp_path):
    # Offline end-to-end: stub the gated HF fetch (outfits JSON + login),
    # fake the dataset image rows and embed_batch (no backbone download),
    # pin the new flow: train-only pairs, hard negatives joined, held-out
    # evaluation, metrics saved. Mirrors this file's existing monkeypatch style.
    import datasets
    import huggingface_hub

    mod = _load_trainer()
    monkeypatch.setattr(mod, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(mod, "MODELS", tmp_path / "models")
    monkeypatch.setattr(mod, "_hf_token", lambda: "tok")
    monkeypatch.setattr(huggingface_hub, "login", lambda *a, **k: None)

    outfits_json = {
        "train": [
            {"set_id": "o1", "items": [{"item_id": "a"}, {"item_id": "b"}]},
            {"set_id": "o2", "items": [{"item_id": "c"}, {"item_id": "d"}]},
        ],
        "valid": [{"set_id": "o3", "items": [{"item_id": "e"}, {"item_id": "f"}]}],
        "test": [{"set_id": "o4", "items": [{"item_id": "g"}, {"item_id": "h"}]}],
    }

    def fake_download(**kwargs):
        split = kwargs["filename"].rsplit("/", 1)[-1].split(".")[0]
        p = tmp_path / kwargs["filename"].replace("/", "_")
        p.write_text(json.dumps(outfits_json[split]))
        return str(p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    class FakeRows:
        column_names = ["item_id", "image"]
        features = {"item_id": datasets.Value("string"), "image": datasets.Image()}

        def __init__(self):
            # distinct mean pixel value per item -> distinct fake embeddings
            self.rows = [
                {"item_id": chr(97 + k), "image": np.full((4, 4, 3), 10 * k + 5, np.uint8)}
                for k in range(8)
            ]

        def __iter__(self):
            return iter(self.rows)

    class FakeDS:
        def __init__(self, *args, **kwargs):
            pass

        def __iter__(self):
            return iter(["train", "validation", "test"])

        def __getitem__(self, key):
            return FakeRows()

    monkeypatch.setattr(datasets, "load_dataset", FakeDS)

    def fake_embed_batch(images):
        out = []
        for im in images:
            r = np.random.default_rng(int(np.mean(im)))
            v = r.normal(size=128).astype(np.float32)
            out.append(v / np.linalg.norm(v))
        return np.stack(out)

    monkeypatch.setattr(mod, "embed_batch", fake_embed_batch)

    mod.main([])
    metrics_path = tmp_path / "cache" / "eval_metrics.json"
    assert metrics_path.exists()
    assert (tmp_path / "models" / "compat.keras").exists()
    metrics = json.load(open(metrics_path))
    assert {"auc", "mean_pos", "mean_neg", "n_pos", "n_neg"} <= metrics.keys()
    assert 0.0 <= metrics["auc"] <= 1.0
    assert metrics["n_pos"] >= 1 and metrics["n_neg"] >= 1


def test_eval_only_scores_model_without_retraining(monkeypatch, tmp_path):
    # Warm cache (embeddings + outfits metadata) => --eval-only must not need
    # the HF token, must not retrain (model bytes unchanged), must save metrics.
    mod = _load_trainer()
    monkeypatch.setattr(mod, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(mod, "MODELS", tmp_path / "models")
    embs = _fake_embeddings(n=8)
    mod.save_checkpoint(embs, tmp_path / "cache" / "item_embeddings.npz")
    json.dump(
        {"outfits": {"o1": ["item0", "item1"], "o2": ["item2", "item3"],
                     "o3": ["item4", "item5"], "o4": ["item6", "item7"]},
         "split_of": {"o1": "train", "o2": "train",
                      "o3": "valid", "o4": "test"}},
        open(tmp_path / "cache" / "outfits_splits.json", "w"),
    )
    pos, neg = _pairs(embs)
    model_path = mod.train_and_export(embs, pos[:4], neg[:4],
                                      tmp_path / "models" / "compat",
                                      epochs=1, batch_size=4)
    before = Path(model_path).read_bytes()

    def boom():
        raise AssertionError("eval-only with warm caches must not fetch")

    monkeypatch.setattr(mod, "_hf_token", boom)
    mod.main(["--eval-only", str(model_path)])
    assert Path(model_path).read_bytes() == before  # no retraining
    assert (tmp_path / "cache" / "eval_metrics.json").exists()


def test_eval_only_without_held_out_exits_with_message(monkeypatch, tmp_path):
    # Review Focus #3: no valid/test outfits -> loud exit, not a crash or
    # a silent "eval skipped".
    mod = _load_trainer()
    monkeypatch.setattr(mod, "CACHE", tmp_path / "cache")
    mod.save_checkpoint(_fake_embeddings(n=4), tmp_path / "cache" / "item_embeddings.npz")
    json.dump({"outfits": {"o1": ["item0", "item1"], "o2": ["item2", "item3"]},
               "split_of": {"o1": "train", "o2": "train"}},
              open(tmp_path / "cache" / "outfits_splits.json", "w"))
    with pytest.raises(SystemExit, match="no valid/test outfits"):
        mod.main(["--eval-only", str(tmp_path / "models" / "compat.keras")])


def test_eval_only_fetches_metadata_when_cold(monkeypatch, tmp_path):
    # Review follow-up (Important): warm embeddings but COLD outfit metadata
    # must not demand a full trainer run — that would overwrite the model
    # being baselined before baseline numbers exist. eval-only fetches the
    # 3 small outfit JSONs with the STORED token (no prompt, no login).
    import huggingface_hub

    mod = _load_trainer()
    monkeypatch.setattr(mod, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(mod, "MODELS", tmp_path / "models")
    embs = _fake_embeddings(n=8)
    mod.save_checkpoint(embs, tmp_path / "cache" / "item_embeddings.npz")

    outfits_json = {
        "train": [
            {"set_id": "o1", "items": [{"item_id": "item0"}, {"item_id": "item1"}]},
            {"set_id": "o2", "items": [{"item_id": "item2"}, {"item_id": "item3"}]},
        ],
        "valid": [{"set_id": "o3", "items": [{"item_id": "item4"}, {"item_id": "item5"}]}],
        "test": [{"set_id": "o4", "items": [{"item_id": "item6"}, {"item_id": "item7"}]}],
    }

    def fake_download(**kwargs):
        split = kwargs["filename"].rsplit("/", 1)[-1].split(".")[0]
        p = tmp_path / kwargs["filename"].replace("/", "_")
        p.write_text(json.dumps(outfits_json[split]))
        return str(p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "stored-token")
    monkeypatch.delenv("HF_TOKEN", raising=False)

    def boom():
        raise AssertionError("eval-only must never prompt for a token")

    monkeypatch.setattr(mod, "_hf_token", boom)

    pos, neg = _pairs(embs)
    model_path = mod.train_and_export(embs, pos[:4], neg[:4],
                                      tmp_path / "models" / "compat",
                                      epochs=1, batch_size=4)
    mod.main(["--eval-only", str(model_path)])
    assert (tmp_path / "cache" / "outfits_splits.json").exists()  # fetched + cached
    assert (tmp_path / "cache" / "eval_metrics.json").exists()


def test_training_pairs_are_train_only_and_capped(monkeypatch, tmp_path):
    # Review follow-up (Minor): pin the leniency fix's wiring at the call
    # site — training pairs come from TRAIN outfits only (held-out outfits
    # must not leak into training) and positives are capped at POS_CAP. The
    # full-run test's outfits make the cap a no-op, so without this pin,
    # dropping max_positives would leave the suite green while the leniency
    # bug regresses. The spy aborts the run at the first generate_pairs
    # call; the rest of the flow is exercised by the full-run test.
    import huggingface_hub

    mod = _load_trainer()
    monkeypatch.setattr(mod, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(mod, "MODELS", tmp_path / "models")
    monkeypatch.setattr(mod, "_hf_token", lambda: "tok")
    monkeypatch.setattr(huggingface_hub, "login", lambda *a, **k: None)

    outfits_json = {
        "train": [
            {"set_id": "o1", "items": [{"item_id": "a"}, {"item_id": "b"}]},
            {"set_id": "o2", "items": [{"item_id": "c"}, {"item_id": "d"}]},
        ],
        "valid": [{"set_id": "o3", "items": [{"item_id": "e"}, {"item_id": "f"}]}],
        "test": [{"set_id": "o4", "items": [{"item_id": "g"}, {"item_id": "h"}]}],
    }

    def fake_download(**kwargs):
        split = kwargs["filename"].rsplit("/", 1)[-1].split(".")[0]
        p = tmp_path / kwargs["filename"].replace("/", "_")
        p.write_text(json.dumps(outfits_json[split]))
        return str(p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    calls = []

    def spy(outfits, seed=0, max_positives=None):
        calls.append((sorted(outfits), seed, max_positives))
        raise SystemExit("spy: training-pair call pinned")

    monkeypatch.setattr(mod, "generate_pairs", spy)
    with pytest.raises(SystemExit, match="spy"):
        mod.main([])
    assert calls == [(["o1", "o2"], 0, mod.POS_CAP)]


def test_eval_only_partial_embedding_cache_exits_loudly(monkeypatch, tmp_path):
    # Review follow-up (Minor): held-out outfits referencing items missing
    # from a partial item_embeddings.npz must fail with the project's loud
    # message, not a raw KeyError from np.stack deep inside pair_scores.
    mod = _load_trainer()
    monkeypatch.setattr(mod, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(mod, "MODELS", tmp_path / "models")
    embs = _fake_embeddings(n=4)  # only item0..item3 cached
    mod.save_checkpoint(embs, tmp_path / "cache" / "item_embeddings.npz")
    json.dump({"outfits": {"o1": ["item0", "item1"], "o2": ["item2", "item3"],
                           "o3": ["item4", "item5"]},
               "split_of": {"o1": "train", "o2": "train", "o3": "valid"}},
              open(tmp_path / "cache" / "outfits_splits.json", "w"))
    pos, neg = _pairs(embs)
    model_path = mod.train_and_export(embs, pos[:2], neg[:2],
                                      tmp_path / "models" / "compat",
                                      epochs=1, batch_size=2)
    with pytest.raises(SystemExit, match="missing from"):
        mod.main(["--eval-only", str(model_path)])


def test_eval_only_cold_metadata_without_token_exits(monkeypatch, tmp_path):
    # Review follow-up (Minor): the cold-metadata fetch needs a stored token
    # (HF_TOKEN env or get_token(); hub >= 2.x returns None, never raises,
    # when none exists). With neither, exit loudly — never prompt, never let
    # hf_hub_download traceback.
    import huggingface_hub

    mod = _load_trainer()
    monkeypatch.setattr(mod, "CACHE", tmp_path / "cache")
    mod.save_checkpoint(_fake_embeddings(n=4), tmp_path / "cache" / "item_embeddings.npz")
    # no outfits_splits.json in tmp cache -> metadata is cold
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)

    def boom():
        raise AssertionError("eval-only must never prompt for a token")

    monkeypatch.setattr(mod, "_hf_token", boom)
    with pytest.raises(SystemExit, match="no HF token"):
        mod.main(["--eval-only", str(tmp_path / "models" / "compat.keras")])