import json

import pytest

from fitcheck_ml import pairs
from fitcheck_ml.pairs import generate_pairs


def test_generate_pairs_positive_and_negative():
    outfits = {"o1": ["a", "b"], "o2": ["c", "d"]}
    pos, neg = generate_pairs(outfits)
    assert ("a", "b") in pos or ("b", "a") in pos
    assert ("a", "c") in neg or ("c", "a") in neg
    assert len(pos) >= 1 and len(neg) >= 1


def _stub_outfit_jsons(monkeypatch, tmp_path, data_by_split):
    """Point hf_hub_download at local JSON files; record what was requested."""
    import huggingface_hub

    seen = []

    def fake_download(**kwargs):
        seen.append(kwargs)
        split = kwargs["filename"].rsplit("/", 1)[-1].split(".")[0]
        p = tmp_path / kwargs["filename"].replace("/", "_")
        p.write_text(json.dumps(data_by_split[split]))
        return str(p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    return seen


def test_load_polyvore_reads_outfit_jsons(monkeypatch, tmp_path):
    # Root cause of the first Windows-run crash: load_dataset("mvasil/
    # polyvore-outfits", config) returns the flat PARQUET image view (columns
    # item_id+image — no outfit structure anywhere). The outfit structure
    # lives in the repo's raw <config>/<split>.json files, official format
    # (github.com/mvasil/fashion-compatibility): a JSON array of
    # {"set_id": ..., "items": [{"item_id": ...}, ...]}. The dataset is
    # gated, so the real download can't run locally; stub hf_hub_download to
    # pin the source + parsing contract.
    seen = _stub_outfit_jsons(
        monkeypatch,
        tmp_path,
        {
            "train": [{"set_id": "o1", "items": [{"item_id": "a"}, {"item_id": "b"}]}],
            "valid": [
                {
                    "set_id": "o2",
                    "items": [{"item_id": "c"}, {"item_id": "d"}, {"item_id": "e"}],
                }
            ],
            # nondisjoint splits may repeat an outfit; first occurrence wins.
            "test": [{"set_id": "o1", "items": [{"item_id": "a"}, {"item_id": "b"}]}],
        },
    )
    outfits = pairs.load_polyvore(str(tmp_path / "cache"))
    assert outfits == {"o1": ["a", "b"], "o2": ["c", "d", "e"]}
    assert [k["filename"] for k in seen] == [
        "nondisjoint/train.json",
        "nondisjoint/valid.json",
        "nondisjoint/test.json",
    ]
    assert all(
        k["repo_id"] == "mvasil/polyvore-outfits" and k["repo_type"] == "dataset"
        for k in seen
    )


def test_load_polyvore_config_selects_files(monkeypatch, tmp_path):
    seen = _stub_outfit_jsons(
        monkeypatch,
        tmp_path,
        {
            "train": [{"set_id": "o1", "items": [{"item_id": "a"}]}],
            "valid": [],
            "test": [],
        },
    )
    assert pairs.load_polyvore(str(tmp_path / "cache"), config="disjoint") == {
        "o1": ["a"]
    }
    assert [k["filename"] for k in seen] == [
        "disjoint/train.json",
        "disjoint/valid.json",
        "disjoint/test.json",
    ]


def test_load_polyvore_bad_shape_raises(monkeypatch, tmp_path):
    # Keep the loud-failure contract: unexpected JSON shape -> RuntimeError
    # with context, so the loader gets fixed instead of training on garbage.
    _stub_outfit_jsons(
        monkeypatch,
        tmp_path,
        {"train": {"set_id": "oops"}, "valid": [], "test": []},
    )
    with pytest.raises(RuntimeError, match="list"):
        pairs.load_polyvore(str(tmp_path / "cache"))


def test_load_polyvore_outfit_missing_keys_raises(monkeypatch, tmp_path):
    _stub_outfit_jsons(
        monkeypatch,
        tmp_path,
        {
            "train": [{"items": [{"item_id": "a"}]}],  # no set_id
            "valid": [],
            "test": [],
        },
    )
    with pytest.raises(RuntimeError, match="set_id"):
        pairs.load_polyvore(str(tmp_path / "cache"))


def test_generate_pairs_caps_positives_deterministically():
    # The leniency fix: positives are uncapped in generate_pairs (~0.5M on the
    # full dataset) vs 50k negatives; a seeded cap makes the training mix
    # balanced and reproducible.
    outfits = {f"o{i}": [f"i{i}_{j}" for j in range(6)] for i in range(10)}
    full_pos, _ = generate_pairs(outfits, seed=0)
    assert len(full_pos) == 150  # 10 outfits x C(6, 2)
    capped_pos, _ = generate_pairs(outfits, seed=0, max_positives=20)
    assert len(capped_pos) == 20
    assert capped_pos == generate_pairs(outfits, seed=0, max_positives=20)[0]
    # cap above the count is a no-op
    assert generate_pairs(outfits, seed=0, max_positives=10_000)[0] == full_pos


def test_load_polyvore_splits_records_first_split(monkeypatch, tmp_path):
    # The eval harness needs to know which outfits are held out (valid/test);
    # nondisjoint splits may repeat an outfit, first occurrence wins.
    _stub_outfit_jsons(
        monkeypatch,
        tmp_path,
        {
            "train": [{"set_id": "o1", "items": [{"item_id": "a"}, {"item_id": "b"}]}],
            "valid": [
                {"set_id": "o2", "items": [{"item_id": "c"}, {"item_id": "d"}]},
                # nondisjoint splits may repeat an outfit; first occurrence wins.
                {"set_id": "o1", "items": [{"item_id": "a"}, {"item_id": "b"}]},
            ],
            "test": [{"set_id": "o3", "items": [{"item_id": "e"}]}],
        },
    )
    outfits, split_of = pairs.load_polyvore_splits(str(tmp_path / "cache"))
    assert outfits == {"o1": ["a", "b"], "o2": ["c", "d"], "o3": ["e"]}
    assert split_of == {"o1": "train", "o2": "valid", "o3": "test"}
