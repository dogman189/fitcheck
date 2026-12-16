"""Polyvore outfit pair generation for training the compatibility model.

Training signal (see design doc): items curated in the same Polyvore outfit
are a positive pair ("goes together"); items from different outfits are a
negative pair. Schema verified against the official dataset parser
(github.com/mvasil/fashion-compatibility, polyvore_outfits.py): outfits are
{'set_id': ..., 'items': [{'item_id': ...}, ...]}.

NOTE: the HuggingFace mirror (mvasil/polyvore-outfits) is GATED — access must
be requested with an institutional/research email and a HF token is needed to
download (the data is public Polyvore content, no privacy concern). A Kaggle
mirror is the documented fallback. The mirror stores TWO views of the same
data, which tripped up the first non-Colab run: data/<config>/<split>.parquet
is a flat item_id+image table (the only image source — the repo has no
images/ folder), while the outfit structure lives in the raw
<config>/<split>.json files (official format). load_polyvore therefore reads
the JSON files via hf_hub_download, not load_dataset.
"""

import itertools
import random

DATASET_ID = "mvasil/polyvore-outfits"
# The Hub dataset ships two configs (nondisjoint/disjoint) and load_dataset
# raises "Config name is missing" without one (hit on the first Colab run).
# nondisjoint = the easier outfit-level split; disjoint is the card's pick
# for fair generalization assessment, which this MVP does not run.
DEFAULT_CONFIG = "nondisjoint"
_MAX_NEGATIVES = 50_000
_MAX_EXHAUSTIVE_OUTFITS = 100  # enumerate all cross pairs below this many outfits


def generate_pairs(outfits: dict, seed: int = 0, max_positives: int | None = None) -> tuple:
    """Return (positive_pairs, negative_pairs); pairs are (item_a, item_b).

    Positives: all within-outfit item combinations (deterministic order), or —
    when `max_positives` is set and there are more — a seeded random subset of
    that size. The cap exists because positives are uncapped by nature (every
    within-outfit combination) while negatives are capped: on the full dataset
    the raw mix is ~10:1 positive-heavy, which biases the sigmoid model toward
    scoring everything high (the "too lenient" symptom).
    Negatives: cross-outfit item pairs — all of them for small inputs, or a
    seeded, de-duplicated sample (capped) for large ones.
    """
    rng = random.Random(seed)
    pos = []
    for items in outfits.values():
        pos.extend(itertools.combinations(sorted(items), 2))

    if max_positives is not None and len(pos) > max_positives:
        # A separate Random(seed) from the negatives sampler below, so the
        # negative sample doesn't shift when the cap changes.
        pos = random.Random(seed).sample(pos, max_positives)

    ids = list(outfits)
    if len(ids) < 2 or not pos:
        return pos, []

    if len(ids) <= _MAX_EXHAUSTIVE_OUTFITS:
        neg = []
        for o1, o2 in itertools.combinations(ids, 2):
            for i1 in sorted(outfits[o1]):
                for i2 in sorted(outfits[o2]):
                    neg.append((i1, i2))
        return pos, neg

    neg = []
    seen = set()
    attempts = 0
    while len(neg) < min(len(pos), _MAX_NEGATIVES) and attempts < _MAX_NEGATIVES * 10:
        attempts += 1
        o1, o2 = rng.sample(ids, 2)
        pair = (rng.choice(outfits[o1]), rng.choice(outfits[o2]))
        key = tuple(sorted(pair))
        if key in seen:
            continue
        seen.add(key)
        neg.append(pair)
    return pos, neg


_OUTFIT_SPLITS = ("train", "valid", "test")


def load_polyvore_splits(cache_dir: str, config: str = DEFAULT_CONFIG) -> tuple:
    """Download the Polyvore Outfits dataset and return (outfits, split_of).

    outfits maps outfit_id -> [item_ids]; split_of maps outfit_id -> the
    first split ("train"/"valid"/"test") the outfit appears in, so the
    trainer can hold out valid/test outfits for evaluation.

    Requires HF access approval + token for the gated dataset. The outfit
    structure comes from the raw <config>/<split>.json files (official
    format: a JSON array of {"set_id": ..., "items": [{"item_id": ...}, ...]})
    fetched with hf_hub_download — NOT from load_dataset, which returns the
    flat parquet image view (item_id+image, no outfit info; see module NOTE).
    The config names both the JSON folder and the parquet view; nondisjoint
    splits may repeat an outfit, so the first occurrence wins (for both
    outfits and split_of).
    Raises RuntimeError with context if the JSON shape is unexpected.
    """
    import json

    from huggingface_hub import hf_hub_download

    outfits: dict = {}
    split_of: dict = {}
    for split in _OUTFIT_SPLITS:
        filename = f"{config}/{split}.json"
        path = hf_hub_download(
            repo_id=DATASET_ID,
            filename=filename,
            repo_type="dataset",
            cache_dir=cache_dir,
        )
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise RuntimeError(
                f"unexpected {DATASET_ID} {filename}: expected a JSON list of "
                f"outfits, got {type(data).__name__}"
            )
        for outfit in data:
            if not isinstance(outfit, dict) or "set_id" not in outfit or "items" not in outfit:
                keys = sorted(outfit) if isinstance(outfit, dict) else type(outfit).__name__
                raise RuntimeError(
                    f"unexpected {DATASET_ID} {filename} outfit keys: {keys}; "
                    "expected set_id + items"
                )
            sid = str(outfit["set_id"])
            if sid in outfits:
                continue
            outfits[sid] = [
                it["item_id"] if isinstance(it, dict) else str(it)
                for it in outfit["items"]
            ]
            split_of[sid] = split
    if not outfits:
        raise RuntimeError(f"no outfits parsed from {DATASET_ID} config {config!r}")
    return outfits, split_of


def load_polyvore(cache_dir: str, config: str = DEFAULT_CONFIG) -> dict:
    """Return outfit_id -> [item_ids]; see load_polyvore_splits for details."""
    return load_polyvore_splits(cache_dir, config)[0]
