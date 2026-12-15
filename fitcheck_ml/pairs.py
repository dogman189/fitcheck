"""Polyvore outfit pair generation for training the compatibility model.

Training signal (see design doc): items curated in the same Polyvore outfit
are a positive pair ("goes together"); items from different outfits are a
negative pair. Schema verified against the official dataset parser
(github.com/mvasil/fashion-compatibility, polyvore_outfits.py): outfits are
{'set_id': ..., 'items': [{'item_id': ...}, ...]}.

NOTE: the HuggingFace mirror (mvasil/polyvore-outfits) is GATED — access must
be requested with an institutional/research email and a HF token is needed to
download (done on Colab in Task 6, never locally; the data is public Polyvore
content, no privacy concern). A Kaggle mirror is the documented fallback.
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


def generate_pairs(outfits: dict, seed: int = 0) -> tuple:
    """Return (positive_pairs, negative_pairs); pairs are (item_a, item_b).

    Positives: all within-outfit item combinations (deterministic order).
    Negatives: cross-outfit item pairs — all of them for small inputs, or a
    seeded, de-duplicated sample (capped) for large ones.
    """
    rng = random.Random(seed)
    pos = []
    for items in outfits.values():
        pos.extend(itertools.combinations(sorted(items), 2))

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


def load_polyvore(cache_dir: str, config: str = DEFAULT_CONFIG) -> dict:
    """Download the Polyvore Outfits dataset and return outfit_id -> [item_ids].

    Requires HF access approval + token for the gated dataset (Colab only).
    The dataset has two configs (nondisjoint/disjoint); a config name is
    mandatory — load_dataset raises ValueError without one.
    Raises RuntimeError with the actual column names if the schema differs
    from the verified one, so the Colab notebook can adapt with full context.
    """
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, config, cache_dir=cache_dir)
    split = next(iter(ds))
    rows = ds[split]
    cols = rows.column_names

    outfits: dict = {}
    if "set_id" in cols and "items" in cols:  # one row per outfit
        for row in rows:
            outfits[str(row["set_id"])] = [
                it["item_id"] if isinstance(it, dict) else str(it)
                for it in row["items"]
            ]
    elif "set_id" in cols and "item_id" in cols:  # one row per item
        for row in rows:
            outfits.setdefault(str(row["set_id"]), []).append(str(row["item_id"]))
    else:
        raise RuntimeError(
            f"unexpected {DATASET_ID} columns: {cols}; "
            "expected set_id + items (or set_id + item_id)"
        )
    return outfits
