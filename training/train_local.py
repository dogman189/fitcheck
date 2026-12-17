"""Train the fitcheck compatibility model on your own machine.

Mirrors training/fitcheck_train.ipynb (the Colab path) using the same
fitcheck_ml code, so the exported model is contract-identical. Differences:

- Batched embeddings (fitcheck_ml.embedding.embed_batch) — several times
  faster than the notebook's one-at-a-time loop.
- Resume everywhere: item embeddings checkpoint to cache/item_embeddings.npz
  periodically, the model to models/compat_train.keras after every epoch
  (Keras .keras saves preserve weights AND optimizer state). Interrupt and
  re-run; it continues instead of restarting.
- No Drive: everything caches under cache/ in the repo (git-ignored).

Prerequisites: Python >= 3.10 with requirements.txt installed (training/
train_windows.ps1 does that for you on Windows), and an approved Hugging Face
token for the gated Polyvore dataset (HF_TOKEN env var, or prompted).

Usage:  python training/train_local.py
        python training/train_local.py --eval-only models/compat.keras
        (or on Windows: powershell -ExecutionPolicy Bypass -File training\\train_windows.ps1)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from fitcheck_ml.embedding import embed_batch
from fitcheck_ml.eval import evaluate
from fitcheck_ml.hardneg import mine_hard_negatives
from fitcheck_ml.model import build_model, score_pair
from fitcheck_ml.pairs import generate_pairs, load_polyvore_splits
from fitcheck_ml.train import train
from fitcheck_ml.export import export_model

CACHE = REPO / "cache"
MODELS = REPO / "models"
EMBED_BATCH = 64      # images per backbone forward pass
SAVE_EVERY = 2000     # checkpoint embeddings roughly every this many new items
EPOCHS = 8
BATCH = 256
DATASET_ID = "mvasil/polyvore-outfits"  # gated: needs HF access + token
# Leniency-fix constants (design: docs/superpowers/specs/2026-12-16-model-lenience-fix-design.md):
POS_CAP = 150_000   # cap on within-outfit positive pairs (were uncapped: ~10:1 skew)
HARD_K = 3          # hard negatives mined per anchor item
HARD_CAP = 50_000   # cap on mined hard negatives per run
EVAL_SEED = 1       # held-out eval pair seed (deliberately != training seed 0)


def save_checkpoint(embeddings: dict, path) -> None:
    """Persist item embeddings so an interrupted run can resume."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(embeddings)
    np.savez(
        path,
        ids=np.array(keys, dtype="U"),
        vecs=np.stack([embeddings[k] for k in keys]),
    )


def load_checkpoint(path) -> dict:
    """Return {item_id: embedding} from a checkpoint; {} if none exists."""
    path = Path(path)
    if not path.exists():
        return {}
    z = np.load(path)
    return {str(i): np.asarray(v, np.float32) for i, v in zip(z["ids"], z["vecs"])}


def _held_out(outfits: dict, split_of: dict) -> dict:
    """The eval set: outfits from the valid/test splits only."""
    return {sid: items for sid, items in outfits.items()
            if split_of[sid] in ("valid", "test")}


def _dedupe_pairs(pairs: list) -> list:
    """Drop repeated pairs (same items, either direction), keep first order."""
    seen: set = set()
    out: list = []
    for a, b in pairs:
        key = tuple(sorted((a, b)))
        if key not in seen:
            seen.add(key)
            out.append((a, b))
    return out


def _load_outfits(cache_dir) -> tuple:
    """Return (outfits, split_of), cached at <cache_dir>/outfits_splits.json.

    The pre-fix cache/outfits.json (no split info) is deliberately ignored:
    re-fetching costs 3 small JSON downloads, and the big caches (dataset
    parquet cache, item_embeddings.npz) are untouched.
    """
    path = Path(cache_dir) / "outfits_splits.json"
    if path.exists():
        with open(path) as f:
            data = json.load(f)
        return data["outfits"], data["split_of"]
    outfits, split_of = load_polyvore_splits(str(cache_dir))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"outfits": outfits, "split_of": split_of}, f)
    return outfits, split_of


def train_and_export(item_embeddings: dict, pairs_pos: list, pairs_neg: list,
                     out_base, epochs: int = EPOCHS, batch_size: int = BATCH) -> str:
    """Train the pairwise model, checkpointing after every epoch.

    out_base is the final export path without extension (e.g. models/compat);
    the epoch checkpoint is <out_base>_train.keras. If that checkpoint exists,
    training resumes from it, so re-running after an interrupt continues
    instead of restarting. Returns the final exported (.keras) path.
    """
    import keras

    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    ckpt_base = out_base.with_name(out_base.name + "_train")
    ckpt_file = Path(str(ckpt_base) + ".keras")

    if ckpt_file.exists():
        m = keras.models.load_model(str(ckpt_file))
        print(f"resumed training from {ckpt_file}")
    else:
        m = build_model(embedding_dim=128)

    for ep in range(epochs):
        m = train(m, pairs_pos, pairs_neg, item_embeddings,
                  epochs=1, batch_size=batch_size)
        export_model(m, str(ckpt_base))
        print(f"epoch {ep + 1}/{epochs} checkpointed")

    return export_model(m, str(out_base))


def _hf_token() -> str:
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    from huggingface_hub import get_token

    # login() below persists the token to ~/.cache/huggingface/token, so a
    # key entered once is reused on later runs (shared with huggingface-cli
    # and the notebook). Deliberately not stored in the repo: cache/ is
    # git-ignored, but a secret inside the repo tree risks an accidental commit.
    saved = (get_token() or "").strip()
    if saved:
        return saved
    prompt = "HF token (dataset is gated; see README; stored on this machine for future runs): "
    try:
        import getpass
        return getpass.getpass(prompt).strip()
    except Exception:  # non-TTY: fall back to plain input
        return input(prompt).strip()


class _AllSplitsRows:
    """Lazy row view over every split of one config.

    Outfit structure comes from ALL <config>/*.json files (pairs.
    load_polyvore), so embeddings must cover items from every parquet split
    too. The nondisjoint splits share items across splits; the embedding
    loop's done/pending check makes this union deduplicated by item_id.
    """

    def __init__(self, splits):
        self._splits = splits

    @property
    def column_names(self):
        return self._splits[0].column_names

    @property
    def features(self):
        return self._splits[0].features

    def __iter__(self):
        for rows in self._splits:
            yield from rows


def _image_column(features):
    """Name of the image column in a split's features, or None.

    Two schemas occur for this dataset depending on the datasets version:
    its Image feature (row values arrive as decoded PIL images) and the raw
    parquet struct {'bytes': binary, 'path': string} (the /home/dogman run —
    row values arrive as dicts of encoded image bytes). Detection must use
    isinstance: Image().id is None on datasets 2.7, so the notebook's
    id == "Image" check matches no real Image feature there.
    """
    from datasets import Image as HFImage

    for c, f in features.items():
        if isinstance(f, HFImage):
            return c
        if isinstance(f, dict) and getattr(f.get("bytes"), "dtype", "") == "binary":
            return c
    return None


def _row_image_to_array(img) -> np.ndarray:
    """One dataset row's image cell -> RGB uint8 (H, W, 3) for embed_batch."""
    if isinstance(img, dict):  # raw parquet struct: decode the embedded bytes
        import io

        from PIL import Image

        img = Image.open(io.BytesIO(img["bytes"]))
    if hasattr(img, "convert"):  # Image feature: already a PIL image
        return np.asarray(img.convert("RGB"), np.uint8)
    return np.asarray(img, np.uint8)


def _load_dataset_rows(cache_dir: str):
    """Load the gated Polyvore dataset and return rows from ALL its splits.

    A config name is mandatory — the Hub ships nondisjoint/disjoint variants
    and load_dataset raises "Config name is missing" without one (hit on the
    first Colab run, 4400927). Reuses pairs.DEFAULT_CONFIG so this trainer
    and load_polyvore always agree on the variant.
    """
    from datasets import load_dataset
    from fitcheck_ml.pairs import DEFAULT_CONFIG

    ds = load_dataset(DATASET_ID, DEFAULT_CONFIG, cache_dir=cache_dir)
    return _AllSplitsRows([ds[s] for s in ds])


def _held_out_pairs(item_embeddings: dict, held: dict) -> tuple:
    """(positive, negative) pairs for held-out evaluation.

    Positives: within-outfit combos of the held-out outfits. Negatives:
    random cross-outfit pairs plus hard negatives mined INSIDE the held-out
    view only — train items never leak in as partners (nondisjoint splits
    reuse items across splits). Items missing from the embedding cache
    (partial item_embeddings.npz) exit loudly, not as a raw KeyError from
    np.stack deep inside pair_scores.
    """
    missing = sorted({it for its in held.values() for it in its}
                     - set(item_embeddings))
    if missing:
        sys.exit(f"held-out outfits reference {len(missing)} item(s) missing "
                 f"from the embedding cache (e.g. {missing[0]}) — re-run the "
                 "full trainer to refresh cache/item_embeddings.npz")
    e_pos, e_rand = generate_pairs(held, seed=EVAL_SEED)
    e_hard = mine_hard_negatives(item_embeddings, held,
                                 k=HARD_K, cap=HARD_CAP, seed=EVAL_SEED)
    return e_pos, _dedupe_pairs(e_rand + e_hard)


def _report_and_save_metrics(metrics: dict) -> None:
    """One summary line + cache/eval_metrics.json (the leniency gauge)."""
    print(f"held-out eval: auc={metrics['auc']:.3f}  "
          f"mean_pos={metrics['mean_pos']:.3f}  mean_neg={metrics['mean_neg']:.3f}  "
          f"(n_pos={metrics['n_pos']}, n_neg={metrics['n_neg']})")
    path = CACHE / "eval_metrics.json"
    with open(path, "w") as f:
        json.dump(metrics, f)
    print(f"eval metrics saved: {path}")


def _run_eval_only(model_path) -> None:
    """Baseline an existing model: score held-out pairs, save metrics, exit.

    Warm caches mean no token, no login, no download, no training. The one
    exception: cold outfit metadata is fetched (3 small JSONs) using a
    STORED token — never prompted — because the alternative (forcing a full
    trainer run to populate the metadata) would overwrite the very model
    being baselined. Check order is pinned: embeddings -> held-out outfits
    -> the model itself, so the failure you see is always the one to fix
    first.
    """
    import keras

    ckpt_path = CACHE / "item_embeddings.npz"
    if not ckpt_path.exists():
        sys.exit("no item embeddings in cache — run the full trainer once "
                 "(python training/train_local.py) to build item_embeddings.npz")
    pending = load_checkpoint(ckpt_path)

    # Held-out outfits need the split metadata. Warm metadata -> pure cache
    # read; cold metadata -> fetch the 3 small outfit JSONs with a stored
    # token (HF_TOKEN env or the one login() persisted). No token at all ->
    # loud exit pointing at the full trainer, which stores one.
    meta_path = CACHE / "outfits_splits.json"
    if not meta_path.exists():
        token = os.environ.get("HF_TOKEN", "").strip()
        if not token:
            from huggingface_hub import get_token

            token = (get_token() or "").strip()
        if not token:
            sys.exit("no cached outfit metadata and no HF token — run the "
                     "full trainer once (it stores the token and populates "
                     "cache/outfits_splits.json), then retry --eval-only")
    outfits, split_of = _load_outfits(str(CACHE))
    held = _held_out(outfits, split_of)
    if not held:
        sys.exit("no valid/test outfits in the outfit metadata — nothing to evaluate")

    if not Path(model_path).exists():
        sys.exit(f"model not found: {model_path}")
    model = keras.models.load_model(str(model_path))

    pos, neg = _held_out_pairs(pending, held)
    metrics = evaluate(model, pending, pos, neg)
    _report_and_save_metrics(metrics)


def main(argv=None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Train the fitcheck compatibility model on this machine.")
    parser.add_argument(
        "--eval-only", metavar="MODEL_PATH",
        help="baseline an existing model on held-out valid/test outfits and "
             "exit — never retrains; warm caches run fully offline, cold "
             "outfit metadata is fetched with a stored HF token (never prompted)",
    )
    args = parser.parse_args(argv)

    if args.eval_only:
        _run_eval_only(args.eval_only)
        return

    import tensorflow as tf
    from huggingface_hub import login

    token = _hf_token()
    if not token:
        sys.exit("no HF token given — set HF_TOKEN or paste one when prompted")
    login(token)

    gpus = tf.config.list_physical_devices("GPU")
    print(f"GPU available: {bool(gpus)} — CPU works too; batching keeps it practical")

    CACHE.mkdir(parents=True, exist_ok=True)

    # 1. outfit metadata WITH split info (cached; the pre-fix outfits.json is
    #    ignored — re-fetching is 3 small JSON downloads, image caches untouched)
    outfits, split_of = _load_outfits(str(CACHE))
    train_outfits = {sid: items for sid, items in outfits.items()
                     if split_of[sid] == "train"}
    held = _held_out(outfits, split_of)
    if not held:
        # Fail fast BEFORE hours of training, not after (Review Focus #3).
        sys.exit("no valid/test outfits in the outfit metadata — nothing to evaluate")
    print(f"outfits: {len(train_outfits)} train / {len(held)} held out")

    # 2. training pairs — positives capped at POS_CAP (the leniency fix:
    #    uncapped positives overwhelmed the 50k-capped negatives ~10:1)
    pos, neg = generate_pairs(train_outfits, seed=0, max_positives=POS_CAP)
    print(f"pairs: {len(pos)} positive / {len(neg)} negative")

    # 3. item images -> embeddings (batched, checkpointed, resumable)
    ckpt_path = CACHE / "item_embeddings.npz"
    done = load_checkpoint(ckpt_path)
    if done:
        print(f"resuming: {len(done)} items already embedded")

    rows = _load_dataset_rows(str(CACHE))
    cols = rows.column_names
    id_col = next((c for c in cols if c in ("item_id", "image_id", "id")), None)
    img_col = _image_column(rows.features)
    if id_col is None or img_col is None:
        raise RuntimeError(f"unexpected schema — columns: {cols}, features: {dict(rows.features)}")

    pending = dict(done)
    new = 0
    buf_ids: list = []
    buf_imgs: list = []
    t0 = time.perf_counter()

    def flush():
        nonlocal new
        vecs = embed_batch(buf_imgs)
        for iid, v in zip(buf_ids, vecs):
            pending[iid] = v
        new += len(buf_ids)
        buf_ids.clear()
        buf_imgs.clear()
        rate = new / max(time.perf_counter() - t0, 1e-9)
        print(f"{new} new items embedded ({rate:.1f}/s, {len(pending)} total)")

    for row in rows:
        iid = str(row[id_col])
        if iid in done or iid in pending:
            continue
        arr = _row_image_to_array(row[img_col])
        buf_ids.append(iid)
        buf_imgs.append(arr)
        if len(buf_imgs) >= EMBED_BATCH:
            flush()
            if new % SAVE_EVERY < EMBED_BATCH:
                save_checkpoint(pending, ckpt_path)

    if buf_ids:
        flush()
    save_checkpoint(pending, ckpt_path)
    print(f"item embeddings: {len(pending)}")

    # 3b. hard negatives: LOOK-similar but cross-outfit pairs mined in
    #     embedding space — random negatives are mostly easy, and easy
    #     negatives teach the model nothing about fashion compatibility.
    hard = mine_hard_negatives(pending, train_outfits,
                               k=HARD_K, cap=HARD_CAP, seed=0)
    neg = _dedupe_pairs(neg + hard)
    print(f"pairs after hard negatives: {len(pos)} positive / {len(neg)} negative")

    # 4. train + export (checkpointed per epoch; resumable)
    final = train_and_export(pending, pos, neg, MODELS / "compat")

    # 5. held-out evaluation — the leniency gauge (AUC + mean pos/neg scores
    #    on valid/test outfits the model never trained on)
    import keras

    reloaded = keras.models.load_model(final)
    e_pos, e_neg = _held_out_pairs(pending, held)
    metrics = evaluate(reloaded, pending, e_pos, e_neg)
    _report_and_save_metrics(metrics)

    # 6. validate: scores in [0, 1] (mirrors the notebook)
    sample_ids = list(pending)[:2]
    if len(sample_ids) >= 2:
        s = score_pair(reloaded, pending[sample_ids[0]], pending[sample_ids[1]])
        assert 0.0 <= s <= 1.0, s
        print(f"sample compatibility score: {float(s):.4f}")
    print(f"done — copy {final} to your Mac's fitcheck/models/compat.keras")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\ninterrupted — re-run to resume from cache/ (nothing is lost)")
        sys.exit(130)