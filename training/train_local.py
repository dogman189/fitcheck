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
        (or on Windows: powershell -ExecutionPolicy Bypass -File training\\train_windows.ps1)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from fitcheck_ml.embedding import embed_batch
from fitcheck_ml.model import build_model, score_pair
from fitcheck_ml.pairs import generate_pairs, load_polyvore
from fitcheck_ml.train import train
from fitcheck_ml.export import export_model

CACHE = REPO / "cache"
MODELS = REPO / "models"
EMBED_BATCH = 64      # images per backbone forward pass
SAVE_EVERY = 2000     # checkpoint embeddings roughly every this many new items
EPOCHS = 8
BATCH = 256
DATASET_ID = "mvasil/polyvore-outfits"  # gated: needs HF access + token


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


def main() -> None:
    import json

    import tensorflow as tf
    from huggingface_hub import login

    token = _hf_token()
    if not token:
        sys.exit("no HF token given — set HF_TOKEN or paste one when prompted")
    login(token)

    gpus = tf.config.list_physical_devices("GPU")
    print(f"GPU available: {bool(gpus)} — CPU works too; batching keeps it practical")

    CACHE.mkdir(parents=True, exist_ok=True)

    # 1. outfit metadata (cached; first run downloads the 4.3 GB dataset)
    outfits_cache = CACHE / "outfits.json"
    if outfits_cache.exists():
        outfits = json.load(open(outfits_cache))
        print(f"loaded cached outfits: {len(outfits)}")
    else:
        outfits = load_polyvore(str(CACHE))
        json.dump(outfits, open(outfits_cache, "w"))
        print(f"downloaded outfits: {len(outfits)}")

    # 2. training pairs
    pos, neg = generate_pairs(outfits)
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

    # 4. train + export (checkpointed per epoch; resumable)
    final = train_and_export(pending, pos, neg, MODELS / "compat")

    # 5. validate: reloads and scores in [0, 1] (mirrors the notebook)
    import keras

    reloaded = keras.models.load_model(final)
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