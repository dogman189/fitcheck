"""Hard negative mining for the compatibility model (numpy only).

The random cross-outfit negatives are mostly visually dissimilar items — the
model can separate them without learning fashion sense. Hard negatives are
the opposite: item pairs that LOOK similar (high cosine similarity of their
embeddings) but come from different outfits, i.e. "similar does not mean
compatible". Training on those forces the pair model to learn the fine
distinctions instead of drifting toward high scores for everything.

Contract:
- `item_embeddings`: {item_id: 128-d L2-normalized vector} (the
  embedding.embed contract) — dot products are then cosines.
- `outfits`: the outfit view to mine within. Anchors AND candidates come only
  from items that appear in `outfits` AND have an embedding, so passing a
  restricted view (e.g. held-out outfits only) restricts mining to it — that
  is how eval negatives are mined without leaking train items.
- Items missing from `item_embeddings` (partial cache after an interrupt) are
  skipped cleanly, never crash.
- Deterministic: same embeddings + outfits + seed -> identical pair list.
"""

import numpy as np


def mine_hard_negatives(
    item_embeddings: dict,
    outfits: dict,
    k: int = 3,
    cap: int = 50_000,
    seed: int = 0,
) -> list:
    """Mine cross-outfit pairs with the highest cosine similarity.

    Returns up to `cap` (item_a, item_b) tuples: for each anchor item (seeded
    random order), the top-`k` most similar other items that do NOT share any
    outfit with it. Duplicates (both directions of a pair) are collapsed.
    """
    # Candidates/anchors: sorted union of outfit items, restricted to those
    # with embeddings (sorted -> deterministic candidate order).
    items = sorted(
        {it for its in outfits.values() for it in its} & set(item_embeddings)
    )
    if not items:
        return []

    index = {it: pos for pos, it in enumerate(items)}
    E = np.stack([item_embeddings[it] for it in items])  # (N, dim), L2-normalized

    # owner[item] = outfits containing it; outfit_idx[outfit] = candidate
    # positions, so the same-outfit mask is a few boolean assignments per
    # anchor instead of N set comparisons.
    owner: dict = {it: set() for it in items}
    outfit_idx: dict = {}
    for o, its in outfits.items():
        idx = np.array([index[it] for it in its if it in index], dtype=np.intp)
        if idx.size:
            outfit_idx[o] = idx
            for it in its:
                if it in owner:
                    owner[it].add(o)

    rng = np.random.default_rng(seed)
    seen: set = set()
    out: list = []
    for a in rng.permutation(items):
        a = str(a)
        blocked = np.zeros(len(items), dtype=bool)
        for o in owner[a]:
            idx = outfit_idx.get(o)
            if idx is not None:
                blocked[idx] = True
        blocked[index[a]] = True  # never pair an item with itself

        sim = E @ item_embeddings[a]  # cosine similarities (embeddings normalized)
        sim[blocked] = -np.inf
        k_eff = min(k, int(np.count_nonzero(~blocked)))
        if k_eff <= 0:
            continue  # every candidate shares an outfit (e.g. single-item outfit)
        top = np.argpartition(-sim, k_eff - 1)[:k_eff]
        for j in top:
            if sim[j] == -np.inf:
                continue  # fewer valid candidates than k
            pair = tuple(sorted((a, items[int(j)])))
            if pair in seen:
                continue
            seen.add(pair)
            out.append((a, items[int(j)]))
            if len(out) >= cap:
                return out
    return out
