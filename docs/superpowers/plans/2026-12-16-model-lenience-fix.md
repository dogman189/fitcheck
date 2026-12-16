# Fix the Too-Lenient Compatibility Model — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stop the outfit rater from scoring everything high — balance the Polyvore training pairs, add hard negatives, and prove the fix with a held-out eval on the training machine.

**Architecture:** Three new/extended pure-Python units in `fitcheck_ml/` (capped+split-aware pair generation, embedding-space hard-negative mining, held-out metrics), then `training/train_local.py` orchestrates them: mine → train → evaluate → export, plus an `--eval-only` mode to baseline the current model. The exported model contract and `embedding.py` are untouched, so existing caches and the backend keep working.

**Tech Stack:** Python 3.10+, Keras 3 / TensorFlow (existing), numpy only — no new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-16-model-lenience-fix-design.md`

## Global Constraints

- No new dependencies; `requirements.txt` stays as-is (numpy-only eval/mining).
- Deterministic: every sampling/mining step seeded; same inputs + seed → identical output.
- Public API preserved: `generate_pairs(outfits, seed=0)` and `load_polyvore(cache_dir, config)` keep their exact behavior; `fitcheck_ml.train.train()` signature unchanged (Colab notebook path); exported model stays `[emb_a, emb_b]` → score in [0,1] at `models/compat.keras`.
- `fitcheck_ml/embedding.py` untouched — existing `cache/item_embeddings.npz` on the training box stays valid.
- No network in tests: the HF dataset is gated; stub `hf_hub_download`, `datasets.load_dataset`, `login`, and `embed_batch` (see `tests/test_train_local.py` patterns).
- Python 3.10+ compatible (trainer uses built-in generics + `from __future__ import annotations`).
- Full pytest suite green after every task: `.venv/bin/python -m pytest tests/ -q`.

## Review Focus

Failure modes the spec implies that a user would hit; each is pinned by a test in the owning task:

1. **Outfit items missing from `item_embeddings`** (partial cache after an interrupt) — mining must skip them cleanly, never crash. → `test_hardneg_skips_items_missing_embeddings` (Task 2).
2. **Score ties** (blank/solid photo bands embed identically) — AUC must report 0.5, not garbage. → `test_auc_ties_are_half` (Task 3).
3. **No valid/test outfits** (tiny or disjoint dataset) — the trainer must exit with a clear message, not crash or silently skip eval. → `test_eval_only_without_held_out_exits_with_message` (Task 4).
4. **Nondisjoint item reuse** — the same item appears in outfits across splits; eval pairs and mined negatives must stay inside their outfit view, never pair held-out items with train items. → `test_hardneg_restricted_view_stays_inside` (Task 2) + `test_held_out_excludes_train_outfits` (Task 4).
5. **Resume/cache compatibility** — existing `item_embeddings.npz` and per-epoch checkpoints must keep resuming. → existing `test_train_and_export_synthetic` resume branch stays green (Task 4, full-suite step).

---

### Task 1: `pairs.py` — capped positives + split-aware loader

**Files:**
- Modify: `fitcheck_ml/pairs.py`
- Test: `tests/test_pairs.py`

**Interfaces:**
- Consumes: nothing (pure change to existing module).
- Produces:
  - `generate_pairs(outfits: dict, seed: int = 0, max_positives: int | None = None) -> tuple[list, list]` — when `max_positives` is set and positives exceed it, keep a seeded random subset. `None` = today's behavior.
  - `load_polyvore_splits(cache_dir: str, config: str = DEFAULT_CONFIG) -> tuple[dict, dict]` — `(outfits, split_of)`; `split_of[set_id]` is the first split in `_OUTFIT_SPLITS` order (`"train"`, `"valid"`, `"test"`) the set_id appears in; first occurrence wins (same dedupe rule as today). Same loud `RuntimeError` validation as `load_polyvore`.
  - `load_polyvore(cache_dir, config)` becomes a thin wrapper: `return load_polyvore_splits(cache_dir, config)[0]`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_pairs.py`)

```python
def test_generate_pairs_caps_positives_deterministically():
    outfits = {f"o{i}": [f"i{i}_{j}" for j in range(6)] for i in range(10)}
    full_pos, _ = generate_pairs(outfits, seed=0)
    assert len(full_pos) == 150  # 10 outfits x C(6, 2)
    capped_pos, _ = generate_pairs(outfits, seed=0, max_positives=20)
    assert len(capped_pos) == 20
    assert capped_pos == generate_pairs(outfits, seed=0, max_positives=20)[0]
    # cap above the count is a no-op
    assert generate_pairs(outfits, seed=0, max_positives=10_000)[0] == full_pos


def test_load_polyvore_splits_records_first_split(monkeypatch, tmp_path):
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_pairs.py -q`
Expected: the two new tests FAIL (`TypeError`/`AttributeError` — `max_positives` unexpected keyword, no `load_polyvore_splits`); the four existing tests still PASS.

- [ ] **Step 3: Implement in `fitcheck_ml/pairs.py`**

- `generate_pairs`: add `max_positives: int | None = None`. After building `pos`, if `max_positives is not None and len(pos) > max_positives`: `pos = random.Random(seed).sample(pos, max_positives)` — a **separate** `Random(seed)` instance from the negatives sampler, so negatives don't shift when the cap changes. Update the docstring.
- `load_polyvore_splits`: move the existing body into it; additionally record `split_of[sid] = split` on first occurrence only. Return `(outfits, split_of)`.
- `load_polyvore`: one-line wrapper delegating to `load_polyvore_splits(...)[0]`; keep its docstring and error contract.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_pairs.py -q`
Expected: all 6 PASS.

- [ ] **Step 5: Commit**

```bash
git add fitcheck_ml/pairs.py tests/test_pairs.py
git commit -m "pairs: cap positives (seeded subset) + split-aware load_polyvore_splits"
```

---

### Task 2: `hardneg.py` — hard negative mining

**Files:**
- Create: `fitcheck_ml/hardneg.py`
- Test: `tests/test_hardneg.py`

**Interfaces:**
- Consumes: `item_embeddings: dict[str, np.ndarray]` (128-d L2-normalized vectors, the `embedding.embed` contract), `outfits: dict[str, list[str]]`.
- Produces: `mine_hard_negatives(item_embeddings, outfits, k: int = 3, cap: int = 50_000, seed: int = 0) -> list[tuple[str, str]]` — cross-outfit item pairs with the highest cosine similarity. Candidates and anchors come **only** from items that appear in `outfits` AND have an embedding (so passing a restricted outfits view restricts mining to it — that's how held-out eval negatives are mined).

- [ ] **Step 1: Write the failing tests** (create `tests/test_hardneg.py`)

```python
import numpy as np

from fitcheck_ml.hardneg import mine_hard_negatives


def _fixtures():
    """Two orthogonal clusters: t1-t4 near u, p1-p4 near v (jittered).

    o1/o2 hold the t-items, o3/o4 the p-items — so the genuinely hard
    negatives are cross-outfit pairs INSIDE a cluster (t* with t*, p* with p*),
    which is exactly what mining must find and random negatives never do.
    """
    rng = np.random.default_rng(7)
    u = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
    v = np.array([0.0, 1.0, 0.0, 0.0], np.float32)

    def jitter(vec):
        x = vec + 0.05 * rng.normal(size=4).astype(np.float32)
        return (x / np.linalg.norm(x)).astype(np.float32)

    embs = {
        "t1": jitter(u), "t2": jitter(u), "t3": jitter(u), "t4": jitter(u),
        "p1": jitter(v), "p2": jitter(v), "p3": jitter(v), "p4": jitter(v),
    }
    outfits = {"o1": ["t1", "t2"], "o2": ["t3", "t4"],
               "o3": ["p1", "p2"], "o4": ["p3", "p4"]}
    return embs, outfits


def test_hardneg_prefers_similar_cross_outfit():
    embs, outfits = _fixtures()
    owner = {it: o for o, items in outfits.items() for it in items}
    mined = mine_hard_negatives(embs, outfits, k=2, cap=100, seed=0)
    assert mined, "cluster structure must yield hard negatives"
    for a, b in mined:
        assert owner[a] != owner[b]          # never same outfit
        assert a[0] == b[0]                  # stays inside a cluster


def test_hardneg_is_deterministic():
    embs, outfits = _fixtures()
    assert mine_hard_negatives(embs, outfits, k=2, cap=100, seed=0) == \
           mine_hard_negatives(embs, outfits, k=2, cap=100, seed=0)


def test_hardneg_respects_cap():
    embs, outfits = _fixtures()
    assert len(mine_hard_negatives(embs, outfits, k=2, cap=4, seed=0)) <= 4


def test_hardneg_skips_items_missing_embeddings():
    # Review Focus #1: partial cache after an interrupt must not crash mining.
    embs, outfits = _fixtures()
    partial = {k: v for k, v in embs.items() if k != "t4"}
    mined = mine_hard_negatives(partial, outfits, k=2, cap=100, seed=0)
    assert all("t4" not in (a, b) for a, b in mined)


def test_hardneg_restricted_view_stays_inside():
    # Review Focus #4: held-out mining gets a restricted outfits view and must
    # never pull train items in as partners (nondisjoint item reuse).
    embs, outfits = _fixtures()
    held = {"o3": ["p1", "p2"], "o4": ["p3", "p4"]}
    mined = mine_hard_negatives(embs, held, k=2, cap=100, seed=0)
    assert all(a in ("p1", "p2", "p3", "p4") and b in ("p1", "p2", "p3", "p4")
               for a, b in mined)
    owner = {"p1": "o3", "p2": "o3", "p3": "o4", "p4": "o4"}
    assert all(owner[a] != owner[b] for a, b in mined)


def test_hardneg_empty_inputs():
    assert mine_hard_negatives({}, {}, k=3, cap=50, seed=0) == []
    embs, _ = _fixtures()
    assert mine_hard_negatives(embs, {}, k=3, cap=50, seed=0) == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_hardneg.py -q`
Expected: FAIL with `ModuleNotFoundError: No named module 'fitcheck_ml.hardneg'` (or collection error).

- [ ] **Step 3: Implement `fitcheck_ml/hardneg.py`**

Module docstring: what hard negatives are and why (the 50k random negatives are mostly dissimilar items; mining forces the model to learn "similar ≠ compatible"). Signature exactly as in Interfaces. Algorithm (memory-bounded, deterministic):

1. `items` = sorted union of `outfits` values, filtered to keys present in `item_embeddings` (sorted → deterministic candidate order).
2. `E = np.stack([item_embeddings[i] for i in items])` — embeddings are L2-normalized by contract, so dot products are cosines.
3. `owner[item] = set(outfits containing item)` from `outfits`.
4. `rng = np.random.default_rng(seed)`; anchors processed in `rng.permutation(items)` order.
5. Per anchor `a`: `sim = E @ item_embeddings[a]`; mask `c == a` and every `c` with `owner[c] ∩ owner[a] ≠ ∅` (set to `-inf`); take top-`k` via `np.argpartition` (skip masked/-inf picks); append `(a, c)` pairs.
6. Dedupe by `tuple(sorted((a, c)))`, stop at `cap` pairs.

For 261k items, chunk the anchor loop so the `sim` matrix stays bounded (builder's choice of chunk size; determinism is what the tests pin, not the chunking).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_hardneg.py -q`
Expected: all 6 PASS.

- [ ] **Step 5: Commit**

```bash
git add fitcheck_ml/hardneg.py tests/test_hardneg.py
git commit -m "hardneg: mine similar-but-cross-outfit hard negatives (seeded, capped)"
```

---

### Task 3: `eval.py` — the leniency gauge

**Files:**
- Create: `fitcheck_ml/eval.py`
- Test: `tests/test_eval.py`

**Interfaces:**
- Consumes: a Keras model (anything callable as `model([A, B], training=False)` returning `(N, 1)`), `item_embeddings`, pair lists.
- Produces:
  - `pair_scores(model, item_embeddings: dict, pairs: list[tuple[str, str]]) -> np.ndarray` — one score per pair, in order; batches internally (constant `_BATCH = 8192`).
  - `auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float` — Mann-Whitney U with tie-averaged ranks (numpy only, no scipy).
  - `evaluate(model, item_embeddings, pos_pairs, neg_pairs) -> dict` — keys exactly `"auc"` (float), `"mean_pos"`, `"mean_neg"` (floats), `"n_pos"`, `"n_neg"` (ints). Raises `ValueError("pos_pairs and neg_pairs must both be non-empty")` when either list is empty.

- [ ] **Step 1: Write the failing tests** (create `tests/test_eval.py`)

```python
import numpy as np
import pytest

from fitcheck_ml.eval import auc, evaluate, pair_scores


def test_auc_perfect_separation():
    assert auc(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 1.0


def test_auc_inverted():
    assert auc(np.array([0.1, 0.2]), np.array([0.9, 0.8])) == 0.0


def test_auc_ties_are_half():
    # Review Focus #2: identical scores (blank/solid bands embed alike) must
    # report 0.5, not garbage.
    assert auc(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 0.5
    assert auc(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == 0.5


class _StubModel:
    """Stands in for the Keras model: 'score' = mean of the first embedding."""
    def __call__(self, inputs, training=False):
        return np.asarray(inputs[0]).mean(axis=1, keepdims=True)


def test_pair_scores_returns_one_score_per_pair_in_order():
    embs = {"a": np.array([0.5, 0.5], np.float32),
            "b": np.array([0.2, 0.8], np.float32)}
    scores = pair_scores(_StubModel([0.9, 0.1]), embs, [("a", "b"), ("b", "a")])
    assert scores.tolist() == [0.9, 0.1]


def test_evaluate_reports_auc_and_means():
    embs = {
        "x": np.array([0.9, 0.9], np.float32),
        "y": np.array([0.1, 0.1], np.float32),
        "z": np.array([0.8, 0.8], np.float32),
        "w": np.array([0.2, 0.2], np.float32),
    }
    res = evaluate(_StubModel(), embs,
                   [("x", "y"), ("z", "w")],   # scores 0.9, 0.8
                   [("y", "x"), ("w", "z")])   # scores 0.1, 0.2
    assert res["auc"] == 1.0
    assert res["mean_pos"] == pytest.approx(0.85)
    assert res["mean_neg"] == pytest.approx(0.15)
    assert res["n_pos"] == 2 and res["n_neg"] == 2


def test_evaluate_empty_raises():
    embs = {"x": np.array([0.5, 0.5], np.float32)}
    with pytest.raises(ValueError, match="non-empty"):
        evaluate(_StubModel(), embs, [], [("x", "x")])
```

Note on `_StubModel` in `test_pair_scores_...`: it returns a fixed `(1, 2)` array; `pair_scores` ravels and slices to the batch length, so a single small batch works. The builder keeps `pair_scores`' call shape as `model([A, B], training=False)` so stubs like this stay valid.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_eval.py -q`
Expected: FAIL with `ModuleNotFoundError: No named module 'fitcheck_ml.eval'`.

- [ ] **Step 3: Implement `fitcheck_ml/eval.py`**

Module docstring: this is the leniency gauge — AUC + mean scores on held-out positive vs negative pairs; leniency shows up as `mean_neg` sitting high and a narrow `mean_pos − mean_neg` gap.

- `pair_scores`: chunk pairs by `_BATCH = 8192`; per chunk stack `A`/`B` from `item_embeddings`, `s = np.asarray(model([A, B], training=False)).ravel()`, keep `s[:len(chunk)]`; concatenate.
- `auc`: concatenate pos+neg scores; tie-averaged ranks via `np.unique(..., return_inverse=True, return_counts=True)` (average 1-based rank per unique value: `cum_counts - (counts - 1) / 2`); `auc = (ranks_of_pos.sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)`.
- `evaluate`: guard non-empty (exact message above), score both halves via `pair_scores`, return the dict with the five exact keys (floats/ints, not numpy scalars — cast with `float()`/`int()` so JSON saving is clean).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_eval.py -q`
Expected: all 6 PASS.

- [ ] **Step 5: Commit**

```bash
git add fitcheck_ml/eval.py tests/test_eval.py
git commit -m "eval: held-out leniency gauge (AUC + mean pos/neg scores)"
```

---

### Task 4: `train_local.py` — balanced pairs, mining, eval, `--eval-only`

**Files:**
- Modify: `training/train_local.py`
- Modify: `README.md` ("The model" section)
- Test: `tests/test_train_local.py`

**Interfaces:**
- Consumes: Task 1 `generate_pairs(outfits, seed=0, max_positives=...)` + `load_polyvore_splits(...)`; Task 2 `mine_hard_negatives(...)`; Task 3 `evaluate(...)`.
- Produces (the trainer's new surface, all pinned here):
  - Constants: `POS_CAP = 150_000`, `HARD_K = 3`, `HARD_CAP = 50_000`, `EVAL_SEED = 1`.
  - `_held_out(outfits: dict, split_of: dict) -> dict` — outfits whose split is `"valid"` or `"test"`.
  - `_dedupe_pairs(pairs) -> list` — drop repeats by `tuple(sorted(pair))`, keep first occurrence order.
  - `_load_outfits(cache_dir) -> tuple[dict, dict]` — cache file `cache/outfits_splits.json` holding `{"outfits": {...}, "split_of": {...}}`; fetch via `load_polyvore_splits` and save when absent. The old `cache/outfits.json` is ignored (re-fetch is 3 small JSONs; the 4.3 GB image cache is untouched).
  - `main(argv=None)` — argparse with optional `--eval-only MODEL_PATH`.
  - Metrics file: `cache/eval_metrics.json` with the five `evaluate()` keys.

**Flow (full run):** token/login/GPU check unchanged → `_load_outfits` → `train_outfits = {sid: items for sid where split_of[sid] == "train"}`; `held = _held_out(...)`; **fail fast before training** if `held` is empty: `sys.exit("no valid/test outfits in the outfit metadata — nothing to evaluate")` (Review Focus #3) → `pos, neg = generate_pairs(train_outfits, seed=0, max_positives=POS_CAP)` → embedding loop **unchanged** (same cache path, same resume) → `hard = mine_hard_negatives(pending, train_outfits, k=HARD_K, cap=HARD_CAP, seed=0)`; `neg = _dedupe_pairs(neg + hard)` → `train_and_export` **unchanged** (resume semantics intact) → reload final model → held-out pairs: `e_pos, e_rand = generate_pairs(held, seed=EVAL_SEED)`, `e_hard = mine_hard_negatives(pending, held, k=HARD_K, cap=HARD_CAP, seed=EVAL_SEED)`, `e_neg = _dedupe_pairs(e_rand + e_hard)` → `metrics = evaluate(reloaded, pending, e_pos, e_neg)` → print one summary line + save `cache/eval_metrics.json` → existing final sample-score validation unchanged.

**Flow (`--eval-only`):** check order pinned: (1) cached `item_embeddings.npz` exists (else `sys.exit` mentioning "embeddings"), (2) held-out outfits exist (else the Review-Focus-#3 exit), (3) load the model at the given path. Then build held-out pairs exactly as above, `evaluate`, print, save metrics. No token, no login, no download, no training when the caches are warm.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_train_local.py`; add `import json`, `import pytest`, `from pathlib import Path` is already there)

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_train_local.py -q`
Expected: the 5 new tests FAIL (`AttributeError` on `_held_out`/`_dedupe_pairs`, `TypeError` on `main([])`/argv, metrics file missing); the 11 existing tests still PASS.

- [ ] **Step 3: Implement constants, helpers, and `_load_outfits` in `training/train_local.py`**

Add `POS_CAP = 150_000`, `HARD_K = 3`, `HARD_CAP = 50_000`, `EVAL_SEED = 1` next to the existing constants; import `mine_hard_negatives`, `evaluate`, `load_polyvore_splits`; implement `_held_out`, `_dedupe_pairs`, `_load_outfits` exactly per the Interfaces block (cache schema pinned: `{"outfits": {...}, "split_of": {...}}` at `CACHE / "outfits_splits.json"`).

- [ ] **Step 4: Implement `main(argv=None)` with both flows**

Convert `main()` to take `argv=None` + argparse `--eval-only MODEL_PATH`; restructure per the Flow block above (fail-fast held-out check **before** training in full mode; check order embeddings → held-out → model in eval-only mode). Keep: embedding loop, `train_and_export`, resume prints, final sample-score validation. Keep `if __name__ == "__main__": main()` working (argparse with `argv=None` reads `sys.argv`).

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_train_local.py -q`
Expected: all 16 PASS.

- [ ] **Step 6: Run the full suite**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: all PASS (this is Review Focus #5's resume-regression guard: `test_train_and_export_synthetic`'s second-call resume branch must stay green).

- [ ] **Step 7: README paragraph** (folded in — the docs belong to this deliverable)

In README.md "The model" section, after the Option C paragraph, add ~4 lines: the local trainer now caps positives (`POS_CAP`), joins mined hard negatives (`fitcheck_ml/hardneg.py`), and evaluates on held-out valid/test outfits — metrics land in `cache/eval_metrics.json` (AUC + mean positive/negative scores; that's the leniency gauge). Baseline any existing model without retraining with `python training/train_local.py --eval-only models/compat.keras`.

- [ ] **Step 8: Commit**

```bash
git add training/train_local.py tests/test_train_local.py README.md
git commit -m "trainer: balanced pairs + hard negatives + held-out eval; --eval-only baselining"
```

---

## After the last task (not a code task)

Hand the runbook to the user for the Linux box (from the design doc §6): sync the changes, `--eval-only` for baseline numbers, full retrain, compare `cache/eval_metrics.json`, copy the new `models/compat.keras` back to the Mac. Success = held-out AUC up and `mean_neg` meaningfully down vs baseline.
