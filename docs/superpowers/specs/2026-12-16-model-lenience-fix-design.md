# Design: fix the too-lenient compatibility model

Date: 2026-12-16
Status: approved (2026-12-16, "do it")

## Intent and why

The app rates outfits too leniently: the pair model scores most pairs high, so
clashing outfits still get 6–8/10. Root cause found in code:

- `fitcheck_ml/pairs.py` makes every within-outfit item combination a positive
  (uncapped — roughly half a million on the full dataset) while negatives are
  capped at 50,000 random cross-outfit pairs (`_MAX_NEGATIVES`). The ~10:1
  positive skew biases the sigmoid model toward high scores for everything.
- The 50k negatives are random pairs — mostly visually dissimilar items — so
  the model never learned to separate pieces that look similar but clash.
- Nothing measures quality: no held-out split, no metric. `train_local.py`
  only asserts scores land in [0, 1]. "Better" is currently unverifiable.

## Goals

1. Balanced training data (positives capped; hard negatives added).
2. A held-out evaluation that quantifies leniency (AUC + mean scores on
   positive vs negative pairs), so improvement is measured, not guessed.
3. Baseline numbers for the current model, then new-model numbers, on the same
   held-out pairs.
4. Everything stays offline/local; the exported model contract is unchanged
   (`[emb_a, emb_b]` → score in [0, 1], `models/compat.keras`).

## Non-goals

- No perception/segmentation changes (symptom is model leniency, not band
  detection).
- No aggregation or rating-formula changes (design doc pins the mean and the
  round-half-up map; both are fine once the model separates classes).
- No backbone or projection changes — `embedding.py` is untouched, so existing
  `cache/item_embeddings.npz` on the training machine stays valid.
- No model architecture change (one variable at a time; capacity can be a
  follow-up once eval numbers exist).
- No Colab notebook update — `fitcheck_ml.train.train()` keeps its exact
  signature so the notebook path keeps working. Known divergence, accepted.
- No switch to the `disjoint` config (would invalidate the 4.3 GB image cache
  on the training box).

## Constraints

- Retrain runs on the user's Linux box (has the dataset cache + HF token);
  this Mac has no `cache/`. Code changes land here; the runbook is below.
- Public API compatibility: `generate_pairs(outfits, seed=0)` and
  `load_polyvore(cache_dir, config)` signatures and semantics stay (tests
  pin them). New behavior arrives via new optional parameters / new functions.
- No new dependencies (numpy only; AUC is rank-based via argsort — no scipy).
- Deterministic: seeded sampling everywhere; mining is reproducible from
  (embeddings, outfits, seed).

## Approaches considered

- **A. Retrain with balanced pairs + hard negatives + eval harness (chosen).**
  Attacks the cause (class skew + easy negatives) and adds the measurement the
  project lacks. Costs a re-embed/retrain run on the Linux box (metadata
  re-fetch is 3 small JSONs; images/embeddings resume from cache).
- **B. Inference calibration patch.** Rescale scores before aggregation.
  Fast but masks a biased model — ordering between outfits stays wrong and the
  constants are guesses. Rejected as the fix; not worth doing even as a
  stopgap since A's first step produces the numbers to calibrate with.
- **C. Sharpen aggregation (mean → min).** Only helps when the model
  discriminates but averaging washes it out; a uniformly lenient model stays
  high under min. Rejected — doesn't attack the cause.

## The design

### 1. `fitcheck_ml/pairs.py` — balanced positives, split-aware loading

- `generate_pairs(outfits, seed=0, max_positives=None)`: when `max_positives`
  is set and positives exceed it, keep a seeded random subset (deterministic,
  same seed → same subset). Default `None` = today's behavior.
- New `load_polyvore_splits(cache_dir, config=DEFAULT_CONFIG)` →
  `(outfits, split_of)` where `split_of[set_id]` is the first split in order
  (train, valid, test) the set_id appears in (nondisjoint splits may repeat
  outfits; first occurrence wins — same rule the current dedupe uses).
  `load_polyvore` becomes a thin wrapper returning `outfits` only, so its
  tests and callers are unaffected.

### 2. `fitcheck_ml/hardneg.py` (new) — hard negative mining

- `mine_hard_negatives(item_embeddings, outfits, k=3, cap=50_000, seed=0)`
  → list of (item_a, item_b) pairs with high cosine similarity that come from
  different outfits.
- Build item → set-of-outfits map; for each anchor item, candidates sharing
  any outfit with it are masked out; keep the top-k most similar remaining
  items. Anchor subsample is seeded; similarity is a chunked numpy matmul
  (bounded memory, deterministic). Output capped at `cap` pairs.
- Also usable for held-out eval negatives: pass a restricted outfits view and
  only pairs whose items are all in that view are kept.

### 3. `fitcheck_ml/eval.py` (new) — the leniency gauge

- `evaluate(model, item_embeddings, pos_pairs, neg_pairs)` → dict:
  `{"auc": float, "mean_pos": float, "mean_neg": float, "n_pos": int,
  "n_neg": int}`.
- AUC is Mann-Whitney U via numpy argsort with tie handling (no scipy).
- Held-out pairs (built by the trainer, not by eval.py): positives = all
  within-outfit combinations of outfits whose split is valid or test;
  negatives = random cross-outfit pairs among those outfits + hard negatives
  mined restricted to those outfits' items. Train pairs never touch valid/test
  outfits (nondisjoint caveat: an item can appear in outfits across splits —
  mining masks by outfit membership, which is the honest granularity
  available; noted as a known limitation).

### 4. `training/train_local.py` — wire it together

- Constants: `POS_CAP = 150_000` (≈1.5:1 vs 50k random + ≤50k hard
  negatives), hard-negative `k=3`, `cap=50_000`. Tunable, seeded.
- Outfit metadata: new cache file `cache/outfits_splits.json` (old
  `outfits.json` ignored; re-fetch is cheap). Embedding step, resume logic,
  and per-epoch checkpoints unchanged.
- Flow: load outfits+splits → build train pairs (capped) → embed (unchanged,
  cache-compatible) → mine hard negatives → `train()` (API unchanged) →
  evaluate on held-out pairs → export `models/compat.keras` → print metrics
  and save `cache/eval_metrics.json` (before/after comparison across runs).
- New flag `--eval-only <model.keras>`: loads cached embeddings + held-out
  pairs, evaluates the given model, skips download/embed/training. Used to
  get baseline numbers for the current `models/compat.keras` on the Linux box.

### 5. Tests (all existing must stay green)

- `test_pairs.py`: positive cap (size, determinism, subset-of-all),
  `load_polyvore_splits` first-split-wins mapping, `load_polyvore` wrapper
  unchanged.
- `test_hardneg.py` (new): mined pairs are cross-outfit, similar (higher
  cosine than random negatives), deterministic for a seed, respect `cap`,
  respect a restricted outfits view.
- `test_eval.py` (new): AUC = 1.0 on perfectly separated scores, 0.0 on
  inverted, ≈0.5 on random; mean_pos/mean_neg/n_* reported correctly.
- `test_train_local.py`: extended (monkeypatched, mirroring its existing
  style) for the new flow: capped positives, hard negatives joined, metrics
  saved, `--eval-only` path.

### 6. Runbook (the Linux box)

1. Sync the repo changes (git pull, or copy `fitcheck_ml/`, `training/`,
   `tests/`, `docs/`).
2. Baseline: `python training/train_local.py --eval-only models/compat.keras`
   → current AUC / mean_pos / mean_neg land in `cache/eval_metrics.json`.
   (If `cache/outfits_splits.json` doesn't exist yet, this run fetches the
   3 small outfit JSONs with the stored HF token — no prompt, no retraining.)
   Set it aside: `cp cache/eval_metrics.json cache/eval_metrics_baseline.json`.
3. Clean-slate retrain: if a pre-fix `models/compat_train.keras` epoch
   checkpoint exists, remove or rename it first — otherwise the new run
   resumes from old weights (by design) and muddies the comparison. Then
   `python training/train_local.py` → new model + new metrics in
   `cache/eval_metrics.json`. `cache/item_embeddings.npz` is reused as-is
   (the backbone didn't change).
4. Success = held-out AUC up and mean_neg meaningfully down vs baseline;
   copy the new `models/compat.keras` back to the Mac.
5. README "The model" section gets a short paragraph: balanced pairs, hard
   negatives, eval numbers, the `--eval-only` flag. (Done in this branch.)

## Left to the builder

- Exact chunk sizes / anchor subsample rate for mining (memory-bounded,
  deterministic); exact tie-handling detail in the AUC.
- Keeping `train_and_export`'s resume semantics intact while inserting the
  mining + eval steps around it.
- Test fixtures mirroring the existing monkeypatch style in
  `test_train_local.py`.
