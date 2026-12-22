# Fitcheck Feature Additions — Design

**Date:** 2026-12-22
**Status:** proposed (awaiting approval)
**Size:** Small project — three contained additions to one app

## Intent and why

Fitcheck is mature (worn-photo rating, Wardrobe + Combine, theming, packaging).
The ask is open-ended — "just wanna add some stuff" — and three concrete
additions were sketched in conversation and approved with "do it all":

1. **Outfit journal (History)** — every rated photo currently vanishes after
   you look at it. Persist it and browse it in a new History view.
2. **More tip types** — the tip bank has only three issues
   (`color_clash`, `low_contrast`, `too_many_colors`). Add two more useful,
   deterministic ones detectable from the existing color features.
3. **Wardrobe outfit builder** — let garments carry a category, then assemble
   a full outfit from categories and rate it (not just free 2-item pairs).

All three stay local/offline and fit the app's coordination-rating purpose.
No ML retraining, no runtime network, no score recalibration.

## Goals

- **History:** each rated photo (photo bytes, score, tips, date) persists in
  the local store and is browsable and deletable in a new History view.
- **Tips:** two new issue types, each with a concrete tip, computed from the
  palette/features that already exist. The rating score is unchanged.
- **Outfit builder:** garments carry an optional category; a new view groups
  garments by category, lets you pick pieces, and rates the selection.
- Full pytest suite and the Electron smoke harnesses stay green; existing
  element IDs, view contracts, and the privacy promise are preserved.

## Non-goals / anti-goals

- **No change to the cohesion score formula or the 0–10 map.** New issues only
  enrich the tips; they never move a rating. (The score is pinned and
  calibrated; the user deprioritized rating-accuracy work.)
- No pair-model retrain; `models/compat.keras` stays out of the runtime path.
- No runtime network of any kind (the offline/privacy promise is intact).
- No full UI redesign; new views follow the existing token system and the
  current nav/view-switch contract.
- History journals **worn-photo ratings only**; Combine selections are not
  journaled in this pass (easy follow-on, out of scope here).
- Do not reset or overwrite the existing uncommitted Electron backend-relay
  work in the working tree (`backend_lifecycle.js`, `backend_relay.js`,
  `backend_stream.js`, modified smoke files).

## Constraints

- Backend storage reuses the wardrobe's SQLite pattern: `~/Library/Application
  Support/fitcheck` (override `FITCHECK_WARDROBE_DIR`), lazy `init_db()`,
  idempotent `CREATE TABLE IF NOT EXISTS`, fresh connection per call.
- The category column must **migrate existing databases** without data loss
  (idempotent `ALTER TABLE` when the column is absent) — real installs already
  have a garments table.
- New views hook the existing nav contract (`viewSections`, `viewButtons`,
  `viewLoaders`, `switchView`) and expose the same smoke-testable globals
  (`window.switchView`, selection sets) the harnesses pin.
- CSP unchanged (`connect-src http://127.0.0.1:*`); images load via
  fetch→blob→object-URL exactly like wardrobe thumbnails.
- Every new failure path degrades softly with a visible note, never a 500 and
  never a silent state change.

## Approaches considered

- **History storage:** new `ratings` table + `history/` image dir in the same
  SQLite DB — **chosen** over a JSON sidecar file (consistent with the
  wardrobe, queryable, delete-safe, one `_connect` seam).
- **New tips:** extend `ISSUES` / `_TEMPLATES` / `detect_issues` in
  `backend/suggestions.py` — **chosen** over a learned scorer (deterministic,
  offline, and there are no worn-photo labels to train on anyway).
- **Outfit builder:** a **new** category-grouped view that reuses `/combine`
  for rating — **chosen** over (a) modifying Combine, which the smoke harnesses
  pin and a new view avoids touching, and (b) a strict one-slot-per-category
  builder, which is more rigid than "pick your pieces" warrants.

## Design

### 1. Outfit journal (History)

**Backend** — new `backend/history.py` with its own `APIRouter` (included by
`backend.main`, mirroring how the wardrobe router is wired):

- `ratings` table: `id`, `photo_path`, `score REAL`, `rating INTEGER`,
  `suggestions TEXT` (JSON list), `created_at TEXT`. Photos saved as
  `{id}_original.{ext}` under `<data dir>/history/`.
- `POST /rate` persists the photo bytes + result **after a successful rating**.
  Saving is best-effort: a disk failure still returns the rating (soft
  degrade), it never fails the request.
- `GET /history` → `{"items": [...]}` with `id`, `rating`, `suggestions`,
  `created_at`, `has_photo` (newest first).
- `GET /history/{id}/image?kind=original` → stored photo bytes (thumbnail
  source; unknown id → 404, missing file → 404, mirroring the wardrobe image
  route).
- `DELETE /history/{id}` → removes the row + photo file; unknown id → 404.

**Frontend:**

- Nav button `nav-history` ("History") + section `view-history`;
  `viewLoaders.history = loadHistory` so the view never shows stale data.
- Card grid reusing the garment-card surface: thumbnail (blob via the image
  endpoint), the rating as a number, the date, and the tips. A "Remove" button
  per card with a confirm, same as wardrobe.
- Empty state: "No rated outfits yet — rate a photo to start your journal."

### 2. More tip types

In `backend/suggestions.py`, computed from the palette with the existing
`_is_vivid` helper (saturation ≥ 0.35 and brightness ≥ 0.40):

- **`no_neutral`** — two or more vivid palette colors and **no** non-vivid
  color in the palette. Tip: *"Bold colors with no neutral to anchor them —
  add white, black, or denim somewhere."*
- **`vivid_clutter`** — three or more vivid palette colors. Tip: *"Three or
  more bold colors are competing — pick one hero color and let the rest
  support it."*

Both are distinct from the existing three (hue-distance clash, total color
count, brightness contrast). Canonical `ISSUES` order and the ≤3 tip budget are
preserved; the score formula is untouched.

**Known limitation (stated, accepted):** detection is palette-based, so a very
small neutral anchor (e.g. white shoes below the top-5 mass cut) can be missed.
That is the honest signal the available features give.

### 3. Wardrobe outfit builder

**Schema:** add `category TEXT` (nullable) to `garments`, migrated idempotently
(`ALTER TABLE ... ADD COLUMN` guarded by a `table_info` check). Existing rows
get `NULL` and keep working.

**Categories:** `top`, `bottom`, `shoes`, `outerwear`, `accessory`; anything
empty/unknown is stored as `NULL` and shown as "Other".

**Backend:** `POST /garments` accepts an optional `category` form field
(validated against the set; unknown/empty → NULL). `GET /garments` returns
`category` per item. **No rating endpoint changes** — the builder rates through
the existing `/combine`.

**Frontend:**

- Wardrobe toolbar gains a category `<select>`; garment cards show a category
  badge when set.
- New Outfit view (`nav-outfit` "Outfit" + `view-outfit`): garments rendered as
  rows grouped by category; each piece is a selectable tile (multiple allowed
  per row, like Combine's checkboxes but organized by category). "Rate outfit"
  POSTs `/combine` with the selection (same ≥2 gate) and renders rating + tips
  through the existing combine-result path.
- Per-category empty states; the whole view degrades softly if the engine is
  not ready.

## Build order

Three independent commits, one per feature: **History → Tips → Outfit
builder.** (History first because it's the most visible win; the order is a
call and can be flipped.)

## Left to the builder

- Exact migration mechanics for the `category` column and history table.
- History/outfit card markup within the existing token system.
- The minimal smoke-test additions per feature and the commit split.

## Verification

- `pytest` green, including new tests: history store + endpoints (save on
  /rate, list, image, delete), and `no_neutral` / `vivid_clutter` detection +
  tip output on synthetic features.
- Electron smoke harnesses green: new view contracts added, existing fluid /
  contrast / theme / wardrobe / combine checks preserved.
- **Six-photo gate:** ratings unchanged by the new tips; images(3) still
  returns "Looks cohesive!" (mono palette ⇒ no new flags); no new false flags
  on the gate photos.
- **Migration:** a pre-existing wardrobe DB gains the `category` column with no
  data loss and no crash on next launch.