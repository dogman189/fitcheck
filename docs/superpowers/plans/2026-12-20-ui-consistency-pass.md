# Fitcheck UI Consistency Pass Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Rate photo, Wardrobe, and Combine share one consistent native UI without changing app behavior.

**Architecture:** Keep the existing Electron renderer and layout. Add shared design tokens and grouped CSS rules in `styles.css`, then pin the resulting computed styles with a focused Electron smoke harness. No markup or renderer-logic changes are needed.

**Tech Stack:** Vanilla HTML/CSS/JS in Electron; existing `theme.js`; Electron smoke harnesses; pytest for backend regression coverage.

**Spec:** `docs/superpowers/specs/2026-12-20-ui-consistency-pass-design.md`

## File map

- Modify `electron/renderer/styles.css`: design tokens, shared control geometry, shared surfaces, and view spacing.
- Create `electron/smoke_consistency.js`: computed-style regression coverage for controls, surfaces, spacing, and both themes.
- Leave `electron/renderer/index.html` and `electron/renderer/renderer.js` unchanged for this pass; their existing working-tree edits must be preserved.
- Reuse the existing smoke harnesses for fluid layout, themes, contrast, motion, wardrobe, combine, drag/drop, readiness, and flow.

## Global Constraints

- No backend, rating, API, upload, selection, theme-behavior, dependency, or CSP changes.
- Preserve the fluid contract: `main` uses `max-width: min(1148px, 640px + max(0px, 100vw - 760px))`; rings use `clamp(96px, 12vw, 176px)`; previews use `clamp(120px, 25vh, 240px)`; `h1` remains `26px`; the window floor remains `560×440`.
- Keep both themes on the existing CSS custom properties and preserve their contrast guarantees.
- Preserve the existing uncommitted Combine-card and theme-swap edits. Never stage or commit those pre-existing edits accidentally; stage only task-owned hunks, or leave product changes uncommitted for review.
- Keep every existing DOM ID, interaction, status update, and privacy-footer behavior.

## Review Focus

1. A narrow or resized window must not overflow or lose the fluid layout. (Task 2; `smoke_fluid.js`.)
2. Light/dark switching must not drift colors or contrast. (Task 1; `smoke_consistency.js` and `smoke_contrast.js`.)
3. Combine selection and checked-state behavior must remain intact. (Task 2; `smoke_combine.js` and the consistency harness.)
4. Empty, loading, and error states must remain visible and update the status line. (Task 2; `smoke_wardrobe.js` and `smoke_flow.js`.)
5. Shared CSS must not regress the existing Combine cards, thumbnails, or theme-swap behavior. (Task 2; `smoke_combine.js`, `smoke_wardrobe.js`, and `smoke_theme.js`.)

---

### Task 1: Shared tokens and control geometry

**Files:**
- Modify: `electron/renderer/styles.css`
- Create: `electron/smoke_consistency.js`

**Interfaces:**
- Consumes: the existing renderer DOM and CSS color tokens.
- Produces for Task 2: `--space-1: 4px`, `--space-2: 8px`, `--space-3: 12px`, `--space-4: 16px`, `--space-5: 24px`, `--radius-control: 8px`, `--radius-panel: 12px`, `--radius-thumb: 8px`, `--font-title: 26px`, `--font-body: 13px`, `--font-small: 12px`, and `--font-micro: 11px`.

- [ ] **Step 1: Write the failing consistency test** in `electron/smoke_consistency.js`, using the real page and preload in a hidden `BrowserWindow`. Assert that `#pick`, `#add-garment`, `#combine-rate`, `.view-nav button`, `#garment-label`, and a `.garment-remove` fixture all have `borderRadius === "8px"`, vertical padding `6px`, horizontal padding `14px`, and `fontSize === "13px"`; also check the same geometry after applying both `dark` and `light` themes.

```js
const selectors = ["#pick", "#add-garment", "#combine-rate", ".view-nav button", "#garment-label"];
for (const selector of selectors) {
  const cs = getComputedStyle(document.querySelector(selector));
  push(`${selector} shares control geometry`,
    cs.borderRadius === "8px" &&
    cs.paddingTop === "6px" && cs.paddingRight === "14px" &&
    cs.fontSize === "13px");
}
```

- [ ] **Step 2: Run the test to verify it fails** — `cd electron && ./node_modules/.bin/electron smoke_consistency.js`. Expected: FAIL on the current `6px` control radii and the remove/input geometry differences.

- [ ] **Step 3: Implement the tokens and shared control rule** in `electron/renderer/styles.css`. Add the tokens to `:root`; use `--font-title` for the existing `h1` size and the body/small/micro tokens for their existing text rules without changing computed sizes. Replace the repeated base button declarations with one grouped rule for `#pick`, `#add-garment`, `#combine-rate`, `.garment-remove`, and `.view-nav button`. Give `#garment-label` the same geometry but `cursor: text`. Keep active-navigation, disabled, hover, focus, and pressed rules after the shared rule so their semantics win. Do not change markup or JavaScript.

- [ ] **Step 4: Run the test to verify it passes** — `cd electron && ./node_modules/.bin/electron smoke_consistency.js`. Expected: PASS for control geometry in both themes.

- [ ] **Step 5: Commit only task-owned changes** — review `git diff`, stage only the new smoke harness and the CSS hunks introduced by this task, and commit with `git commit -m "style: share control tokens and geometry"`. Leave the pre-existing Combine/theme edits unstaged; if selective staging is not possible, leave the product change uncommitted and report that rather than committing user work.

---

### Task 2: Shared surfaces and view spacing

**Files:**
- Modify: `electron/renderer/styles.css`
- Modify: `electron/smoke_consistency.js`

**Interfaces:**
- Consumes: the tokens produced by Task 1.
- Produces: shared surface and spacing rules used by all three views; no new JavaScript API.

- [ ] **Step 1: Add the failing surface and spacing assertions** to `electron/smoke_consistency.js`. For `.status`, `.result`, a `.garment-card` fixture, and `#garment-empty`, assert `borderRadius === "12px"`, a `1px` solid border, and equal computed background colors in both themes. Assert `.panel`, `.wardrobe-view`, and `.combine-view` have `marginBottom === "16px"`, and assert `#dropzone` retains `borderTopStyle === "dashed"` with a `12px` radius. Add a Combine-tile fixture and assert that checking its checkbox changes the tile border from the unchecked color.

```js
const fixture = document.createElement("div");
fixture.className = "garment-card";
document.body.appendChild(fixture);
const surfaces = [".status", ".result", fixture, "#garment-empty"].map((target) =>
  typeof target === "string" ? document.querySelector(target) : target);
const backgrounds = surfaces.map((el) => {
  const cs = getComputedStyle(el);
  return { bg: cs.backgroundColor, radius: cs.borderRadius, border: cs.borderTopWidth + " " + cs.borderTopStyle };
});
push("shared surface geometry", backgrounds.every((s) =>
  s.radius === "12px" && s.border === "1px solid" && s.bg === backgrounds[0].bg));
push("shared view spacing", [".panel", ".wardrobe-view", ".combine-view"].every((selector) =>
  getComputedStyle(document.querySelector(selector)).marginBottom === "16px"));
fixture.remove();

const tile = document.createElement("label");
tile.className = "garment-card combine-item";
const box = document.createElement("input");
box.type = "checkbox";
tile.appendChild(box);
document.body.appendChild(tile);
const uncheckedBorder = getComputedStyle(tile).borderTopColor;
box.checked = true;
push("checked Combine tile changes border",
  getComputedStyle(tile).borderTopColor !== uncheckedBorder);
tile.remove();
```

- [ ] **Step 2: Run the test to verify it fails** — `cd electron && ./node_modules/.bin/electron smoke_consistency.js`. Expected: FAIL on the current status/empty-state surface differences and the Wardrobe view's missing bottom margin.

- [ ] **Step 3: Implement shared surfaces and spacing** in `electron/renderer/styles.css`. Group the surface background, border, and radius declarations for `.status`, `.result`, `.garment-card`, and `.garment-empty`; give the empty state `16px` padding. Set the three view sections' bottom margin to `var(--space-4)`, the garment grid gap to `var(--space-3)`, card padding/gap to `var(--space-3)`/`var(--space-2)`, and thumbnail radius to `var(--radius-thumb)`. Keep the dropzone's dashed border and all existing Combine-card/theme-swap edits intact.

- [ ] **Step 4: Run the focused test to verify it passes** — `cd electron && ./node_modules/.bin/electron smoke_consistency.js`. Expected: PASS for surfaces, spacing, and both themes.

- [ ] **Step 5: Run the existing renderer regression suite** — from `electron/`, run `smoke_theme.js`, `smoke_fluid.js`, `smoke_wardrobe.js`, `smoke_combine.js`, `smoke_motion.js`, `smoke_drop.js`, `smoke_ready.js`, and `smoke_flow.js` with `./node_modules/.bin/electron`, then run `node smoke_contrast.js`. Expected: every harness reports `ok` and exits `0`.

- [ ] **Step 6: Run backend regression tests** — `.venv/bin/python -m pytest tests/ -v`. Expected: PASS.

- [ ] **Step 7: Review and commit only task-owned changes** — inspect `git diff` and stage only this task's CSS/harness hunks. Do not include the pre-existing renderer edits; if they cannot be excluded cleanly, leave the product changes uncommitted and report that instead.

---

### Task 3: Final consistency review

**Files:** No product files; review only.

- [ ] **Step 1: Review the final diff against the spec** — confirm shared controls, surfaces, spacing, both themes, and unchanged behavior; confirm the fluid-layout values and existing uncommitted edits were not overwritten.
- [ ] **Step 2: Run the focused consistency harness once more** — `cd electron && ./node_modules/.bin/electron smoke_consistency.js`. Expected: PASS.
- [ ] **Step 3: Report verification and any uncommitted pre-existing changes** — provide the changed-file list and test results; do not claim a clean commit if pre-existing edits remain in the working tree.
