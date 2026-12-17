# Fitcheck UI Theme Toggle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restyle Fitcheck's rating screen (photo beside a score-colored rating ring, verdict, tip pills) with light and dark themes switched by an in-window toggle that follows macOS appearance and remembers manual overrides.

**Architecture:** Renderer-only. All colors live as CSS custom properties on `:root[data-theme]`; a small `theme.js` resolves/applies/persists the theme, and `renderer.js` renders the rating ring. One stylesheet and one layout serve both themes, so they cannot drift apart.

**Tech Stack:** Electron 45 renderer (plain HTML/CSS/JS — no framework, no new deps), Node smoke harness following the established `electron/smoke_*.js` pattern, pytest for backend sanity.

**Spec:** `docs/superpowers/specs/2026-12-17-ui-theme-toggle-design.md`

## Global Constraints

- CSP unchanged: `default-src 'self'; img-src 'self' data: blob:; connect-src http://127.0.0.1:*` — no web fonts, no remote assets.
- No new dependencies (`electron` is the only devDependency).
- Renderer-only: `electron/renderer/*` and smoke scripts; `electron/main.js` untouched (760×600 window fits the layout).
- DOM ids must survive (renderer.js and smoke_drop.js depend on them): `status`, `dropzone`, `pick`, `file-input`, `preview`, `result`, `rating-value`, `rating-label`, `suggestions`, and an `h1`.
- Behavior must survive: document-level drag-and-drop claim, busy guard, backend-ready/error states, JPEG/PNG-only validation.
- Both themes: identical layout; ring coding green → amber → red in both (rating ≤2 red, 3–5 amber, ≥6 green).
- Persistence: localStorage key `fitcheck-theme`, values `light` or `dark`.

## Review Focus

1. **Theme flash on launch** — the wrong theme paints before JS resolves. `theme.js` must apply synchronously in `<head>` before body renders. (Task 1: apply-on-load check; manual launch check in Task 3.)
2. **Override lost across relaunches** — a manual choice must persist. (Task 1: set/flip/remove checks pin this.)
3. **Drag-and-drop regression from the restructure** — a photo dropped anywhere in the window must still be claimed; all ids survive. (Task 2: `smoke_drop.js` re-run.)
4. **Ring color wrong at score boundaries 2/3 and 5/6** — off-by-one flips amber/red/green. (Task 3: boundary checks pin every edge.)
5. **System appearance not followed while no override is stored** — the app must track macOS Light/Dark changes until the user flips the switch. matchMedia change events cannot be fired from the smoke harness, so this is pinned by a manual relaunch check in Task 3.

---

### Task 1: Theme module (resolve / apply / toggle / persist)

**Files:**
- Create: `electron/renderer/theme.js`
- Modify: `electron/renderer/index.html` — add `<script src="theme.js"></script>` inside `<head>` after the stylesheet link; nothing else changes
- Create: `electron/smoke_theme.js`

**Interfaces:**
- Produces: `window.fitcheckTheme = { resolveTheme(), applyTheme(theme), toggleTheme(), initTheme() }` — `resolveTheme(): "light" | "dark"`, others return nothing. localStorage key `fitcheck-theme`.
- `applyTheme(theme)` sets `document.documentElement.dataset.theme` and, **only if `#theme-toggle` exists**, sets its `aria-checked` (`"true"` when dark). The guard matters: this task runs before the button exists.
- `initTheme()` is called by the script itself at load time (script sits in `<head>`, so the theme is applied before the body paints — no flash).

- [ ] **Step 1: Write the failing test** — create `electron/smoke_theme.js` copying the harness from `smoke_drop.js` (hidden `BrowserWindow`, `loadFile` the renderer page with `preload.js`, run checks via `executeJavaScript`, print `ok`/`FAIL` per check, exit 0/1, timeout). Page-script checks, in order:
  1. The page script first removes any stored `fitcheck-theme` entry (Electron's localStorage persists between runs), then: with no override stored, `document.documentElement.dataset.theme` is `"light"` or `"dark"` and equals `window.fitcheckTheme.resolveTheme()`.
  2. `localStorage.setItem("fitcheck-theme", "light")` then `fitcheckTheme.applyTheme(fitcheckTheme.resolveTheme())` → `dataset.theme === "light"`.
  3. `fitcheckTheme.toggleTheme()` → `dataset.theme === "dark"` and `localStorage.getItem("fitcheck-theme") === "dark"`.
  4. `localStorage.removeItem("fitcheck-theme")` → `resolveTheme()` equals `(matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")`.

- [ ] **Step 2: Run test to verify it fails**

Run: `cd electron && ./node_modules/.bin/electron smoke_theme.js`
Expected: FAIL — `window.fitcheckTheme` is undefined.

- [ ] **Step 3: Implement `electron/renderer/theme.js`**

One file, one IIFE assigning `window.fitcheckTheme`. `resolveTheme()`: return the localStorage value if it is exactly `"light"` or `"dark"`, else derive from `matchMedia("(prefers-color-scheme: dark)")`. `applyTheme(theme)`: set `dataset.theme`; update `#theme-toggle` `aria-checked` only when the element exists. `toggleTheme()`: resolve current → flip → store → apply. `initTheme()`: `applyTheme(resolveTheme())`, then register a `matchMedia` change listener that re-applies `resolveTheme()` **only while no override is stored** (so a manual choice wins over later system changes). Call `initTheme()` at the end of the script.

- [ ] **Step 4: Add the script tag and run test to verify it passes**

Add `<script src="theme.js"></script>` to `<head>` in `index.html`.
Run: `cd electron && ./node_modules/.bin/electron smoke_theme.js`
Expected: PASS (all 4 checks).
Also run `cd electron && ./node_modules/.bin/electron smoke_drop.js` → still PASS (DOM untouched).

- [ ] **Step 5: Commit**

```bash
git add electron/renderer/theme.js electron/renderer/index.html electron/smoke_theme.js
git commit -m "feat(ui): theme module — resolve/apply/toggle with localStorage override"
```

---

### Task 2: Visual redesign — layout + both palettes

**Files:**
- Modify: `electron/renderer/index.html` — restructure (keep every id; `theme.js` script stays in `<head>`)
- Modify: `electron/renderer/styles.css` — full rewrite around custom properties

**Interfaces:**
- Consumes: Task 1's `window.fitcheckTheme` (auto-initializes on load).
- Produces: the DOM contract Task 3 codes against —
  - `button#theme-toggle` with `role="switch"`, `aria-checked`, and `aria-label="Dark mode"`; inside it: ☀ icon span, `.toggle-track` span containing `.toggle-knob` span, ☾ icon span.
  - Ring SVG: `svg#ring` with `viewBox="0 0 96 96"`, a `circle.ring-track` and a `circle#ring-fill` (both `cx="48" cy="48" r="38"`, `stroke-width="8"`, `fill="none"`), `#ring-fill` carrying `transform="rotate(-90 48 48)"`; `text#rating-value` inside the SVG plus a static `/10` text.
  - Layout: `.panel` row — left column `#dropzone` (empty: dashed border + label + `#pick` + hidden `#file-input`; photo state: `#preview` shown framed), right column `#result[hidden]` (ring + `#rating-label` verdict + `ul#suggestions` pills); `footer.privacy` reading "Your photo stays on this machine."; `p#status.status[role=status]` above the panel; short subtitle under the `h1`.

- [ ] **Step 1: Restructure `index.html`**

Build the layout exactly as the Interfaces block describes. Keep all existing ids and the existing hidden `#file-input` (`accept="image/jpeg,image/png"`). The ring SVG ships empty of rating (Task 3 fills it). The toggle button is markup-only in this task — it becomes functional in Task 3.

- [ ] **Step 2: Rewrite `styles.css` around custom properties**

`:root` holds the dark palette as the default; `:root[data-theme="light"]` overrides the same variable names. Exact values (from the approved mockups):

| Variable | Dark | Light |
|---|---|---|
| `--bg` | `#101216` | `#f5f5f7` |
| `--panel` | `#1b1f26` | `#ffffff` |
| `--border` | `#2a2f37` | `#e3e4e8` |
| `--text` | `#e8e6e3` | `#1d1d1f` |
| `--muted` | `#9aa0a6` | `#86868b` |
| `--accent` (green) | `#6fe0b0` | `#2f9e6e` |
| `--amber` | `#e0b45c` | `#b97c1c` |
| `--red` | `#e06c6c` | `#c44a4a` |
| `--ring-track` | `#262b33` | `#e2e5ea` |
| `--zone-dash` | `#3a4250` | `#c8ccd4` |

Rules to include: `.ring-track` stroke `var(--ring-track)`; `#ring-fill.ring-green` stroke `var(--accent)`, `.ring-amber` `var(--amber)`, `.ring-red` `var(--red)`; `#ring-fill { transition: stroke-dasharray 0.4s ease; }` (subtle fill animation when a rating lands); `#rating-value` SVG text `fill: var(--text)`, bold, font-size sized to fit the ring; toggle track 38×22px rounded, knob 16×16 white circle at top/left 3px, `[data-theme="dark"] .toggle-knob { transform: translateX(16px); }` with a 0.15s transition; `.status.error` color `var(--red)`; `.status.busy` pulse animation (opacity 1 ↔ 0.55, 1.2s infinite — styling only, class added in Task 3); `#suggestions li` styled as pills (panel background, 1px border, rounded); `.dropzone.hover` border `var(--accent)` (keep); `#preview` max-width 160px, rounded; `.privacy` footer muted and small.

- [ ] **Step 3: Verify the restructure broke nothing**

Run: `cd electron && ./node_modules/.bin/electron smoke_drop.js` → PASS (ids and drag behavior survived).
Run: `cd electron && ./node_modules/.bin/electron smoke_theme.js` → PASS.

- [ ] **Step 4: Manual structural check**

Run `./run.sh` from the repo root. Expected: window opens in the theme resolved from the Mac's appearance (dark if the system is dark — `theme.js` applies it at load, no flash), new layout renders, dropzone accepts a photo, toggle is visible but inert. (Behavior wiring comes in Task 3.)

- [ ] **Step 5: Commit**

```bash
git add electron/renderer/index.html electron/renderer/styles.css
git commit -m "feat(ui): rating screen redesign — side-by-side photo + ring, light/dark palettes"
```

---

### Task 3: renderer.js — ring rendering + toggle wiring (test-first)

**Files:**
- Modify: `electron/smoke_theme.js` — add ring and toggle-click checks
- Modify: `electron/renderer/renderer.js`

**Interfaces:**
- Consumes: Task 2's ring DOM (`#ring-fill`, `.ring-track`, `#rating-value`) and `#theme-toggle`; Task 1's `window.fitcheckTheme.toggleTheme()`.
- Produces: `renderRating(rating: number)` — a top-level function in `renderer.js` (classic script, so the smoke harness can call `window.renderRating`). It sets `#rating-value` text, `#ring-fill` stroke-dasharray to `` `${(rating / 10) * CIRC} ${CIRC}` `` where `CIRC = 2 * Math.PI * 38` (≈ 238.76), the color class (`ring-red` for ≤2, `ring-amber` for 3–5, `ring-green` for ≥6), and `#rating-label` via the existing `ratingLabel()`.

- [ ] **Step 1: Extend `smoke_theme.js` with failing checks**

Page-script additions:
- `renderRating(9)` → `#ring-fill` dasharray first number ≈ 214.88 (±1.5) and classList includes `ring-green`.
- `renderRating(4)` → ≈ 95.50 (±1.5), `ring-amber`.
- `renderRating(1)` → ≈ 23.88 (±1.5), `ring-red`.
- Boundaries: `renderRating(2)` → `ring-red`; `renderRating(3)` → `ring-amber`; `renderRating(5)` → `ring-amber`; `renderRating(6)` → `ring-green`.
- Toggle click: dispatch click on `#theme-toggle` → `document.documentElement.dataset.theme` flips from its prior value, and localStorage `fitcheck-theme` equals the new theme.

- [ ] **Step 2: Run to verify it fails**

Run: `cd electron && ./node_modules/.bin/electron smoke_theme.js`
Expected: FAIL — `renderRating` is undefined.

- [ ] **Step 3: Implement in `renderer.js`**

Add `renderRating(rating)` per the Interfaces block. In `rateFile`, replace the inline `ratingEl`/`labelEl` updates with `renderRating(b.rating)`; keep the suggestions loop, `resultEl.hidden = false`, busy guard, error paths, and all drag-and-drop handlers exactly as they are. Wire the toggle: `document.getElementById("theme-toggle").addEventListener("click", () => window.fitcheckTheme.toggleTheme())`. Add the busy class: in `rateFile`, `statusEl.classList.add("busy")` right before the fetch and remove it in the `finally`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd electron && ./node_modules/.bin/electron smoke_theme.js` → PASS (all checks).
Run: `cd electron && ./node_modules/.bin/electron smoke_drop.js` → PASS.

- [ ] **Step 5: Manual full-flow verification**

Run `./run.sh`:
- Drop a photo → ring fills to the score with the right color; status pulses while rating; tips appear as pills.
- Flip the toggle → theme flips live, no flash.
- Close and relaunch with an override stored → the chosen theme persists.
- Remove the override (`localStorage.removeItem("fitcheck-theme")` in devtools), change macOS appearance → app follows (Review Focus #5).

- [ ] **Step 6: Backend sanity**

Run: `.venv/bin/python -m pytest tests/ -v` → all green (UI-only change; confirming nothing else moved).

- [ ] **Step 7: Commit**

```bash
git add electron/smoke_theme.js electron/renderer/renderer.js
git commit -m "feat(ui): rating ring rendering + theme toggle wiring"
```

---

### Task 4: Housekeeping + final sweep

**Files:**
- Modify: `.gitignore` — add `.superpowers/`

- [ ] **Step 1: Add `.superpowers/` to `.gitignore` and commit**

```bash
git add .gitignore
git commit -m "chore: ignore .superpowers brainstorm artifacts"
```

- [ ] **Step 2: Full verification sweep**

Run all four and confirm each is green:
- `cd electron && ./node_modules/.bin/electron smoke_theme.js`
- `cd electron && ./node_modules/.bin/electron smoke_drop.js`
- `.venv/bin/python -m pytest tests/ -v`
- `git status --short` → clean (no stray artifacts tracked)

- [ ] **Step 3: Final manual pass**

`./run.sh` once in each theme: drop a photo, read the rating, flip the toggle, relaunch once. Expected: everything renders and persists in both themes.
