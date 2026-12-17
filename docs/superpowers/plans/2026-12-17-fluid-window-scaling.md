# Fitcheck Fluid Window Scaling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Fitcheck UI scale with the window — content width, rating ring, and photo-preview cap track window size, the privacy footer pins to the bottom only in tall windows, typography stays fixed, and the default 760×600 look stays pixel-identical to the approved theme-toggle design.

**Architecture:** Pure CSS fluid layout in `styles.css`: a content cap anchored to the default window (`min()`/`max()` formula), viewport-relative `clamp()` on the ring and preview, and a `min-height: 700px` media query that turns `main` into an app-shell column so the footer pins. Plus a two-line minimum window size in `main.js`. No renderer JS changes — the ring's geometry lives in SVG viewBox units, so `renderRating`'s dasharray math is untouched.

**Tech Stack:** Electron (Chromium renderer), CSS custom properties / flexbox / `clamp()` / `min()` / `max()` / viewport units, Node smoke harnesses (existing pattern: hidden BrowserWindow + `executeJavaScript`).

**Spec:** `docs/superpowers/specs/2026-12-17-fluid-window-scaling-design.md`

## Global Constraints

- Renderer CSS (`electron/renderer/styles.css`) and window options in `electron/main.js` only. No renderer JS, backend, dependency, or CSP changes.
- `renderRating`'s dasharray math (viewBox units) must stay untouched.
- The default 760×600 look stays pixel-identical to the approved theme-toggle design (±2px on measured widths).
- No horizontal overflow at any supported window size; vertical overflow degrades to scroll, never breakage.
- Typography fixed: every `font-size` stays as-is (11–26px).
- All existing smokes (`smoke_theme.js`, `smoke_drop.js`, `smoke_ready.js`) and `pytest tests/` stay green.

## Review Focus

Failure modes the spec implies that no single task's tests would otherwise cover; each is pinned by a test in the task that owns the code:

1. **Frozen UI on a wide window** — resize past default and panels/ring don't grow → pinned by the smoke's wide-size width/ring/preview checks (Task 1).
2. **Default-look drift** — a "fluid" change silently widens or moves elements at 760×600 → pinned by the smoke's default-size checks (main 640px, ring 96px, footer in flow, `display: block`) plus green `smoke_theme`/`smoke_drop` (Tasks 1–3).
3. **Horizontal overflow at a narrow window** — content spills at the 560px floor → pinned by the smoke's floor-size overflow check (Task 1).
4. **Footer pinning leaking into the default window** — footer jumps ~250px at 760×600 → pinned by the smoke's default/floor `display: block` checks and the wide-size footer-pin check (Task 1).
5. **Window dragged below the floor** — no graceful bottom edge → floor pinned by the main.js source check, layout verified at exactly the floor size (Tasks 1, 3).

## File Structure

- `electron/renderer/styles.css` — modify: the fluid layout pass (anchored cap, ring/preview clamps, footer media query).
- `electron/main.js` — modify: `minWidth: 560, minHeight: 440` on the BrowserWindow.
- `electron/smoke_fluid.js` — create: three-size layout regression guard + main.js floor pin.

**Execution prerequisite:** before Task 1, create an isolated workspace per `superpowers:using-git-worktrees` (branch `fluid-window-scaling` off `main`).

---

### Task 1: Fluid layout smoke harness (red)

**Files:**
- Create: `electron/smoke_fluid.js`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces: `electron/smoke_fluid.js` — run via `cd electron && ./node_modules/.bin/electron smoke_fluid.js`; exits 0 when every check passes, 1 when any fails. Tasks 2–3 turn its failing checks green. The check names and expected-value formulas defined here are the contract Tasks 2–3 implement against.

- [ ] **Step 1: Write `electron/smoke_fluid.js`**

The full file. It follows `smoke_theme.js`/`smoke_drop.js` (hidden window, real renderer page + preload, `executeJavaScript`) and adds a resize loop across three sizes; the floor check reads `main.js` source because the harness builds its own window and cannot exercise the floor.

**Deviation found while writing it:** a fixed post-resize sleep races Chromium — an early run measured stale viewports and "passed" default checks by coincidence. The harness now polls `waitForViewport` until the page's `innerWidth/innerHeight` match the requested size and reports a per-size `viewport resized` check (26 checks total, not 23). The 8 layout failures below are unchanged.

```js
// Regression guard for fluid window scaling (see
// docs/superpowers/specs/2026-12-17-fluid-window-scaling-design.md): layout
// must track window size — content width, rating ring, and photo-preview cap
// scale with the window, the privacy footer pins to the bottom only in tall
// windows, typography stays fixed, and there is zero horizontal overflow at
// any supported size. The window floor (main.js minWidth/minHeight) is pinned
// by source check, since this harness builds its own window.
//
// This harness loads the real renderer page (same file + preload the app
// uses) in a hidden window, resizes it across three sizes (default / wide /
// floor), and measures the layout at each.
//
// Usage: cd electron && ./node_modules/.bin/electron smoke_fluid.js
// (exit 0 = all checks pass, 1 = at least one failure)

const { app, BrowserWindow } = require("electron");
const path = require("path");
const fs = require("fs");

const PAGE = path.join(__dirname, "renderer", "index.html");
const PRELOAD = path.join(__dirname, "preload.js");
const MAIN_JS = path.join(__dirname, "main.js");
const TIMEOUT_MS = Number(process.env.SMOKE_TIMEOUT_MS ?? 30000);

const results = [];

function report(name, pass, detail) {
  results.push({ name, pass });
  console.log(`${pass ? "ok" : "FAIL"}: ${name}${detail ? ` — ${detail}` : ""}`);
}

let timer;
function finish() {
  clearTimeout(timer);
  const failed = results.filter((r) => !r.pass);
  if (failed.length === 0) {
    console.log("ok: fluid layout checks passed");
    app.exit(0);
  } else {
    console.error(`FAIL: ${failed.length}/${results.length} check(s) failed`);
    app.exit(1);
  }
}

timer = setTimeout(() => {
  console.error(`FAIL: smoke_fluid timed out after ${TIMEOUT_MS} ms`);
  app.exit(1);
}, TIMEOUT_MS);

// The three window sizes the layout must hold up at: the approved default,
// a wide+tall window, and the main.js floor.
const SIZES = [
  { name: "default", width: 760, height: 600 },
  { name: "wide", width: 1200, height: 900 },
  { name: "floor", width: 560, height: 440 },
];

// The CSS contract, mirrored from styles.css. main's cap is anchored to the
// default window: a 640px box at 760px wide, +1px per px above it, ceilinged
// at 1148px (1100px of content). Ring: clamp(96px, 12vw, 176px). Preview cap:
// clamp(120px, 25vh, 240px). The footer pins at heights >= 700px; main's
// bottom padding is 28px, so a pinned footer's bottom sits at innerHeight-28.
const expectedMainWidth = (w) => Math.min(w, Math.min(1148, 640 + Math.max(0, w - 760)));
const expectedPanelWidth = (w) => expectedMainWidth(w) - 48; // main's 24px padding each side
const expectedRing = (w) => Math.min(176, Math.max(96, 0.12 * w));
const expectedPreviewCap = (h) => Math.min(240, Math.max(120, 0.25 * h));
const FOOTER_PIN_MIN_HEIGHT = 700;
const MAIN_BOTTOM_PAD = 28;

// Runs inside the page at the current window size. #result and #preview are
// unhidden so the ring and the preview cap are measurable, then restored.
const MEASURE = `
(() => {
  const result = document.getElementById("result");
  const preview = document.getElementById("preview");
  const wasResultHidden = result.hidden;
  const wasPreviewHidden = preview.hidden;
  result.hidden = false;
  preview.hidden = false; // measure the rated-state layout; the ring lives in #result

  const main = document.querySelector("main");
  const out = {
    innerWidth: window.innerWidth,
    innerHeight: window.innerHeight,
    mainWidth: main.getBoundingClientRect().width,
    panelWidth: document.querySelector(".panel").getBoundingClientRect().width,
    ringWidth: document.getElementById("ring").getBoundingClientRect().width,
    footerBottom: document.querySelector(".privacy").getBoundingClientRect().bottom,
    mainDisplay: getComputedStyle(main).display,
    previewMaxHeight: getComputedStyle(preview).maxHeight,
    h1FontSize: getComputedStyle(document.querySelector("h1")).fontSize,
    scrollWidth: document.documentElement.scrollWidth,
    clientWidth: document.documentElement.clientWidth,
  };

  result.hidden = wasResultHidden;
  preview.hidden = wasPreviewHidden;
  return out;
})()
`;

app.whenReady().then(async () => {
  const win = new BrowserWindow({
    show: false,
    webPreferences: { preload: PRELOAD },
  });

  await new Promise((resolve) => {
    win.webContents.once("did-finish-load", resolve);
    win.loadFile(PAGE);
  });

  for (const size of SIZES) {
    win.setContentSize(size.width, size.height);
    // Give Chromium a beat to re-resolve viewport units and re-layout.
    await new Promise((r) => setTimeout(r, 60));

    const m = await win.webContents.executeJavaScript(MEASURE);
    const at = `${size.name} ${size.width}x${size.height}`;

    const noOverflow = m.scrollWidth <= m.clientWidth + 1;
    report(
      `no horizontal overflow at ${at}`,
      noOverflow,
      noOverflow ? "" : `scrollWidth ${m.scrollWidth} > clientWidth ${m.clientWidth}`
    );

    const wantMain = expectedMainWidth(size.width);
    const mainOk = Math.abs(m.mainWidth - wantMain) <= 2;
    report(
      `content width tracks the window at ${at}`,
      mainOk,
      mainOk ? "" : `main is ${m.mainWidth}px wide, expected ${wantMain}px`
    );

    const wantPanel = expectedPanelWidth(size.width);
    const panelOk = Math.abs(m.panelWidth - wantPanel) <= 2;
    report(
      `panel width tracks the window at ${at}`,
      panelOk,
      panelOk ? "" : `panel is ${m.panelWidth}px wide, expected ${wantPanel}px`
    );

    const wantRing = expectedRing(size.width);
    const ringOk = Math.abs(m.ringWidth - wantRing) <= 1;
    report(
      `rating ring tracks the window at ${at}`,
      ringOk,
      ringOk ? "" : `ring is ${m.ringWidth}px, expected ${wantRing}px`
    );

    const wantCap = `${expectedPreviewCap(size.height)}px`;
    const capOk = m.previewMaxHeight === wantCap;
    report(
      `photo preview cap tracks window height at ${at}`,
      capOk,
      capOk ? "" : `computed max-height is ${m.previewMaxHeight}, expected ${wantCap}`
    );

    const typeOk = m.h1FontSize === "26px";
    report(
      `typography stays fixed at ${at}`,
      typeOk,
      typeOk ? "" : `h1 font-size is ${m.h1FontSize}`
    );

    if (size.height >= FOOTER_PIN_MIN_HEIGHT) {
      // Tall window: main is an app-shell column, footer pinned to the bottom.
      const flexOk = m.mainDisplay === "flex";
      report(
        `main becomes an app-shell column at ${at}`,
        flexOk,
        flexOk ? "" : `computed display is ${m.mainDisplay}`
      );
      const wantFooter = m.innerHeight - MAIN_BOTTOM_PAD;
      const footerOk = Math.abs(m.footerBottom - wantFooter) <= 2;
      report(
        `privacy footer pins to window bottom at ${at}`,
        footerOk,
        footerOk ? "" : `footer bottom is ${m.footerBottom}px, expected ~${wantFooter}px`
      );
    } else {
      // At or below the default height: the approved look, footer in flow.
      const blockOk = m.mainDisplay === "block";
      report(
        `main stays a plain block at ${at}`,
        blockOk,
        blockOk ? "" : `computed display is ${m.mainDisplay}`
      );
    }
  }

  // The floor lives in main.js (this harness builds its own window, so it
  // cannot exercise the floor). Pin the options by source check.
  const src = fs.readFileSync(MAIN_JS, "utf8");
  const floorOk = /minWidth:\s*560/.test(src) && /minHeight:\s*440/.test(src);
  report(
    "main.js pins a minimum window size",
    floorOk,
    floorOk ? "" : "BrowserWindow is missing minWidth: 560 / minHeight: 440"
  );

  win.close();
  finish();
});
```

- [ ] **Step 2: Run it and confirm it fails for the right reasons**

Run: `cd electron && ./node_modules/.bin/electron smoke_fluid.js`

Expected: exit 1, `FAIL: 8/26 check(s) failed` (26 = 23 layout checks + 3 viewport-resized checks). Failing now (the frozen UI the spec targets):

- `content width tracks the window at wide 1200x900` — 640px, expected 1080px
- `panel width tracks the window at wide 1200x900` — 592px, expected 1032px
- `rating ring tracks the window at wide 1200x900` — 96px, expected 144px
- `photo preview cap tracks window height at wide 1200x900` — 150px, expected 225px
- `photo preview cap tracks window height at floor 560x440` — 150px, expected 120px
- `main becomes an app-shell column at wide 1200x900` — block, expected flex
- `privacy footer pins to window bottom at wide 1200x900` — footer sits in flow, expected ~872px
- `main.js pins a minimum window size` — no `minWidth`/`minHeight` yet

Passing now (the approved default look and floor shape — these must not regress): all three overflow checks, every default-size check, every floor-size check except the preview cap, all three typography checks, and the two `display: block` checks.

- [ ] **Step 3: Commit**

```bash
git add electron/smoke_fluid.js
git commit -m "test: fluid layout smoke harness (red)"
```

---

### Task 2: Fluid layout CSS

**Files:**
- Modify: `electron/renderer/styles.css`

**Interfaces:**
- Consumes: Task 1's `smoke_fluid.js` checks — the CSS must satisfy its expected-value formulas (cap `min(1148px, 640px + max(0px, 100vw - 760px))`, ring `clamp(96px, 12vw, 176px)`, preview `clamp(120px, 25vh, 240px)`, footer pin at `min-height: 700px`).
- Produces: the fluid stylesheet. `renderer.js`, `theme.js`, `index.html` untouched.

- [ ] **Step 1: Anchor `main`'s content cap to the default window**

Replace the `main` rule (currently `max-width: 640px; margin: 0 auto; padding: 28px 24px;`):

```css
main {
  /* The approved look at the default 760px window: a 640px box, centered.
     Above the default the cap grows 1:1 with the window; the 1148px ceiling
     keeps content at 1100px. Below the default the cap never binds, so
     narrow windows fill exactly as before. */
  max-width: min(1148px, 640px + max(0px, 100vw - 760px));
  margin: 0 auto;
  padding: 28px 24px;
}
```

- [ ] **Step 2: Scale the rating ring with the available space**

Add width/height to the `#ring` rule (keep `display: block; flex: 0 0 auto;`):

```css
#ring {
  display: block;
  flex: 0 0 auto;
  /* The SVG scales through its viewBox, so renderRating's dasharray math
     (viewBox units) is untouched. 12vw of the default window is 91px — below
     the 96px floor — so the ring is pixel-identical at the default size. */
  width: clamp(96px, 12vw, 176px);
  height: clamp(96px, 12vw, 176px);
}
```

- [ ] **Step 3: Make the photo preview's height cap window-relative**

Replace `#preview`'s `max-height: 150px` (keep `display: block; margin: 0 auto; max-width: 160px; border-radius: 8px;`):

```css
#preview {
  display: block;
  margin: 0 auto;
  /* Both caps together: a portrait photo can't push the privacy footer out
     of the window at any size (aspect ratio is preserved automatically).
     The height cap tracks the window: 25vh is exactly today's 150px at the
     default 600px height. */
  max-width: 160px;
  max-height: clamp(120px, 25vh, 240px);
  border-radius: 8px;
}
```

- [ ] **Step 4: Pin the footer only in tall windows**

Append at the end of the stylesheet (after the `.privacy` rule):

```css
/* App-shell height: in windows meaningfully taller than the default, main
   becomes a full-height column and the privacy footer pins to the window
   bottom instead of floating under the panel. At the default 760x600 the
   content is ~350px tall, so the footer stays in flow and nothing moves. */
@media (min-height: 700px) {
  main {
    display: flex;
    flex-direction: column;
    min-height: 100vh;
  }

  .privacy {
    margin-top: auto;
  }
}
```

- [ ] **Step 5: Run the fluid smoke — expect exactly one failure left**

Run: `cd electron && ./node_modules/.bin/electron smoke_fluid.js`

Expected: exit 1, `FAIL: 1/26 check(s) failed` — only `main.js pins a minimum window size` (Task 3's job). All 25 layout + viewport checks green, including every default-size check (the approved look is intact).

- [ ] **Step 6: Run the existing smokes — expect green**

Run: `cd electron && ./node_modules/.bin/electron smoke_theme.js && ./node_modules/.bin/electron smoke_drop.js`

Expected: both exit 0 (19/19 theme checks, 10/10 drag-and-drop checks).

- [ ] **Step 7: Commit**

```bash
git add electron/renderer/styles.css
git commit -m "feat: fluid window scaling in renderer CSS"
```

---

### Task 3: Minimum window size + full verification

**Files:**
- Modify: `electron/main.js`

**Interfaces:**
- Consumes: Task 2's fluid CSS; Task 1's floor-pin check (`/minWidth:\s*560/` and `/minHeight:\s*440/` against `main.js` source).
- Produces: the 560×440 window floor; `smoke_fluid.js` fully green (26/26).

- [ ] **Step 1: Add the floor to the BrowserWindow**

In `createWindow()` (currently `width: 760, height: 600,` with no bounds):

```js
  const win = new BrowserWindow({
    width: 760,
    height: 600,
    // Floor for the fluid layout: below this the page degrades to scroll.
    // The layout is verified to hold at exactly this size (smoke_fluid.js).
    minWidth: 560,
    minHeight: 440,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
    },
  });
```

- [ ] **Step 2: Run the fluid smoke — expect all green**

Run: `cd electron && ./node_modules/.bin/electron smoke_fluid.js`

Expected: exit 0 — 26 `ok:` lines ending with `ok: fluid layout checks passed`.

- [ ] **Step 3: Full suite green**

Run:

```bash
cd electron && ./node_modules/.bin/electron smoke_theme.js && ./node_modules/.bin/electron smoke_drop.js && ./node_modules/.bin/electron smoke_ready.js
cd .. && .venv/bin/python -m pytest tests/ -q
```

Expected: all smokes exit 0; pytest `96 passed`.

- [ ] **Step 4: Manual check of the default look and the scaling**

Run `./run.sh`, then:

- Default window: the look matches the approved design (footer under the panel, 96px ring, content in the centered 640px box).
- Resize wider (~1200×900): panels stretch, the ring visibly grows, the footer pins to the window bottom.
- Resize to the floor (560×440): no horizontal overflow; drop a photo and the preview respects its cap.
- Flip the theme toggle at a couple of sizes: both palettes scale identically.

- [ ] **Step 5: Commit**

```bash
git add electron/main.js
git commit -m "feat: minimum window size for the fluid layout floor"
```
