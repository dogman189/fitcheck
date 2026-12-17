# Fitcheck Fluid Window Scaling — Design

**Date:** 2026-12-17
**Status:** design approved in conversation (fluid layout chosen over proportional zoom); corrected during planning — three design values adjusted so the default-window look stays pixel-identical (see Design bullets). This doc records the decisions and what's left to the builder.

## Intent

The Fitcheck window is resizable (Electron default; `main.js` sets no bounds), but the UI inside is frozen at fixed pixel sizes: `main` caps at 640px, fonts 11–26px, ring 96px, preview capped 160×150. Shrinking the window spills content into scroll; growing it leaves dead margin. The partner wants the window's elements to **scale with the window** — specifically *fluid responsive layout*, not proportional zoom: layout flexes with the window while typography stays at fixed, readable sizes.

## Goals

- Layout (panels, padding, gaps, ring, photo preview) adapts to window size at any supported size.
- The look at the default 760×600 window stays pixel-identical to the approved theme-toggle design.
- No horizontal overflow at any supported size; vertical degradation is scroll, never breakage.
- Existing behavior untouched: themes, drag-and-drop, rating flow, all DOM ids, all smoke contracts.

## Non-goals

- Scaling typography (fluid's contract is: layout flexes, type doesn't).
- Panel stacking / container-query breakpoints at narrow widths (the 1:2 side-by-side degrades acceptably to the floor).
- `zoomFactor`, CSS `zoom`, or any uniform-scaling mechanism.
- New dependencies, backend changes, CSP changes.

## Constraints

- Renderer CSS (`styles.css`) plus window options in `main.js` only.
- `renderRating`'s dasharray math must stay untouched: the ring's geometry lives in SVG viewBox units, so CSS-only scaling of `#ring` is safe.
- The default-size look is the approved mockup's; changing it is a design violation, not a fix.
- All smoke harnesses (`smoke_theme.js`, `smoke_drop.js`, `smoke_ready.js`) and pytest must stay green.

## Approaches

1. **Proportional zoom** — `main.js` resize hook setting Electron `zoomFactor = clamp(min(w/760, h/568), 0.8, 1.7)`. Same look at every size, ~8 lines. **Rejected by the partner**: "scale with the window" read as website-style adaptation, not uniform magnification; zoom also shrinks text toward unreadability at the floor.
2. **Fluid responsive layout (chosen)** — CSS flex + `clamp()` + viewport units; panels stretch, ring and preview caps become size-relative, fonts fixed. Trades: layout character varies across sizes (intended), more CSS surface than zoom.
3. **Hybrid zoom + fluid** — not pursued: the partner's pick rules zoom out, and the two mechanisms fighting over layout is a maintenance trap.

## Design (the how, as decided)

- **Fill the window (corrected during planning):** a plain cap removal widens the default-window content from 592px to 712px, breaking the pixel-identical goal. Anchor the cap to the default window instead: `main { max-width: min(1148px, 640px + max(0px, 100vw - 760px)) }` — a 640px box (today's exact look) at a 760px window, growing 1:1 with the window above that, ceilinged at a 1148px box (1100px of content, the approved sanity cap). Below the default width the cap never binds, so narrow windows fill exactly as today. Continuous at every size — no jump when crossing the default. *(call: cap formula)*
- **Ring grows with space:** `#ring { width: clamp(96px, 12vw, 176px) }` (SVG scales via viewBox; height follows). Pixel-identical at 760×600 (12vw = 91px < 96px floor), grows on wide windows. No JS change. *(call: clamp values)*
- **Photo preview (corrected during planning):** replace the fixed `max-height: 150px` overflow guard with `clamp(120px, 25vh, 240px)` — not 30vh, which resolves to 180px at the default 600px height and would change the photo-dropped look; 25vh is exactly today's 150px at default. Keep `max-width: 160px`. The old cap existed only to stop window overflow; the vh-based clamp keeps that guarantee at any height. (The real app's viewport is ~575px tall under the macOS titlebar, so the live cap is ~144px there — an invisible ~6px nuance in the photo state only.) *(call: clamp values)*
- **App-style height (corrected during planning):** measured, the content at 760×600 is ~350px tall — it does *not* fill the viewport, so pinning the footer unconditionally would move it ~250px down at the default window and break the pixel-identical goal. Pin only in windows meaningfully taller than default: `@media (min-height: 700px)` turns `main` into a full-height flex column (`min-height: 100vh`) and pins the privacy footer to the window bottom (`margin-top: auto`). At the default window and below, `main` stays a plain block and the footer stays in flow — nothing moves. *(call: footer pinning)*
- **A floor:** `minWidth: 560, minHeight: 440` on the BrowserWindow in `main.js`. Below the floor the layout degrades to scroll; nothing breaks. *(call: floor values)*
- **Typography fixed:** every `font-size` stays as-is (11–26px). The toggle, pills, and status bar keep their sizes — controls don't inflate with the window.

## What's left to the builder

- Exact CSS mechanics: which properties carry the flex (panel ratios already exist: dropzone `1 1 0`, result `2 1 0`), ordering, and any container tweaks the clamp values need.
- Smoke check details: which window sizes to test, which assertions pin "tracks the window" vs "unchanged at default".
- Commit split and plan structure.

## Verification

- Extended smoke harness: resize the window to default, wide, and minimum sizes; assert zero horizontal overflow at all three, ring rendered width follows the clamp (96px at default, larger when wide), and panel widths track window width.
- All existing smokes + pytest green on the final tree.
- Default-size visual capture compared against the approved look (should be unchanged).