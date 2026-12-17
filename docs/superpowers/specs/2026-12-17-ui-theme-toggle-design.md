# Fitcheck UI: light/dark themes with a toggle — design

**Date:** 2026-12-17
**Status:** shape approved via browser mockups (`light-dark-toggle-v2.html`); behavior calls approved in terminal.

## Intent and why

The app works but the UI reads plain/bland. Goal: a polished rating screen in
**both light and dark appearances**, switched by an in-window toggle. The user
clicked both theme mockups and approved the combined light/dark-with-switch
shape.

## Goals

- Redesign the rating screen per the approved mockup: photo preview and rating
  **side by side**, rating as an SVG **ring** (score-colored), verdict line,
  tips as pill chips, refined dropzone, "Fitcheck" header.
- Light and dark palettes with the **identical layout** — themes differ only in
  colors.
- Toggle switch top-right, sun/moon icons flanking it (as in the mockup).
- Ring keeps its **green → amber → red coding in both themes** (proposed:
  ≤2 red, 3–5 amber, 6–10 green; exact shades are the builder's call).
- Keep the privacy reassurance ("your photo stays on this machine") as a subtle
  footer line — it's a selling point of the app and shouldn't disappear.

## Non-goals / anti-goals

- No new features (no history, no settings screen, no multi-photo compare).
- No backend or rating-logic changes; no changes to what data the UI sends.
- Don't break existing behavior: drag-and-drop document-level claim, file
  picker, busy guard, backend-ready/error states, CSP.
- Anti-goal: theming that changes layout or information between themes.

## Constraints

- Renderer-only work: `electron/renderer/index.html`, `styles.css`,
  `renderer.js` (plus at most a one-line window tweak in `main.js` if sizing
  demands — current 760×600 fits the mockup layout).
- CSP unchanged: `default-src 'self'` — no web fonts, no remote assets.
- No new dependencies.

## Approaches (considered)

1. **CSS variables + theme class (chosen).** One stylesheet, all colors via
   custom properties on `:root`; a `data-theme="light|dark"` attribute (or
   class) swaps the palette. JS toggles it and persists the choice. Single
   source of truth for layout; themes can't drift apart.
2. Two separate stylesheets (rejected: duplication, drift between themes).
3. Invert the dark palette with CSS filters (rejected: looks wrong, breaks the
   ring colors).

## Decided how-parts (the user's calls)

- Toggle top-right next to the title, sun/moon flanking the switch.
- **On launch: follow the macOS system appearance** (`prefers-color-scheme`).
- **Flipping the switch overrides** the system setting; the override is
  **remembered across launches** (renderer `localStorage` — no backend needed).
- While no manual override exists, live-follow system appearance changes.
- Ring color coding identical in both themes.

## Left to the builder

- Exact palette values (mockup colors are the starting point: dark
  `#101216/#1b1f26/#2a2f37`, light `#f5f5f7/#ffffff/#e3e4e8`, accents green
  `#6fe0b0` dark / `#2f9e6e` light).
- Styling the **idle state** (dropzone + status line) and the **rating-in-
  progress** and **error states** in both themes — the mockups only show the
  finished-rating state. Keep the status line's role (ready/rating/error
  text), give it theme-aware styling; a small spinner during rating is welcome
  but optional.
- Ring geometry/thresholds and how the ring animates in (subtle is fine).
- Housekeeping: add `.superpowers/` to `.gitignore` (flagged, user deferred).

## Verification

- Manual: `./run.sh`, flip the toggle in both states, confirm persistence
  across relaunch, confirm system-follow with no override stored.
- Existing tests (`pytest tests/ -v`) stay green (UI-only change, but cheap to
  confirm).
- Smoke scripts in `electron/` (`smoke_ready.js`, `smoke_drop.js`) still pass.
