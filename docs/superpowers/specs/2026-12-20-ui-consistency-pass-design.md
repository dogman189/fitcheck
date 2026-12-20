# Fitcheck UI Consistency Pass — Design

**Date:** 2026-12-20  
**Status:** approved in conversation (low-risk consistency pass)  
**Size:** Small change — short design doc

## Intent and why

Fitcheck's Electron renderer already has Rate photo, Wardrobe, and Combine views, light/dark themes, and fluid window sizing. The request is to make the UI better and more uniform: one coherent visual system across those views, without changing what the app does.

## Goals

- Give buttons, inputs, navigation, cards, status panels, and empty states a shared spacing, radius, surface, and typography system.
- Improve visual hierarchy while preserving the existing layout, element IDs, and interactions.
- Make Rate photo, Wardrobe, and Combine feel like parts of the same app in both themes.

## Non-goals and anti-goals

- No backend, rating, API, upload, selection, or theme-behavior changes.
- No new dependencies, remote assets, web fonts, or CSP changes.
- No full layout redesign or proportional zoom.
- Do not reset or overwrite the existing uncommitted Combine-card and theme-swap work in the working tree.

## Constraints

- Renderer work is centered in `electron/renderer/styles.css`; any markup or renderer changes must be minimal and must preserve all existing IDs and smoke contracts.
- Preserve the fluid-window contract: the existing `main` width formula, ring and preview clamps, fixed typography, and window floor.
- Preserve both themes through the existing CSS custom properties and their contrast guarantees.
- Keep the existing local-only data flow and privacy footer.

## Approaches

1. **Low-risk consistency pass (chosen):** centralize shared UI tokens and component rules while retaining the current layout and behavior. This is the smallest change that addresses the inconsistency and protects existing tests.
2. **Structured UI refresh:** also reorganize view headings, toolbars, and card anatomy. Rejected for this pass because it touches more markup and UI contracts than the approved scope.
3. **Full redesign:** replace the visual language and layout more broadly. Rejected because it risks the approved default-window appearance and existing regression coverage.

## Design

- Introduce shared spacing, border-radius, and typography tokens in `styles.css`, using the existing color tokens for surfaces and states.
- Apply one control treatment across navigation, file picking, garment adding, removal, and combine rating; retain distinct active, disabled, hover, focus, and pressed states.
- Apply one panel/card surface treatment across status, result, and garment cards. The dropzone keeps its dashed border because it is the upload affordance.
- Use consistent gaps and padding for view sections and garment grids, with clearer hierarchy through existing heading and label styles rather than type scaling.
- Keep loading and empty states visible and consistent; no silent state changes.

## Left to the builder

- Exact selector grouping and shared token values.
- The smallest necessary test additions and commit split.

## Verification

- Add focused renderer coverage for the shared computed styles across views and themes.
- Run the existing Electron smoke harnesses and the full pytest suite; preserve the fluid-layout, contrast, motion, theme, wardrobe, and combine checks.
