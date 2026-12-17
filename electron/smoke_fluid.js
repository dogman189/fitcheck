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

// setContentSize is async on macOS: the page's viewport can lag the call by
// tens of ms, and measuring before it lands measures the stale viewport.
// Poll until the page agrees, then measure.
async function waitForViewport(win, width, height) {
  const deadline = Date.now() + 5000;
  for (;;) {
    const ok = await win.webContents.executeJavaScript(
      `window.innerWidth === ${width} && window.innerHeight === ${height}`
    );
    if (ok) return true;
    if (Date.now() > deadline) return false;
    await new Promise((r) => setTimeout(r, 50));
  }
}

// The three window sizes the layout must hold up at: the approved default,
// a wide+tall window, and the main.js floor.
const SIZES = [
  { name: "default", width: 760, height: 600 },
  { name: "wide", width: 1200, height: 900 },
  { name: "floor", width: 560, height: 440 },
];

// A photo rendered in the rated state (result panel visible, so the dropzone
// has shrunk): the preview image must stay inside the dropzone's content box
// at a skinny tall window — where the dropzone is narrow but the preview's
// height cap is tall — and at the default window. Square aspect: its rendered
// width is min(160px, height cap), so it hits the width cap on tall windows.
const PHOTO_SVG =
  "data:image/svg+xml," +
  encodeURIComponent(
    '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400"><rect width="400" height="400" fill="#808080"/></svg>'
  );
const PHOTO_SIZES = [
  { name: "skinny tall", width: 560, height: 1200 },
  { name: "default", width: 760, height: 600 },
];

// Inside the page: show the preview with a real image and the result panel
// (the rated state), then report the image's right edge vs the dropzone's
// content-box right edge. Resolves when the image finishes loading.
const PHOTO_MEASURE = `
(photoSrc) => {
  const preview = document.getElementById("preview");
  const dropzone = document.getElementById("dropzone");
  const result = document.getElementById("result");
  preview.hidden = false;
  preview.src = photoSrc;
  result.hidden = false; // rated state: dropzone and result side by side
  return new Promise((resolve) => {
    preview.onload = () => {
      const p = preview.getBoundingClientRect();
      const d = dropzone.getBoundingClientRect();
      const cs = getComputedStyle(dropzone);
      resolve({
        previewWidth: p.width,
        previewRight: p.right,
        zoneContentRight: d.right - parseFloat(cs.paddingRight) - parseFloat(cs.borderRightWidth),
        windowRight: window.innerWidth,
      });
    };
  });
}
`;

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
    const resized = await waitForViewport(win, size.width, size.height);
    const at = `${size.name} ${size.width}x${size.height}`;

    // Without this, a lagging viewport silently measures the previous size.
    report(
      `viewport resized to ${at}`,
      resized,
      resized ? "" : `page viewport never reached ${size.width}x${size.height}`
    );

    const m = await win.webContents.executeJavaScript(MEASURE);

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

  // Photo bounds: with a real image in the rated state, the preview must not
  // escape the dropzone's content box. Regression guard for the skinny-tall
  // report: the dropzone shrinks to its 180px min-width on narrow windows
  // while the preview's height cap grows with window height, so a fixed
  // width cap alone let the photo spill into (and past) the dashed border.
  for (const size of PHOTO_SIZES) {
    win.setContentSize(size.width, size.height);
    const resized = await waitForViewport(win, size.width, size.height);
    const at = `${size.name} ${size.width}x${size.height}`;
    report(
      `viewport resized to photo ${at}`,
      resized,
      resized ? "" : `page viewport never reached ${size.width}x${size.height}`
    );

    const pm = await win.webContents.executeJavaScript(
      `(${PHOTO_MEASURE})(${JSON.stringify(PHOTO_SVG)})`
    );

    const inZone = pm.previewRight <= pm.zoneContentRight + 1;
    report(
      `photo stays inside the dropzone at ${at}`,
      inZone,
      inZone
        ? ""
        : `photo right edge is ${Math.round(pm.previewRight)}px, dropzone content ends at ${Math.round(pm.zoneContentRight)}px (photo is ${Math.round(pm.previewWidth)}px wide)`
    );
  }

  // The floor lives in main.js (this harness builds its own window, so it
  // cannot exercise the floor). Pin the options by source check: scoped to
  // the BrowserWindow options (not comments or other objects), and the
  // (?!\d) rejects 5600/56000-style drift this check exists to catch.
  const src = fs.readFileSync(MAIN_JS, "utf8");
  const winOptions = src.match(/new BrowserWindow\(\{([\s\S]*?)\}\s*\)/);
  const floorOk =
    !!winOptions &&
    /minWidth:\s*560(?!\d)/.test(winOptions[1]) &&
    /minHeight:\s*440(?!\d)/.test(winOptions[1]);
  report(
    "main.js pins a minimum window size",
    floorOk,
    floorOk ? "" : "BrowserWindow is missing minWidth: 560 / minHeight: 440"
  );

  win.close();
  finish();
});