// Regression guard for the Fitcheck theme module (renderer/theme.js):
// resolve -> apply -> toggle -> persist, and system-follow with no override.
//
// This harness loads the real renderer page (same file + preload the app
// uses) in a hidden window and runs the theme API checks in the page.
//
// Usage: cd electron && ./node_modules/.bin/electron smoke_theme.js
// (exit 0 = all checks pass, 1 = at least one failure)

const { app, BrowserWindow, ipcMain } = require("electron");

// renderer.js pulls the backend's state when the page boots; this harness
// runs no backend, so answer "pending" (the gate stays closed unless the
// harness relays a fake port itself).
ipcMain.handle("backend-state", () => ({ status: "pending" }));
const path = require("path");

const PAGE = path.join(__dirname, "renderer", "index.html");
const PRELOAD = path.join(__dirname, "preload.js");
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
    console.log("ok: theme checks passed");
    app.exit(0);
  } else {
    console.error(`FAIL: ${failed.length}/${results.length} check(s) failed`);
    app.exit(1);
  }
}

timer = setTimeout(() => {
  console.error(`FAIL: smoke_theme timed out after ${TIMEOUT_MS} ms`);
  app.exit(1);
}, TIMEOUT_MS);

// Runs inside the page. Returns [{name, pass, detail}] for every check.
const PAGE_SCRIPT = `
(() => {
  const out = [];
  const push = (name, pass, detail) => out.push({ name: name, pass: pass, detail: detail });

  // Electron's localStorage persists between runs; start every run clean.
  localStorage.removeItem("fitcheck-theme");

  if (!window.fitcheckTheme || typeof window.fitcheckTheme.resolveTheme !== "function") {
    push("theme module loads", false, "window.fitcheckTheme is missing — theme.js is not loaded");
    return out;
  }
  push("theme module loads", true);

  // Re-apply from the clean state so the applied theme reflects "no override".
  window.fitcheckTheme.initTheme();

  // With no override stored, the applied theme must be valid and equal
  // to what resolveTheme() says.
  const applied = document.documentElement.dataset.theme;
  const resolved = window.fitcheckTheme.resolveTheme();
  const valid = applied === "light" || applied === "dark";
  push(
    "no override: applied theme is light/dark and matches resolveTheme()",
    valid && applied === resolved,
    applied === resolved ? "" :
      "applied " + JSON.stringify(applied) + ", resolveTheme() says " + JSON.stringify(resolved)
  );

  // A stored override wins over the system appearance.
  localStorage.setItem("fitcheck-theme", "light");
  window.fitcheckTheme.applyTheme(window.fitcheckTheme.resolveTheme());
  push("stored override wins", document.documentElement.dataset.theme === "light");

  // Flipping the toggle stores and applies the other theme.
  window.fitcheckTheme.toggleTheme();
  const flipped = document.documentElement.dataset.theme === "dark";
  const stored = localStorage.getItem("fitcheck-theme") === "dark";
  push(
    "toggle flips to dark and persists",
    flipped && stored,
    flipped ? (stored ? "" : "flipped but not persisted") : "did not flip to dark"
  );

  // With no override, resolveTheme() follows the system appearance.
  localStorage.removeItem("fitcheck-theme");
  const system = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  const r = window.fitcheckTheme.resolveTheme();
  push(
    "resolveTheme follows system with no override",
    r === system,
    r === system ? "" :
      "resolveTheme() says " + JSON.stringify(r) + ", system says " + JSON.stringify(system)
  );

  // --- System-follow, deterministic on any machine ---------------------------
  // Real matchMedia change events cannot be fired from a harness, so this
  // section swaps window.matchMedia for a controllable stub, re-initializes,
  // and fires synthetic changes. Pins Review Focus #5 in both branches:
  // follow the system only while no override is stored.
  const fakeMql = {
    matches: false, // start out reporting "light"
    _listeners: [],
    addEventListener: function (type, fn) {
      this._listeners.push(fn);
    },
    removeEventListener: function (type, fn) {
      this._listeners = this._listeners.filter(function (f) {
        return f !== fn;
      });
    },
    fire: function () {
      for (const fn of this._listeners.slice()) fn({ matches: this.matches });
    },
  };
  const realMatchMedia = window.matchMedia;
  window.matchMedia = function () {
    return fakeMql;
  };

  // initTheme() must not stack follow-listeners: after two inits with the
  // stub in place, exactly one listener is active.
  window.fitcheckTheme.initTheme();
  window.fitcheckTheme.initTheme();
  push(
    "initTheme does not stack listeners",
    fakeMql._listeners.length === 1,
    "active listeners on stub: " + fakeMql._listeners.length
  );

  // No override stored: a system change to dark is followed live.
  fakeMql.matches = true;
  fakeMql.fire();
  push(
    "follows system change to dark (no override)",
    document.documentElement.dataset.theme === "dark",
    "applied=" + document.documentElement.dataset.theme
  );

  // Override stored: a system change must not be followed.
  localStorage.setItem("fitcheck-theme", "light");
  window.fitcheckTheme.applyTheme(window.fitcheckTheme.resolveTheme());
  fakeMql.fire();
  push(
    "stored override survives a system change",
    document.documentElement.dataset.theme === "light",
    "applied=" + document.documentElement.dataset.theme
  );

  // A garbage stored value falls back to the system appearance.
  localStorage.setItem("fitcheck-theme", "garbage");
  const g = window.fitcheckTheme.resolveTheme();
  push(
    "garbage override falls back to system",
    g === (fakeMql.matches ? "dark" : "light"),
    "resolveTheme()=" + JSON.stringify(g) + ", stub system=" + (fakeMql.matches ? "dark" : "light")
  );

  // Restore the real matchMedia and leave a clean state.
  window.matchMedia = realMatchMedia;
  localStorage.removeItem("fitcheck-theme");
  window.fitcheckTheme.initTheme();

  // --- Rating ring rendering (renderer.js) ----------------------------------
  // The fill is proportional to the score (dasharray against the full
  // circumference of the r=38 ring) and color-coded: <=2 red, 3-5 amber,
  // >=6 green. The 2/3 and 5/6 boundaries are pinned explicitly, and a
  // stale color class must never survive next to the new one.
  if (typeof window.renderRating !== "function") {
    push("renderRating exists", false, "window.renderRating is missing — renderer.js does not render the ring yet");
  } else {
    push("renderRating exists", true);
    const fill = document.getElementById("ring-fill");
    const ringCheck = (name, rating, wantDash, wantClass, banClasses) => {
      window.renderRating(rating);
      const raw = String(fill.getAttribute("stroke-dasharray") || fill.style.strokeDasharray || "");
      const dash = parseFloat(raw.trim().split(" ")[0] || "0");
      const okDash = Math.abs(dash - wantDash) <= 1.5;
      const okClass = fill.classList.contains(wantClass) && !banClasses.some((c) => fill.classList.contains(c));
      const pass = okDash && okClass;
      push(
        name,
        pass,
        pass ? "" :
          "dash=" + dash.toFixed(2) + " (want ~" + wantDash.toFixed(2) + "), class=" + fill.getAttribute("class")
      );
    };
    ringCheck("renderRating(9): green ring, ~88% full", 9, 214.88, "ring-green", ["ring-amber", "ring-red"]);
    ringCheck("renderRating(4): amber ring, ~40% full", 4, 95.5, "ring-amber", ["ring-green", "ring-red"]);
    ringCheck("renderRating(1): red ring, ~10% full", 1, 23.88, "ring-red", ["ring-green", "ring-amber"]);
    ringCheck("boundary 2 stays red", 2, 47.75, "ring-red", ["ring-green", "ring-amber"]);
    ringCheck("boundary 3 turns amber", 3, 71.63, "ring-amber", ["ring-green", "ring-red"]);
    ringCheck("boundary 5 stays amber", 5, 119.38, "ring-amber", ["ring-green", "ring-red"]);
    ringCheck("boundary 6 turns green", 6, 143.26, "ring-green", ["ring-amber", "ring-red"]);

    // The verdict line follows the score bands (ratingLabel()).
    window.renderRating(1);
    const low = document.getElementById("rating-label").textContent;
    window.renderRating(9);
    const high = document.getElementById("rating-label").textContent;
    push(
      "verdict line follows the score",
      low !== "" && high !== "" && low !== high,
      "low=" + JSON.stringify(low) + " high=" + JSON.stringify(high)
    );
  }

  // --- Toggle wiring (renderer.js) -------------------------------------------
  // Clicking the in-window switch must flip the theme and persist it.
  // Pinned to a known state AND direction (light override -> dark): reading
  // "prior" from whatever theme happens to be applied made this check fail
  // on light-appearance machines (review finding). Deterministic by
  // construction on any machine now.
  const toggleBtn = document.getElementById("theme-toggle");
  if (!toggleBtn) {
    push("theme toggle button exists", false, "#theme-toggle is missing");
  } else {
    localStorage.setItem("fitcheck-theme", "light");
    window.fitcheckTheme.applyTheme("light");
    toggleBtn.click();
    const flipped = document.documentElement.dataset.theme === "dark";
    const stored = localStorage.getItem("fitcheck-theme") === "dark";
    const pass = flipped && stored;
    push(
      "toggle click flips light -> dark and persists",
      pass,
      pass ? "" : "theme=" + document.documentElement.dataset.theme + ", stored=" + localStorage.getItem("fitcheck-theme")
    );
    // Leave the page clean for any future check.
    localStorage.removeItem("fitcheck-theme");
    window.fitcheckTheme.initTheme();
  }

  // --- Switch state is announced correctly (WCAG 4.1.2) ----------------------
  // The markup ships aria-checked="true"; renderer.js's startup sync must
  // mirror the resolved theme onto the button, and the sync must track later
  // overrides. Deterministic on any machine: the stored override pins the
  // state instead of the system appearance.
  const syncBtn = document.getElementById("theme-toggle");
  if (typeof window.syncThemeToggle !== "function") {
    push(
      "switch aria-checked tracks the stored theme",
      false,
      "window.syncThemeToggle is missing — a light launch announces 'Dark mode: on'"
    );
  } else if (!syncBtn) {
    push("switch aria-checked tracks the stored theme", false, "#theme-toggle is missing");
  } else {
    localStorage.setItem("fitcheck-theme", "light");
    window.syncThemeToggle();
    const lightAnnounced = syncBtn.getAttribute("aria-checked") === "false";
    localStorage.setItem("fitcheck-theme", "dark");
    window.syncThemeToggle();
    const darkAnnounced = syncBtn.getAttribute("aria-checked") === "true";
    push(
      "switch aria-checked tracks the stored theme",
      lightAnnounced && darkAnnounced,
      lightAnnounced
        ? (darkAnnounced ? "" : "dark override not announced")
        : "light override announced as checked"
    );
    // Leave the page clean for any future check.
    localStorage.removeItem("fitcheck-theme");
    window.fitcheckTheme.initTheme();
  }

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

  // The switch must announce the theme the page actually launched with. The
  // markup ships aria-checked="true"; before the renderer's startup sync a
  // light-appearance launch with no stored override announced "Dark mode: on"
  // while painting light (WCAG 4.1.2). This observes the post-load state
  // before any check touches localStorage. On dark-appearance machines the
  // markup default happens to match, so the deterministic guard is the
  // syncThemeToggle check inside PAGE_SCRIPT below.
  const startupSync = await win.webContents.executeJavaScript(
    `(() => {
      const btn = document.getElementById("theme-toggle");
      const resolved = window.fitcheckTheme.resolveTheme();
      return btn.getAttribute("aria-checked") === String(resolved === "dark");
    })()`
  );
  report(
    "switch announces the theme the page launched with",
    startupSync === true,
    startupSync === true ? "" : "aria-checked does not match the resolved theme at load"
  );

  const checks = await win.webContents.executeJavaScript(PAGE_SCRIPT);
  for (const c of checks) report(c.name, c.pass, c.detail);

  win.close();
  finish();
});
