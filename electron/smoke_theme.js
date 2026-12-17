// Regression guard for the Fitcheck theme module (renderer/theme.js):
// resolve -> apply -> toggle -> persist, and system-follow with no override.
//
// This harness loads the real renderer page (same file + preload the app
// uses) in a hidden window and runs the theme API checks in the page.
//
// Usage: cd electron && ./node_modules/.bin/electron smoke_theme.js
// (exit 0 = all checks pass, 1 = at least one failure)

const { app, BrowserWindow } = require("electron");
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

  const checks = await win.webContents.executeJavaScript(PAGE_SCRIPT);
  for (const c of checks) report(c.name, c.pass, c.detail);

  win.close();
  finish();
});
