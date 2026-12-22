// Regression guard for motion timing hygiene:
// - a continuous loop (the busy pulse) runs on linear — every cycle must be
//   identical; ease-in-out throbs unevenly at the loop seam
// - one-shot state changes (knob slide, ring sweep) run on ease-out — fast
//   start, settle — the curve for transitions that complete
//
// Computed styles are read from the real page, so the guard tracks the
// stylesheet rather than a copy of it. On machines with reduced motion the
// pulse is disabled by the media query; its timing check then skips with a
// note instead of failing.
//
// Usage: cd electron && ./node_modules/.bin/electron smoke_motion.js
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
    console.log("ok: motion timing checks passed");
    app.exit(0);
  } else {
    console.error(`FAIL: ${failed.length}/${results.length} check(s) failed`);
    app.exit(1);
  }
}

timer = setTimeout(() => {
  console.error(`FAIL: smoke_motion timed out after ${TIMEOUT_MS} ms`);
  app.exit(1);
}, TIMEOUT_MS);

// Runs inside the page. Returns [{name, pass, detail}] for every check.
const PAGE_SCRIPT = `
(() => {
  const out = [];
  const push = (name, pass, detail) => out.push({ name: name, pass: pass, detail: detail });

  const status = document.getElementById("status");
  const knob = document.querySelector(".toggle-knob");
  const ringFill = document.getElementById("ring-fill");

  // The pulse: a loop must run on linear so every cycle is identical.
  status.classList.add("busy");
  const cs = getComputedStyle(status);
  if (cs.animationName === "none") {
    push(
      "busy pulse loops on linear (skipped: reduced motion disables it)",
      true,
      "animation-name: none"
    );
  } else {
    push(
      "busy pulse loops on linear",
      cs.animationTimingFunction === "linear",
      "animation-timing-function: " + cs.animationTimingFunction
    );
  }
  status.classList.remove("busy");

  // State changes settle: the knob slide and the ring sweep both ease out.
  const knobTiming = getComputedStyle(knob).transitionTimingFunction;
  push("knob slide eases out", knobTiming === "ease-out", "transition-timing-function: " + knobTiming);

  const ringTiming = getComputedStyle(ringFill).transitionTimingFunction;
  push("ring sweep eases out", ringTiming === "ease-out", "transition-timing-function: " + ringTiming);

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
