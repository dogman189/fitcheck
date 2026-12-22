// Regression guard for the lost backend-ready push (the "stuck on
// Starting…" hang): main.js relays readiness exactly once, the moment
// uvicorn announces its port — but the renderer's listeners only exist
// after renderer.js runs. When the page loads slower than the backend
// starts, the push is dropped and the app sits on "Starting…" forever
// with a healthy engine behind it. Electron does not buffer IPC for
// listeners that are not registered yet, and nothing retries.
//
// The fix: the renderer pulls the backend's current state (backend-state
// IPC) when the page boots, so a lost push is recovered. This harness
// owns the state the page pulls — a plain object standing in for
// main.js's relay — and loads the real page + preload. No backend is
// spawned: the scenario is purely "the push was lost; the page must
// still open the gate".
//
// Usage: cd electron && ./node_modules/.bin/electron smoke_relay.js
// (exit 0 = both checks pass, 1 = at least one failure)

const { app, BrowserWindow, ipcMain } = require("electron");
const path = require("path");

const PAGE = path.join(__dirname, "renderer", "index.html");
const PRELOAD = path.join(__dirname, "preload.js");
const TIMEOUT_MS = Number(process.env.SMOKE_TIMEOUT_MS ?? 30000);
const STARTUP = "Starting the rating engine…";

// What main.js's relay would hold after the backend announced its state.
// The handler answers the page's boot pull with whatever is current.
let relayState = { status: "ready", port: 4321 };
ipcMain.handle("backend-state", () => relayState);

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
    console.log("ok: relay recovery checks passed");
    app.exit(0);
  } else {
    console.error(`FAIL: ${failed.length}/${results.length} check(s) failed`);
    app.exit(1);
  }
}

timer = setTimeout(() => {
  console.error(`FAIL: smoke_relay timed out after ${TIMEOUT_MS} ms`);
  app.exit(1);
}, TIMEOUT_MS);

// One scenario: the push is lost, the page boots after it, and the status
// line must still leave "Starting…". The send is intercepted so the loss
// is explicit rather than a buffering accident.
async function lostPushScenario(label, state, expect) {
  relayState = state;
  const win = new BrowserWindow({
    show: false,
    webPreferences: { preload: PRELOAD },
  });

  const realSend = win.webContents.send.bind(win.webContents);
  win.webContents.send = (channel, ...args) => {
    if (channel === "backend-ready" || channel === "backend-error") {
      return; // dropped: the renderer's listeners do not exist yet
    }
    realSend(channel, ...args);
  };
  win.webContents.send(
    state.status === "ready" ? "backend-ready" : "backend-error",
    state.status === "ready" ? state.port : state.message
  );

  await new Promise((resolve) => {
    win.webContents.once("did-finish-load", resolve);
    win.loadFile(PAGE);
  });

  // The page must recover the state by pulling, without any push arriving.
  // The HTML's startup text carries source indentation, so compare trimmed.
  let seen = null;
  for (let i = 0; i < 250; i++) {
    const text = (
      await win.webContents.executeJavaScript(
        'document.getElementById("status").textContent'
      )
    ).trim();
    if (text !== STARTUP) {
      seen = text;
      break;
    }
    await new Promise((r) => setTimeout(r, 20));
  }

  const pass = seen !== null && expect.test(seen);
  report(
    `${label}: a lost push is recovered by the boot pull`,
    pass,
    seen === null
      ? "status never changed from the startup message within 5s"
      : `status: ${JSON.stringify(seen.slice(0, 80))}`
  );
  win.close();
}

app.whenReady().then(async () => {
  await lostPushScenario(
    "ready",
    { status: "ready", port: 4321 },
    /Ready\. Drop a photo of your outfit\./
  );
  await lostPushScenario(
    "error",
    { status: "error", message: "backend died before ready" },
    /Rating engine unavailable: backend died before ready/
  );
  finish();
});
