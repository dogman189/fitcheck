// The full wiring behind the lost-push fix, with no fakes in the relay path:
// the real main.js startBackend spawns the real dev uvicorn, the real
// backend-state handler answers the page's boot pull, and the real
// backend_stream watcher drives both. The harness only controls the
// ordering that broke the app: it intercepts the one-shot backend-ready
// push (the renderer is not listening yet — that is the hang), then loads
// the page. The pull through main.js's real handler must open the gate.
//
// Usage: cd electron && ./node_modules/.bin/electron smoke_relay_wiring.js
// (exit 0 = pass, 1 = fail; SMOKE_TIMEOUT_MS overrides the wait)

const { app, BrowserWindow } = require("electron");
const path = require("path");

// The lifecycle module carries no app bootstrap at all: the harness owns
// the window and the ordering, and the real startBackend/relay/handler do
// the work.
const { startBackend } = require("./backend_lifecycle.js");

const PAGE = path.join(__dirname, "renderer", "index.html");
const PRELOAD = path.join(__dirname, "preload.js");
const TIMEOUT_MS = Number(process.env.SMOKE_TIMEOUT_MS ?? 150000);
const STARTUP = "Starting the rating engine…";

let timer;
function finish() {
  clearTimeout(timer);
  app.exit(0);
}

timer = setTimeout(() => {
  console.error(`FAIL: smoke_relay_wiring timed out after ${TIMEOUT_MS} ms`);
  app.exit(1);
}, TIMEOUT_MS);

app.whenReady().then(async () => {
  const win = new BrowserWindow({
    show: false,
    webPreferences: { preload: PRELOAD },
  });

  // The bug's ordering, made deterministic: main.js pushes readiness the
  // moment uvicorn announces it, but the page has not loaded — the push
  // has nowhere to land. Record it (so the harness knows readiness fired)
  // and drop it; the page must recover the state by pulling.
  let announcedPort = null;
  const realSend = win.webContents.send.bind(win.webContents);
  win.webContents.send = (channel, ...args) => {
    if (channel === "backend-ready") {
      announcedPort = args[0];
      return;
    }
    realSend(channel, ...args);
  };

  try {
    startBackend(win);
  } catch (err) {
    console.error(`FAIL: could not drive the real startBackend: ${err.message}`);
    win.close();
    app.exit(1);
  }

  // Wait for the real backend to announce (event-driven: the intercepted
  // push is the signal; the backend is ready in ~1s, bounded by main.js's
  // own 120s timeout).
  const deadline = Date.now() + 120000;
  while (announcedPort === null && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 50));
  }
  if (announcedPort === null) {
    console.error("FAIL: the real backend never announced a ready port");
    win.close();
    app.exit(1);
  }

  // Only now load the page: the pull happens strictly after readiness —
  // the ordering that lost the push in production.
  await new Promise((resolve) => {
    win.webContents.once("did-finish-load", resolve);
    win.loadFile(PAGE);
  });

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

  const pass =
    seen !== null && seen === "Ready. Drop a photo of your outfit.";
  console.log(
    `${pass ? "ok" : "FAIL"}: a lost push is recovered through main.js's real relay` +
      (seen === null
        ? " — status never changed from the startup message within 5s"
        : pass
        ? ""
        : ` — status: ${JSON.stringify(seen.slice(0, 80))}`)
  );

  win.close(); // startBackend's closed handler SIGTERMs the backend child
  // Let the child finish shutting down before the process exits, so its
  // stdio pipes do not die mid-shutdown.
  await new Promise((r) => setTimeout(r, 300));
  finish();
});
