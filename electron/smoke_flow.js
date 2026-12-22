// Regression guard for the rating pipeline's outcomes (renderer.js):
// - the dashed zone's cursor: pointer promised a click that no handler
//   delivered — clicking the zone must now open the picker (and the pick
//   button must stay a single-fire path)
// - the file-type rejection says what to do, without filler
// - a successful rating rides in the status line, the one element screen
//   readers reliably announce (the aria-live result panel reveals by
//   un-hiding, which is not announced everywhere)
// - an engine failure caps the raw detail (it can carry the backend's
//   multi-line stderr tail) and appends a next step
//
// The main process relays a fake backend-ready port so rateFile's readiness
// gate opens without spawning uvicorn; every check stubs window.fetch, so
// no network is touched. The picker call itself is stubbed on the input —
// a real click() would pop a native dialog mid-harness.
//
// Usage: cd electron && ./node_modules/.bin/electron smoke_flow.js
// (exit 0 = all checks pass, 1 = at least one failure)

const { app, BrowserWindow, ipcMain } = require("electron");

// renderer.js pulls the backend's state when the page boots; this harness
// runs no backend, so answer "pending" (the fake port relay below is what
// opens the gate the checks exercise).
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
    console.log("ok: rating flow checks passed");
    app.exit(0);
  } else {
    console.error(`FAIL: ${failed.length}/${results.length} check(s) failed`);
    app.exit(1);
  }
}

timer = setTimeout(() => {
  console.error(`FAIL: smoke_flow timed out after ${TIMEOUT_MS} ms`);
  app.exit(1);
}, TIMEOUT_MS);

// Runs inside the page. Async: the flow checks await rateFile() against a
// stubbed fetch. Returns [{name, pass, detail}] for every check.
const PAGE_SCRIPT = `
(async () => {
  const out = [];
  const push = (name, pass, detail) => out.push({ name: name, pass: pass, detail: detail });

  const status = document.getElementById("status");
  const zone = document.getElementById("dropzone");
  const btn = document.getElementById("pick");
  const input = document.getElementById("file-input");
  const result = document.getElementById("result");
  const suggestions = document.getElementById("suggestions");
  const realFetch = window.fetch;

  const jpeg = () =>
    new File([new Uint8Array([0xff, 0xd8, 0xff, 0xe0])], "outfit.jpg", { type: "image/jpeg" });

  // --- The dashed zone opens the picker on click ---------------------------
  // cursor: pointer promised this; before the handler existed, clicking the
  // zone did nothing. The zone handler must also not re-enter when the
  // picker's own click event bubbles back up from the hidden input.
  let inputClicks = 0;
  input.click = () => inputClicks++; // stand-in for the native picker
  zone.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  push(
    "clicking the dropzone opens the file picker",
    inputClicks === 1,
    "picker calls: " + inputClicks
  );
  inputClicks = 0;
  btn.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  push(
    "clicking the pick button is a single-fire path",
    inputClicks === 1,
    "picker calls: " + inputClicks
  );
  // What a real picker call does to the DOM: a click event on the input,
  // bubbling up through the zone. The zone handler must skip it.
  inputClicks = 0;
  input.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  push(
    "the picker's own click does not re-enter the zone handler",
    inputClicks === 0,
    "picker calls: " + inputClicks + " (re-entry would show 1)"
  );
  delete input.click; // back to the real (prototype) method

  // --- The backend-ready relay opens the rating gate -----------------------
  // Detection accepts either state: the relay may have landed before this
  // script started (status already says Ready) or arrive during the poll.
  // Looking only for "Ready" later in the script would race with the copy
  // checks below, which overwrite the status line. Compare the TRIMMED
  // text: the status markup wraps its sentence in source whitespace, so a
  // raw !== STARTUP is true from the first iteration and the check goes
  // vacuous (smoke_combine.js hit the same comparison as a flake).
  const STARTUP = "Starting the rating engine…";
  let ready = false;
  for (let i = 0; i < 100 && !ready; i++) {
    ready = status.textContent.trim() !== STARTUP;
    if (!ready) await new Promise((r) => setTimeout(r, 20));
  }
  push("backend-ready relay opens the rating gate", ready, ready ? "" : "status never changed from the startup message within 2s");

  // --- The type rejection is copy, not filler ------------------------------
  await window.rateFile(new File(["not an image"], "notes.txt", { type: "text/plain" }));
  push(
    "file-type rejection names the allowed types",
    status.textContent === "Choose a JPEG or PNG photo.",
    "status: " + JSON.stringify(status.textContent)
  );

  // --- Success carries the rating to the status line -----------------------
  if (ready) {
    window.fetch = async () => ({
      ok: true,
      json: async () => ({
        rating: 8,
        suggestions: ["Match the shoe to the outfit", "Loosen the outer layer"],
      }),
    });
    await window.rateFile(jpeg());
    window.fetch = realFetch;

    push(
      "success announces the rating in the status line",
      status.textContent.includes("Rated 8/10") && status.textContent.includes("Mostly coordinated"),
      "status: " + JSON.stringify(status.textContent)
    );
    push(
      "success reveals the result panel with every suggestion",
      result.hidden === false && suggestions.querySelectorAll("li").length === 2
    );

    // The stale cue goes with the photo: once the preview is up, the hint
    // text and the button that named it are both gone. The zone itself
    // still opens the picker, so the next photo is one click or one drop
    // away. Computed display, not just the attribute: author CSS must not
    // override [hidden] (the trap smoke_drop.js pins for #preview).
    push(
      "preview hides the choose-a-file button",
      btn.hidden === true && getComputedStyle(btn).display === "none",
      "hidden: " + btn.hidden + ", display: " + getComputedStyle(btn).display
    );

    // --- Failure is capped and actionable --------------------------------
    // The backend error path can carry a multi-line stderr tail (main.js
    // appends "Last output: ..."); the status line must stay one sentence:
    // detail capped, whitespace collapsed, next step appended. Gated on the
    // relay: with no port, rateFile stops at the readiness gate instead of
    // the catch path, and that message would fake-pass this check.
    window.fetch = async () => ({
      ok: false,
      status: 500,
      json: async () => ({
        detail: ["engine died", "x".repeat(300), "last line"].join(String.fromCharCode(10)),
      }),
    });
    await window.rateFile(jpeg());
    window.fetch = realFetch;
    const s = status.textContent;
    push(
      "engine failure caps the detail and says what to do next",
      s.length <= 180 && !s.includes(String.fromCharCode(10)) && /try again/i.test(s),
      "length " + s.length + ", starts: " + JSON.stringify(s.slice(0, 60))
    );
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

  // Relay a fake port so rateFile's readiness gate opens; the page stubs
  // fetch for every check, so nothing is ever fetched.
  win.webContents.send("backend-ready", 4321);

  const checks = await win.webContents.executeJavaScript(PAGE_SCRIPT);
  for (const c of checks) report(c.name, c.pass, c.detail);

  win.close();
  finish();
});
