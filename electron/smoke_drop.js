// Regression guard for the drag-and-drop bug: the renderer used to opt into
// drops only on the small #dropzone element. A photo dropped anywhere else
// in the window was never preventDefault()ed, so Chromium applied its
// default file-drop handling (the window opens/navigates to the file and the
// app UI disappears), and the hover highlight flickered off whenever the
// drag moved over the dropzone's own child elements.
//
// This harness loads the real renderer page (same file + preload the app
// uses) in a hidden window and dispatches synthetic drag events at the
// window level, the dropzone, and the zone's children.
//
// Usage: cd electron && ./node_modules/.bin/electron smoke_drop.js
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
    console.log("ok: drag-and-drop regression checks passed");
    app.exit(0);
  } else {
    console.error(`FAIL: ${failed.length}/${results.length} check(s) failed`);
    app.exit(1);
  }
}

timer = setTimeout(() => {
  console.error(`FAIL: smoke_drop timed out after ${TIMEOUT_MS} ms`);
  app.exit(1);
}, TIMEOUT_MS);

// Runs inside the page. Returns [{name, pass, detail}] for every check.
const PAGE_SCRIPT = `
(() => {
  const out = [];
  const status = document.getElementById("status");
  const zone = document.getElementById("dropzone");
  const btn = document.getElementById("pick");

  // --- The hidden attribute actually hides --------------------------------
  // Author CSS must not override the [hidden] UA rule: a hidden <img> with
  // display: block paints a broken-image icon in the idle UI. Checked before
  // any drop can change state.
  const preview = document.getElementById("preview");
  const result = document.getElementById("result");
  out.push({
    name: "hidden preview stays hidden",
    pass: preview.hidden && getComputedStyle(preview).display === "none",
    detail: "computed display: " + getComputedStyle(preview).display,
  });
  out.push({
    name: "hidden result panel stays hidden",
    pass: result.hidden && getComputedStyle(result).display === "none",
    detail: "computed display: " + getComputedStyle(result).display,
  });

  // --- Window-level drop handling ---------------------------------------
  // A dragover outside the dropzone must be prevented, otherwise Chromium
  // keeps its default "open the dropped file" behavior for the whole window
  // and the drop never reaches the app.
  const over = new DragEvent("dragover", { bubbles: true, cancelable: true });
  document.querySelector("h1").dispatchEvent(over);
  out.push({
    name: "dragover outside the dropzone is prevented",
    pass: over.defaultPrevented,
  });

  // Drops a JPEG file at target and reports whether the app both prevented
  // the default (window must not open the file) and reacted (rateFile ran:
  // the status line moved off the sentinel we just set).
  const dropAt = (target) => {
    status.textContent = "BASELINE";
    const dt = new DataTransfer();
    dt.items.add(
      new File([new Uint8Array([0xff, 0xd8, 0xff, 0xc0, 0x0d])], "outfit.jpg", {
        type: "image/jpeg",
      })
    );
    const ev = new DragEvent("drop", {
      bubbles: true,
      cancelable: true,
      dataTransfer: dt,
    });
    target.dispatchEvent(ev);
    return { prevented: ev.defaultPrevented, reacted: status.textContent !== "BASELINE" };
  };

  // A photo dropped on the window background (not the dashed box) must be
  // claimed and handled by the app — never eaten by the window.
  const bg = dropAt(document.body);
  out.push({
    name: "drop on the window background is claimed and rated",
    pass: bg.prevented && bg.reacted,
    detail: bg.prevented ? (bg.reacted ? "" : "app did not react to the file") : "default not prevented",
  });

  // The documented drop target must keep working.
  const zoneDrop = dropAt(zone);
  out.push({
    name: "drop on the dropzone is claimed and rated",
    pass: zoneDrop.prevented && zoneDrop.reacted,
    detail: zoneDrop.prevented ? (zoneDrop.reacted ? "" : "app did not react to the file") : "default not prevented",
  });

  // A drop must clear the highlight even though no dragleave follows it
  // (no stuck glow after dropping).
  zone.dispatchEvent(new DragEvent("dragenter", { bubbles: true, cancelable: true }));
  dropAt(zone);
  out.push({
    name: "drop clears the highlight",
    pass: !zone.classList.contains("hover"),
  });

  // --- Highlight stability ------------------------------------------------
  // dragleave fires when the drag moves between the dropzone's own children
  // (label, button, preview). Toggling .hover off on every dragleave makes
  // the target look dead mid-drag; it must survive while still inside.
  zone.dispatchEvent(new DragEvent("dragenter", { bubbles: true, cancelable: true }));
  out.push({
    name: "dragenter on the dropzone highlights it",
    pass: zone.classList.contains("hover"),
  });

  zone.dispatchEvent(
    new DragEvent("dragleave", { bubbles: true, cancelable: true, relatedTarget: btn })
  );
  out.push({
    name: "highlight survives moving onto a child element",
    pass: zone.classList.contains("hover"),
  });

  btn.dispatchEvent(new DragEvent("dragenter", { bubbles: true, cancelable: true }));
  out.push({
    name: "dragenter bubbling from a child keeps the highlight",
    pass: zone.classList.contains("hover"),
  });

  // Leaving the zone for real must clear the highlight (no stuck glow).
  zone.dispatchEvent(
    new DragEvent("dragleave", { bubbles: true, cancelable: true, relatedTarget: document.body })
  );
  out.push({
    name: "highlight clears when the drag leaves the zone",
    pass: !zone.classList.contains("hover"),
  });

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
