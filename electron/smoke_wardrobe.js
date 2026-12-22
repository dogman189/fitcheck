// Contract guard for the Wardrobe view (wardrobe-combine Task 6). Task 7's
// Combine view is built on these same pins, so this harness locks:
// - #view-nav buttons carry aria-pressed and toggle it on click; the
//   #view-rate / #view-wardrobe / #view-combine sections swap hidden
//   accordingly (rate is the initial view)
// - switching to Wardrobe loads the list: the empty state (#garment-empty)
//   is visible with no garments; an add renders a card carrying
//   data-garment-id with a blob: thumbnail (the CSP-safe image path — a
//   direct http src would violate img-src 'self') and names it in the
//   status line; a remove (confirm stubbed) refreshes and confirms in status
// - a failed load lands in the status line as an error — never silent
// - #add-garment button + hidden #garment-input (jpeg/png) + #garment-label
//   exist
// - window.switchView is exposed (pinned like window.syncThemeToggle)
//
// Same harness shape as smoke_flow.js: hidden BrowserWindow, real page +
// preload, a relayed fake backend-ready port, and a stubbed window.fetch
// standing in for the wardrobe API — no network is touched. confirm() blocks
// on a native dialog, so it is stubbed for the remove check (smoke_flow
// stubs the native picker the same way).
//
// Usage: cd electron && ./node_modules/.bin/electron smoke_wardrobe.js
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
    console.log("ok: wardrobe view checks passed");
    app.exit(0);
  } else {
    console.error(`FAIL: ${failed.length}/${results.length} check(s) failed`);
    app.exit(1);
  }
}

timer = setTimeout(() => {
  console.error(`FAIL: smoke_wardrobe timed out after ${TIMEOUT_MS} ms`);
  app.exit(1);
}, TIMEOUT_MS);

// Runs inside the page. Async: the flow checks drive the nav buttons and
// await the stubbed wardrobe calls. Returns [{name, pass, detail}].
const PAGE_SCRIPT = `
(async () => {
  const out = [];
  const push = (name, pass, detail) => out.push({ name, pass, detail });

  const status = document.getElementById("status");
  const STARTUP = "Starting the rating engine…";

  // Wait for the relayed fake port (the IPC may land before or just after
  // this script starts; smoke_flow handles the same race). Without it the
  // wardrobe gate stops at "not ready" and every flow check would fail.
  // Compare trimmed: the markup wraps the sentence in source whitespace,
  // so a raw !== STARTUP would be true from the first iteration.
  let ready = false;
  for (let i = 0; i < 100 && !ready; i++) {
    ready = status.textContent.trim() !== STARTUP;
    if (!ready) await new Promise((r) => setTimeout(r, 20));
  }
  push(
    "backend-ready relay opens the wardrobe gate",
    ready,
    ready ? "" : "status never left the startup message within 2s"
  );

  // --- static contract ------------------------------------------------------
  const byId = (id) => document.getElementById(id);
  const nav = byId("view-nav");
  const btnIds = ["nav-rate", "nav-wardrobe", "nav-combine"];
  const btns = btnIds.map(byId);
  const rateView = byId("view-rate");
  const wardrobeView = byId("view-wardrobe");
  const combineView = byId("view-combine");
  const grid = byId("garment-grid");
  const emptyEl = byId("garment-empty");
  const addBtn = byId("add-garment");
  const garmentInput = byId("garment-input");
  const labelInput = byId("garment-label");

  const haveNav =
    !!nav &&
    btns.every((b) => b && nav.contains(b) && b.hasAttribute("aria-pressed") && b.hasAttribute("data-view"));
  push(
    "the three nav buttons exist inside #view-nav with aria-pressed and data-view",
    haveNav,
    haveNav ? "" : "#view-nav or a nav button is missing"
  );
  push(
    "Rate photo is the initially active view",
    haveNav &&
      btns[0].getAttribute("aria-pressed") === "true" &&
      btns[1].getAttribute("aria-pressed") === "false" &&
      btns[2].getAttribute("aria-pressed") === "false"
  );
  push(
    "rate shows; wardrobe and combine start hidden",
    !!rateView && !!wardrobeView && !!combineView &&
    !rateView.hidden && wardrobeView.hidden && combineView.hidden &&
    getComputedStyle(wardrobeView).display === "none" &&
    getComputedStyle(combineView).display === "none",
    "a view section is missing or not hidden as expected"
  );
  push(
    "wardrobe view exposes the grid, empty state, add button, label input, and hidden jpeg/png file input",
    !!grid && !!emptyEl && !!addBtn && !!labelInput && !!garmentInput &&
    addBtn.tagName === "BUTTON" && garmentInput.hidden &&
    garmentInput.accept.includes("image/jpeg") && garmentInput.accept.includes("image/png")
  );
  push("window.switchView is exposed", typeof window.switchView === "function");

  const drivable =
    haveNav && !!rateView && !!wardrobeView && !!combineView &&
    !!grid && !!emptyEl && !!addBtn && !!garmentInput && !!labelInput;
  if (!drivable) {
    push("wardrobe flow checks", false, "prerequisite elements missing — flow checks skipped");
    return out;
  }

  // --- stubbed wardrobe API -------------------------------------------------
  // In-memory items: GET /garments lists, POST /garments captures one,
  // DELETE removes, and the image endpoint answers with a real 1x1 PNG so
  // the thumbnail lands as a blob: URL — the CSP-safe pattern.
  const items = [];
  let nextId = 1;
  const PNG = Uint8Array.from(
    atob("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg=="),
    (c) => c.charCodeAt(0)
  );
  const json = (body, code) =>
    new Response(JSON.stringify(body), {
      status: code || 200,
      headers: { "Content-Type": "application/json" },
    });
  window.fetch = async (url, opts) => {
    const u = String(url);
    const method = String((opts && opts.method) || "GET").toUpperCase();
    if (u.includes("/image")) {
      return new Response(PNG, { status: 200, headers: { "Content-Type": "image/png" } });
    }
    if (method === "DELETE") {
      const id = Number(u.split("/garments/")[1].split("?")[0]);
      const idx = items.findIndex((it) => it.id === id);
      if (idx === -1) return json({ detail: "garment not found" }, 404);
      items.splice(idx, 1);
      return json({ deleted: true });
    }
    if (method === "POST") {
      const file = opts.body.get("image");
      const item = { id: nextId++, label: opts.body.get("label") || file.name, has_embedding: false };
      items.push(item);
      return json({ item, note: null });
    }
    return json({ items: items.slice() });
  };

  const settle = async (pred, ms) => {
    const budget = ms || 3000;
    for (let i = 0; i < budget / 20; i++) {
      if (pred()) return true;
      await new Promise((r) => setTimeout(r, 20));
    }
    return pred();
  };

  // --- switching to Wardrobe shows the empty state ---------------------------
  btns[1].click();
  const emptyShown = await settle(() => /empty/i.test(status.textContent));
  push(
    "clicking Wardrobe shows #view-wardrobe and hides #view-rate",
    !wardrobeView.hidden && getComputedStyle(wardrobeView).display !== "none" &&
      rateView.hidden && getComputedStyle(rateView).display === "none"
  );
  push(
    "aria-pressed follows the active view",
    btns[1].getAttribute("aria-pressed") === "true" &&
      btns[0].getAttribute("aria-pressed") === "false" &&
      btns[2].getAttribute("aria-pressed") === "false"
  );
  push(
    "the empty state is visible with no garments",
    emptyShown && !emptyEl.hidden && getComputedStyle(emptyEl).display !== "none" &&
      grid.children.length === 0,
    emptyShown ? "" : "status never reached the empty state within 3s: " + status.textContent
  );
  push(
    "loading an empty wardrobe updates the status line",
    emptyShown && !status.classList.contains("error"),
    "status: " + status.textContent
  );

  // --- add: card with data-garment-id, blob: thumbnail, status names it ------
  labelInput.value = "Red shirt";
  const dt = new DataTransfer();
  dt.items.add(new File([new Uint8Array([0xff, 0xd8, 0xff, 0xe0])], "shot.jpg", { type: "image/jpeg" }));
  garmentInput.files = dt.files;
  garmentInput.dispatchEvent(new Event("change"));
  const added = await settle(() => /Added/i.test(status.textContent));
  const card = grid.querySelector("[data-garment-id]");
  push(
    "adding a garment renders a card carrying data-garment-id",
    added && !!card && card.dataset.garmentId === "1",
    added ? "" : "status never reached the added state within 3s: " + status.textContent
  );
  push(
    "the card shows the label and a remove button",
    !!card && card.textContent.includes("Red shirt") && !!card.querySelector("button")
  );
  const thumb = grid.querySelector("img");
  const blobbed = await settle(() => !!thumb && thumb.src.startsWith("blob:") && !thumb.hidden);
  push(
    "the thumbnail lands as a blob: URL (the CSP-safe image path)",
    blobbed && !!thumb && thumb.src.startsWith("blob:") && !thumb.hidden,
    blobbed ? "" : thumb ? "src: " + thumb.getAttribute("src") : "no thumbnail element"
  );
  push(
    "the status line names the added garment",
    added && status.textContent.includes("Red shirt"),
    "status: " + status.textContent
  );
  push("the empty state hides once a garment exists", emptyEl.hidden === true);

  // --- remove: confirm() -> DELETE -> refresh -> status confirms -------------
  let confirmCalls = 0;
  window.confirm = () => {
    confirmCalls++;
    return true;
  };
  const removeBtn = card.querySelector("button");
  removeBtn.click();
  const removed = await settle(() => /Removed/i.test(status.textContent) && grid.children.length === 0);
  push(
    "removing confirms first, then refreshes and confirms in the status",
    removed && confirmCalls === 1 && grid.children.length === 0 && !emptyEl.hidden,
    removed ? "" : "status/grid never settled: " + status.textContent
  );

  // --- a failed load is an error state, never silent -------------------------
  window.fetch = async () => {
    throw new Error("backend exploded");
  };
  btns[0].click();
  btns[1].click();
  const errored = await settle(() => status.classList.contains("error"));
  push(
    "a failed wardrobe load lands in the status line as an error",
    errored && status.classList.contains("error") && /wardrobe/i.test(status.textContent),
    errored ? "" : "status never entered the error state within 3s: " + status.textContent
  );

  // --- window.switchView is the Task 7 entry point ---------------------------
  const switched = window.switchView("combine");
  push(
    "switchView('combine') shows #view-combine and hides the others",
    switched === true && !combineView.hidden && rateView.hidden && wardrobeView.hidden &&
      btns[2].getAttribute("aria-pressed") === "true" && btns[0].getAttribute("aria-pressed") === "false"
  );
  window.switchView("rate");
  const unknown = window.switchView("nope");
  push(
    "switchView rejects unknown views without changing state",
    unknown === false && !rateView.hidden && wardrobeView.hidden && combineView.hidden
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

  // Relay a fake port so the wardrobe readiness gate opens; the page stubs
  // fetch for every check, so nothing is ever fetched.
  win.webContents.send("backend-ready", 4321);

  const checks = await win.webContents.executeJavaScript(PAGE_SCRIPT);
  for (const c of checks) report(c.name, c.pass, c.detail);

  win.close();
  finish();
});
