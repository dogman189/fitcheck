// Contract guard for the History view (feature-additions Task 2). This
// harness locks:
// - #nav-history exists inside #view-nav with aria-pressed + data-view,
//   and the nav DOM order is append-only: the three original buttons
//   (nav-rate, nav-wardrobe, nav-combine) keep their positions and ids,
//   history comes after them (the smokes pin the originals by id)
// - clicking History shows #view-history, hides #view-rate, and
//   aria-pressed follows the active view
// - switching to History loads the journal: the empty state
//   (#history-empty) is visible with no entries and the status line
//   says so; one entry renders a card carrying data-history-id with a
//   blob: thumbnail (the CSP-safe image path), the rating number, the
//   date, and the tips; a remove (confirm stubbed) issues DELETE,
//   refreshes, and confirms in status
// - a failed load lands in the status line as an error — never silent
// - window.switchView("history") works (the same entry point the other
//   views hang off)
//
// Same harness shape as smoke_wardrobe.js: hidden BrowserWindow, real
// page + preload, a relayed fake backend-ready port, and a stubbed
// window.fetch standing in for the history API — no network is touched.
// confirm() blocks on a native dialog, so it is stubbed for the remove
// check.
//
// Usage: cd electron && ./node_modules/.bin/electron smoke_history.js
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
    console.log("ok: history view checks passed");
    app.exit(0);
  } else {
    console.error(`FAIL: ${failed.length}/${results.length} check(s) failed`);
    app.exit(1);
  }
}

timer = setTimeout(() => {
  console.error(`FAIL: smoke_history timed out after ${TIMEOUT_MS} ms`);
  app.exit(1);
}, TIMEOUT_MS);

// Runs inside the page. Async: the flow checks drive the nav button and
// await the stubbed history calls. Returns [{name, pass, detail}].
const PAGE_SCRIPT = `
(async () => {
  const out = [];
  const push = (name, pass, detail) => out.push({ name, pass, detail });

  const status = document.getElementById("status");
  const STARTUP = "Starting the rating engine…";

  // Wait for the relayed fake port (the IPC may land before or just after
  // this script starts; smoke_wardrobe handles the same race). Without it
  // the history gate stops at "not ready" and every flow check would fail.
  // Compare trimmed: the markup wraps the sentence in source whitespace,
  // so a raw !== STARTUP would be true from the first iteration.
  let ready = false;
  for (let i = 0; i < 100 && !ready; i++) {
    ready = status.textContent.trim() !== STARTUP;
    if (!ready) await new Promise((r) => setTimeout(r, 20));
  }
  push(
    "backend-ready relay opens the history gate",
    ready,
    ready ? "" : "status never left the startup message within 2s"
  );

  // --- static contract ------------------------------------------------------
  const byId = (id) => document.getElementById(id);
  const nav = byId("view-nav");
  const btnIds = ["nav-rate", "nav-wardrobe", "nav-combine", "nav-history", "nav-outfit"];
  const btns = btnIds.map(byId);
  const rateView = byId("view-rate");
  const historyView = byId("view-history");
  const grid = byId("history-grid");
  const emptyEl = byId("history-empty");

  const haveNav =
    !!nav &&
    btns.every((b) => b && nav.contains(b) && b.hasAttribute("aria-pressed") && b.hasAttribute("data-view"));
  // Append-only pin: the nav buttons in DOM order are the three originals
  // first, history then outfit after — the pre-existing smokes pin the
  // originals by id, so a reorder would break them.
  const navOrder = nav.querySelectorAll("button").length === btnIds.length &&
    Array.from(nav.querySelectorAll("button")).every((b, i) => b.id === btnIds[i]);
  push(
    "the five nav buttons exist inside #view-nav, originals first, with aria-pressed and data-view",
    haveNav && navOrder,
    haveNav ? (navOrder ? "" : "nav button order changed — the original three must keep their positions") : "#view-nav or a nav button is missing"
  );
  push(
    "Rate photo is the initially active view",
    haveNav &&
      btns[0].getAttribute("aria-pressed") === "true" &&
      btns[1].getAttribute("aria-pressed") === "false" &&
      btns[2].getAttribute("aria-pressed") === "false" &&
      btns[3].getAttribute("aria-pressed") === "false" &&
      btns[4].getAttribute("aria-pressed") === "false"
  );
  push(
    "history view starts hidden; rate is shown",
    !!rateView && !!historyView &&
    !rateView.hidden && historyView.hidden &&
    getComputedStyle(historyView).display === "none",
    "the history section is missing or not hidden as expected"
  );
  push(
    "history view exposes the grid and the empty state",
    !!grid && !!emptyEl && emptyEl.tagName === "P"
  );
  push("window.switchView is exposed", typeof window.switchView === "function");

  const drivable =
    haveNav && !!rateView && !!historyView && !!grid && !!emptyEl;
  if (!drivable) {
    push("history flow checks", false, "prerequisite elements missing — flow checks skipped");
    return out;
  }

  // --- stubbed history API ---------------------------------------------------
  // In-memory entries: GET /history lists, DELETE removes, and the image
  // endpoint answers with a real 1x1 PNG so the thumbnail lands as a blob:
  // URL — the CSP-safe pattern.
  const items = [];
  let deleteCalls = 0;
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
      deleteCalls++;
      const id = Number(u.split("/history/")[1].split("?")[0]);
      const idx = items.findIndex((it) => it.id === id);
      if (idx === -1) return json({ detail: "history entry not found" }, 404);
      items.splice(idx, 1);
      return json({ deleted: true });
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

  // --- switching to History with an empty journal -----------------------------
  btns[3].click();
  const emptyShown = await settle(() => /empty/i.test(status.textContent));
  push(
    "clicking History shows #view-history and hides #view-rate",
    !historyView.hidden && getComputedStyle(historyView).display !== "none" &&
      rateView.hidden && getComputedStyle(rateView).display === "none"
  );
  push(
    "aria-pressed follows the active view",
    btns[3].getAttribute("aria-pressed") === "true" &&
      btns[0].getAttribute("aria-pressed") === "false" &&
      btns[1].getAttribute("aria-pressed") === "false" &&
      btns[2].getAttribute("aria-pressed") === "false"
  );
  push(
    "the empty state is visible with no rated outfits",
    emptyShown && !emptyEl.hidden && getComputedStyle(emptyEl).display !== "none" &&
      grid.children.length === 0,
    emptyShown ? "" : "status never reached the empty state within 3s: " + status.textContent
  );
  push(
    "loading an empty journal updates the status line",
    emptyShown && !status.classList.contains("error"),
    "status: " + status.textContent
  );

  // --- an entry renders a full card -------------------------------------------
  items.push({
    id: 1,
    rating: 8,
    suggestions: ["Looks cohesive!"],
    created_at: "2026-12-20T12:00:00+00:00",
    has_photo: true,
  });
  btns[3].click();
  const carded = await settle(() => !!grid.querySelector("[data-history-id]"));
  const card = grid.querySelector("[data-history-id]");
  push(
    "a rated outfit renders a card carrying data-history-id",
    carded && !!card && card.dataset.historyId === "1",
    carded ? "" : "status/grid never settled: " + status.textContent
  );
  const thumb = grid.querySelector("img");
  const blobbed = await settle(() => !!thumb && thumb.src.startsWith("blob:") && !thumb.hidden);
  push(
    "the thumbnail lands as a blob: URL (the CSP-safe image path)",
    blobbed && !!thumb && thumb.src.startsWith("blob:") && !thumb.hidden,
    blobbed ? "" : thumb ? "src: " + thumb.getAttribute("src") : "no thumbnail element"
  );
  push(
    "the card shows the rating, the date, and the tips",
    !!card && card.textContent.includes("8/10") && /2026/.test(card.textContent) &&
      card.textContent.includes("Looks cohesive!"),
    card ? "card text: " + card.textContent : "no card"
  );
  push("the card carries a Remove button", !!card && !!card.querySelector("button"));
  push("the empty state hides once an entry exists", emptyEl.hidden === true);

  // --- remove: confirm() -> DELETE -> refresh -> status confirms --------------
  let confirmCalls = 0;
  window.confirm = () => {
    confirmCalls++;
    return true;
  };
  if (card) {
    const removeBtn = card.querySelector("button");
    removeBtn.click();
    const removed = await settle(() => /Removed/i.test(status.textContent) && grid.children.length === 0);
    push(
      "removing confirms first, then refreshes and confirms in the status",
      removed && confirmCalls === 1 && deleteCalls === 1 && grid.children.length === 0 && !emptyEl.hidden,
      removed ? "" : "status/grid never settled: " + status.textContent
    );
  } else {
    push("removing confirms first, then refreshes and confirms in the status", false, "no card to remove");
  }

  // --- a failed load is an error state, never silent --------------------------
  window.fetch = async () => {
    throw new Error("backend exploded");
  };
  btns[3].click();
  const errored = await settle(() => status.classList.contains("error"));
  push(
    "a failed history load lands in the status line as an error",
    errored && status.classList.contains("error") && /history/i.test(status.textContent),
    errored ? "" : "status never entered the error state within 3s: " + status.textContent
  );

  // --- window.switchView("history") is the same entry point -------------------
  const switched = window.switchView("history");
  push(
    "switchView('history') shows #view-history and hides the others",
    switched === true && !historyView.hidden && rateView.hidden &&
      btns[3].getAttribute("aria-pressed") === "true" && btns[0].getAttribute("aria-pressed") === "false"
  );
  window.switchView("rate");
  const unknown = window.switchView("nope");
  push(
    "switchView rejects unknown views without changing state",
    unknown === false && !rateView.hidden && historyView.hidden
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

  // Relay a fake port so the history readiness gate opens; the page stubs
  // fetch for every check, so nothing is ever fetched.
  win.webContents.send("backend-ready", 4321);

  const checks = await win.webContents.executeJavaScript(PAGE_SCRIPT);
  for (const c of checks) report(c.name, c.pass, c.detail);

  win.close();
  finish();
});
