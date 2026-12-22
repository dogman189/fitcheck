// Contract guard for the Outfit view (feature-additions Task 5). Locks:
// - #nav-outfit exists with aria-pressed + data-view="outfit"; clicking it
//   shows #view-outfit and hides the others; aria-pressed follows
// - with no garments (stubbed empty /garments), #outfit-empty is visible
//   (not silent), and #outfit-rate starts disabled
// - stubbed garments spanning categories render grouped rows: headings in
//   the fixed category order with "Other" last, tiles carrying
//   data-garment-id, the empty state hidden; wardrobe cards show a
//   category chip when the item has one
// - #garment-category exists with the five category options + Unspecified
// - selecting 2 tiles enables #outfit-rate; selecting <2 keeps it disabled
//   and the handler refuses without fetching (Review Focus #5);
//   window.outfitSelection reflects the checked ids as a Set
// - "Rate outfit" with 2 selected POSTs /combine with the ids and renders
//   rating + tips in #outfit-result; a failed combine lands in the status
//   as a capped error and hides the result panel again
// - window.renderCombineResult still paints the combine result — the
//   renderRatingResult extraction kept its contract (smoke_combine pins
//   the deep behavior; this harness re-pins the export)
//
// Same harness shape as smoke_combine.js: hidden BrowserWindow, real page +
// preload, a relayed fake backend-ready port, and a stubbed window.fetch
// standing in for the backend — no network is touched.
//
// Usage: cd electron && ./node_modules/.bin/electron smoke_outfit.js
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
    console.log("ok: outfit view checks passed");
    app.exit(0);
  } else {
    console.error(`FAIL: ${failed.length}/${results.length} check(s) failed`);
    app.exit(1);
  }
}

timer = setTimeout(() => {
  console.error(`FAIL: smoke_outfit timed out after ${TIMEOUT_MS} ms`);
  app.exit(1);
}, TIMEOUT_MS);

// Runs inside the page. Async: the flow checks drive the nav click and
// await the stubbed loads. Returns [{name, pass, detail}].
const PAGE_SCRIPT = `
(async () => {
  const out = [];
  const push = (name, pass, detail) => out.push({ name, pass, detail });

  const status = document.getElementById("status");
  const STARTUP = "Starting the rating engine…";
  const CIRC = 2 * Math.PI * 38; // same ring geometry renderer.js paints

  // Wait for the relayed fake port (the IPC may land before or just after
  // this script starts). Compare the TRIMMED text: the status markup wraps
  // its sentence in newlines and spaces, so a raw !== STARTUP is true from
  // the first iteration — the "wait" would never wait, and a relay that
  // lands after the script starts would race the loader into the
  // "engine not ready" gate.
  let ready = false;
  for (let i = 0; i < 500 && !ready; i++) {
    ready = status.textContent.trim() !== STARTUP;
    if (!ready) await new Promise((r) => setTimeout(r, 20));
  }
  push(
    "the relayed fake port opens the outfit gate",
    ready,
    ready ? "" : "status never left the startup message within 10s"
  );

  // --- static contract ------------------------------------------------------
  const byId = (id) => document.getElementById(id);
  const navBtn = byId("nav-outfit");
  const outfitView = byId("view-outfit");
  const rows = byId("outfit-rows");
  const emptyEl = byId("outfit-empty");
  const rateBtn = byId("outfit-rate");
  const result = byId("outfit-result");
  const ringFill = byId("outfit-ring-fill");
  const ratingValue = byId("outfit-rating-value");
  const ratingLabel = byId("outfit-rating-label");
  const suggestions = byId("outfit-suggestions");
  const noteEl = byId("outfit-note");
  const categorySel = byId("garment-category");

  const haveAll =
    !!navBtn && !!outfitView && !!rows && !!emptyEl && !!rateBtn &&
    !!result && !!ringFill && !!ratingValue && !!ratingLabel &&
    !!suggestions && !!noteEl && !!categorySel;
  push(
    "the outfit section starts hidden with its full contract surface",
    haveAll && outfitView.hidden && getComputedStyle(outfitView).display === "none",
    haveAll ? "" : "an outfit element is missing"
  );
  push(
    "#nav-outfit exists with aria-pressed and data-view",
    !!navBtn &&
      navBtn.hasAttribute("aria-pressed") &&
      navBtn.getAttribute("data-view") === "outfit"
  );
  push("#outfit-rate starts disabled", !!rateBtn && rateBtn.disabled === true);
  push("window.outfitSelection is a Set", window.outfitSelection instanceof Set);
  push(
    "the wardrobe toolbar offers the five categories plus Unspecified",
    !!categorySel &&
      categorySel.tagName === "SELECT" &&
      ["top", "bottom", "shoes", "outerwear", "accessory", ""].every(
        (v) => [...categorySel.options].some((o) => o.value === v)
      ) &&
      categorySel.options.length === 6,
    categorySel ? "options: " + [...categorySel.options].map((o) => o.value).join(",") : "missing"
  );
  push(
    "window.renderCombineResult is still exposed (extraction kept its contract)",
    typeof window.renderCombineResult === "function"
  );

  if (!haveAll || typeof window.renderCombineResult !== "function") {
    push("outfit flow checks", false, "prerequisite elements missing — flow checks skipped");
    return out;
  }

  // --- stubbed backend --------------------------------------------------------
  // GET /garments lists whatever garmentItems holds at call time (the
  // phases swap it between empty and a two-category spread); POST /combine
  // records the ids it was called with and answers a fixed rules payload
  // with a note.
  const items = [
    { id: 1, label: "Red tee", category: "top", has_embedding: false },
    { id: 2, label: "Blue jeans", category: "bottom", has_embedding: false },
    { id: 3, label: null, category: null, has_embedding: false },
  ];
  const COMBINE_PAYLOAD = {
    score: 0.66,
    rating: 7,
    suggestions: ["Match the shoe to the pants", "Roll the sleeves once"],
    engine: "rules",
    note: "2 garment(s) lack embeddings — rated with color rules.",
  };
  let garmentItems = [];
  let combineCalls = 0;
  let combineIds = null;
  const json = (body, code) =>
    new Response(JSON.stringify(body), {
      status: code || 200,
      headers: { "Content-Type": "application/json" },
    });
  window.fetch = async (url, opts) => {
    const u = String(url);
    const method = String((opts && opts.method) || "GET").toUpperCase();
    if (method === "POST" && u.includes("/combine")) {
      combineCalls++;
      combineIds = JSON.parse(opts.body).ids;
      return json(COMBINE_PAYLOAD);
    }
    return json({ items: garmentItems });
  };

  const settle = async (pred, ms) => {
    const budget = ms || 3000;
    for (let i = 0; i < budget / 20; i++) {
      if (pred()) return true;
      await new Promise((r) => setTimeout(r, 20));
    }
    return pred();
  };

  // --- the nav click opens the view; with no garments it says so ------------
  navBtn.click();
  const loadedEmpty = await settle(() => !outfitView.hidden && emptyEl.hidden === false);
  push(
    "clicking Outfit shows the section and hides the others",
    loadedEmpty &&
      !outfitView.hidden && getComputedStyle(outfitView).display !== "none" &&
      byId("view-rate").hidden && byId("view-wardrobe").hidden &&
      byId("view-combine").hidden && byId("view-history").hidden,
    loadedEmpty ? "" : "view sections did not swap as expected"
  );
  push("aria-pressed follows the active view", navBtn.getAttribute("aria-pressed") === "true" &&
    byId("nav-combine").getAttribute("aria-pressed") === "false");
  push(
    "the empty state is visible with no garments",
    loadedEmpty && emptyEl.hidden === false && rows.children.length === 0,
    loadedEmpty ? "" : "the empty load never landed"
  );

  // --- garments load into category-grouped tiles ------------------------------
  garmentItems = items;
  window.switchView("outfit");
  const loaded = await settle(() => rows.querySelectorAll('input[type="checkbox"]').length === 3);
  const boxes = rows.querySelectorAll('input[type="checkbox"]');
  push(
    "the wardrobe loads into selectable tiles carrying garment ids",
    loaded && boxes.length === 3 &&
      boxes[0].dataset.garmentId === "1" &&
      boxes[1].dataset.garmentId === "2" &&
      boxes[2].dataset.garmentId === "3" &&
      rows.textContent.includes("Red tee") &&
      rows.textContent.includes("Blue jeans"),
    loaded ? "" : "tiles never landed within 3s — status: " + status.textContent
  );
  push("the empty state hides once garments exist", emptyEl.hidden === true);
  const headings = Array.from(rows.querySelectorAll(".outfit-heading")).map((h) => h.textContent);
  push(
    "groups render in category order with Other last",
    JSON.stringify(headings) === JSON.stringify(["top", "bottom", "Other"]),
    "headings: " + JSON.stringify(headings)
  );

  // A load that never landed must fail the run cleanly, not throw deeper in
  // the flow.
  if (!loaded || boxes.length !== 3) {
    push("outfit flow checks", false, "wardrobe never loaded — flow checks skipped");
    return out;
  }

  // --- the <2 gate: button state AND the request block -----------------------
  push("the rate button is disabled with nothing checked", rateBtn.disabled === true);
  boxes[0].checked = true;
  boxes[0].dispatchEvent(new Event("change"));
  push("the rate button stays disabled with one checked", rateBtn.disabled === true);
  push(
    "one selected warns in the status line",
    /Select at least 2 garments/.test(status.textContent),
    "status: " + status.textContent
  );
  // The gate is the handler, not just the disabled button: force the button
  // on and click — below 2 it must warn and make no request at all.
  rateBtn.disabled = false;
  rateBtn.click();
  const gated = await settle(() => /Select at least 2 garments/.test(status.textContent));
  push(
    "rating below 2 makes no request — the handler gates, not just the button",
    gated && combineCalls === 0,
    "combine calls: " + combineCalls
  );

  // --- two checked: the button enables, the Set pins --------------------------
  boxes[1].checked = true;
  boxes[1].dispatchEvent(new Event("change"));
  push("the rate button enables at two checked", rateBtn.disabled === false);
  push(
    "the selection is a Set of garment ids",
    window.outfitSelection instanceof Set &&
      window.outfitSelection.size === 2 &&
      window.outfitSelection.has(1) &&
      window.outfitSelection.has(2),
    "selection: " + JSON.stringify([...(window.outfitSelection || [])])
  );
  push(
    "two selected readies the status line",
    /ready to rate/i.test(status.textContent),
    "status: " + status.textContent
  );

  // --- rate: POST /combine, render, announce ----------------------------------
  rateBtn.click();
  const rated = await settle(() => combineCalls === 1 && !result.hidden);
  const dash = parseFloat(String(ringFill.getAttribute("stroke-dasharray") || "0"));
  push(
    "rating POSTs the selection ids to /combine",
    rated && combineCalls === 1 && Array.isArray(combineIds) &&
      combineIds.length === 2 && combineIds.includes(1) && combineIds.includes(2),
    "ids: " + JSON.stringify(combineIds) + ", calls: " + combineCalls
  );
  push(
    "the result paints the ring value, band color, and verdict",
    rated && ratingValue.textContent === "7" &&
      Math.abs(dash - (7 / 10) * CIRC) <= 1.5 &&
      ringFill.classList.contains("ring-green") &&
      !ringFill.classList.contains("ring-amber") &&
      !ringFill.classList.contains("ring-red") &&
      ratingLabel.textContent.length > 0,
    "dash=" + dash.toFixed(2) + " (want ~" + ((7 / 10) * CIRC).toFixed(2) + "), class=" + ringFill.getAttribute("class")
  );
  push("every suggestion lands as a list row", rated && suggestions.querySelectorAll("li").length === 2);
  push(
    "the engine note shows under the tips when present",
    rated && !noteEl.hidden && noteEl.textContent === COMBINE_PAYLOAD.note,
    rated ? "" : "note missing or mismatched"
  );
  push(
    "the status announces the outfit rating",
    rated && /Rated 7\\/10/.test(status.textContent),
    "status: " + status.textContent
  );

  // --- backend error: capped one-line status, panel hides ----------------------
  window.fetch = async () => ({
    ok: false,
    status: 500,
    json: async () => ({
      detail: ["outfit died", "x".repeat(300), "last line"].join(String.fromCharCode(10)),
    }),
  });
  rateBtn.click();
  const errored = await settle(() => status.classList.contains("error"));
  const s = status.textContent;
  push(
    "a backend error lands capped and one-line in the status",
    errored && status.classList.contains("error") && s.length <= 180 &&
      !s.includes(String.fromCharCode(10)) && /try again/i.test(s),
    "length " + s.length + ", starts: " + JSON.stringify(s.slice(0, 60))
  );
  push("the failed rating hides the result panel again", result.hidden === true);

  // --- renderCombineResult still paints at the DOM level -----------------------
  window.renderCombineResult({
    score: 0.91,
    rating: 9,
    suggestions: ["Pair the belt with the boots", "Try a darker denim"],
    engine: "model",
    note: null,
  });
  push(
    "renderCombineResult still paints the combine result (extraction kept its contract)",
    byId("combine-rating-value").textContent === "9" &&
      byId("combine-result").hidden === false &&
      byId("combine-suggestions").querySelectorAll("li").length === 2 &&
      byId("combine-note").hidden === true
  );

  // --- wardrobe cards carry the category chip ---------------------------------
  // Last, on purpose: the chip check re-loads the wardrobe, which re-renders
  // the outfit tiles and clears this view's selection — running it mid-flow
  // would race the rate checks (the re-render can land while a request is
  // in flight and disable the rate button under the harness's feet). The
  // garments stub is restored first; the error phase replaced fetch.
  window.fetch = async () => json({ items });
  window.switchView("wardrobe");
  const chipsLanded = await settle(() => document.querySelectorAll("#garment-grid .garment-chip").length === 2);
  const chips = Array.from(document.querySelectorAll("#garment-grid .garment-chip"));
  push(
    "wardrobe cards show a category chip when the item has one",
    chipsLanded && chips.length === 2 &&
      chips[0].textContent === "top" && chips[1].textContent === "bottom",
    "chips: " + chips.map((c) => c.textContent).join(",")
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

  // Relay a fake port so the outfit readiness gate opens; the page stubs
  // fetch for every check, so nothing is ever fetched.
  win.webContents.send("backend-ready", 4321);

  const checks = await win.webContents.executeJavaScript(PAGE_SCRIPT);
  for (const c of checks) report(c.name, c.pass, c.detail);

  win.close();
  finish();
});
