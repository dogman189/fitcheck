// Contract guard for the Combine view (wardrobe-combine Task 7). Locks:
// - #view-combine starts hidden; switching to it shows it and loads the
//   wardrobe list into checkboxes carrying data-garment-id
// - #combine-rate is disabled until >= 2 garments are checked, and the
//   selection lives in window.combineSelection, a Set of garment ids
// - the <2 gate is the handler, not just the disabled button: a forced
//   click below 2 warns "Select at least 2 garments." in the status and
//   makes no request (Review Focus #5, UI side)
// - >=2: POST /combine carries the selected ids; the result paints the
//   ring (dash sweep + band color), the value, the verdict, every
//   suggestion, and the engine note under the tips when present; the
//   status announces the rating
// - a backend error lands as a one-line capped status (the rateFile
//   pattern) and hides the result panel again
// - window.renderCombineResult(payload) paints a fixed payload at the DOM
//   level — no backend needed
//
// Same harness shape as smoke_wardrobe.js: hidden BrowserWindow, real page +
// preload, a relayed fake backend-ready port, and a stubbed window.fetch
// standing in for the backend — no network is touched.
//
// Usage: cd electron && ./node_modules/.bin/electron smoke_combine.js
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
    console.log("ok: combine view checks passed");
    app.exit(0);
  } else {
    console.error(`FAIL: ${failed.length}/${results.length} check(s) failed`);
    app.exit(1);
  }
}

timer = setTimeout(() => {
  console.error(`FAIL: smoke_combine timed out after ${TIMEOUT_MS} ms`);
  app.exit(1);
}, TIMEOUT_MS);

// Runs inside the page. Async: the flow checks drive switchView and await
// the stubbed /combine call. Returns [{name, pass, detail}].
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
  // "engine not ready" gate (a flake this harness hit in ~1 run in 5).
  let ready = false;
  for (let i = 0; i < 500 && !ready; i++) {
    ready = status.textContent.trim() !== STARTUP;
    if (!ready) await new Promise((r) => setTimeout(r, 20));
  }
  push(
    "the relayed fake port opens the combine gate",
    ready,
    ready ? "" : "status never left the startup message within 10s"
  );

  // --- static contract ------------------------------------------------------
  const byId = (id) => document.getElementById(id);
  const combineView = byId("view-combine");
  const rateBtn = byId("combine-rate");
  const itemsBox = byId("combine-items");
  const emptyEl = byId("combine-empty");
  const result = byId("combine-result");
  const ringFill = byId("combine-ring-fill");
  const ratingValue = byId("combine-rating-value");
  const ratingLabel = byId("combine-rating-label");
  const suggestions = byId("combine-suggestions");
  const noteEl = byId("combine-note");

  const haveAll =
    !!combineView && !!rateBtn && !!itemsBox && !!emptyEl && !!result &&
    !!ringFill && !!ratingValue && !!ratingLabel && !!suggestions && !!noteEl;
  push(
    "the combine section starts hidden with its full contract surface",
    haveAll && combineView.hidden && getComputedStyle(combineView).display === "none",
    haveAll ? "" : "a combine element is missing"
  );
  push("window.renderCombineResult is exposed", typeof window.renderCombineResult === "function");
  push("#combine-rate starts disabled", !!rateBtn && rateBtn.disabled === true);
  push(
    "window.combineSelection is a Set",
    window.combineSelection instanceof Set
  );

  if (!haveAll || typeof window.renderCombineResult !== "function") {
    push("combine flow checks", false, "prerequisite elements missing — flow checks skipped");
    return out;
  }

  // --- stubbed backend --------------------------------------------------------
  // GET /garments lists three garments (one unlabeled); POST /combine records
  // the ids it was called with and answers a fixed rules payload with a note.
  const items = [
    { id: 1, label: "Red shirt", has_embedding: false },
    { id: 2, label: "Blue jeans", has_embedding: false },
    { id: 3, label: null, has_embedding: false },
  ];
  const COMBINE_PAYLOAD = {
    score: 0.73,
    rating: 7,
    suggestions: ["Match the shoe to the pants", "Roll the sleeves once"],
    engine: "rules",
    note: "2 garment(s) lack embeddings — rated with color rules.",
  };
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
    return json({ items });
  };

  const settle = async (pred, ms) => {
    const budget = ms || 3000;
    for (let i = 0; i < budget / 20; i++) {
      if (pred()) return true;
      await new Promise((r) => setTimeout(r, 20));
    }
    return pred();
  };

  // --- switching to Combine loads the wardrobe into checkboxes ---------------
  const switched = window.switchView("combine");
  const loaded = await settle(() => itemsBox.children.length === 3);
  push(
    "switching to Combine shows the section and hides the others",
    switched === true && !combineView.hidden && getComputedStyle(combineView).display !== "none" &&
      byId("view-rate").hidden && byId("view-wardrobe").hidden,
    "view sections did not swap as expected"
  );
  const boxes = itemsBox.querySelectorAll('input[type="checkbox"]');
  push(
    "the wardrobe list loads into checkboxes carrying garment ids",
    loaded && boxes.length === 3 &&
      boxes[0].dataset.garmentId === "1" &&
      boxes[1].dataset.garmentId === "2" &&
      boxes[2].dataset.garmentId === "3" &&
      itemsBox.textContent.includes("Red shirt") &&
      itemsBox.textContent.includes("garment 3"),
    loaded ? "" : "checkboxes never landed within 3s — status: " + status.textContent
  );
  // A load that never landed must fail the run cleanly, not throw deeper in
  // the flow (an unguarded boxes[i] index hung the harness on a late relay).
  if (!loaded || boxes.length !== 3) {
    push("combine flow checks", false, "wardrobe never loaded — flow checks skipped");
    return out;
  }
  push("the empty state hides once garments exist", emptyEl.hidden === true);
  push(
    "loading the wardrobe updates the status line",
    loaded && !status.classList.contains("error") &&
      !status.textContent.includes(STARTUP),
    "status: " + status.textContent
  );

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
    window.combineSelection instanceof Set &&
      window.combineSelection.size === 2 &&
      window.combineSelection.has(1) &&
      window.combineSelection.has(2),
    "selection: " + JSON.stringify([...(window.combineSelection || [])])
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
    "the status announces the combine rating",
    rated && /Rated 7\\/10/.test(status.textContent),
    "status: " + status.textContent
  );

  // --- backend error: capped one-line status, panel hides ----------------------
  window.fetch = async () => ({
    ok: false,
    status: 500,
    json: async () => ({
      detail: ["combine died", "x".repeat(300), "last line"].join(String.fromCharCode(10)),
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

  // --- renderCombineResult paints a fixed payload, no backend ------------------
  window.renderCombineResult({
    score: 0.91,
    rating: 9,
    suggestions: ["Pair the belt with the boots", "Try a darker denim"],
    engine: "model",
    note: null,
  });
  const dash2 = parseFloat(String(ringFill.getAttribute("stroke-dasharray") || "0"));
  push(
    "renderCombineResult paints ring value and suggestions at the DOM level",
    ratingValue.textContent === "9" &&
      Math.abs(dash2 - (9 / 10) * CIRC) <= 1.5 &&
      ringFill.classList.contains("ring-green") &&
      suggestions.querySelectorAll("li").length === 2 &&
      result.hidden === false &&
      noteEl.hidden === true,
    "dash=" + dash2.toFixed(2) + " (want ~" + ((9 / 10) * CIRC).toFixed(2) + ")"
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

  // Relay a fake port so the combine readiness gate opens; the page stubs
  // fetch for every check, so nothing is ever fetched.
  win.webContents.send("backend-ready", 4321);

  const checks = await win.webContents.executeJavaScript(PAGE_SCRIPT);
  for (const c of checks) report(c.name, c.pass, c.detail);

  win.close();
  finish();
});
