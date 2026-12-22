// Fitcheck renderer: photo upload -> POST /rate -> rating + suggestions.
// The backend lifecycle lives in the main process; we only learn the port
// and render what comes back. Backend unreachable -> clear error state
// (Review Focus #5), never a silent hang.

const statusEl = document.getElementById("status");
const dropzone = document.getElementById("dropzone");
const dropHint = document.getElementById("drop-hint");
const fileInput = document.getElementById("file-input");
const pickBtn = document.getElementById("pick");
const preview = document.getElementById("preview");
const resultEl = document.getElementById("result");
const ratingEl = document.getElementById("rating-value");
const labelEl = document.getElementById("rating-label");
const suggestionsEl = document.getElementById("suggestions");
const ringFill = document.getElementById("ring-fill");
const themeToggleBtn = document.getElementById("theme-toggle");

let port = null;
let busy = false;

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle("error", isError);
}

function ratingLabel(r) {
  if (r <= 2) return "Not coordinated — the pieces fight each other.";
  if (r <= 5) return "Partially coordinated — a few clashes to fix.";
  if (r <= 8) return "Mostly coordinated — small tweaks would help.";
  return "Strongly coordinated — these pieces go together.";
}

// Ring geometry: the SVG circle sits at r=38 in a 96x96 viewBox, so a full
// score sweeps 2*PI*38 of dash and nothing. Colors follow the score bands
// (same boundaries as ratingLabel): <=2 red, 3-5 amber, >=6 green.
const CIRC = 2 * Math.PI * 38;

// Paints one ring's fill for a 0-10 rating: the dash sweep plus the band
// color class. Both views call it with their own svg ids — the rate view
// through renderRating (smoke_theme.js pins that path), the combine view
// directly — so the fill math lives in exactly one place.
function renderRing(fillEl, r) {
  fillEl.setAttribute(
    "stroke-dasharray",
    ((r / 10) * CIRC).toFixed(2) + " " + CIRC.toFixed(2)
  );
  fillEl.classList.remove("ring-green", "ring-amber", "ring-red");
  fillEl.classList.add(r <= 2 ? "ring-red" : r <= 5 ? "ring-amber" : "ring-green");
}

function renderRating(r) {
  renderRing(ringFill, r);
  ratingEl.textContent = String(r);
  labelEl.textContent = ratingLabel(r);
}

window.fitcheck.onBackendReady((p) => {
  port = p;
  setStatus("Ready. Drop a photo of your outfit.");
});

window.fitcheck.onBackendError((msg) => {
  port = null;
  setStatus(`Rating engine unavailable: ${msg}`, true);
});

// The backend can announce readiness before this script runs (slow page
// load): the one-shot push is lost in that window, and the app would sit
// on "Starting…" forever with a healthy engine behind it. Ask the main
// process for the current state on boot; the listeners above still catch
// anything that arrives later.
window.fitcheck.backendState().then((state) => {
  if (state.status === "ready") {
    port = state.port;
    setStatus("Ready. Drop a photo of your outfit.");
  } else if (state.status === "error") {
    port = null;
    setStatus(`Rating engine unavailable: ${state.message}`, true);
  }
});

async function rateFile(file) {
  if (!file || busy) return;

  if (!/^image\/(jpeg|png)$/.test(file.type)) {
    setStatus("Choose a JPEG or PNG photo.", true);
    return;
  }
  if (port === null) {
    setStatus("Rating engine is not ready yet — try again in a moment.", true);
    return;
  }

  busy = true;
  setStatus("Rating your outfit…");
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  // The photo is in the zone now: the "drag & drop a photo" cue beside it is
  // stale, so it goes — and with it the button that named the cue's other
  // half. The zone itself still opens the picker, so the next photo is one
  // click or one drop away.
  dropHint.hidden = true;
  pickBtn.hidden = true;

  const form = new FormData();
  form.append("image", file);

  try {
    statusEl.classList.add("busy"); // pulse while the engine is thinking
    const res = await fetch(`http://127.0.0.1:${port}/rate`, {
      method: "POST",
      body: form,
    });
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      throw new Error((body && body.detail) || `HTTP ${res.status}`);
    }
    const b = await res.json();
    renderRating(b.rating);
    suggestionsEl.textContent = "";
    for (const tip of b.suggestions) {
      const li = document.createElement("li");
      li.textContent = tip;
      suggestionsEl.appendChild(li);
    }
    resultEl.hidden = false;
    // The rating is the app's primary output. The aria-live result panel
    // reveals by un-hiding, which screen readers do not reliably announce;
    // the status line (role="status") is announced everywhere, so the score
    // and verdict ride there too.
    setStatus(`Rated ${b.rating}/10. ${ratingLabel(b.rating)} Drop another photo whenever you like.`);
  } catch (err) {
    resultEl.hidden = true;
    // err.message can carry the backend's multi-line stderr tail (main.js
    // appends "Last output: ..."), which reads as a run-on in the status
    // line. Collapse it to one line, cap the detail, and name a next step.
    const detail = String(err.message).replace(/\s+/g, " ").trim();
    const capped = detail.length > 120 ? detail.slice(0, 119).trimEnd() + "…" : detail;
    setStatus(`Could not rate: ${capped} — try again, or drop a different photo.`, true);
  } finally {
    statusEl.classList.remove("busy");
    busy = false;
  }
}

pickBtn.addEventListener("click", () => fileInput.click());

// Clicking the dashed zone opens the picker too: cursor: pointer promised
// this, but no handler delivered it. Clicks landing on the button or the
// hidden input are skipped — the button owns its own click, and the picker
// call's own event bubbling back up must not re-enter this handler.
dropzone.addEventListener("click", (e) => {
  if (e.target.closest("button, input")) return;
  fileInput.click();
});

fileInput.addEventListener("change", () => rateFile(fileInput.files[0]));

// Drag & drop: claim every drag at the document level. Without preventDefault()
// on dragover/drop for the whole document, Chromium keeps its default "open
// the dropped file" handling — the window navigates to the photo and the app
// UI disappears. Any file dropped anywhere in the window is routed to the
// rating pipeline; the dropzone is just where the highlight lives.
document.addEventListener("dragover", (e) => {
  e.preventDefault();
});
document.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("hover");
  const file = e.dataTransfer && e.dataTransfer.files[0];
  if (file) rateFile(file);
});

// Highlight only while the drag is over the dropzone. dragleave also fires
// when the pointer moves onto the zone's own children (label, button,
// preview), so keep the highlight unless the drag truly left the zone.
dropzone.addEventListener("dragenter", (e) => {
  e.preventDefault();
  dropzone.classList.add("hover");
});
dropzone.addEventListener("dragleave", (e) => {
  if (e.relatedTarget && dropzone.contains(e.relatedTarget)) return;
  dropzone.classList.remove("hover");
});

// Theme switch: the in-window control flips light/dark and remembers the
// choice. theme.js owns resolution, persistence, and the follow-system rule.
themeToggleBtn.addEventListener("click", () => {
  window.fitcheckTheme.toggleTheme();
});

// theme.js ran in <head>, before this button existed, so its startup apply()
// skipped the aria-checked mirror: a light launch kept the markup default and
// announced "Dark mode: on" to screen readers while painting light (WCAG 4.1.2).
// Sync once now that the markup has landed; later flips and system changes
// re-sync through applyTheme. Exposed globally for the smoke harness to pin.
window.syncThemeToggle = window.fitcheckTheme.syncThemeToggle;
window.syncThemeToggle();

// --- views: nav ------------------------------------------------------------
// Nav buttons toggle which section is visible; the active button carries
// aria-pressed. switchView is the entry point the Combine view (Task 7) hangs
// off, exposed globally for the smoke harness the same way syncThemeToggle is.
const viewSections = {
  rate: document.getElementById("view-rate"),
  wardrobe: document.getElementById("view-wardrobe"),
  combine: document.getElementById("view-combine"),
  history: document.getElementById("view-history"),
  outfit: document.getElementById("view-outfit"),
};
const viewButtons = {
  rate: document.getElementById("nav-rate"),
  wardrobe: document.getElementById("nav-wardrobe"),
  combine: document.getElementById("nav-combine"),
  history: document.getElementById("nav-history"),
  outfit: document.getElementById("nav-outfit"),
};
// A loader runs when its view is switched to, so the view never shows stale
// data on arrival (the wardrobe list loads; Combine reloads it into
// checkboxes so the selection can never outlive the garments it names;
// History reloads the journal; Outfit reloads it grouped by category).
const viewLoaders = { wardrobe: loadGarments, combine: loadCombineItems, history: loadHistory, outfit: loadOutfitItems };

function switchView(name) {
  const section = viewSections[name];
  if (!section) return false;
  for (const key of Object.keys(viewSections)) {
    const active = key === name;
    viewSections[key].hidden = !active;
    viewButtons[key].setAttribute("aria-pressed", String(active));
  }
  const loader = viewLoaders[name];
  if (loader) loader();
  return true;
}
window.switchView = switchView;

for (const name of Object.keys(viewButtons)) {
  viewButtons[name].addEventListener("click", () => switchView(name));
}

// --- wardrobe ---------------------------------------------------------------
const garmentGrid = document.getElementById("garment-grid");
const garmentEmpty = document.getElementById("garment-empty");
const addGarmentBtn = document.getElementById("add-garment");
const garmentInput = document.getElementById("garment-input");
const garmentLabel = document.getElementById("garment-label");
const garmentCategory = document.getElementById("garment-category");

let wardrobeBusy = false;
let thumbGen = 0;
const thumbUrls = []; // blob: URLs, revoked on the next render

// Same capping the rate path applies to backend details: they can carry a
// multi-line stderr tail that reads as a run-on in the status line.
function cappedDetail(message) {
  const detail = String(message).replace(/\s+/g, " ").trim();
  return detail.length > 120 ? detail.slice(0, 119).trimEnd() + "…" : detail;
}

function engineNotReady() {
  setStatus("Rating engine is not ready yet — try again in a moment.", true);
}

async function loadGarments() {
  if (port === null) {
    engineNotReady();
    return;
  }
  setStatus("Loading your wardrobe…");
  try {
    const res = await fetch(`http://127.0.0.1:${port}/garments`);
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      throw new Error((body && body.detail) || `HTTP ${res.status}`);
    }
    const b = await res.json();
    renderGarments(b.items);
    const n = b.items.length;
    setStatus(
      n === 0
        ? "Your wardrobe is empty — add a garment to get started."
        : `Your wardrobe holds ${n} ${n === 1 ? "garment" : "garments"}. Add or remove any time.`
    );
  } catch (err) {
    setStatus(`Could not load the wardrobe: ${cappedDetail(err.message)} — try again.`, true);
  }
}

function renderGarments(items) {
  // Bump the generation and revoke last render's thumbnails, so in-flight
  // fetches from a previous render land nowhere (their URL is revoked the
  // moment it arrives).
  thumbGen += 1;
  const gen = thumbGen;
  for (const url of thumbUrls) URL.revokeObjectURL(url);
  thumbUrls.length = 0;
  garmentGrid.replaceChildren();
  garmentEmpty.hidden = items.length > 0;
  for (const item of items) {
    const card = document.createElement("div");
    card.className = "garment-card";
    card.dataset.garmentId = item.id;
    const thumb = document.createElement("img");
    thumb.className = "garment-thumb";
    thumb.alt = `${item.label || `garment ${item.id}`} cutout`;
    thumb.hidden = true; // until the blob lands; a src-less img paints a broken icon
    const noPreview = document.createElement("p");
    noPreview.className = "garment-no-preview";
    noPreview.textContent = "preview unavailable";
    noPreview.hidden = true;
    const labelEl = document.createElement("p");
    labelEl.className = "garment-label";
    labelEl.textContent = item.label || `garment ${item.id}`;
    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "garment-remove";
    removeBtn.textContent = "Remove";
    removeBtn.addEventListener("click", () => deleteGarment(item));
    card.append(thumb, noPreview, labelEl);
    // The category chip rides under the label only when the garment carries
    // one — the exception gets the chip, the default gets nothing.
    if (item.category) {
      const chip = document.createElement("span");
      chip.className = "garment-chip";
      chip.textContent = item.category;
      card.appendChild(chip);
    }
    card.appendChild(removeBtn);
    garmentGrid.appendChild(card);
    loadThumb(`http://127.0.0.1:${port}/garments/${item.id}/image?kind=cutout`, thumb, noPreview, gen);
  }
}

// Thumbnails go through fetch -> blob -> object URL: CSP's img-src is 'self'
// and blob:, so a direct http://127.0.0.1 src would be blocked. The first
// argument is the full endpoint URL — each view builds its own.
async function loadThumb(url, imgEl, noPreviewEl, gen) {
  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    const blobUrl = URL.createObjectURL(blob);
    if (gen !== thumbGen) {
      URL.revokeObjectURL(blobUrl); // a newer render replaced this card
      return;
    }
    thumbUrls.push(blobUrl);
    imgEl.src = blobUrl;
    imgEl.hidden = false;
  } catch {
    if (gen === thumbGen) noPreviewEl.hidden = false;
  }
}

async function addGarment(file) {
  if (!file || wardrobeBusy) return;
  if (!/^image\/(jpeg|png)$/.test(file.type)) {
    setStatus("Choose a JPEG or PNG garment photo.", true);
    return;
  }
  if (port === null) {
    engineNotReady();
    return;
  }
  wardrobeBusy = true;
  const form = new FormData();
  form.append("image", file);
  const label = garmentLabel.value.trim();
  if (label) form.append("label", label);
  // The toolbar selector rides along when set (the store normalizes unknown
  // values to None, so a stale value never breaks the add).
  const category = garmentCategory.value;
  if (category) form.append("category", category);
  setStatus("Capturing garment photo…");
  statusEl.classList.add("busy"); // pulse while capture runs (same pattern as /rate)
  try {
    const res = await fetch(`http://127.0.0.1:${port}/garments`, { method: "POST", body: form });
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      throw new Error((body && body.detail) || `HTTP ${res.status}`);
    }
    const b = await res.json();
    await loadGarments();
    const name = (b.item && b.item.label) || file.name;
    setStatus(`Added “${name}” to your wardrobe.${b.note ? ` ${b.note}` : ""}`);
  } catch (err) {
    setStatus(`Could not add the garment: ${cappedDetail(err.message)} — try again.`, true);
  } finally {
    statusEl.classList.remove("busy");
    wardrobeBusy = false;
  }
}

async function deleteGarment(item) {
  if (wardrobeBusy) return;
  if (port === null) {
    engineNotReady();
    return;
  }
  const name = item.label || `garment ${item.id}`;
  if (!confirm(`Remove “${name}” from your wardrobe?`)) return;
  wardrobeBusy = true;
  setStatus(`Removing “${name}”…`);
  try {
    const res = await fetch(`http://127.0.0.1:${port}/garments/${item.id}`, { method: "DELETE" });
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      throw new Error((body && body.detail) || `HTTP ${res.status}`);
    }
    await loadGarments();
    setStatus(`Removed “${name}” from your wardrobe.`);
  } catch (err) {
    setStatus(`Could not remove “${name}”: ${cappedDetail(err.message)} — try again.`, true);
  } finally {
    wardrobeBusy = false;
  }
}

addGarmentBtn.addEventListener("click", () => garmentInput.click());
garmentInput.addEventListener("change", () => addGarment(garmentInput.files[0]));

// --- history ------------------------------------------------------------------
const historyGrid = document.getElementById("history-grid");
const historyEmpty = document.getElementById("history-empty");

async function loadHistory() {
  if (port === null) {
    engineNotReady();
    return;
  }
  setStatus("Loading your journal…");
  try {
    const res = await fetch(`http://127.0.0.1:${port}/history`);
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      throw new Error((body && body.detail) || `HTTP ${res.status}`);
    }
    const b = await res.json();
    renderHistory(b.items);
    const n = b.items.length;
    setStatus(
      n === 0
        ? "Your journal is empty — rate a photo to start."
        : `Your journal holds ${n} ${n === 1 ? "rated outfit" : "rated outfits"}. Remove any time.`
    );
  } catch (err) {
    setStatus(`Could not load the history: ${cappedDetail(err.message)} — try again.`, true);
  }
}

function renderHistory(items) {
  // Same thumbnail lifecycle as renderGarments/renderCombineItems: bump the
  // generation and revoke the last render's URLs, so in-flight fetches from
  // a previous render land nowhere.
  thumbGen += 1;
  const gen = thumbGen;
  for (const url of thumbUrls) URL.revokeObjectURL(url);
  thumbUrls.length = 0;
  historyGrid.replaceChildren();
  historyEmpty.hidden = items.length > 0;
  for (const item of items) {
    // The card mirrors the wardrobe's garment-card anatomy — photo, rating,
    // date, tips, remove — with the rating and date sharing one meta row.
    const card = document.createElement("div");
    card.className = "garment-card";
    card.dataset.historyId = item.id;
    const thumb = document.createElement("img");
    thumb.className = "garment-thumb";
    thumb.alt = `Outfit rated ${item.rating}/10`;
    thumb.hidden = true; // until the blob lands; a src-less img paints a broken icon
    const noPreview = document.createElement("p");
    noPreview.className = "garment-no-preview";
    noPreview.textContent = "preview unavailable";
    noPreview.hidden = true;
    const meta = document.createElement("p");
    meta.className = "history-meta";
    meta.textContent = `${item.rating}/10 · ${new Date(item.created_at).toLocaleDateString()}`;
    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "garment-remove";
    removeBtn.textContent = "Remove";
    removeBtn.addEventListener("click", () => deleteHistoryEntry(item));
    card.append(thumb, noPreview, meta);
    // Tips ride the same muted treatment: one short line each, in order.
    for (const tip of item.suggestions) {
      const tipEl = document.createElement("p");
      tipEl.className = "history-meta";
      tipEl.textContent = tip;
      card.appendChild(tipEl);
    }
    card.appendChild(removeBtn);
    historyGrid.appendChild(card);
    loadThumb(`http://127.0.0.1:${port}/history/${item.id}/image`, thumb, noPreview, gen);
  }
}

async function deleteHistoryEntry(item) {
  if (wardrobeBusy) return;
  if (port === null) {
    engineNotReady();
    return;
  }
  const name = `outfit rated ${item.rating}/10`;
  if (!confirm(`Remove the ${name} from your journal?`)) return;
  wardrobeBusy = true;
  setStatus(`Removing the ${name}…`);
  try {
    const res = await fetch(`http://127.0.0.1:${port}/history/${item.id}`, { method: "DELETE" });
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      throw new Error((body && body.detail) || `HTTP ${res.status}`);
    }
    await loadHistory();
    setStatus(`Removed the ${name} from your journal.`);
  } catch (err) {
    setStatus(`Could not remove the ${name}: ${cappedDetail(err.message)} — try again.`, true);
  } finally {
    wardrobeBusy = false;
  }
}

// --- combine ------------------------------------------------------------------
const combineItems = document.getElementById("combine-items");
const combineEmpty = document.getElementById("combine-empty");
const combineRateBtn = document.getElementById("combine-rate");
const combineResult = document.getElementById("combine-result");
const combineRingFill = document.getElementById("combine-ring-fill");
const combineRatingEl = document.getElementById("combine-rating-value");
const combineLabelEl = document.getElementById("combine-rating-label");
const combineSuggestions = document.getElementById("combine-suggestions");
const combineNote = document.getElementById("combine-note");

// The element bundle renderRatingResult paints into — Combine's and the
// Outfit view's, same shape, so one renderer serves both.
const combineEls = {
  ringFill: combineRingFill,
  ratingEl: combineRatingEl,
  labelEl: combineLabelEl,
  suggestionsEl: combineSuggestions,
  noteEl: combineNote,
  resultEl: combineResult,
};

let combineBusy = false;
// The selection lives as a Set of garment ids, rebuilt from the checked
// boxes on every change. Exposed globally for the smoke harness to pin,
// the same way window.switchView is.
const combineSelection = new Set();
window.combineSelection = combineSelection;

async function loadCombineItems() {
  if (port === null) {
    engineNotReady();
    return;
  }
  setStatus("Loading your wardrobe…");
  try {
    const res = await fetch(`http://127.0.0.1:${port}/garments`);
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      throw new Error((body && body.detail) || `HTTP ${res.status}`);
    }
    const b = await res.json();
    renderCombineItems(b.items);
    const n = b.items.length;
    setStatus(
      n === 0
        ? "No garments yet — add one in the Wardrobe view first."
        : `Your wardrobe holds ${n} ${n === 1 ? "garment" : "garments"} — select at least 2 to rate.`
    );
  } catch (err) {
    setStatus(`Could not load the wardrobe: ${cappedDetail(err.message)} — try again.`, true);
  }
}

function renderCombineItems(items) {
  combineSelection.clear();
  // Same thumbnail lifecycle as renderGarments: bump the generation and
  // revoke the last render's URLs, so in-flight fetches from a previous
  // render land nowhere.
  thumbGen += 1;
  const gen = thumbGen;
  for (const url of thumbUrls) URL.revokeObjectURL(url);
  thumbUrls.length = 0;
  combineItems.replaceChildren();
  combineEmpty.hidden = items.length > 0;
  for (const item of items) {
    // The card mirrors the wardrobe's garment-card, with the checkbox in
    // the Remove button's slot. The whole tile is a <label> wrapping the
    // box: clicking anywhere on it toggles the selection.
    const card = document.createElement("label");
    card.className = "garment-card combine-item";
    card.dataset.garmentId = item.id;
    const thumb = document.createElement("img");
    thumb.className = "garment-thumb";
    // Decorative: the wrapping label already names the checkbox, so an alt
    // here would only duplicate it in the accessible name.
    thumb.alt = "";
    thumb.hidden = true; // until the blob lands; a src-less img paints a broken icon
    const noPreview = document.createElement("p");
    noPreview.className = "garment-no-preview";
    noPreview.textContent = "preview unavailable";
    noPreview.hidden = true;
    const labelEl = document.createElement("p");
    labelEl.className = "garment-label";
    labelEl.textContent = item.label || `garment ${item.id}`;
    const box = document.createElement("input");
    box.type = "checkbox";
    box.dataset.garmentId = item.id;
    box.addEventListener("change", updateCombineSelection);
    card.append(thumb, noPreview, labelEl, box);
    combineItems.appendChild(card);
    loadThumb(`http://127.0.0.1:${port}/garments/${item.id}/image?kind=cutout`, thumb, noPreview, gen);
  }
  updateCombineButton();
}

function updateCombineButton() {
  combineRateBtn.disabled = combineSelection.size < 2;
}

// Every checkbox change re-reads the checked boxes into the Set, flips the
// button, and keeps the status line current — every selection state is
// announced, never silent.
function updateCombineSelection() {
  combineSelection.clear();
  for (const box of combineItems.querySelectorAll('input[type="checkbox"]:checked')) {
    combineSelection.add(Number(box.dataset.garmentId));
  }
  updateCombineButton();
  const n = combineSelection.size;
  if (n >= 2) {
    setStatus(`${n} garments selected — ready to rate.`);
  } else {
    setStatus("Select at least 2 garments.", true);
  }
}

// The rating gate is the handler itself, not just the disabled button:
// below 2 garments it warns and makes no request, whatever the button's
// state (Review Focus #5, UI side).
async function rateCombine() {
  if (combineBusy) return;
  if (combineSelection.size < 2) {
    setStatus("Select at least 2 garments.", true);
    return;
  }
  if (port === null) {
    engineNotReady();
    return;
  }
  combineBusy = true;
  setStatus("Rating your selection…");
  statusEl.classList.add("busy"); // pulse while the engine is thinking (same pattern as /rate)
  try {
    const res = await fetch(`http://127.0.0.1:${port}/combine`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids: [...combineSelection] }),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      throw new Error((body && body.detail) || `HTTP ${res.status}`);
    }
    const b = await res.json();
    renderCombineResult(b);
    // The rating is the app's primary output; it rides the status line so
    // screen readers announce it (same reasoning as the /rate path).
    setStatus(`Rated ${b.rating}/10. ${ratingLabel(b.rating)} Rate another selection whenever you like.`);
  } catch (err) {
    combineResult.hidden = true;
    // Same capping the rate path applies: the detail can carry the
    // backend's multi-line stderr tail.
    setStatus(`Could not rate the selection: ${cappedDetail(err.message)} — try again.`, true);
  } finally {
    statusEl.classList.remove("busy");
    combineBusy = false;
  }
}

// Renders one rating payload — a /rate or /combine answer — into a view's
// element bundle: ring + verdict, suggestions, and the engine note under
// the tips when present (a null note stays hidden). Pure DOM — the caller
// owns the status line, the same split renderRating/rateFile use. Combine
// and Outfit share it; each view passes its own element bundle.
function renderRatingResult(payload, els) {
  renderRing(els.ringFill, payload.rating);
  els.ratingEl.textContent = String(payload.rating);
  els.labelEl.textContent = ratingLabel(payload.rating);
  els.suggestionsEl.textContent = "";
  for (const tip of payload.suggestions) {
    const li = document.createElement("li");
    li.textContent = tip;
    els.suggestionsEl.appendChild(li);
  }
  els.noteEl.hidden = !payload.note;
  if (payload.note) els.noteEl.textContent = payload.note;
  els.resultEl.hidden = false;
}

function renderCombineResult(payload) {
  renderRatingResult(payload, combineEls);
}
window.renderCombineResult = renderCombineResult;

combineRateBtn.addEventListener("click", rateCombine);

// --- outfit ------------------------------------------------------------------
// The Outfit view groups the wardrobe by category and rates a selection
// through the same /combine path — no rating endpoint of its own, and the
// selection is never journaled (History journals worn photos only).
const OUTFIT_CATEGORIES = ["top", "bottom", "shoes", "outerwear", "accessory"];
const outfitRows = document.getElementById("outfit-rows");
const outfitEmpty = document.getElementById("outfit-empty");
const outfitRateBtn = document.getElementById("outfit-rate");
const outfitResult = document.getElementById("outfit-result");
const outfitRingFill = document.getElementById("outfit-ring-fill");
const outfitRatingEl = document.getElementById("outfit-rating-value");
const outfitLabelEl = document.getElementById("outfit-rating-label");
const outfitSuggestions = document.getElementById("outfit-suggestions");
const outfitNote = document.getElementById("outfit-note");

const outfitEls = {
  ringFill: outfitRingFill,
  ratingEl: outfitRatingEl,
  labelEl: outfitLabelEl,
  suggestionsEl: outfitSuggestions,
  noteEl: outfitNote,
  resultEl: outfitResult,
};

let outfitBusy = false;
// The selection lives as a Set of garment ids, rebuilt from the checked
// boxes on every change — the combine pattern, across the category groups.
const outfitSelection = new Set();
window.outfitSelection = outfitSelection;

async function loadOutfitItems() {
  if (port === null) {
    engineNotReady();
    return;
  }
  setStatus("Loading your wardrobe…");
  try {
    const res = await fetch(`http://127.0.0.1:${port}/garments`);
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      throw new Error((body && body.detail) || `HTTP ${res.status}`);
    }
    const b = await res.json();
    renderOutfitRows(b.items);
    const n = b.items.length;
    setStatus(
      n === 0
        ? "No garments yet — add one in the Wardrobe view first."
        : `Your wardrobe holds ${n} ${n === 1 ? "garment" : "garments"} — select at least 2 to rate.`
    );
  } catch (err) {
    setStatus(`Could not load the wardrobe: ${cappedDetail(err.message)} — try again.`, true);
  }
}

function renderOutfitRows(items) {
  outfitSelection.clear();
  // Same thumbnail lifecycle as renderGarments/renderCombineItems: bump the
  // generation and revoke the last render's URLs, so in-flight fetches from
  // a previous render land nowhere.
  thumbGen += 1;
  const gen = thumbGen;
  for (const url of thumbUrls) URL.revokeObjectURL(url);
  thumbUrls.length = 0;
  outfitRows.replaceChildren();
  outfitEmpty.hidden = items.length > 0;
  // Group by category in the fixed order; category-less garments land in
  // "Other". Empty groups are omitted; a full empty view keeps the
  // whole-view empty state.
  const groups = new Map();
  for (const item of items) {
    const key = item.category || null;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(item);
  }
  for (const cat of [...OUTFIT_CATEGORIES, null]) {
    const group = groups.get(cat);
    if (!group || group.length === 0) continue;
    const heading = document.createElement("h3");
    heading.className = "outfit-heading";
    heading.textContent = cat || "Other";
    const grid = document.createElement("div");
    grid.className = "garment-grid";
    for (const item of group) {
      // The tile mirrors the combine tile: a <label> wrapping thumb +
      // label + checkbox, so clicking anywhere on it toggles the selection.
      const card = document.createElement("label");
      card.className = "garment-card combine-item";
      card.dataset.garmentId = item.id;
      const thumb = document.createElement("img");
      thumb.className = "garment-thumb";
      // Decorative: the wrapping label already names the checkbox, so an alt
      // here would only duplicate it in the accessible name.
      thumb.alt = "";
      thumb.hidden = true; // until the blob lands; a src-less img paints a broken icon
      const noPreview = document.createElement("p");
      noPreview.className = "garment-no-preview";
      noPreview.textContent = "preview unavailable";
      noPreview.hidden = true;
      const labelEl = document.createElement("p");
      labelEl.className = "garment-label";
      labelEl.textContent = item.label || `garment ${item.id}`;
      const box = document.createElement("input");
      box.type = "checkbox";
      box.dataset.garmentId = item.id;
      box.addEventListener("change", updateOutfitSelection);
      card.append(thumb, noPreview, labelEl, box);
      grid.appendChild(card);
      loadThumb(`http://127.0.0.1:${port}/garments/${item.id}/image?kind=cutout`, thumb, noPreview, gen);
    }
    outfitRows.append(heading, grid);
  }
  updateOutfitButton();
}

function updateOutfitButton() {
  outfitRateBtn.disabled = outfitSelection.size < 2;
}

// Every checkbox change re-reads the checked boxes into the Set, flips the
// button, and keeps the status line current — the same announcement
// discipline the combine view uses: every selection state is announced,
// never silent.
function updateOutfitSelection() {
  outfitSelection.clear();
  for (const box of outfitRows.querySelectorAll('input[type="checkbox"]:checked')) {
    outfitSelection.add(Number(box.dataset.garmentId));
  }
  updateOutfitButton();
  const n = outfitSelection.size;
  if (n >= 2) {
    setStatus(`${n} garments selected — ready to rate.`);
  } else {
    setStatus("Select at least 2 garments.", true);
  }
}

// The rating gate is the handler itself, not just the disabled button
// (Review Focus #5, UI side): below 2 garments it warns and makes no
// request, whatever the button's state.
async function rateOutfit() {
  if (outfitBusy) return;
  if (outfitSelection.size < 2) {
    setStatus("Select at least 2 garments.", true);
    return;
  }
  if (port === null) {
    engineNotReady();
    return;
  }
  outfitBusy = true;
  setStatus("Rating your outfit…");
  statusEl.classList.add("busy"); // pulse while the engine is thinking (same pattern as /rate)
  try {
    const res = await fetch(`http://127.0.0.1:${port}/combine`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids: [...outfitSelection] }),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      throw new Error((body && body.detail) || `HTTP ${res.status}`);
    }
    const b = await res.json();
    renderRatingResult(b, outfitEls);
    // The rating is the app's primary output; it rides the status line so
    // screen readers announce it (same reasoning as the /rate path).
    setStatus(`Rated ${b.rating}/10. ${ratingLabel(b.rating)} Rate another outfit whenever you like.`);
  } catch (err) {
    outfitResult.hidden = true;
    // Same capping the rate path applies: the detail can carry the
    // backend's multi-line stderr tail.
    setStatus(`Could not rate the outfit: ${cappedDetail(err.message)} — try again.`, true);
  } finally {
    statusEl.classList.remove("busy");
    outfitBusy = false;
  }
}

outfitRateBtn.addEventListener("click", rateOutfit);
