// Fitcheck renderer: photo upload -> POST /rate -> rating + suggestions.
// The backend lifecycle lives in the main process; we only learn the port
// and render what comes back. Backend unreachable -> clear error state
// (Review Focus #5), never a silent hang.

const statusEl = document.getElementById("status");
const dropzone = document.getElementById("dropzone");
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

function renderRating(r) {
  ringFill.setAttribute(
    "stroke-dasharray",
    ((r / 10) * CIRC).toFixed(2) + " " + CIRC.toFixed(2)
  );
  ringFill.classList.remove("ring-green", "ring-amber", "ring-red");
  ringFill.classList.add(r <= 2 ? "ring-red" : r <= 5 ? "ring-amber" : "ring-green");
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
