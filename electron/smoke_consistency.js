// Regression guard for the shared control tokens and geometry. Loads the real
// renderer page and preload in a hidden window, then checks every control in
// both themes, including a remove-button fixture and all padding sides.
//
// Usage: cd electron && ./node_modules/.bin/electron smoke_consistency.js
// (exit 0 = all checks pass, 1 = at least one failure)

const { app, BrowserWindow } = require("electron");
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
    console.log("ok: shared control geometry checks passed in both themes");
    app.exit(0);
  } else {
    console.error(`FAIL: ${failed.length}/${results.length} check(s) failed`);
    app.exit(1);
  }
}

timer = setTimeout(() => {
  console.error(`FAIL: smoke_consistency timed out after ${TIMEOUT_MS} ms`);
  app.exit(1);
}, TIMEOUT_MS);

// Runs inside the real page. Returns [{name, pass, detail}] for every check.
const PAGE_SCRIPT = `
(async () => {
  const out = [];
  const push = (name, pass, detail) => out.push({ name, pass, detail });

  if (!window.fitcheckTheme || typeof window.fitcheckTheme.applyTheme !== "function") {
    push("theme API loads", false, "window.fitcheckTheme.applyTheme is missing");
    return out;
  }
  push("theme API loads", true);

  // Use the real wardrobe renderer to create an existing remove button before
  // the dedicated fixture. The stub keeps this check local and deterministic.
  window.fetch = async (url) => {
    if (String(url).includes("/garments") && !String(url).includes("/image")) {
      return new Response(
        JSON.stringify({ items: [{ id: 1, label: "Existing garment", has_embedding: false }] }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    throw new Error("thumbnail fetch skipped");
  };
  document.querySelector("#nav-wardrobe").click();
  let rendererRemove = null;
  for (let i = 0; i < 100 && !rendererRemove; i++) {
    rendererRemove = document.querySelector("#garment-grid .garment-remove");
    if (!rendererRemove) await new Promise((resolve) => setTimeout(resolve, 20));
  }
  push(
    "renderer-created remove button exists",
    !!rendererRemove,
    rendererRemove ? "" : "wardrobe did not render a remove button"
  );
  if (!rendererRemove) return out;

  const removeFixture = document.createElement("button");
  removeFixture.type = "button";
  removeFixture.className = "garment-remove";
  removeFixture.textContent = "Remove fixture";
  document.body.appendChild(removeFixture);

  const selectors = [
    "#pick",
    "#add-garment",
    "#combine-rate",
    ".view-nav button",
    "#garment-label",
    ".garment-remove",
  ];

  for (const theme of ["dark", "light"]) {
    window.fitcheckTheme.applyTheme(theme);
    for (const selector of selectors) {
      const element = selector === ".garment-remove"
        ? removeFixture
        : document.querySelector(selector);
      if (!element) {
        push(theme + " " + selector + " shares control geometry", false, "selector is missing");
        continue;
      }
      const cs = getComputedStyle(element);
      const cursorPass = selector !== "#garment-label" || cs.cursor === "text";
      const identityPass = selector !== ".garment-remove" || element === removeFixture;
      const pass =
        identityPass &&
        cs.borderRadius === "8px" &&
        cs.paddingTop === "6px" &&
        cs.paddingRight === "14px" &&
        cs.paddingBottom === "6px" &&
        cs.paddingLeft === "14px" &&
        cs.fontSize === "13px" &&
        cursorPass;
      const detail = pass ? "" :
        (selector === ".garment-remove" && !identityPass ? "element=renderer-created; " : "") +
        "radius=" + cs.borderRadius +
        ", padding=" + [cs.paddingTop, cs.paddingRight, cs.paddingBottom, cs.paddingLeft].join(" ") +
        ", fontSize=" + cs.fontSize +
        (selector === "#garment-label" ? ", cursor=" + cs.cursor : "");
      push(theme + " " + selector + " shares control geometry", pass, detail);
    }
  }

  removeFixture.remove();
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

  win.webContents.send("backend-ready", 4321);

  const checks = await win.webContents.executeJavaScript(PAGE_SCRIPT);
  for (const c of checks) report(c.name, c.pass, c.detail);

  win.close();
  finish();
});
