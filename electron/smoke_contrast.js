// Regression guard for the renderer color system: every rendered pair the UI
// depends on must meet its WCAG 2.2 ratio in BOTH themes. Tokens are parsed
// straight out of styles.css, so the guard fails when a palette edit drops a
// pair below its bar (light --muted measured 3.33:1 on bg — below the 4.5:1
// small-text bar — before this harness existed).
//
// Usage: node electron/smoke_contrast.js  (exit 0 = all pairs pass, 1 = fail)

const fs = require("fs");
const path = require("path");

const css = fs.readFileSync(path.join(__dirname, "renderer", "styles.css"), "utf8");

// Custom properties declared inside a given block.
function blockVars(startString) {
  const start = css.indexOf(startString);
  if (start === -1) return null;
  const open = css.indexOf("{", start);
  const close = css.indexOf("}", open);
  const tokens = {};
  for (const line of css.slice(open + 1, close).split("\n")) {
    const m = line.match(/(--[\w-]+)\s*:\s*([^;]+);/);
    if (m) tokens[m[1]] = m[2].trim();
  }
  return tokens;
}

const dark = blockVars(":root {");
const light = { ...dark, ...blockVars(':root[data-theme="light"]') };

function lin(c) {
  c /= 255;
  return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function lum(hex) {
  const h = hex.replace("#", "");
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
}

function ratio(fg, bg) {
  const l1 = lum(fg);
  const l2 = lum(bg);
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
}

// [label, foreground token, background token, required ratio, note]
// Text pairs follow WCAG 1.4.3 (AA: 4.5:1 small text, 3:1 large text >=24px).
// Control boundaries and state visuals follow WCAG 1.4.11 (3:1).
// The dropzone's dashed border is decorative (the label text carries the
// meaning), so it is deliberately not guarded here.
const PAIRS = [
  ["subtitle / footer / toggle glyphs (muted on bg)", "muted", "bg", 4.5],
  ["status / drop label / ring out-of / heading (muted on panel)", "muted", "panel", 4.5],
  ["status error (red on panel)", "red", "panel", 4.5],
  ["h1 + body text (text on bg, large)", "text", "bg", 3.0],
  ["verdict + tip text (text on panel)", "text", "panel", 4.5],
  ["hover fill (text on hover)", "text", "hover", 4.5],
  ["focus ring (accent on bg)", "accent", "bg", 3.0],
  ["rating ring fill + dropzone hover (accent on panel)", "accent", "panel", 3.0],
  ["ring amber band (amber on panel)", "amber", "panel", 3.0],
  ["ring red band (red on panel)", "red", "panel", 3.0],
  // Control boundaries: the edge that makes a control visible against what it
  // sits on. The switch track passes when its background OR its border carries
  // the 3:1 edge (dark leans on the border, light on the track fill).
  ["pick button edge (control border on panel)", "control-border", "panel", 3.0],
  ["switch edge vs page (track fill or border on bg)", "TRACK_OR_BORDER", "bg", 3.0],
  ["switch knob vs track", "knob", "track", 3.0],
];

const results = [];

function report(name, pass, detail) {
  results.push({ name, pass });
  console.log(`${pass ? "ok" : "FAIL"}: ${name}${detail ? ` — ${detail}` : ""}`);
}

function checkTheme(themeName, tokens) {
  console.log(`--- ${themeName} ---`);
  for (const [label, fg, bg, min] of PAIRS) {
    if (fg === "TRACK_OR_BORDER") {
      const tBg = tokens["--track"] ? ratio(tokens["--track"], tokens["--" + bg]) : null;
      const bBg = tokens["--control-border"] ? ratio(tokens["--control-border"], tokens["--" + bg]) : null;
      const best = Math.max(tBg ?? 0, bBg ?? 0);
      const has = tBg !== null || bBg !== null;
      report(label, has && best >= min, has ? `${best.toFixed(2)}:1` : "no --track/--control-border tokens");
      continue;
    }
    const fgVal = tokens["--" + fg];
    const bgVal = tokens["--" + bg];
    if (!fgVal || !bgVal) {
      report(label, false, `token missing: ${!fgVal ? fg : bg}`);
      continue;
    }
    const r = ratio(fgVal, bgVal);
    report(label, r >= min, `${r.toFixed(2)}:1 (need ${min.toFixed(1)}:1)`);
  }
}

checkTheme("dark", dark);
checkTheme("light", light);

const failed = results.filter((r) => !r.pass);
if (failed.length === 0) {
  console.log("ok: every rendered pair meets its WCAG 2.2 ratio in both themes");
  process.exit(0);
} else {
  console.error(`FAIL: ${failed.length}/${results.length} pair(s) below their bar`);
  process.exit(1);
}
