// Fitcheck theme: light/dark with a manual override.
//
// This script loads in <head>, so the resolved theme is applied before the
// body paints — no flash of the wrong theme. A manual flip (stored in
// localStorage as "fitcheck-theme") wins over the system appearance; with no
// override stored, the app follows macOS Light/Dark live.

(() => {
  const KEY = "fitcheck-theme";

  // The stored override, or null when absent/invalid.
  function stored() {
    const v = localStorage.getItem(KEY);
    return v === "light" || v === "dark" ? v : null;
  }

  function systemTheme() {
    return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  // Override first, system appearance otherwise.
  function resolveTheme() {
    const v = stored();
    return v !== null ? v : systemTheme();
  }

  // Mirror a theme onto the switch so screen readers announce the theme the
  // page is actually showing (WCAG 4.1.2). The button does not exist while
  // this module loads in <head>, so guard and let the renderer re-sync once
  // the markup lands.
  function announceToggle(theme) {
    const toggle = document.getElementById("theme-toggle");
    if (toggle) toggle.setAttribute("aria-checked", theme === "dark" ? "true" : "false");
  }

  function applyTheme(theme, suppressSwap = true) {
    document.documentElement.dataset.theme = theme;
    // The swap is a repaint, not a transition: suppress every transition for
    // the two frames between apply and paint (styles.css .theme-swap) so the
    // palette change cannot smear across controls. The startup apply in
    // initTheme() opts out: it runs in <head> before the body paints, so
    // there is no previous palette to smear — and suppressing there would
    // leave the class racing any reader that lands in those two frames.
    if (suppressSwap) {
      document.documentElement.classList.add("theme-swap");
      requestAnimationFrame(() => requestAnimationFrame(() => {
        document.documentElement.classList.remove("theme-swap");
      }));
    }
    announceToggle(theme);
  }

  // Re-announce from the resolved theme. The renderer calls this at startup,
  // after this module's <head> apply() ran before the button existed — without
  // it a light launch keeps the markup's aria-checked="true" and announces
  // "Dark mode: on" while painting light.
  function syncThemeToggle() {
    announceToggle(resolveTheme());
  }

  function toggleTheme() {
    const next = resolveTheme() === "dark" ? "light" : "dark";
    localStorage.setItem(KEY, next);
    applyTheme(next);
  }

  // Follow-listener bookkeeping, so initTheme() can safely run again (the
  // smoke harness re-inits against a stubbed matchMedia) without stacking
  // listeners on the previous MediaQueryList.
  let followMq = null;
  let followHandler = null;

  function initTheme() {
    applyTheme(resolveTheme(), false); // pre-paint: nothing to smear
    // Follow the system only while no manual override is stored — a flip is
    // a deliberate choice and must not be undone by a later system change.
    if (followMq && followHandler) {
      followMq.removeEventListener("change", followHandler);
    }
    followMq = matchMedia("(prefers-color-scheme: dark)");
    followHandler = () => {
      if (stored() === null) applyTheme(resolveTheme());
    };
    followMq.addEventListener("change", followHandler);
  }

  window.fitcheckTheme = { resolveTheme, applyTheme, toggleTheme, initTheme, syncThemeToggle };
  initTheme();
})();
