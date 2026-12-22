// Fitcheck main process: owns the window and the app lifecycle. The backend
// (spawn, ready relay, state pull) lives in backend_lifecycle.js, extracted
// so the smoke harnesses can drive the real spawn and relay without booting
// a window. Review Focus #5 still governs the renderer's side of the
// contract: a spawn failure or a backend that never comes up must show a
// clear error state, never hang.
const { app, BrowserWindow } = require("electron");
const path = require("path");
const { startBackend } = require("./backend_lifecycle");

function createWindow() {
  const win = new BrowserWindow({
    width: 760,
    height: 600,
    // Floor for the fluid layout: below this the page degrades to scroll.
    // The layout is verified to hold at exactly this size (smoke_fluid.js).
    minWidth: 560,
    minHeight: 440,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
    },
  });
  win.loadFile(path.join(__dirname, "renderer", "index.html"));
  // startBackend owns the child's cleanup: it registers the window's closed
  // handler and SIGTERMs the backend it spawned when the window goes away.
  startBackend(win);
}

app.whenReady().then(() => {
  createWindow();
  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") app.quit();
});
