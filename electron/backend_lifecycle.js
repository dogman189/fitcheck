// Fitcheck backend lifecycle: spawns the Python backend, watches its ready
// line, and owns the state the renderer relies on — the one-shot pushes
// (backend-ready / backend-error) and the pull (backend-state) the page
// makes when it boots. Extracted from main.js (same pattern as
// backend_stream.js) so the smoke harnesses can drive the real spawn and
// relay without booting a window.
const { app, ipcMain } = require("electron");
const fs = require("fs");
const path = require("path");
const { spawn } = require("child_process");

const ROOT = path.join(__dirname, "..");
const PYTHON = path.join(ROOT, ".venv", "bin", "python");

// Packaged builds ship the frozen backend (PyInstaller onedir) plus the
// staged model assets inside the app bundle; dev builds run the repo's venv.
// The ready-line contract is identical either way: uvicorn's
// "Uvicorn running on http://127.0.0.1:<port>" on stderr (backend_stream.js).
const IS_PACKAGED = app.isPackaged;

function backendCommand() {
  if (IS_PACKAGED) {
    const resources = process.resourcesPath;
    const poseAsset = path.join(resources, "assets", "pose_landmarker_lite.task");
    const rembgHome = path.join(resources, "assets", "rembg");
    // The release promises no runtime network, and the backend refuses to
    // fetch a pose asset it was explicitly pointed at. A missing bundled
    // asset is therefore a corrupt install: fail clearly here instead of
    // letting the backend stall on a download or degrade silently.
    const u2net = path.join(rembgHome, "models", "u2net", "u2net.onnx");
    for (const required of [poseAsset, u2net]) {
      if (!fs.existsSync(required)) {
        throw new Error(
          `bundled asset missing: ${required} — the app bundle is corrupt; reinstall Fitcheck`
        );
      }
    }
    return {
      cmd: path.join(resources, "fitcheck-backend", "fitcheck-backend"),
      args: [],
      env: {
        ...process.env,
        // Offline asset resolution: bundled paths only, never downloads.
        // U2NET_HOME outranks REMBG_HOME inside rembg's resolution, so a
        // stray user export must not redirect weight resolution out of
        // the bundle — blank it (empty = unset for rembg's checks).
        FITCHECK_POSE_PATH: poseAsset,
        REMBG_HOME: rembgHome,
        U2NET_HOME: "",
      },
    };
  }
  return {
    cmd: PYTHON,
    args: ["-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "0"],
    env: process.env,
  };
}

// First backend start can be slow (dependency init, model load); give it a
// generous but bounded wait.
const READY_TIMEOUT_MS = 120_000;

const { watchBackendReady } = require("./backend_stream");
const { createBackendRelay } = require("./backend_relay");

// The renderer learns the backend's state two ways: a one-shot push
// (backend-ready / backend-error) and a pull (backend-state) it makes
// when the page boots. A push that fires before the page's listeners
// exist is lost — Electron does not buffer it — so the relay keeps the
// latest state and the pull recovers it. One source of truth for both.
const relay = createBackendRelay();
ipcMain.handle("backend-state", () => relay.current());

let backendChild = null;

function startBackend(win) {
  // A fresh backend run: a stale ready/error from a previous window must
  // not answer the new page's boot pull (its port is dead).
  relay.reset();
  // --port 0 lets the OS pick a free port; uvicorn logs the port it actually
  // bound, which we relay to the renderer. No fixed port -> no collisions.
  // backendCommand() itself can throw (packaged: missing bundled assets).
  let cmd;
  let child;
  try {
    cmd = backendCommand();
    child = spawn(cmd.cmd, cmd.args, {
      cwd: ROOT,
      env: cmd.env,
      stdio: ["ignore", "pipe", "pipe"],
    });
  } catch (err) {
    sendError(win, `Backend failed to start: ${err.message}`);
    return;
  }
  backendChild = child;

  // The window owns the child's life: closing it SIGTERMs the backend this
  // call spawned. The local capture keeps a later startBackend's child safe
  // if an old window closes late.
  win.on("closed", () => {
    if (backendChild === child) {
      backendChild.kill("SIGTERM");
      backendChild = null;
    }
  });

  // uvicorn logs its ready line to stderr, so the watcher inspects both
  // pipes (final-review C1) and keeps a capped stderr tail for the exit
  // diagnostic below.
  const stream = watchBackendReady(child, (port) => {
    // Record before pushing: a pull racing the push must still see ready.
    relay.ready(port);
    if (win && !win.isDestroyed()) win.webContents.send("backend-ready", port);
  });

  // Spawn failure (missing venv python, permissions, ...).
  child.on("error", (err) => {
    sendError(win, `Backend could not be spawned: ${err.message}`);
  });

  // Backend died before announcing its port (bad deps, crash, ...).
  child.on("exit", (code, signal) => {
    if (!stream.ready) {
      const tail = stream.stderr.trim().split("\n").slice(-6).join("\n");
      sendError(
        win,
        `Backend exited before it was ready (code ${code ?? "signal " + signal}).` +
          (tail ? `\nLast output:\n${tail}` : "")
      );
    }
    backendChild = null;
  });

  // Hung backend: surface an error instead of waiting forever.
  setTimeout(() => {
    if (!stream.ready && backendChild === child) {
      child.kill("SIGTERM");
      sendError(
        win,
        "Backend did not become ready in time. It may be missing dependencies — see README."
      );
    }
  }, READY_TIMEOUT_MS);
}

function sendError(win, message) {
  // Record before pushing: a pull racing the push must still see the error.
  relay.failed(message);
  if (win && !win.isDestroyed()) {
    win.webContents.send("backend-error", message);
  }
}

module.exports = { startBackend };
