// Fitcheck main process: spawns the Python backend, owns the window, and
// relays backend readiness/failure to the renderer (Review Focus #5: spawn
// failure or a backend that never comes up must show a clear error state,
// never hang).
const { app, BrowserWindow } = require("electron");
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
  startBackend(win);
  win.on("closed", () => {
    if (backendChild) {
      backendChild.kill("SIGTERM");
      backendChild = null;
    }
  });
}

let backendChild = null;

function startBackend(win) {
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

  // uvicorn logs its ready line to stderr, so the watcher inspects both
  // pipes (final-review C1) and keeps a capped stderr tail for the exit
  // diagnostic below.
  const stream = watchBackendReady(child, (port) => {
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
  if (win && !win.isDestroyed()) {
    win.webContents.send("backend-error", message);
  }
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
