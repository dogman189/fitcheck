// Regression guard for final-review finding C1: uvicorn writes its ready
// line to stderr, so the ready-watch must inspect BOTH pipes. This spawns
// the backend exactly as electron/main.js does and asserts the watch fires
// and reports the bound port within the timeout.
//
// Usage: node electron/smoke_ready.js  (exit 0 = ready seen, 1 = not)
// SMOKE_TIMEOUT_MS overrides the wait (default 60000).

const { spawn } = require("child_process");
const path = require("path");
const { watchBackendReady } = require("./backend_stream");

const ROOT = path.join(__dirname, "..");
const PYTHON = path.join(ROOT, ".venv", "bin", "python");
const TIMEOUT_MS = Number(process.env.SMOKE_TIMEOUT_MS ?? 60000);

const child = spawn(PYTHON, [
  "-m",
  "uvicorn",
  "backend.main:app",
  "--host",
  "127.0.0.1",
  "--port",
  "0",
], { cwd: ROOT, stdio: ["ignore", "pipe", "pipe"] });

const timer = setTimeout(() => {
  child.kill("SIGTERM");
  console.error(`FAIL: backend never announced a ready port within ${TIMEOUT_MS} ms`);
  process.exit(1);
}, TIMEOUT_MS);

watchBackendReady(child, (port) => {
  clearTimeout(timer);
  console.log(`ok: backend ready on port ${port}`);
  child.kill("SIGTERM");
  // Wait for the child to actually exit before leaving: a flat exit here
  // orphans it (it keeps a port and its model weights in memory).
  child.on("exit", () => process.exit(0));
  setTimeout(() => {
    console.error("FAIL: backend did not exit within 5s of SIGTERM");
    process.exit(1);
  }, 5000);
});
