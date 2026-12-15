// Shared backend-stream handling for the Electron main process.
//
// uvicorn logs its ready line to stderr (its default logging handler stream
// is ext://sys.stderr), so the watcher inspects BOTH pipes — watching only
// stdout means readiness is never announced (final-review finding C1;
// electron/smoke_ready.js is the regression guard for exactly this).
const READY_RE = /Uvicorn running on http:\/\/127\.0\.0\.1:(\d+)/;

const stripAnsi = (s) => s.replace(/\x1b\[[0-9;]*m/g, "");

function watchBackendReady(child, onReady) {
  let announced = false;
  const state = { ready: false, stderr: "" };

  const handle = (chunk) => {
    const text = stripAnsi(chunk.toString());
    const m = text.match(READY_RE);
    if (m && !announced) {
      announced = true;
      state.ready = true;
      onReady(Number(m[1]));
    }
  };

  child.stdout.on("data", handle);
  child.stderr.on("data", (chunk) => {
    handle(chunk);
    // Capped tail for the pre-ready exit diagnostic in main.js.
    state.stderr += chunk.toString();
    if (state.stderr.length > 8000) state.stderr = state.stderr.slice(-8000);
  });

  return state;
}

module.exports = { watchBackendReady, stripAnsi, READY_RE };
