// The backend lifecycle state, owned by the main process. The renderer
// learns the backend's state two ways: a one-shot push (backend-ready /
// backend-error IPC) and a pull (backend-state) made when the page boots.
// The push can be lost — the renderer's listeners only exist after the
// page script runs, and a slow page load can outlast the backend's ready
// line — and Electron does not buffer it. So the relay keeps the latest
// state: whatever the last push was, a pull returns it. The push stays
// for updates that arrive after the pull.

function createBackendRelay() {
  let state = { status: "pending" };
  return {
    ready(port) {
      state = { status: "ready", port };
    },
    failed(message) {
      state = { status: "error", message };
    },
    // A new backend run (new window) must not answer a pull with the
    // previous run's state — its port is dead.
    reset() {
      state = { status: "pending" };
    },
    current() {
      return state;
    },
  };
}

module.exports = { createBackendRelay };
