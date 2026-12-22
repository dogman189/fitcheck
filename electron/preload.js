// Minimal bridge: the renderer only needs to hear about the backend's
// lifecycle; it never talks to Node directly.
const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("fitcheck", {
  onBackendReady: (callback) =>
    ipcRenderer.on("backend-ready", (_event, port) => callback(port)),
  onBackendError: (callback) =>
    ipcRenderer.on("backend-error", (_event, message) => callback(message)),
  // Pull-based recovery: the page asks for the backend's current state when
  // it boots. A one-shot push that fires before the page's listeners exist
  // is lost (Electron does not buffer it), and nothing retries — the pull
  // is how a slow page load still learns the backend came up.
  backendState: () => ipcRenderer.invoke("backend-state"),
});
