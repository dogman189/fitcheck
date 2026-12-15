// Minimal bridge: the renderer only needs to hear about the backend's
// lifecycle; it never talks to Node directly.
const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("fitcheck", {
  onBackendReady: (callback) =>
    ipcRenderer.on("backend-ready", (_event, port) => callback(port)),
  onBackendError: (callback) =>
    ipcRenderer.on("backend-error", (_event, message) => callback(message)),
});
