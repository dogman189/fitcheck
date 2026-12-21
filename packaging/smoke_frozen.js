// Regression gate for the frozen backend: the app's own ready-line contract
// (electron/backend_stream.js) must fire against packaging/dist's binary,
// /rate must return a rating, and the pose path must actually run offline.
// Usage: node packaging/smoke_frozen.js
// (exit 0 = pass, 1 = fail; SMOKE_TIMEOUT_MS overrides the wait;
//  SMOKE_PHOTO overrides the real-photo path used for the pose proof.)
//
// FITCHECK_POSE_PATH / REMBG_HOME are inherited from the caller — the smoke
// must never download, so point them at bundled assets (or the repo's cached
// pose asset) before running it against a machine without models/.

const { spawn, spawnSync } = require("child_process");
const fs = require("fs");
const path = require("path");
const { watchBackendReady } = require("../electron/backend_stream.js");

const ROOT = path.join(__dirname, "..");
const BIN = path.join(ROOT, "packaging", "dist", "fitcheck-backend", "fitcheck-backend");
const DYLIB = path.join(
  ROOT, "packaging", "dist", "fitcheck-backend", "_internal",
  "mediapipe", "tasks", "c", "libmediapipe.dylib"
);
const FIXTURE = path.join(ROOT, "packaging", "fixtures", "rate_sample.png");
const PHOTO = process.env.SMOKE_PHOTO ?? path.join(ROOT, "images", "extra-01-street-arcades.jpg");
const TIMEOUT_MS = Number(process.env.SMOKE_TIMEOUT_MS ?? 120000);

// Hard gate 1: mediapipe's native lib must be bundled. Its Python loader
// resolves it via importlib.resources at runtime (invisible to static
// analysis); a missing dylib degrades pose to the border-strip fallback
// with a 200 response, so this check is what makes the failure visible.
if (!fs.existsSync(DYLIB)) {
  console.error(`FAIL: ${DYLIB} not bundled — pose would silently degrade`);
  process.exit(1);
}

const child = spawn(BIN, [], { cwd: ROOT, stdio: ["ignore", "pipe", "pipe"] });

const timer = setTimeout(() => {
  child.kill("SIGTERM");
  console.error("FAIL: frozen backend never announced a ready port");
  process.exit(1);
}, TIMEOUT_MS);

function postImage(port, file) {
  const r = spawnSync(
    "curl",
    ["-s", "-f", "-F", `image=@${file}`, `http://127.0.0.1:${port}/rate`],
    { encoding: "utf8" }
  );
  if (r.status !== 0) return null;
  try {
    return JSON.parse(r.stdout);
  } catch {
    return null;
  }
}

watchBackendReady(child, async (port) => {
  clearTimeout(timer);

  const body = postImage(port, FIXTURE);
  if (!body || typeof body.rating !== "number" || body.rating < 0 || body.rating > 10) {
    console.error("FAIL: /rate on the fixture did not return a rating");
    child.kill("SIGTERM");
    process.exit(1);
  }
  console.log(`ok: frozen backend ready on ${port}, rated ${body.rating}/10`);

  // Hard gate 2 (the pose path itself): a real photo with a person must map
  // libmediapipe.dylib into the process. Without this, a bundle that boots
  // but silently rate's everything through the fallback would pass gate 1.
  if (fs.existsSync(PHOTO)) {
    const real = postImage(port, PHOTO);
    if (!real || typeof real.rating !== "number") {
      console.error("FAIL: /rate on the real photo did not return a rating");
      child.kill("SIGTERM");
      process.exit(1);
    }
    const vm = spawnSync("vmmap", [String(child.pid)], { encoding: "utf8" });
    if (vm.error) {
      // vmmap ships with Xcode Command Line Tools; without it the mapping
      // proof can't run — say so distinctly instead of reporting a false
      // "pose degraded" (gate 1 + the rating check above still ran).
      console.log("note: pose proof unavailable (vmmap missing — install Xcode CLT)");
    } else if (!vm.stdout.includes("libmediapipe")) {
      console.error("FAIL: libmediapipe not mapped after a real-photo rate — pose degraded to fallback");
      child.kill("SIGTERM");
      process.exit(1);
    } else {
      console.log(`ok: pose path live on ${PHOTO} (libmediapipe mapped)`);
    }
  } else {
    console.log(`note: pose proof skipped (${PHOTO} not found); gate 1 only`);
  }

  child.kill("SIGTERM");
  setTimeout(() => process.exit(0), 500);
});
