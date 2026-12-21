#!/usr/bin/env bash
# Build the shippable dmg end-to-end: frozen backend + staged assets -> signed
# .app (electron-builder) -> dmg container (hdiutil; electron-builder's dmgbuild
# fails at its finalize detach on this toolchain, see ledger).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
bash packaging/build_backend.sh
cd "$ROOT/electron"
# Ad-hoc signing (the design's choice: no Developer ID / notarization).
# CSC_IDENTITY_AUTO_DISCOVERY=false also removes the --timestamp server
# dependency, which is flaky from this network. Dependency installs and the
# one-time rembg weight fetch are the build's only network touches; the
# shipped app never goes online. electron-builder then skips signing
# entirely, so sign the assembled bundle ad-hoc here (verified: deep-strict
# verify passes and the app launches on arm64).
CSC_IDENTITY_AUTO_DISCOVERY=false npx electron-builder --config electron-builder.yml
cd "$ROOT"

APP="$ROOT/release/mac-arm64/Fitcheck.app"
# The artifact name tracks the app version (electron/package.json), so a
# version bump can't silently desync the dmg from the app inside it.
VERSION="$(node -p "require('$ROOT/electron/package.json').version")"
DMG="$ROOT/release/Fitcheck-$VERSION.dmg"
test -d "$APP" || { echo "error: $APP missing after electron-builder" >&2; exit 1; }
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"

# Review-Focus #2, automated on every build: the shipped app must never
# download. Prove both model assets are inside the finished bundle and the
# U²-Net weights match the digest the plan pinned.
ASSETS="$APP/Contents/Resources/assets"
test -f "$ASSETS/pose_landmarker_lite.task" || { echo "error: pose asset missing from bundle" >&2; exit 1; }
U2NET="$ASSETS/rembg/models/u2net/u2net.onnx"
test -f "$U2NET" || { echo "error: u2net weights missing from bundle" >&2; exit 1; }
got="$(md5 -q "$U2NET")"
if [ "$got" != "60024c5c889badc19c04ad937298a77b" ]; then
  echo "error: u2net digest $got != pinned 60024c5c889badc19c04ad937298a77b" >&2
  exit 1
fi
echo "ok: bundled assets present, u2net digest matches pin"

# Drag-to-install staging: the app plus an Applications shortcut (the same UX
# electron-builder's dmg presents).
#
# Why the manual image flow: on this toolchain (macOS 27.2.1) every packaged
# dmg route is broken — `hdiutil create -srcfolder` errors "Resource busy",
# `create -size` refuses `-format` without `-srcfolder`, `hdiutil convert`
# dies "Resource temporarily unavailable", and `diskutil image create from`
# fails on folder sources (error 156). What does work, verified end-to-end:
# blank UDIF -> attach (explicit mountpoint in $TMPDIR — mounting into the
# repo's /Volumes/SSD path gets "Permission denied") -> copy -> sync ->
# force-detach -> `diskutil image create from` (image sources) to UDZO.
# Force-after-sync is safe (writes flushed) and is dmgbuild's own fallback;
# the dissenter blocking plain unmounts here is user daemons (CoreSimulator,
# Console.app).
WORK="$(mktemp -d "${TMPDIR:-/tmp}/fitcheck-dmg.XXXXXX")"
MNT="$WORK/mnt"
# If the script dies between attach and detach, unmount first: the cleanup
# rm would otherwise fight a busy mountpoint and stale mounts accumulate.
trap 'hdiutil detach "$MNT" -force >/dev/null 2>&1 || true; rm -rf "$WORK"' EXIT
BLANK="$WORK/fitcheck-blank.dmg"
mkdir -p "$MNT"

SIZE_KB=$(( $(du -sk "$APP" | awk '{print $1}') + 51200 ))
rm -f "$DMG"
hdiutil create -size "${SIZE_KB}k" -fs HFS+ -volname "Fitcheck" "$BLANK"
hdiutil attach "$BLANK" -nobrowse -mountpoint "$MNT" >/dev/null
# ditto, not cp -R: preserves xattrs/bundle structure for the signed app.
ditto "$APP" "$MNT/Fitcheck.app"
ln -s /Applications "$MNT/Applications"
sync
hdiutil detach "$MNT" -force >/dev/null
diskutil image create from "$BLANK" "$WORK/Fitcheck-$VERSION.dmg" \
  --format UDZO --volumeName "Fitcheck" >/dev/null
mv "$WORK/Fitcheck-$VERSION.dmg" "$DMG"
echo "dmg: $DMG ($(du -h "$DMG" | cut -f1))"
