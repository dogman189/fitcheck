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
# dependency, which is flaky from this network — the build stays hermetic
# apart from the one-time rembg weight fetch. electron-builder then skips
# signing entirely, so sign the assembled bundle ad-hoc here (verified:
# deep-strict verify passes and the app launches on arm64).
CSC_IDENTITY_AUTO_DISCOVERY=false npx electron-builder --config electron-builder.yml
cd "$ROOT"

APP="$ROOT/release/mac-arm64/Fitcheck.app"
DMG="$ROOT/release/Fitcheck-0.1.0.dmg"
test -d "$APP" || { echo "error: $APP missing after electron-builder" >&2; exit 1; }
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"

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
trap 'rm -rf "$WORK"' EXIT
BLANK="$WORK/fitcheck-blank.dmg"
MNT="$WORK/mnt"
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
diskutil image create from "$BLANK" "$WORK/Fitcheck-0.1.0.dmg" \
  --format UDZO --volumeName "Fitcheck" >/dev/null
mv "$WORK/Fitcheck-0.1.0.dmg" "$DMG"
echo "dmg: $DMG ($(du -h "$DMG" | cut -f1))"
