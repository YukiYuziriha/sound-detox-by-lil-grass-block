#!/usr/bin/env bash
set -euo pipefail

# Build Universal (arm64 + x86_64) Serum Finder + Serum Finder Capture VST3/AU, and SerumFinderSetup.app + .dmg on macOS.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "Error: scripts/build_macos.sh must be run on macOS." >&2
    exit 1
fi

ARCHS="${ARCHS:-arm64;x86_64}"
MACOS_DEPLOYMENT_TARGET="${MACOS_DEPLOYMENT_TARGET:-11.0}"
BUILD_DIR="${BUILD_DIR:-plugin/build-macos}"
OUT_DIR="${OUT_DIR:-dist/macos}"
CODESIGN_IDENTITY="${CODESIGN_IDENTITY:--}"
DEPS_DIR="${DEPS_DIR:-plugin/_deps}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 4)}"

CMAKE_GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
    CMAKE_GEN_ARGS=(-G Ninja)
fi

echo "==> Configuring CMake (${ARCHS}, macOS >= ${MACOS_DEPLOYMENT_TARGET})"
cmake -S plugin -B "${BUILD_DIR}" \
    "${CMAKE_GEN_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_ARCHITECTURES="${ARCHS}" \
    -DCMAKE_OSX_DEPLOYMENT_TARGET="${MACOS_DEPLOYMENT_TARGET}" \
    -DFETCHCONTENT_BASE_DIR="${DEPS_DIR}"

echo "==> Stage 1: Building SerumFinder VST3, AU, the desktop app and Serum Finder Capture VST3, AU"
cmake --build "${BUILD_DIR}" --config Release     --target SerumFinder_VST3 SerumFinder_AU SerumFinder_Standalone SerumFinderCapture_VST3 SerumFinderCapture_AU     --parallel "${JOBS}"

# $1 = CMake target (artefacts folder), $2 = bundle path inside it
locate_bundle() {
    local target="$1" sub="$2"
    local c1="${BUILD_DIR}/${target}_artefacts/Release/${sub}"
    local c2="${BUILD_DIR}/${target}_artefacts/${sub}"
    if [[ -d "$c1" ]]; then
        echo "$c1"
    elif [[ -d "$c2" ]]; then
        echo "$c2"
    else
        echo "Error: built bundle not found under ${c1} or ${c2}" >&2
        exit 1
    fi
}

VST3_BUNDLE="$(locate_bundle SerumFinder "VST3/Serum Finder.vst3")"
AU_BUNDLE="$(locate_bundle SerumFinder "AU/Serum Finder.component")"
APP_BUNDLE="$(locate_bundle SerumFinder "Standalone/Serum Finder.app")"
CAPTURE_VST3_BUNDLE="$(locate_bundle SerumFinderCapture "VST3/Serum Finder Capture.vst3")"
CAPTURE_AU_BUNDLE="$(locate_bundle SerumFinderCapture "AU/Serum Finder Capture.component")"

echo "==> Stage 2: Signing plugin bundles (identity: ${CODESIGN_IDENTITY})"
codesign --force --deep --sign "${CODESIGN_IDENTITY}" "${VST3_BUNDLE}"
codesign --force --deep --sign "${CODESIGN_IDENTITY}" "${AU_BUNDLE}"
codesign --force --deep --sign "${CODESIGN_IDENTITY}" "${APP_BUNDLE}"
codesign --force --deep --sign "${CODESIGN_IDENTITY}" "${CAPTURE_VST3_BUNDLE}"
codesign --force --deep --sign "${CODESIGN_IDENTITY}" "${CAPTURE_AU_BUNDLE}"

echo "==> Stage 3: Packing payload & building SerumFinderSetup.app"
cmake --build "${BUILD_DIR}" --config Release --target SerumFinderSetup --parallel "${JOBS}"

SETUP_APP=""
for cand in \
    "${BUILD_DIR}/SerumFinderSetup_artefacts/Release/SerumFinderSetup.app" \
    "${BUILD_DIR}/SerumFinderSetup_artefacts/SerumFinderSetup.app"; do
    if [[ -d "$cand" ]]; then
        SETUP_APP="$cand"
        break
    fi
done
if [[ -z "$SETUP_APP" ]]; then
    echo "Error: SerumFinderSetup.app not found under ${BUILD_DIR}/SerumFinderSetup_artefacts" >&2
    exit 1
fi

# Refresh embedded payload.zip inside the .app bundle so incremental builds always carry the latest signed bundles.
mkdir -p "${SETUP_APP}/Contents/Resources"
cp -f "${BUILD_DIR}/payload.zip" "${SETUP_APP}/Contents/Resources/payload.zip"
codesign --force --deep --sign "${CODESIGN_IDENTITY}" "${SETUP_APP}"

echo "==> Stage 4: Verifying bundles & architectures"
codesign --verify --deep --strict "${VST3_BUNDLE}"
codesign --verify --deep --strict "${AU_BUNDLE}"
codesign --verify --deep --strict "${APP_BUNDLE}"
codesign --verify --deep --strict "${CAPTURE_VST3_BUNDLE}"
codesign --verify --deep --strict "${CAPTURE_AU_BUNDLE}"
codesign --verify --deep --strict "${SETUP_APP}"

lipo -info "${VST3_BUNDLE}/Contents/MacOS/Serum Finder"
lipo -info "${AU_BUNDLE}/Contents/MacOS/Serum Finder"
lipo -info "${APP_BUNDLE}/Contents/MacOS/Serum Finder"
lipo -info "${CAPTURE_VST3_BUNDLE}/Contents/MacOS/Serum Finder Capture"
lipo -info "${CAPTURE_AU_BUNDLE}/Contents/MacOS/Serum Finder Capture"
lipo -info "${SETUP_APP}/Contents/MacOS/SerumFinderSetup"

python3 - "${SETUP_APP}/Contents/Resources/payload.zip" <<'PY'
import sys, zipfile
zip_path = sys.argv[1]
with zipfile.ZipFile(zip_path, "r") as zf:
    names = set(zf.namelist())
assert "payload_version.txt" in names, "missing payload_version.txt"
assert "models/timbre_encoder_v3.onnx" in names, "missing timbre_encoder_v3.onnx"
assert "models/basic_pitch_nmp.onnx" in names, "missing basic_pitch_nmp.onnx"
assert "server.py" in names, "missing server.py"
assert any(n.startswith("Serum Finder.vst3/") for n in names), "missing VST3 in payload.zip"
assert any(n.startswith("Serum Finder.component/") for n in names), "missing AU in payload.zip"
assert any(n.startswith("Serum Finder.app/Contents/MacOS/") for n in names), "missing desktop app (Serum Finder.app) in payload.zip"
assert any(n.startswith("Serum Finder Capture.vst3/Contents/MacOS/") for n in names), "missing Capture VST3 (macOS binary) in payload.zip"
assert any(n.startswith("Serum Finder Capture.component/Contents/MacOS/") for n in names), "missing Capture AU in payload.zip"
win = [n for n in names if "x86_64-win" in n or n.lower().endswith((".exe", ".dll", ".pdb", ".ico")) or n.lower().endswith("desktop.ini")]
assert not win, f"Windows artifacts leaked into macOS payload.zip: {win[:10]}"
assert any(n.startswith("Serum Finder.vst3/Contents/MacOS/") for n in names), "VST3 in payload.zip has no macOS binary"
print(f"Verified payload.zip: {len(names)} entries")
PY

echo "==> Stage 5: Packaging ${OUT_DIR}/SerumFinderSetup-macOS.dmg"
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"
ditto "${SETUP_APP}" "${OUT_DIR}/SerumFinderSetup.app"
ditto "${VST3_BUNDLE}" "${OUT_DIR}/Serum Finder.vst3"
ditto "${AU_BUNDLE}" "${OUT_DIR}/Serum Finder.component"
ditto "${CAPTURE_VST3_BUNDLE}" "${OUT_DIR}/Serum Finder Capture.vst3"
ditto "${CAPTURE_AU_BUNDLE}" "${OUT_DIR}/Serum Finder Capture.component"

DMG_STAGE="$(mktemp -d "${TMPDIR:-/tmp}/sf-dmg.XXXXXX")"
trap 'rm -rf "$DMG_STAGE"' EXIT
ditto "${SETUP_APP}" "${DMG_STAGE}/SerumFinderSetup.app"
cat > "${DMG_STAGE}/README-macOS.txt" <<'TXT'
Serum Finder for macOS
======================

1. Drag SerumFinderSetup.app to your Applications folder.
2. This open-source build is ad-hoc signed (not notarized with an Apple
   Developer ID), so macOS blocks the first launch. To allow it:

   RECOMMENDED, any macOS version (required on macOS 26 Tahoe):
   - Open Terminal (Applications -> Utilities -> Terminal), paste this line
     and press Return:
       xattr -cr /Applications/SerumFinderSetup.app && open /Applications/SerumFinderSetup.app
   - This removes the "downloaded from the internet" flag. After that the
     app opens with a normal double-click.
   - On Tahoe the block often shows only "SerumFinderSetup can't be opened"
     with an OK button, and there is no "Open Anyway" button in
     Privacy & Security. Use the Terminal command above.

   Without Terminal, macOS 15 Sequoia:
   - Double-click SerumFinderSetup.app once and click "Done" on the warning.
   - Within about an hour, open System Settings -> Privacy & Security and
     scroll down to "Security".
   - Click "Open Anyway" next to "SerumFinderSetup was blocked...",
     then confirm with your password or Touch ID.
   (Right-click -> Open no longer works on macOS 15 and later.)

   Without Terminal, macOS 14 Sonoma and earlier:
   - Right-click (or Control-click) SerumFinderSetup.app -> Open -> Open

   If the app still does not start after the xattr command, run this in
   Terminal and send the output with your bug report:
     /Applications/SerumFinderSetup.app/Contents/MacOS/SerumFinderSetup
3. Follow the setup wizard to install Python 3.12 (3.10-3.14 on Apple Silicon; 3.10-3.12 on Intel) dependencies, Serum Finder.vst3,
   Serum Finder.component (AU), Serum Finder Capture (VST3 + AU), and index your Serum 1 / Serum 2 presets.
4. To search with a sound from your project: put "Serum Finder Capture" on the track or the master
   bus, press Record in its window, play the sound, then press Stop.
TXT

DMG_PATH="${OUT_DIR}/SerumFinderSetup-macOS.dmg"
hdiutil create -volname "Serum Finder Setup" -srcfolder "${DMG_STAGE}" -ov -format UDZO "${DMG_PATH}"

echo "==> Done: ${DMG_PATH}"
ls -lh "${DMG_PATH}"
