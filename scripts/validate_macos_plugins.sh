#!/usr/bin/env bash
set -euo pipefail

# Validate the built macOS plugins the way a DAW would load them:
#   - auval     (Apple's AU validator; Logic refuses AUs that fail it)
#   - pluginval (Tracktion's host-compat tester; VST3 + AU, opens/closes the editor, runs audio)
# Each check runs natively and again as x86_64 under Rosetta when the runner has it, so the
# Intel half of the Universal binary is exercised too.
#
# Usage (macOS only): bash scripts/validate_macos_plugins.sh [bundle-dir]   (default: dist/macos)
# NOTE: installs the bundles into ~/Library/Audio/Plug-Ins (auval only sees installed AUs),
# replacing any Serum Finder already there.
#
# Env: PLUGINVAL=/path/to/pluginval (skip download), PLUGINVAL_VERSION (default v1.0.4),
#      PLUGINVAL_STRICTNESS (default 5), LOG_DIR (default dist/validation-logs).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "Error: scripts/validate_macos_plugins.sh must be run on macOS." >&2
    exit 1
fi

BUNDLE_DIR="${1:-dist/macos}"
PLUGINVAL_VERSION="${PLUGINVAL_VERSION:-v1.0.4}"
STRICTNESS="${PLUGINVAL_STRICTNESS:-5}"
LOG_DIR="${LOG_DIR:-dist/validation-logs}"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sf-validate.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

# Must match juce_add_plugin() in plugin/CMakeLists.txt: IS_SYNTH -> aumu, PLUGIN_CODE, PLUGIN_MANUFACTURER_CODE.
AU_TYPE="aumu"
AU_SUBTYPE="Srf1"
AU_MANUFACTURER="Srfm"

warn() {
    echo "WARNING: $*" >&2
    if [[ -n "${GITHUB_ACTIONS:-}" ]]; then echo "::warning::$*"; fi
}

VST3_SRC="${BUNDLE_DIR}/Serum Finder.vst3"
AU_SRC="${BUNDLE_DIR}/Serum Finder.component"
for b in "$VST3_SRC" "$AU_SRC"; do
    if [[ ! -d "$b" ]]; then
        echo "Error: bundle not found: $b (run scripts/build_macos.sh first)" >&2
        exit 1
    fi
done

# The plugin auto-starts the Python backend only when backend.json exists; without it the editor just shows "offline".
if [[ -f "$HOME/Library/Application Support/SerumFinder/backend.json" ]]; then
    warn "backend.json exists: the plugin may start the Python backend during validation."
fi

mkdir -p "$LOG_DIR"
FAILED=()

echo "==> Installing bundles into ~/Library/Audio/Plug-Ins"
PLUGIN_ROOT="$HOME/Library/Audio/Plug-Ins"
VST3_PATH="${PLUGIN_ROOT}/VST3/Serum Finder.vst3"
AU_PATH="${PLUGIN_ROOT}/Components/Serum Finder.component"
mkdir -p "${PLUGIN_ROOT}/VST3" "${PLUGIN_ROOT}/Components"
rm -rf "$VST3_PATH" "$AU_PATH"
ditto "$VST3_SRC" "$VST3_PATH"
ditto "$AU_SRC" "$AU_PATH"
# Force the AU registry to rescan instead of serving a cached component list.
killall -9 AudioComponentRegistrar >/dev/null 2>&1 || true

echo "==> Waiting for the AU to register (${AU_TYPE} ${AU_SUBTYPE} ${AU_MANUFACTURER})"
registered=0
for _ in $(seq 1 15); do
    if auval -a 2>/dev/null | grep -q "${AU_TYPE} ${AU_SUBTYPE} ${AU_MANUFACTURER}"; then
        registered=1
        break
    fi
    sleep 2
done
if [[ "$registered" != 1 ]]; then
    echo "Error: AU ${AU_TYPE} ${AU_SUBTYPE} ${AU_MANUFACTURER} did not show up in 'auval -a'." >&2
    exit 1
fi

HOST_ARCH="$(uname -m)"
ROSETTA=0
if [[ "$HOST_ARCH" == "arm64" ]] && arch -x86_64 /usr/bin/true >/dev/null 2>&1; then
    ROSETTA=1
elif [[ "$HOST_ARCH" == "arm64" ]]; then
    warn "Rosetta 2 is not available: the x86_64 (Intel) slice is NOT validated."
fi

# $1 = label, rest = command prefix ("env" for native, "arch -x86_64" for Rosetta)
run_auval() {
    local label="$1"; shift
    local log="${LOG_DIR}/auval-${label}.txt"
    echo "==> auval (${label})"
    if "$@" auval -v "$AU_TYPE" "$AU_SUBTYPE" "$AU_MANUFACTURER" >"$log" 2>&1 \
        && grep -q "AU VALIDATION SUCCEEDED" "$log"; then
        echo "    passed"
    else
        tail -n 60 "$log"
        echo "    FAILED (full log: $log)"
        FAILED+=("auval-${label}")
    fi
}

run_auval "$HOST_ARCH" env
if [[ "$ROSETTA" == 1 ]]; then
    run_auval "x86_64-rosetta" arch -x86_64
fi

if [[ -n "${PLUGINVAL:-}" ]]; then
    PV="$PLUGINVAL"
else
    echo "==> Downloading pluginval ${PLUGINVAL_VERSION}"
    curl -fsSL --retry 3 -o "${WORK_DIR}/pluginval.zip" \
        "https://github.com/Tracktion/pluginval/releases/download/${PLUGINVAL_VERSION}/pluginval_macOS.zip"
    ditto -x -k "${WORK_DIR}/pluginval.zip" "${WORK_DIR}/pluginval"
    PV="${WORK_DIR}/pluginval/pluginval.app/Contents/MacOS/pluginval"
fi
if [[ ! -x "$PV" ]]; then
    echo "Error: pluginval binary not found at $PV" >&2
    exit 1
fi
PV_ARCHS="$(lipo -archs "$PV" 2>/dev/null || echo "$HOST_ARCH")"
echo "    pluginval archs: ${PV_ARCHS}"

# $1 = label, $2 = plugin path, rest = command prefix
run_pluginval() {
    local label="$1" plugin="$2"; shift 2
    local out="${LOG_DIR}/pluginval-${label}"
    mkdir -p "$out"
    echo "==> pluginval (${label}, strictness ${STRICTNESS})"
    if "$@" "$PV" --strictness-level "$STRICTNESS" --validate-in-process --timeout-ms 600000 \
        --output-dir "$out" --validate "$plugin" >"${out}/console.txt" 2>&1; then
        echo "    passed"
    else
        tail -n 80 "${out}/console.txt"
        echo "    FAILED (full log: ${out}/console.txt)"
        FAILED+=("pluginval-${label}")
    fi
}

run_pluginval "vst3-${HOST_ARCH}" "$VST3_PATH" env
run_pluginval "au-${HOST_ARCH}" "$AU_PATH" env
if [[ "$ROSETTA" == 1 ]]; then
    if [[ " ${PV_ARCHS} " == *" x86_64 "* ]]; then
        run_pluginval "vst3-x86_64-rosetta" "$VST3_PATH" arch -x86_64
        run_pluginval "au-x86_64-rosetta" "$AU_PATH" arch -x86_64
    else
        warn "pluginval ${PLUGINVAL_VERSION} has no x86_64 slice; the Intel slice is covered by auval only."
    fi
fi

if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "==> FAILED: ${FAILED[*]}" >&2
    exit 1
fi
echo "==> All plugin validations passed (logs in ${LOG_DIR})"
