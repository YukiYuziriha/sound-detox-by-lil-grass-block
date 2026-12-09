#!/usr/bin/env bash
set -euo pipefail

# Smoke-test the Python backend the way the installer sets it up:
#   1. Intel-Mac wheel check: every requirement resolves to a binary wheel for macOS x86_64
#      on each Python the installer accepts there (no compiling on users' machines).
#   2. Fresh venv + `pip install --prefer-binary -r requirements.txt` (same flags as the installer).
#   3. The installer's own import check, plus loading the bundled ONNX timbre model.
#   4. Start server.py and wait for GET /health to answer {"status": "ok"}.
# The server runs with a throwaway HOME/APPDATA so the real backend.json is never overwritten.
# It still reads the repo's config.json/index if present (read-only for /health); in CI there is none.
#
# Usage: bash scripts/smoke_backend.sh
# Env:   PYTHON (default python3), SMOKE_VENV_PYTHON (reuse an existing venv, skips steps 1-2),
#        INTEL_PYTHONS (default "3.10 3.11 3.12", empty to skip step 1), SMOKE_PORT (default 18765).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python3}"
INTEL_PYTHONS="${INTEL_PYTHONS-3.10 3.11 3.12}"
PORT="${SMOKE_PORT:-18765}"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sf-smoke.XXXXXX")"
SERVER_PID=""
cleanup() {
    if [[ -n "$SERVER_PID" ]]; then kill "$SERVER_PID" >/dev/null 2>&1 || true; fi
    rm -rf "$WORK_DIR"
}
trap cleanup EXIT

if [[ -n "${SMOKE_VENV_PYTHON:-}" ]]; then
    VENV_PY="$SMOKE_VENV_PYTHON"
    echo "==> Reusing ${VENV_PY} (skipping wheel check and pip install)"
else
    if [[ -n "$INTEL_PYTHONS" ]]; then
        echo "==> Intel Mac wheel check (Python ${INTEL_PYTHONS})"
        # pip evaluates environment markers for the *running* interpreter even with --platform,
        # so resolve requirements.txt's markers for darwin/x86_64 first.
        "$PYTHON" - requirements.txt "${WORK_DIR}/req-intel.txt" <<'PY'
import sys
from pip._vendor.packaging.requirements import Requirement

env = {"sys_platform": "darwin", "platform_system": "Darwin", "platform_machine": "x86_64", "os_name": "posix"}
out = []
for line in open(sys.argv[1], encoding="utf-8"):
    line = line.split("#", 1)[0].strip()
    if not line:
        continue
    req = Requirement(line)
    if req.marker is None or req.marker.evaluate(env):
        req.marker = None
        out.append(str(req))
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(out) + "\n")
print("    " + ", ".join(out))
PY
        for pyver in $INTEL_PYTHONS; do
            echo "    Python ${pyver} / macosx_11_0_x86_64"
            if ! "$PYTHON" -m pip install --dry-run --quiet --disable-pip-version-check --ignore-installed \
                --target "${WORK_DIR}/intel-target" --only-binary=:all: \
                --platform macosx_11_0_x86_64 --platform macosx_10_15_x86_64 --platform macosx_10_9_x86_64 \
                --python-version "$pyver" --implementation cp -r "${WORK_DIR}/req-intel.txt"; then
                echo "Error: requirements.txt has no complete set of x86_64 macOS wheels for Python ${pyver}." >&2
                exit 1
            fi
        done
    fi

    echo "==> Creating venv and installing requirements.txt"
    "$PYTHON" -m venv "${WORK_DIR}/venv"
    if [[ -x "${WORK_DIR}/venv/bin/python" ]]; then
        VENV_PY="${WORK_DIR}/venv/bin/python"
    else
        VENV_PY="${WORK_DIR}/venv/Scripts/python.exe"
    fi
    "$VENV_PY" -X utf8 -m pip install --disable-pip-version-check --prefer-binary -r requirements.txt
fi

echo "==> Import check (same modules as the installer)"
"$VENV_PY" -X utf8 -c "import numpy, librosa, soundfile, torch, transformers, onnxruntime, dawdreamer, pedalboard, fastapi, uvicorn, serum2_preset_loader, dotenv, multipart; print('ok')"

echo "==> Loading ONNX models & MP3 audio codec check"
"$VENV_PY" -X utf8 -c "
import io, numpy as np, onnxruntime as ort, soundfile as sf
for p in ('models/timbre_encoder_v3.onnx', 'models/basic_pitch_nmp.onnx'):
    s = ort.InferenceSession(p, providers=['CPUExecutionProvider'])
    print('   ', p, 'inputs:', [(i.name, i.shape) for i in s.get_inputs()])
t = (0.3 * np.sin(2 * np.pi * 220 * np.arange(4800) / 48000)).astype(np.float32)
buf = io.BytesIO()
sf.write(buf, np.stack([t, t], axis=1), 48000, format='MP3', subtype='MPEG_LAYER_III', bitrate_mode='CONSTANT', compression_level=0.25)
buf.seek(0)
y, sr = sf.read(buf)
assert y.shape[0] > 0 and sr == 48000, (y.shape, sr)
print('    mp3 ok:', len(buf.getvalue()), 'bytes')
"

echo "==> Render worker exits cleanly with its parent pipe open (no 'Fatal Python error' at shutdown)"
# No manifest: main() returns 2 right after the stdin watcher thread started. The old watcher
# held the stdin buffer lock and the worker aborted during interpreter shutdown.
set +e
sleep 5 | SERUM_FINDER_PARENT_PIPE=1 "$VENV_PY" -X utf8 -u -m src.render_worker >"${WORK_DIR}/worker.out" 2>"${WORK_DIR}/worker.err"
worker_rc=${PIPESTATUS[1]}
set -e
if [[ "$worker_rc" != "2" ]] || grep -q "Fatal Python error" "${WORK_DIR}/worker.err"; then
    echo "Error: render worker exited with ${worker_rc} (expected 2)." >&2
    cat "${WORK_DIR}/worker.out" "${WORK_DIR}/worker.err" >&2
    exit 1
fi
echo "    worker exit code 2, stderr clean"

if [[ "$(uname -s)" == "Darwin" ]]; then
    echo "==> Native crash in a render worker exits quietly (no macOS crash report / dialog)"
    for mode in segv abort; do
        set +e
        "$VENV_PY" -X utf8 -c "
import ctypes, os, sys
from src.render_worker import _exit_quietly_on_native_crash
_exit_quietly_on_native_crash()
if sys.argv[1] == 'segv':
    ctypes.string_at(0)
else:
    os.abort()
" "$mode" 2>"${WORK_DIR}/crash.err"
        crash_rc=$?
        set -e
        expected=11
        [[ "$mode" == "abort" ]] && expected=6
        if [[ "$crash_rc" != "$expected" ]]; then
            echo "Error: ${mode} test exited with ${crash_rc}, expected ${expected} (_exit from the signal handler)." >&2
            cat "${WORK_DIR}/crash.err" >&2
            exit 1
        fi
        echo "    ${mode}: exit code ${crash_rc}"
    done
fi

echo "==> Starting server.py on 127.0.0.1:${PORT}"
SMOKE_HOME="${WORK_DIR}/home"
mkdir -p "$SMOKE_HOME"
HOME="$SMOKE_HOME" APPDATA="$SMOKE_HOME" SERUM_FINDER_HOST=127.0.0.1 SERUM_FINDER_PORT="$PORT" \
    "$VENV_PY" -X utf8 server.py >"${WORK_DIR}/server.log" 2>&1 &
SERVER_PID=$!

health=""
for _ in $(seq 1 180); do
    if health="$(curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/health" 2>/dev/null)"; then
        break
    fi
    health=""
    if ! kill -0 "$SERVER_PID" >/dev/null 2>&1; then
        echo "Error: server.py exited during startup. Log:" >&2
        cat "${WORK_DIR}/server.log" >&2
        exit 1
    fi
    sleep 1
done
if [[ "$health" != *'"status":"ok"'* ]]; then
    echo "Error: /health did not report ok within 180 s (got: '${health}'). Log:" >&2
    cat "${WORK_DIR}/server.log" >&2
    exit 1
fi
echo "    /health -> ${health}"
echo "==> Backend smoke test passed"
