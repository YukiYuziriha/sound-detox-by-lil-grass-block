# Rebuild Serum Finder.vst3, Serum Finder Capture.vst3 + SerumFinderSetup.exe locally on Windows and verify the embedded payload.
# Outputs land in the project root (git-ignored) for local testing only; GitHub Actions builds the released installers.
#
#   powershell -ExecutionPolicy Bypass -File scripts/build_windows.ps1

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
if (-not $cmake) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vs = & $vswhere -latest -products * -property installationPath
        $cand = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
        if (Test-Path $cand) { $cmake = $cand }
    }
}
if (-not $cmake) { throw 'cmake not found (install CMake or the Visual Studio C++ workload)' }

if (-not (Test-Path 'plugin/build/CMakeCache.txt')) {
    & $cmake -S plugin -B plugin/build -A x64 -DFETCHCONTENT_BASE_DIR="plugin/_deps"
    if ($LASTEXITCODE -ne 0) { throw 'CMake configure failed' }
}

& $cmake --build plugin/build --config Release --target SerumFinder_VST3 SerumFinderCapture_VST3 SerumFinder_Standalone SerumFinderSetup --parallel
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }

$py = Join-Path $repo '.venv/Scripts/python.exe'
if (-not (Test-Path $py)) { $py = 'python' }
$check = @'
import sys, zipfile
from pathlib import Path
exe = Path("SerumFinderSetup.exe")
assert exe.is_file(), "SerumFinderSetup.exe missing"
with zipfile.ZipFile("plugin/build/payload.zip") as zf:
    names = set(zf.namelist())
for req in ("payload_version.txt", "models/timbre_encoder_v3.onnx", "models/basic_pitch_nmp.onnx", "server.py"):
    assert req in names, f"payload.zip missing {req}"
assert any(n.startswith("Serum Finder.vst3/Contents/x86_64-win/") for n in names), "no Windows VST3 binary in payload"
assert any(n.startswith("Serum Finder Capture.vst3/Contents/x86_64-win/") for n in names), "no Windows Capture VST3 binary in payload"
assert "Serum Finder.exe" in names, "no desktop app (Serum Finder.exe) in payload"
mac = [n for n in names if n.split("/")[0].endswith((".component", ".app")) or "/Contents/MacOS/" in n or n.endswith(".icns")]
assert not mac, f"macOS artifacts in Windows payload: {mac[:10]}"
print(f"OK: SerumFinderSetup.exe {exe.stat().st_size / 1048576:.2f} MB, payload {len(names)} entries")
'@
$check | & $py -I -
if ($LASTEXITCODE -ne 0) { throw 'Payload verification failed' }
