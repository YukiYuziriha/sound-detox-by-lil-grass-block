# Build the Windows VST3, CLAP, Standalone and installer, and verify the embedded payload.
# Use -KeepInstallerInBuildDirectory to skip copying the installer and VST3 to the repo root.
param([switch]$KeepInstallerInBuildDirectory, [switch]$BundleLocalFxp)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

# Prefer the CMake shipped with the C++ workload: an older CMake on PATH may not
# know the installed Visual Studio version and default to NMake (which rejects -A).
$cmake = $null
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) {
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($vs) {
        $cand = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
        if (Test-Path $cand) { $cmake = $cand }
    }
}
if (-not $cmake) { $cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source }
if (-not $cmake) { throw 'cmake not found (install CMake or the Visual Studio C++ workload)' }

$cache = 'plugin/build/CMakeCache.txt'
$copySetup = if ($KeepInstallerInBuildDirectory) { 'OFF' } else { 'ON' }
$bundleFxp = if ($BundleLocalFxp) { 'ON' } else { 'OFF' }
$setup = if ($KeepInstallerInBuildDirectory) {
    'plugin/build/SoundDetoxSetup_artefacts/Release/SoundDetoxSetup.exe'
} else { 'SoundDetoxSetup.exe' }

if (-not (Test-Path $cache)) {
    & $cmake -S plugin -B plugin/build -A x64 "-DFETCHCONTENT_BASE_DIR=$repo/plugin/_deps" "-DSF_COPY_SETUP_TO_ROOT=$copySetup" "-DSF_COPY_VST3_TO_ROOT=$copySetup" "-DSF_BUNDLE_LOCAL_FXP=$bundleFxp"
    if ($LASTEXITCODE -ne 0) { throw 'CMake configure failed' }
} else {
    & $cmake -S plugin -B plugin/build "-DSF_COPY_SETUP_TO_ROOT=$copySetup" "-DSF_COPY_VST3_TO_ROOT=$copySetup" "-DSF_BUNDLE_LOCAL_FXP=$bundleFxp"
    if ($LASTEXITCODE -ne 0) { throw 'CMake configure failed' }
}

# Respect CMAKE_BUILD_PARALLEL_LEVEL set by the documented HalfCpu wrapper.
& $cmake --build plugin/build --config Release --target SoundDetoxCaptureGainTest
if ($LASTEXITCODE -ne 0) { throw 'Capture gain test build failed' }
& './plugin/build/Release/SoundDetoxCaptureGainTest.exe'
if ($LASTEXITCODE -ne 0) { throw 'Capture gain test failed' }

& $cmake --build plugin/build --config Release --target SoundDetoxSetup
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }

$py = Join-Path $repo '.venv/Scripts/python.exe'
if (-not (Test-Path $py)) { $py = 'python' }
$check = @'
import ctypes as c
from ctypes import wintypes as w
import io
from pathlib import Path
import sys
import zipfile

exe = Path(sys.argv[1])
assert exe.is_file(), "SoundDetoxSetup.exe missing"

# Read RCDATA 101 as data only: never launch the installer or map it for execution.
k32 = c.WinDLL("kernel32", use_last_error=True)
def bind(name, result, *args):
    fn = getattr(k32, name)
    fn.restype, fn.argtypes = result, args
    return fn

load_library = bind("LoadLibraryExW", w.HMODULE, w.LPCWSTR, w.HANDLE, w.DWORD)
find_resource = bind("FindResourceW", w.HANDLE, w.HMODULE, c.c_void_p, c.c_void_p)
load_resource = bind("LoadResource", w.HANDLE, w.HMODULE, w.HANDLE)
resource_size = bind("SizeofResource", w.DWORD, w.HMODULE, w.HANDLE)
lock_resource = bind("LockResource", c.c_void_p, w.HANDLE)
free_library = bind("FreeLibrary", w.BOOL, w.HMODULE)

module = load_library(str(exe.resolve()), None, 2)  # LOAD_LIBRARY_AS_DATAFILE
if not module:
    raise c.WinError(c.get_last_error())
try:
    resource = find_resource(module, 101, 10)  # RT_RCDATA
    size = resource_size(module, resource) if resource else 0
    data = load_resource(module, resource) if size else None
    ptr = lock_resource(data) if data else None
    assert ptr, "No embedded payload in SoundDetoxSetup.exe"
    payload = c.string_at(ptr, size)
finally:
    free_library(module)
assert payload == Path("plugin/build/payload.zip").read_bytes(), "Embedded payload differs from the built ZIP"

with zipfile.ZipFile(io.BytesIO(payload)) as zf:
    assert zf.testzip() is None, "Embedded payload is corrupt"
    names = set(zf.namelist())
    artefacts = Path("plugin/build/SerumFinder_artefacts/Release")
    for name, fmt in (("Sound Detox.clap", "CLAP"), ("SoundDetox.exe", "Standalone")):
        assert name in names, f"payload.zip missing {name}"
        assert zf.read(name) == (artefacts / fmt / name).read_bytes(), f"Embedded {name} differs from built file"
for req in ("payload_version.txt", "models/timbre_encoder_v3.onnx", "models/basic_pitch_nmp.onnx", "server.py", "config.py",
            "index_library.py", "requirements.txt", "src/legacy_converter.py",
            "Sound Detox.vst3/Contents/x86_64-win/Sound Detox.vst3", "licenses/clap-juce-extensions.txt",
            "licenses/clap.txt", "licenses/clap-helpers.txt", "licenses/BasicPitch-LICENSE.txt",
            "licenses/BasicPitch-NOTICE.txt"):
    assert req in names, f"payload.zip missing {req}"
mac = [n for n in names if n.startswith("Sound Detox.component/") or "/Contents/MacOS/" in n or n.endswith(".icns")]
assert not mac, f"macOS artifacts in Windows payload: {mac[:10]}"
converter = "tools/flp-extract-fxp.exe"
if sys.argv[2] == "ON":
    assert {converter, "tools/flp-extract-fxp-LICENSE.txt", "tools/flp-extract-fxp-SOURCE.txt"} <= names
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        built = Path("plugin/build/fxp-converter/cargo-target/x86_64-pc-windows-msvc/release/flp-extract-fxp.exe")
        assert zf.read(converter) == built.read_bytes(), "Embedded converter differs from pinned build"
else:
    assert not any("flp-extract-fxp" in n.lower() for n in names), "Converter files leaked into payload"
print(f"OK: SoundDetoxSetup.exe {exe.stat().st_size / 1048576:.2f} MB, payload {len(names)} entries")
'@
$check | & $py -I - $setup $bundleFxp
if ($LASTEXITCODE -ne 0) { throw 'Payload verification failed' }
