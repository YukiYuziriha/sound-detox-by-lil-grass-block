param(
    [string]$TargetDir = "C:\Program Files\Common Files\VST3"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuiltVst3 = Join-Path $ProjectRoot "plugin\build\SerumFinder_artefacts\Release\VST3\Serum Finder.vst3"

if (-not (Test-Path $BuiltVst3)) {
    throw "Built VST3 not found at: $BuiltVst3`nBuild the plugin first with CMake."
}

# 1. Write %APPDATA%\SerumFinder\backend.json so the VST3 knows where Python & server.py live
$AppDataDir = Join-Path $env:APPDATA "SerumFinder"
New-Item -ItemType Directory -Force -Path $AppDataDir | Out-Null

$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$PythonwExe = Join-Path $ProjectRoot ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $PythonwExe)) { $PythonwExe = $PythonExe }

$BackendInfo = @{
    project_root = $ProjectRoot
    python_exe   = $PythonExe
    pythonw_exe  = $PythonwExe
    server_script = (Join-Path $ProjectRoot "server.py")
    host         = "127.0.0.1"
    port         = 8765
} | ConvertTo-Json -Depth 3

$DiscoveryPath = Join-Path $AppDataDir "backend.json"
Set-Content -Path $DiscoveryPath -Value $BackendInfo -Encoding UTF8
Write-Host "Wrote backend discovery file: $DiscoveryPath"

# 2. Copy SerumFinder.vst3 into VST3 folder (elevate via UAC if Program Files requires Admin)
$DestVst3 = Join-Path $TargetDir "Serum Finder.vst3"

function Copy-PluginBundle {
    param([string]$Src, [string]$Dst)
    if (Test-Path $Dst) {
        Remove-Item -Recurse -Force $Dst
    }
    Copy-Item -Recurse -Force $Src $Dst
}

try {
    New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
    Copy-PluginBundle -Src $BuiltVst3 -Dst $DestVst3
    Write-Host "Installed SerumFinder.vst3 -> $DestVst3"
    Write-Host "Next step: Open FL Studio -> Options -> Manage plugins -> Find installed plugins."
}
catch [System.UnauthorizedAccessException] {
    Write-Host "Administrator permission required to write to '$TargetDir'. Requesting elevation..."
    $Cmd = "New-Item -ItemType Directory -Force -Path '$TargetDir' | Out-Null; if (Test-Path '$DestVst3') { Remove-Item -Recurse -Force '$DestVst3' }; Copy-Item -Recurse -Force '$BuiltVst3' '$DestVst3'"
    Start-Process powershell -Verb RunAs -Wait -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $Cmd
    if (Test-Path $DestVst3) {
        Write-Host "Installed SerumFinder.vst3 -> $DestVst3"
        Write-Host "Next step: Open FL Studio -> Options -> Manage plugins -> Find installed plugins."
    } else {
        throw "Installation was cancelled or failed."
    }
}
