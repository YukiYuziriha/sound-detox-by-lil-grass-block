# Install the locally built Sound Detox VST3 without changing library settings.
param(
    [string]$TargetDir = "C:\Program Files\Common Files\VST3"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildRoot = Join-Path $ProjectRoot "plugin\build"
$Bundles = @(
    (Join-Path $BuildRoot "SerumFinder_artefacts\Release\VST3\Sound Detox.vst3")
)

foreach ($b in $Bundles) {
    if (-not (Test-Path $b)) {
        throw "Built VST3 not found at: $b`nBuild the plugin first with CMake."
    }
}

# 1. Write %APPDATA%\SerumFinder\backend.json so the VST3 knows where Python & server.py live
$AppDataDir = Join-Path $env:APPDATA "SerumFinder"
New-Item -ItemType Directory -Force -Path $AppDataDir | Out-Null

$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$PythonwExe = Join-Path $ProjectRoot ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $PythonwExe)) { $PythonwExe = $PythonExe }

$BackendInfo = @{
    project_root  = $ProjectRoot
    python_exe    = $PythonExe
    pythonw_exe   = $PythonwExe
    server_script = (Join-Path $ProjectRoot "server.py")
    host          = "127.0.0.1"
    port          = 8765
} | ConvertTo-Json -Depth 3

$DiscoveryPath = Join-Path $AppDataDir "backend.json"
Set-Content -Path $DiscoveryPath -Value $BackendInfo -Encoding UTF8
Write-Host "Wrote backend discovery file: $DiscoveryPath"

# 2. Copy the VST3 bundle into TargetDir (elevate via UAC if Program Files requires Admin)
function Copy-PluginBundle {
    param([string]$Src, [string]$Dst)
    if (Test-Path $Dst) {
        Remove-Item -Recurse -Force $Dst
    }
    Copy-Item -Recurse -Force $Src $Dst
}

try {
    New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
    foreach ($b in $Bundles) {
        $dst = Join-Path $TargetDir (Split-Path -Leaf $b)
        Copy-PluginBundle -Src $b -Dst $dst
        Write-Host "Installed -> $dst"
    }
    foreach ($name in @('Serum Finder.vst3', 'Serum Finder FX.vst3')) {
        $old = Join-Path $TargetDir $name
        if (Test-Path $old) { Remove-Item -Recurse -Force $old }
    }
}
catch [System.UnauthorizedAccessException] {
    Write-Host "Administrator permission required to write to '$TargetDir'. Requesting elevation..."
    # Single-quoted PowerShell literals: double any apostrophe inside a path
    function Quote-Ps([string]$s) { "'" + $s.Replace("'", "''") + "'" }
    $cmds = @("New-Item -ItemType Directory -Force -Path $(Quote-Ps $TargetDir) | Out-Null")
    foreach ($b in $Bundles) {
        $dst = Join-Path $TargetDir (Split-Path -Leaf $b)
        $cmds += "if (Test-Path $(Quote-Ps $dst)) { Remove-Item -Recurse -Force $(Quote-Ps $dst) }; Copy-Item -Recurse -Force $(Quote-Ps $b) $(Quote-Ps $dst)"
    }
    foreach ($name in @('Serum Finder.vst3', 'Serum Finder FX.vst3')) {
        $old = Join-Path $TargetDir $name
        $cmds += "if (Test-Path $(Quote-Ps $old)) { Remove-Item -Recurse -Force $(Quote-Ps $old) }"
    }
    $joined = $cmds -join "; "
    Start-Process powershell -Verb RunAs -Wait -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $joined
}

Write-Host 'Rescan your DAW for "Sound Detox".'
Write-Host 'Manage preset and sample libraries in the plugin.'
