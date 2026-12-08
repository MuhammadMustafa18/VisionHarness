<#
.SYNOPSIS
  Builds the VisionHarness Windows desktop app and installers (.msi & -setup.exe)
  with both the Python CV backend and the Pi agent bridge bundled as Tauri sidecars.

.EXAMPLE
  .\scripts\build_desktop.ps1
  .\scripts\build_desktop.ps1 -SkipBackend
  .\scripts\build_desktop.ps1 -SkipBackend -SkipPi
#>
param(
    [switch]$SkipBackend,
    [switch]$SkipPi
)

$ErrorActionPreference = "Continue"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$TripleLine = (rustc -vV | Select-String "^host:\s*(.+)$").Matches[0].Groups[1].Value.Trim()
$BinDir = Join-Path $Root "web\src-tauri\binaries"
$ResDir = Join-Path $Root "web\src-tauri\resources"
$PyBuildDir = Join-Path $Root "build\pyinstaller"

New-Item -ItemType Directory -Force -Path $BinDir, $ResDir, $PyBuildDir | Out-Null

$BackendBin = Join-Path $BinDir "visionharness-server-$TripleLine.exe"
$NodeBin = Join-Path $BinDir "visionharness-node-$TripleLine.exe"
$PiBundle = Join-Path $ResDir "pi-bridge.mjs"

if (-not $SkipBackend) {
    Write-Host "==> Building Python backend sidecar ($TripleLine)" -ForegroundColor Cyan
    $VenvPython = Join-Path $Root "venv\Scripts\python.exe"
    if (-not (Test-Path $VenvPython)) {
        throw "Python venv not found at $VenvPython. Create it first with: python -m venv venv"
    }

    $PyInstallerExe = Join-Path $Root "venv\Scripts\pyinstaller.exe"
    if (-not (Test-Path $PyInstallerExe)) {
        Write-Host "==> Installing PyInstaller into venv..." -ForegroundColor Yellow
        & $VenvPython -m pip install pyinstaller
        if ($LASTEXITCODE -ne 0) { throw "Failed to install PyInstaller" }
    }

    & $VenvPython -m PyInstaller --noconfirm --clean `
        --distpath (Join-Path $PyBuildDir "dist") `
        --workpath (Join-Path $PyBuildDir "work") `
        (Join-Path $Root "packaging\visionharness-server.spec")
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }

    Copy-Item (Join-Path $PyBuildDir "dist\visionharness-server.exe") $BackendBin -Force
    Write-Host "==> Backend sidecar ready: $BackendBin" -ForegroundColor Green
}

if (-not (Test-Path $BackendBin)) {
    throw "Missing backend sidecar $BackendBin. Re-run without -SkipBackend."
}

if (-not $SkipPi) {
    Write-Host "==> Bundling Pi agent bridge ($TripleLine)" -ForegroundColor Cyan
    $NodePath = (Get-Command node).Source
    if (-not $NodePath -or -not (Test-Path $NodePath)) {
        throw "node.exe not found on PATH."
    }

    Push-Location (Join-Path $Root "services\pi-bridge")
    try {
        if (-not (Test-Path "node_modules")) {
            npm ci
            if ($LASTEXITCODE -ne 0) { throw "npm ci failed in services/pi-bridge" }
        }
        npx --yes esbuild server.js `
            --bundle `
            --platform=node `
            --format=esm `
            --target=node22 `
            "--outfile=$PiBundle" `
            "--banner:js=import { createRequire as __vhCreateRequire } from 'node:module'; const require = __vhCreateRequire(import.meta.url);"
        if ($LASTEXITCODE -ne 0) { throw "esbuild failed for pi-bridge" }
    } finally {
        Pop-Location
    }

    Copy-Item $NodePath $NodeBin -Force
    Write-Host "==> Pi bridge sidecar ready: $NodeBin + $PiBundle" -ForegroundColor Green
}

if (-not (Test-Path $NodeBin) -or -not (Test-Path $PiBundle)) {
    throw "Missing Pi bridge sidecar ($NodeBin) or bundle ($PiBundle). Re-run without -SkipPi."
}

Write-Host "==> Building Tauri desktop app and Windows installers" -ForegroundColor Cyan
Push-Location (Join-Path $Root "web")
try {
    npm run tauri build
    if ($LASTEXITCODE -ne 0) { throw "tauri build failed" }
} finally {
    Pop-Location
}

Write-Host "`nDone! Installers generated under web\src-tauri\target\release\bundle\" -ForegroundColor Green
