<#
.SYNOPSIS
    Reproducible Windows setup script for AETHER.
.DESCRIPTION
    Creates a Python virtual environment, installs pinned dependencies,
    downloads the official MediaPipe hand_landmarker.task model, and runs tests.
#>
param(
    [switch]$SkipTests,
    [switch]$Dev
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "=== AETHER Setup ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[1/4] Creating Python virtual environment (.venv)..." -ForegroundColor Yellow
    python -m venv .venv
} else {
    Write-Host "[1/4] Virtual environment already exists." -ForegroundColor Green
}

$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Req = if ($Dev) { "requirements-dev.txt" } else { "requirements.txt" }

Write-Host "[2/4] Installing dependencies from $Req..." -ForegroundColor Yellow
& $Py -m pip install --upgrade pip
& $Py -m pip install -r $Req

Write-Host "[3/4] Downloading official MediaPipe Hand Landmarker model..." -ForegroundColor Yellow
& $Py scripts\download_model.py

if (-not $SkipTests) {
    Write-Host "[4/4] Running automated test suite..." -ForegroundColor Yellow
    & $Py -m pytest -v
} else {
    Write-Host "[4/4] Skipping tests." -ForegroundColor DarkGray
}

Write-Host "`nSetup complete! Launch AETHER with:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\python.exe main.py" -ForegroundColor Cyan
