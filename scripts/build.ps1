<#
.SYNOPSIS
    Build a standalone Windows executable for AETHER using PyInstaller.
#>
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "Virtual environment not found. Run .\scripts\setup.ps1 -Dev first."
}

Write-Host "Installing/checking pinned dev dependencies (including PyInstaller)..." -ForegroundColor Yellow
& $Py -m pip install -r requirements-dev.txt

Write-Host "Ensuring model file and UI fonts exist..." -ForegroundColor Yellow
& $Py scripts\download_model.py
& $Py scripts\download_fonts.py

Write-Host "Building AETHER executable..." -ForegroundColor Cyan
& $Py -m PyInstaller --clean --noconfirm aether.spec

Write-Host "`nBuild complete! Output: dist\AETHER\AETHER.exe" -ForegroundColor Green
