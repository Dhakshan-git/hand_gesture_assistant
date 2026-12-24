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

Write-Host "Installing/checking PyInstaller..." -ForegroundColor Yellow
& $Py -m pip install pyinstaller

Write-Host "Ensuring model file exists..." -ForegroundColor Yellow
& $Py scripts\download_model.py

Write-Host "Building AETHER executable..." -ForegroundColor Cyan
& $Py -m PyInstaller --clean --noconfirm aether.spec

Write-Host "`nBuild complete! Output: dist\AETHER\AETHER.exe" -ForegroundColor Green
