<#
.SYNOPSIS
    Build self-contained Windows installers (.exe via Inno Setup, .msi via WiX v5, and portable .zip).
.PARAMETER SkipPyInstaller
    Reuse an existing dist\AETHER build instead of rebuilding it.
.PARAMETER IncludeVCRedist
    Download Microsoft VC++ 2015-2022 x64 Redistributable into installer\redist\ so Setup.exe checks/installs it offline.
#>
param(
    [switch]$SkipPyInstaller,
    [switch]$IncludeVCRedist
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$cfg = Get-Content "config\default.json" -Raw | ConvertFrom-Json
$Version = "$($cfg.app.version)"
$MsiVersion = "$Version.0"

if (-not $SkipPyInstaller) {
    & "$PSScriptRoot\build.ps1"
}

if (-not (Test-Path "dist\AETHER\AETHER.exe")) {
    throw "dist\AETHER\AETHER.exe not found. Run without -SkipPyInstaller first."
}

New-Item -ItemType Directory -Force -Path "release" | Out-Null

if ($IncludeVCRedist) {
    New-Item -ItemType Directory -Force -Path "installer\redist" | Out-Null
    Write-Host "Downloading VC++ 2015-2022 x64 Redistributable..." -ForegroundColor Yellow
    Invoke-WebRequest -Uri "https://aka.ms/vs/17/release/vc_redist.x64.exe" -OutFile "installer\redist\vc_redist.x64.exe" -UseBasicParsing
}

# 1. Inno Setup (.exe)
$iscc = Get-Command iscc.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $iscc -and (Test-Path "C:\Program Files (x86)\Inno Setup 6\ISCC.exe")) {
    $iscc = "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
}
if ($iscc) {
    Write-Host "Building AETHER-Setup-$Version-x64.exe..." -ForegroundColor Cyan
    & $iscc "/DMyAppVersion=$Version" "installer\AETHER.iss"
} else {
    Write-Warning "Inno Setup 6 (ISCC.exe) not installed — skipping Setup.exe."
}

# 2. WiX v5 (.msi)
$wix = Get-Command wix.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if ($wix) {
    Write-Host "Building AETHER-$Version-x64.msi..." -ForegroundColor Cyan
    $srcDir = (Resolve-Path "dist\AETHER").Path
    & $wix build -b "SourceDir=$srcDir" -d AppVersion=$MsiVersion installer\AETHER.wxs -o "release\AETHER-$Version-x64.msi"
} else {
    Write-Warning "WiX Toolset v5 (wix.exe) not installed — skipping .msi."
}

# 3. Portable ZIP
$zipPath = "release\AETHER-$Version-windows-x64.zip"
Write-Host "Packaging $zipPath..." -ForegroundColor Cyan
Compress-Archive -Path "dist\AETHER\*" -DestinationPath $zipPath -Force

Write-Host "`nArtifacts created in release\:" -ForegroundColor Green
Get-ChildItem "release" | Select-Object Name, @{Name="SizeMB";Expression={[math]::Round($_.Length / 1MB, 1)}} | Format-Table -AutoSize
