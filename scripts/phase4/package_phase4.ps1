$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

$Temp = Join-Path $env:TEMP (
    "LendScope360_Phase4_" + [guid]::NewGuid().ToString("N")
)

$Destination = Join-Path $Root "dist\LendScope360_Phase4_Complete.zip"

New-Item -ItemType Directory -Path $Temp -Force | Out-Null

$Include = @(
    "docker-compose.phase4.yml",
    "sql\phase4",
    "src\lendscope\phase4.py",
    "tests\test_phase4.py",
    "scripts\phase4",
    "docs\PHASE4_IMPLEMENTATION.md",
    "docs\PHASE4_DATA_MODEL.md",
    ".env.phase4.example"
)

foreach ($Item in $Include) {

    $Source = Join-Path $Root $Item

    if (-not (Test-Path $Source)) {
        throw "Missing package file: $Item"
    }

    $Target = Join-Path $Temp $Item
    $Parent = Split-Path -Parent $Target

    New-Item -ItemType Directory -Path $Parent -Force | Out-Null

    if ((Get-Item $Source).PSIsContainer) {
        Copy-Item $Source $Target -Recurse -Force
    }
    else {
        Copy-Item $Source $Target -Force
    }
}

$ReportDir = Join-Path $Root "data\analytics\phase4\reports"

if (Test-Path $ReportDir) {

    $TargetReport = Join-Path $Temp "data\analytics\phase4\reports"

    New-Item -ItemType Directory -Path $TargetReport -Force | Out-Null

    Get-ChildItem $ReportDir -File |
        Where-Object {
            $_.Name -in @(
                "phase4_reconciliation_report.json",
                "phase4_kpi_reconciliation.csv",
                "phase4_aggregate_reconciliation.csv"
            )
        } |
        Copy-Item -Destination $TargetReport
}

$Dist = Split-Path -Parent $Destination

New-Item -ItemType Directory -Path $Dist -Force | Out-Null

if (Test-Path $Destination) {
    Remove-Item $Destination -Force
}

Compress-Archive `
    -Path (Join-Path $Temp "*") `
    -DestinationPath $Destination `
    -CompressionLevel Optimal

Remove-Item $Temp -Recurse -Force

$Zip = Get-Item $Destination

Write-Host ""
Write-Host "PHASE 4 PACKAGE CREATED"
Write-Host $Destination
Write-Host ("Size: {0:N0} bytes" -f $Zip.Length)