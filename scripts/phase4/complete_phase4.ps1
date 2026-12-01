$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root

$Branch = (& git branch --show-current).Trim()

if ($Branch -ne "phase4-sql-data-warehouse") {
    throw "Switch to phase4-sql-data-warehouse before running Phase 4."
}

$EnvPath = Join-Path $Root ".env.phase4"

if (-not (Test-Path $EnvPath)) {
    throw ".env.phase4 is missing. Run the Phase 4 builder first."
}

Get-Content $EnvPath | ForEach-Object {
    $Line = $_.Trim()

    if ($Line -and -not $Line.StartsWith("#") -and $Line.Contains("=")) {
        $Parts = $Line.Split("=", 2)

        [Environment]::SetEnvironmentVariable(
            $Parts[0].Trim(),
            $Parts[1].Trim(),
            "Process"
        )
    }
}

Write-Host "`n1. Running Phase 4 unit tests..."

uv run --extra dev python -W error::FutureWarning -m pytest -q tests/test_phase4.py

if ($LASTEXITCODE -ne 0) {
    throw "Phase 4 tests failed."
}

Write-Host "`n2. Starting dedicated PostgreSQL 16..."

docker compose `
    --env-file .env.phase4 `
    -f docker-compose.phase4.yml `
    -p lendscope360-phase4 `
    up -d --wait

if ($LASTEXITCODE -ne 0) {
    throw "PostgreSQL container did not become healthy."
}

Write-Host "`n3. Loading Phase 3 data into PostgreSQL..."

uv run python -m lendscope.phase4 load `
    --input ".\data\analytics\phase3\sql\fact_loans.csv.gz" `
    --phase3-dir ".\data\analytics\phase3" `
    --report-dir ".\data\analytics\phase4\reports"

if ($LASTEXITCODE -ne 0) {
    throw "Phase 4 ETL or reconciliation failed."
}

Write-Host "`n4. Independent warehouse verification..."

& (Join-Path $PSScriptRoot "verify_phase4.ps1")

if ($LASTEXITCODE -ne 0) {
    throw "Phase 4 verification failed."
}

Write-Host "`n5. Creating final Phase 4 ZIP..."

& (Join-Path $PSScriptRoot "package_phase4.ps1")

if ($LASTEXITCODE -ne 0) {
    throw "Phase 4 packaging failed."
}

Write-Host "`nPHASE 4 COMPLETED."