$ErrorActionPreference = "Stop"

$Python = ".\.venv\Scripts\python.exe"

$env:PYTHONPATH = (Resolve-Path ".\src").Path

Write-Host "`n1. Full regression test suite"

& $Python -W error::FutureWarning -m pytest -q

if ($LASTEXITCODE -ne 0) {
    throw "Automated tests failed."
}

Write-Host "`n2. Full Phase 3 analysis"

& $Python -m lendscope.phase3 `
    --input ".\data\processed\phase2\accepted_loans_phase2_features.csv.gz" `
    --output-dir ".\data\analytics\phase3" `
    --chunksize 100000

if ($LASTEXITCODE -ne 0) {
    throw "Phase 3 analysis failed."
}

Write-Host "`n3. Independent output verification"

& $Python -m lendscope.phase3 `
    --output-dir ".\data\analytics\phase3" `
    --verify-existing `
    --expected-rows 2260701

if ($LASTEXITCODE -ne 0) {
    throw "Independent output verification failed."
}

Write-Host "`nPHASE 3 VALIDATION COMPLETED"
