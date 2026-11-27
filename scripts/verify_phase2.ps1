
$ErrorActionPreference = "Stop"

$Python = ".\.venv\Scripts\python.exe"

$env:PYTHONPATH = (Resolve-Path ".\src").Path

Write-Host "`n1. Automated tests"

& $Python -m pytest -q

if ($LASTEXITCODE -ne 0) {
    throw "Phase 2 tests failed."
}

Write-Host "`n2. Existing output verification"

& $Python -m lendscope.phase2 `
    --input ".\data\processed\accepted_loans_cleaned.csv.gz" `
    --output ".\data\processed\phase2\accepted_loans_phase2_features.csv.gz" `
    --report-dir ".\data\reports\phase2_complete" `
    --verify-existing

if ($LASTEXITCODE -ne 0) {
    throw "Phase 2 output verification failed."
}

Write-Host "`nPHASE 2 VERIFICATION PASSED"
