$ErrorActionPreference = "Stop"

$Python = ".\.venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    throw "Virtual environment was not found."
}

$env:PYTHONPATH = (Resolve-Path ".\src").Path

Write-Host "`n1. CLI verification"

& $Python -m lendscope --help

if ($LASTEXITCODE -ne 0) {
    throw "CLI check failed."
}

Write-Host "`n2. Automated tests"

& $Python -m pytest -q

if ($LASTEXITCODE -ne 0) {
    throw "Automated tests failed."
}

Write-Host "`n3. Full dataset audit"

& $Python -m lendscope audit `
    --input ".\data\raw\lending_club\accepted_2007_to_2018Q4.csv.gz" `
    --output-dir ".\data\reports\phase1_complete" `
    --chunksize 100000

if ($LASTEXITCODE -ne 0) {
    throw "Full audit failed."
}

Write-Host "`n4. Full preprocessing"

& $Python -m lendscope preprocess `
    --input ".\data\raw\lending_club\accepted_2007_to_2018Q4.csv.gz" `
    --output ".\data\processed\accepted_loans_cleaned.csv.gz" `
    --chunksize 100000

if ($LASTEXITCODE -ne 0) {
    throw "Preprocessing failed."
}

Write-Host "`nPHASE 1 VALIDATION COMMANDS COMPLETED."
