$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root

Get-Content ".env.phase4" | ForEach-Object {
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

uv run python -m lendscope.phase4 verify `
    --report-dir ".\data\analytics\phase4\reports"

if ($LASTEXITCODE -ne 0) {
    throw "Phase 4 warehouse verification failed."
}

Write-Host "PHASE 4 DATABASE VERIFICATION PASSED."