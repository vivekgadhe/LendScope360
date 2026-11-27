# LendScope 360 – Python Audit & Preprocessing

Starter implementation for the LendScope 360 credit-risk analytics project.

## Setup (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place the original source file at `data/raw/lending_club/accepted_2007_to_2018Q4.csv.gz`.

## Run
```powershell
python -m lendscope audit --input data/raw/lending_club/accepted_2007_to_2018Q4.csv.gz --output-dir data/reports/audit
python -m lendscope preprocess --input data/raw/lending_club/accepted_2007_to_2018Q4.csv.gz --output data/processed/accepted_loans_cleaned.csv
python -m pytest
```

The pipeline reads CSV/GZIP data in chunks, preserves raw data, reports missingness, and applies conservative cleaning only. It does not invent missing business metrics, impute every null, drop outliers, or train a model.

See `docs/PHASE_PLAN.md` for the full implementation roadmap.
