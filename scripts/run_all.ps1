# Run the full GeoTree pipeline end-to-end from PowerShell.
# Pre-reqs:
#   1. python -m venv .venv ; .\.venv\Scripts\Activate.ps1
#   2. pip install -r requirements.txt
#   3. Copy .env.example to .env and set MAPILLARY_TOKEN=<your-token>

$ErrorActionPreference = "Stop"

# Phase 1: dataset build (idempotent; cache-friendly)
python scripts/01_build_dataset.py --config config.yaml

# Phase 2: features, training, evaluation
python scripts/02_train_and_evaluate.py --config config.yaml

# Phase 3: fill abstract placeholders
python scripts/03_make_abstract.py `
    --results results/results.json `
    --abstract paper/abstract.md `
    --out paper/abstract_filled.md `
    --manifest data/processed/manifest.parquet

# Phase 4: full supplementary report
python scripts/04_make_report.py `
    --results results/results.json `
    --manifest data/processed/manifest.parquet `
    --out paper/supplement.md

Write-Host ""
Write-Host "Done." -ForegroundColor Green
Write-Host "  Results:    results/results.json"
Write-Host "  Abstract:   paper/abstract_filled.md"
Write-Host "  Supplement: paper/supplement.md"
