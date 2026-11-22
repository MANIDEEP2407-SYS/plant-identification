# Run street-level fetch + train + eval + report (assumes overhead crops are already cached).
$ErrorActionPreference = "Stop"
python scripts/01_build_dataset.py --config config.yaml
python scripts/02_train_and_evaluate.py --config config.yaml
python scripts/03_make_abstract.py `
    --results results/results.json `
    --abstract paper/abstract.md `
    --out paper/abstract_filled.md `
    --manifest data/processed/manifest.parquet
python scripts/04_make_report.py `
    --results results/results.json `
    --manifest data/processed/manifest.parquet `
    --out paper/supplement.md
Write-Host "Done. See paper/abstract_filled.md and paper/supplement.md" -ForegroundColor Green
