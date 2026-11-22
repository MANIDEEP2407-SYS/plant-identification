#!/usr/bin/env pwsh
# Runs the full experimental matrix post-build.
#
#   1. refilter streetlevel to produce manifest_strict.parquet
#   2. build within-city and cross-city splits
#   3. Track A (match-aware fusion) on both splits
#   4. Track B (multi-temporal) on both splits
#   5. Combined A+B on both splits
#
# Prerequisite: scripts/01_build_dataset.py has been run and the base
# manifest exists under data/processed/.

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

Write-Host "`n=== 1. Refilter streetlevel (strict) ===" -ForegroundColor Cyan
python scripts/refilter_streetlevel.py

Write-Host "`n=== 2. Build within-city + cross-city DC splits ===" -ForegroundColor Cyan
python scripts/resplit_manifest.py --mode within `
    --manifest data/processed/manifest_strict.parquet `
    --out data/processed/manifest_strict_within.parquet
python scripts/resplit_manifest.py --mode cross --test-city DC `
    --manifest data/processed/manifest_strict.parquet `
    --out data/processed/manifest_strict_cross_DC.parquet

foreach ($cfg in @(
    @{ Tag = "within"; Manifest = "data/processed/manifest_strict_within.parquet" },
    @{ Tag = "cross_DC"; Manifest = "data/processed/manifest_strict_cross_DC.parquet" }
)) {
    Write-Host "`n=== 3. Track A (match-aware) — split=$($cfg.Tag) ===" -ForegroundColor Cyan
    python scripts/05_train_matchaware.py --epochs 80 `
        --manifest $cfg.Manifest --out-tag "matchaware_$($cfg.Tag)"

    Write-Host "`n=== 4. Track B (multi-temporal, satellite+single-street) — split=$($cfg.Tag) ===" -ForegroundColor Cyan
    python scripts/06_train_multitemporal.py --epochs 80 `
        --manifest $cfg.Manifest --out-tag "multitemporal_$($cfg.Tag)"

    Write-Host "`n=== 5. Combined A+B — split=$($cfg.Tag) ===" -ForegroundColor Cyan
    python scripts/07_train_combined.py --epochs 80 `
        --manifest $cfg.Manifest --out-tag "combined_$($cfg.Tag)"
}

Write-Host "`n=== Done. Results under results/ ===" -ForegroundColor Green
