#!/usr/bin/env bash
# Run the full GeoTree pipeline end-to-end.
# Pre-reqs:
#   1. python -m venv .venv && source .venv/bin/activate
#   2. pip install -r requirements.txt
#   3. cp .env.example .env   # and set MAPILLARY_TOKEN

set -euo pipefail

python scripts/01_build_dataset.py --config config.yaml
python scripts/02_train_and_evaluate.py --config config.yaml

echo
echo "Done. Results are at results/results.json"
