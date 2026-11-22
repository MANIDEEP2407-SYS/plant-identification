"""Phase 2: feature extraction + head training + evaluation.

Reads data/processed/manifest.parquet, writes results/results.json and
results/heads.pkl and prints a readable summary.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from src.train import run
from src.utils import get_logger, load_config

logger = get_logger(__name__)


def _print_summary(payload: dict) -> None:
    print("\n==== GeoTree results ====\n")
    hdr = f"{'model':24s} {'cond':12s} {'n':>5s} {'top1':>8s} {'top1_95CI':>18s} {'macro_f1':>10s}"
    print(hdr)
    print("-" * len(hdr))
    for r in payload["results"]:
        ci = f"[{r['top1_ci'][0]:.3f},{r['top1_ci'][1]:.3f}]"
        print(f"{r['model']:24s} {r['condition']:12s} {r['n']:>5d} "
              f"{r['top1']:>8.4f} {ci:>18s} {r['macro_f1']:>10.4f}")
    print()


def main(cfg_path: str, manifest: str):
    cfg = load_config(cfg_path)
    payload = run(manifest, cfg)
    _print_summary(payload)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--manifest", default="data/processed/manifest.parquet")
    args = ap.parse_args()
    main(args.config, args.manifest)
