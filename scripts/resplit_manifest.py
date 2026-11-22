"""Reassign train/val/test splits on an existing manifest without refetching.

Two modes:
  --mode within    : whole-block random split within each city (default)
  --mode cross     : hold out --test-city entirely; split the rest

Writes manifest_{mode}.parquet alongside the input, preserving everything
else (image paths, blocks, etc.).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import pandas as pd

from src.data.splits import split_by_blocks, split_cross_city
from src.utils import get_logger, load_config

logger = get_logger("resplit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_strict.parquet")
    ap.add_argument("--mode", choices=["within", "cross"], default="within")
    ap.add_argument("--test-city", default="DC",
                    help="For --mode cross: city to hold out as test.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config("config.yaml")
    df = pd.read_parquet(args.manifest)
    if "split" in df.columns:
        df = df.drop(columns=["split"])
    if args.mode == "within":
        df = split_by_blocks(
            df,
            cfg["splits"]["train_frac"],
            cfg["splits"]["val_frac"],
            cfg["splits"]["test_frac"],
            seed=cfg["splits"]["random_seed"],
        )
    else:
        df = split_cross_city(df, test_city=args.test_city,
                              seed=cfg["splits"]["random_seed"])

    out = args.out
    if out is None:
        suffix = args.mode if args.mode == "within" else f"cross_{args.test_city}"
        out = str(Path(args.manifest).with_name(f"manifest_{suffix}.parquet"))
    df.to_parquet(out, index=False)
    logger.info("Wrote %s (%d rows)", out, len(df))


if __name__ == "__main__":
    main()
