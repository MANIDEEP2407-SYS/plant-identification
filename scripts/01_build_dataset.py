"""Phase 1: build the manifest.

  1. Download and normalise NYC + SF + DC inventories.
  2. Filter to the target species.
  3. Cap per (city, species) group for runtime.
  4. Assign geohash blocks and train/val/test splits.
  5. Fetch overhead crop (NAIP via Planetary Computer) for each tree.
  6. Fetch best-matching Mapillary image for each tree.
  7. Write the manifest (manifest.parquet) with per-tree image paths.

Idempotent: already-downloaded images are skipped.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from dotenv import load_dotenv

from src.data.inventories import (
    balance_and_cap,
    filter_target_species,
    load_all_inventories,
)
from src.data.overhead import OverheadFetcher
from src.data.splits import assign_blocks, split_by_blocks
from src.data.streetlevel import StreetLevelFetcher
from src.utils import ensure_dir, get_logger, load_config

logger = get_logger(__name__)


def main(cfg_path: str, limit_rows: int | None):
    load_dotenv()
    cfg = load_config(cfg_path)

    # 1-3: inventories -> filter -> cap
    df = load_all_inventories(cfg)
    df = filter_target_species(df, cfg["target_species"])
    df = balance_and_cap(df, cfg["max_trees_per_species_per_city"],
                        seed=cfg["splits"]["random_seed"])

    # 4: blocks + splits
    df = assign_blocks(df, cfg["splits"]["geohash_precision"])
    df = split_by_blocks(
        df,
        cfg["splits"]["train_frac"],
        cfg["splits"]["val_frac"],
        cfg["splits"]["test_frac"],
        seed=cfg["splits"]["random_seed"],
    )

    if limit_rows is not None:
        df = df.head(limit_rows).copy()
        logger.info("DEV: limited manifest to %d rows", len(df))

    # 5: overhead
    overhead = OverheadFetcher(cfg)
    df = overhead.fetch_batch(df)

    # 6: streetlevel
    street = StreetLevelFetcher(cfg)
    df = street.fetch_batch(df)

    # 7: write manifest
    out_dir = ensure_dir(cfg["paths"]["processed_dir"])
    out = out_dir / "manifest.parquet"
    try:
        df.to_parquet(out, index=False)
    except Exception:
        out = out_dir / "manifest.csv"
        df.to_csv(out, index=False)
    logger.info("Manifest written to %s (%d rows)", out, len(df))

    # Quick coverage report.
    n_oh = df["overhead_path"].notna().sum()
    n_st = df["street_path"].notna().sum()
    n_both = (df["overhead_path"].notna() & df["street_path"].notna()).sum()
    logger.info("Overhead OK: %d / %d (%.1f%%)", n_oh, len(df), 100 * n_oh / max(1, len(df)))
    logger.info("Street OK:   %d / %d (%.1f%%)", n_st, len(df), 100 * n_st / max(1, len(df)))
    logger.info("Both OK:     %d / %d (%.1f%%)", n_both, len(df), 100 * n_both / max(1, len(df)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--limit", type=int, default=None,
                    help="Dev switch: cap total rows after balancing")
    args = ap.parse_args()
    main(args.config, args.limit)
