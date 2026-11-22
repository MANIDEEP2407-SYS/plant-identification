"""Fetch per-tree NAIP + Sentinel-2 time series for Track B.

Scope: trees in --manifest that have BOTH views (default: the strict manifest).
This keeps the fetch focused on the actual eval set and avoids wasting
STAC time on trees that will not be used.

NAIP is fast (handful of items per point, already cached by Planetary
Computer's signed URLs). S2 is the slow part: `s2_months_back` months × up
to 5 items each × 3 bands per item. 12 months × ~2 s/month per tree
yields ~24 min of real wall time per 1000 trees with max_workers=6.

Writes:
    data/raw/overhead_ts/<tree_id>/
        naip_<yyyymmdd>.png
        s2_<yyyymm>.png
        manifest.json
    data/processed/overhead_ts_manifest.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import pandas as pd

from src.data.overhead_timeseries import OverheadTimeseriesFetcher, write_manifest
from src.utils import get_logger, load_config

logger = get_logger("fetch_oh_ts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_strict.parquet")
    ap.add_argument("--both-views-only", action="store_true", default=True)
    ap.add_argument("--s2-months", type=int, default=12)
    ap.add_argument("--max-naip", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    cfg = load_config("config.yaml")
    df = pd.read_parquet(args.manifest)
    if args.both_views_only:
        m = df["overhead_path"].notna() & df["street_path"].notna()
        df = df[m].reset_index(drop=True)
    logger.info("Fetching overhead timeseries for %d trees "
                "(s2_months=%d, max_naip=%d, workers=%d)",
                len(df), args.s2_months, args.max_naip, args.workers)

    fetcher = OverheadTimeseriesFetcher(
        cfg,
        s2_months_back=args.s2_months,
        max_naip_items=args.max_naip,
    )
    out_df = fetcher.fetch_batch(df, max_workers=args.workers)
    logger.info("Fetched %d (tree, frame) rows total.", len(out_df))

    if len(out_df):
        logger.info("Breakdown by modality:\n%s",
                    out_df.groupby("modality").size().to_string())
        write_manifest(out_df, cfg)
    else:
        logger.warning("No frames fetched.")


if __name__ == "__main__":
    main()
