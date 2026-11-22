"""Pilot 1 — Mapillary temporal density.

For a random sample of N trees from the strict manifest, query Mapillary
for ALL images within the search radius (not just the single best pick)
and count distinct capture dates per tree. Reports the fraction of trees
with >= K pose-passing images across distinct dates (K = 2, 4).

This is the Track B go/no-go gate: if < 40% of trees have >= 2 pose-
passing frames across dates, pivot to satellite-only temporal track.

Requires MAPILLARY_TOKEN in the environment (same as streetlevel.py).
Output: pilot/temporal_density.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

from src.data.streetlevel import StreetLevelFetcher
from src.utils import LatLon, angular_diff, bearing_deg, ensure_dir, get_logger, haversine_m, load_config

logger = get_logger("pilot_temporal_density")


def _ms_to_date(ms: int | None) -> str | None:
    if ms is None:
        return None
    try:
        import datetime as dt
        return dt.datetime.utcfromtimestamp(int(ms) / 1000.0).date().isoformat()
    except Exception:  # noqa: BLE001
        return None


def _pose_pass(cand: dict, tree: LatLon, dmin: float, dmax: float, tol: float) -> bool:
    geom = cand.get("computed_geometry") or {}
    coords = geom.get("coordinates")
    if not coords:
        return False
    cam = LatLon(lat=coords[1], lon=coords[0])
    d = haversine_m(cam, tree)
    if not (dmin <= d <= dmax):
        return False
    h = cand.get("computed_compass_angle")
    if h is None:
        return False
    if angular_diff(float(h), bearing_deg(cam, tree)) > tol:
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_strict.parquet")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="pilot/temporal_density.json")
    args = ap.parse_args()

    cfg = load_config("config.yaml")
    fetcher = StreetLevelFetcher(cfg)
    if not fetcher.token:
        logger.error("MAPILLARY_TOKEN unset — cannot run pilot.")
        sys.exit(2)

    sl = cfg["streetlevel"]
    dmin, dmax = sl["min_distance_m"], sl["max_distance_m"]
    tol = sl["heading_tolerance_deg"]

    df = pd.read_parquet(args.manifest)
    sample = df.sample(n=min(args.n, len(df)), random_state=args.seed).reset_index(drop=True)

    per_tree: list[dict] = []
    hist = defaultdict(int)  # n_distinct_dates -> count

    for r in tqdm(sample.itertuples(index=False), total=len(sample), desc="pilot"):
        tree = LatLon(lat=float(r.lat), lon=float(r.lon))
        cands = fetcher._query_candidates(r.lat, r.lon)
        dates = set()
        passed = 0
        for c in cands:
            if _pose_pass(c, tree, dmin, dmax, tol):
                passed += 1
                d = _ms_to_date(c.get("captured_at"))
                if d is not None:
                    dates.add(d)
        per_tree.append({
            "tree_id": r.tree_id,
            "city": r.city,
            "n_candidates": len(cands),
            "n_pose_pass": passed,
            "n_distinct_dates": len(dates),
        })
        hist[len(dates)] += 1

    n = len(per_tree)
    frac_ge2 = sum(1 for r in per_tree if r["n_distinct_dates"] >= 2) / max(1, n)
    frac_ge4 = sum(1 for r in per_tree if r["n_distinct_dates"] >= 4) / max(1, n)
    out = {
        "n_sample": n,
        "frac_ge_2_dates": frac_ge2,
        "frac_ge_4_dates": frac_ge4,
        "histogram_distinct_dates": dict(sorted(hist.items())),
        "per_tree": per_tree,
    }
    ensure_dir(Path(args.out).parent)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    logger.info("Fraction with >=2 distinct dates: %.3f", frac_ge2)
    logger.info("Fraction with >=4 distinct dates: %.3f", frac_ge4)
    logger.info("Wrote %s", args.out)
    # Go/no-go
    verdict = "GO" if frac_ge2 >= 0.40 else "PIVOT to satellite-only temporal"
    logger.info("Track B gate: %s (threshold frac_ge_2 >= 0.40)", verdict)


if __name__ == "__main__":
    main()
