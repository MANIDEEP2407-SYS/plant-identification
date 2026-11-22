"""Re-apply a stricter pose/distance filter to cached Mapillary meta.

Reads data/processed/manifest.parquet, then for each tree that has a
street_path, loads its sibling .json meta and re-checks (distance,
heading) against `cfg['streetlevel_strict']`. If the pair fails, we null
out street_path so the downstream training only sees clean pairs.

This way we can experiment with tighter matching without re-downloading
anything.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import pandas as pd

from src.utils import LatLon, angular_diff, bearing_deg, haversine_m, load_config


def main(cfg_path: str, manifest: str, out: str | None):
    cfg = load_config(cfg_path)
    strict = cfg.get("streetlevel_strict")
    if not strict:
        print("No streetlevel_strict in config; nothing to do.")
        return
    df = pd.read_parquet(manifest) if manifest.endswith(".parquet") \
        else pd.read_csv(manifest)
    dmin = float(strict["min_distance_m"])
    dmax = float(strict["max_distance_m"])
    tol = float(strict["heading_tolerance_deg"])

    before = int(df["street_path"].notna().sum())
    kept = 0
    dropped = 0

    for i, row in df.iterrows():
        sp = row["street_path"]
        if sp is None or (isinstance(sp, float) and math.isnan(sp)):
            continue
        sp_path = Path(sp)
        meta_path = sp_path.with_suffix(".json")
        if not meta_path.exists():
            df.at[i, "street_path"] = None
            dropped += 1
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            df.at[i, "street_path"] = None
            dropped += 1
            continue
        tree = LatLon(row["lat"], row["lon"])
        cam = LatLon(meta["camera_lat"], meta["camera_lon"])
        dist = haversine_m(cam, tree)
        heading = meta.get("heading")
        if heading is None or not (dmin <= dist <= dmax):
            df.at[i, "street_path"] = None
            dropped += 1
            continue
        bear = bearing_deg(cam, tree)
        dh = angular_diff(heading, bear)
        if dh > tol:
            df.at[i, "street_path"] = None
            dropped += 1
            continue
        kept += 1

    after = int(df["street_path"].notna().sum())
    print(f"strict filter: kept={kept} dropped={dropped} "
          f"(before={before} -> after={after})")

    out = out or manifest
    try:
        df.to_parquet(out, index=False)
    except Exception:
        df.to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--manifest", default="data/processed/manifest.parquet")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    main(args.config, args.manifest, args.out)
