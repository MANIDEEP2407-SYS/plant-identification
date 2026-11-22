"""Geographic block splits.

Trees are grouped by geohash of configurable precision. All trees in the
same geohash block end up in the same split (train, val or test). This
prevents the obvious leakage of nearby trees that share a photographer,
microclimate or neighbourhood sampling bias.

If `python-geohash` is unavailable we fall back to a simple grid of
`block_deg` x `block_deg` tiles (precision=5 -> ~0.044 degrees).
"""
from __future__ import annotations

import math
import random
from collections import defaultdict

import pandas as pd

from src.utils import get_logger

logger = get_logger(__name__)

try:
    import geohash  # python-geohash
    HAS_GEOHASH = True
except Exception:  # noqa: BLE001
    HAS_GEOHASH = False


_PRECISION_DEG = {3: 1.4, 4: 0.18, 5: 0.044, 6: 0.0055, 7: 0.00068}


def _block_id(lat: float, lon: float, precision: int) -> str:
    if HAS_GEOHASH:
        return geohash.encode(lat, lon, precision=precision)
    step = _PRECISION_DEG.get(precision, 0.044)
    return f"{math.floor(lat / step)}_{math.floor(lon / step)}"


def assign_blocks(df: pd.DataFrame, precision: int) -> pd.DataFrame:
    out = df.copy()
    out["block"] = [
        _block_id(lat, lon, precision)
        for lat, lon in zip(out["lat"].to_numpy(), out["lon"].to_numpy())
    ]
    logger.info("%d unique blocks at precision %d", out["block"].nunique(), precision)
    return out


def split_by_blocks(
    df: pd.DataFrame,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int = 1337,
) -> pd.DataFrame:
    """Assign each tree to train/val/test by whole-block randomisation.

    Stratifies across (city, species_label) so each split contains every
    class where possible.
    """
    rng = random.Random(seed)
    out = df.copy()
    out["split"] = ""

    assert math.isclose(train_frac + val_frac + test_frac, 1.0, abs_tol=1e-6)

    for (city, label), grp in out.groupby(["city", "species_label"]):
        blocks = list(grp["block"].unique())
        rng.shuffle(blocks)
        n = len(blocks)
        n_tr = max(1, int(round(n * train_frac)))
        n_va = max(0, int(round(n * val_frac)))
        tr = set(blocks[:n_tr])
        va = set(blocks[n_tr:n_tr + n_va])
        te = set(blocks[n_tr + n_va:])
        # If test ended up empty but we have >=2 blocks, move one from train.
        if not te and len(tr) >= 2:
            move = next(iter(tr))
            tr.discard(move)
            te.add(move)
        for blk in tr:
            out.loc[(out["city"] == city) & (out["species_label"] == label)
                    & (out["block"] == blk), "split"] = "train"
        for blk in va:
            out.loc[(out["city"] == city) & (out["species_label"] == label)
                    & (out["block"] == blk), "split"] = "val"
        for blk in te:
            out.loc[(out["city"] == city) & (out["species_label"] == label)
                    & (out["block"] == blk), "split"] = "test"

    # Any tree without a split assignment (edge case: single block in group)
    # defaults to train.
    out.loc[out["split"] == "", "split"] = "train"

    counts = out.groupby(["split", "species_label"]).size().unstack(fill_value=0)
    logger.info("Split sizes by species:\n%s", counts.to_string())
    return out


def split_cross_city(
    df: pd.DataFrame,
    test_city: str,
    val_frac_of_train: float = 0.1,
    seed: int = 1337,
) -> pd.DataFrame:
    """Cross-city split: `test_city` is held out entirely; every other city
    becomes train, with a block-level val carve-out of `val_frac_of_train`.

    The `split` column takes values in {train, val, test}. Within the train
    cities, val blocks are chosen uniformly over (city, species_label)
    groups, mirroring `split_by_blocks` so the val set reflects the train
    distribution. The test set is every row from `test_city`.
    """
    rng = random.Random(seed)
    out = df.copy()
    out["split"] = ""
    out.loc[out["city"] == test_city, "split"] = "test"

    train_df = out[out["city"] != test_city]
    for (_, _), grp in train_df.groupby(["city", "species_label"]):
        blocks = list(grp["block"].unique())
        rng.shuffle(blocks)
        n = len(blocks)
        n_val = max(1, int(round(n * val_frac_of_train))) if n >= 2 else 0
        val_blocks = set(blocks[:n_val])
        for blk in blocks:
            mask = (out["city"] != test_city) & (out["block"] == blk) \
                   & (out["species_label"] == grp["species_label"].iloc[0])
            out.loc[mask & (out["split"] == ""), "split"] = \
                "val" if blk in val_blocks else "train"
    out.loc[out["split"] == "", "split"] = "train"

    counts = out.groupby(["split", "city"]).size().unstack(fill_value=0)
    logger.info("Cross-city split (held-out=%s) by city:\n%s",
                test_city, counts.to_string())
    return out
