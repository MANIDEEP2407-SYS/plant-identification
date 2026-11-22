"""Download and normalise municipal tree inventories.

Supported cities: NYC, SF, DC. Each has an open CC0 CSV endpoint. We fetch
once, cache locally, and emit a normalised DataFrame with columns:
    tree_id, city, lat, lon, species_sci, species_common

Scientific-name strings are normalised (lower-cased, 'x' hybrid markers
collapsed to " x ") so a species shortlist in the config can match across
cities with inconsistent naming. A single column may hold "Sci :: Common";
set `species_split` on the city config to split on that separator.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from src.utils import ensure_dir, get_logger

logger = get_logger(__name__)


def _download(url: str, dest: Path, chunk: int = 1 << 20) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        logger.info("Cache hit: %s", dest)
        return dest
    logger.info("Downloading %s", url)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
            for buf in r.iter_content(chunk_size=chunk):
                if buf:
                    f.write(buf)
                    bar.update(len(buf))
    return dest


_HYBRID_RE = re.compile(r"\s+[xX×]\s+")


def normalise_species(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = name.strip().lower()
    s = _HYBRID_RE.sub(" x ", s)
    s = re.sub(r"\s+", " ", s)
    # Strip cultivar markers in single-quotes: "ficus microcarpa nitida 'green gem'"
    s = re.sub(r"'[^']*'", "", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _load_city(city_cfg: dict, raw_dir: Path) -> pd.DataFrame:
    name = city_cfg["name"]
    cols = city_cfg["columns"]
    url = city_cfg["inventory_url"]
    bbox = city_cfg.get("bbox")
    species_split = city_cfg.get("species_split")

    csv_path = raw_dir / f"inventory_{name}.csv"
    _download(url, csv_path)

    usecols = sorted({cols["lat"], cols["lon"], cols["species_sci"],
                      cols["species_common"]})
    df = pd.read_csv(csv_path, usecols=usecols, low_memory=False, encoding="utf-8-sig")
    df = df.rename(columns={
        cols["lat"]: "lat",
        cols["lon"]: "lon",
    })
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")

    # Species: either (sci, common) in separate cols or combined "sci :: common".
    if cols["species_sci"] == cols["species_common"] and species_split:
        src = cols["species_sci"]
        parts = df[src].astype(str).str.split(species_split, n=1, expand=True)
        df["species_sci_raw"] = parts[0]
        df["species_common"] = parts[1].fillna("").astype(str).str.strip()
    else:
        df = df.rename(columns={
            cols["species_sci"]: "species_sci_raw",
            cols["species_common"]: "species_common",
        })

    df = df.dropna(subset=["lat", "lon", "species_sci_raw"]).copy()

    if bbox is not None:
        west, south, east, north = bbox
        in_bbox = (df["lon"].between(west, east) & df["lat"].between(south, north))
        df = df[in_bbox].copy()

    df["city"] = name
    df["species_sci"] = df["species_sci_raw"].astype(str).map(normalise_species)
    df["species_common"] = df["species_common"].astype(str).str.strip()
    df["tree_id"] = [f"{name}-{i:07d}" for i in range(len(df))]

    logger.info("%s: %d usable rows", name, len(df))
    return df[["tree_id", "city", "lat", "lon", "species_sci", "species_common"]]


def load_all_inventories(cfg: dict) -> pd.DataFrame:
    raw_dir = ensure_dir(cfg["paths"]["raw_dir"])
    frames: list[pd.DataFrame] = []
    for cc in cfg["cities"]:
        try:
            frames.append(_load_city(cc, raw_dir))
        except Exception as e:  # noqa: BLE001
            logger.warning("Skipping %s inventory: %s", cc["name"], e)
    if not frames:
        raise RuntimeError("No inventories loaded.")
    df = pd.concat(frames, ignore_index=True)
    logger.info("Combined inventory: %d rows (cities: %s)",
                len(df), df["city"].unique().tolist())
    return df


def filter_target_species(
    df: pd.DataFrame, target: list[list[str] | str]
) -> pd.DataFrame:
    """Keep rows whose normalised species matches any synonym for a target.

    `target` may be a list of strings (one name per target) OR a list of
    lists (first string = canonical label; others are synonyms). Returns a
    DataFrame with an added `species_label` column holding the canonical
    name.
    """
    norm_targets: list[tuple[str, list[str]]] = []
    for t in target:
        if isinstance(t, str):
            syns = [t]
        else:
            syns = list(t)
        canon = normalise_species(syns[0])
        all_syns = [normalise_species(s) for s in syns]
        norm_targets.append((canon, all_syns))

    def _match(s: str) -> str | None:
        for canon, syns in norm_targets:
            if any(s.startswith(syn) for syn in syns):
                return canon
        return None

    labels = df["species_sci"].map(_match)
    out = df[labels.notna()].copy()
    out["species_label"] = labels[labels.notna()].values
    counts = out["species_label"].value_counts()
    logger.info("Target-species row counts (by canonical label):\n%s",
                counts.to_string())
    return out


def balance_and_cap(
    df: pd.DataFrame,
    per_species_per_city: int,
    seed: int = 1337,
) -> pd.DataFrame:
    parts = []
    for (city, label), grp in df.groupby(["city", "species_label"]):
        if len(grp) > per_species_per_city:
            # Stable prefix: shuffle the WHOLE group deterministically, then
            # take the first per_species_per_city rows. This way raising the
            # cap later makes the smaller sample a strict subset of the
            # larger one — so cached NAIP/Mapillary fetches stay valid.
            perm = grp.sample(frac=1.0, random_state=seed).reset_index(drop=True)
            grp = perm.iloc[:per_species_per_city]
        parts.append(grp)
    out = pd.concat(parts, ignore_index=True)
    logger.info("After per-city cap of %d: %d rows across %d (city,species) groups",
                per_species_per_city, len(out),
                out.groupby(["city", "species_label"]).ngroups)
    return out
