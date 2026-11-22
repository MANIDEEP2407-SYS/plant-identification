"""Multi-temporal street-level fetcher (Track B).

For each tree, query Mapillary for every image in the search radius,
keep only pose-passing images (same filter as `streetlevel.py`), group by
distinct capture date, and pick up to K dates — most recent first — with
one image per date. Downloads thumbnails and writes a per-tree JSON
manifest listing frames + metadata.

Cached layout:
    data/raw/streetlevel_ts/<tree_id>/
        frame_000.jpg
        frame_001.jpg
        ...
        manifest.json          # list of {mapillary_id, captured_at,
                               #           camera_lat, camera_lon, heading,
                               #           dist_m, bearing_diff, is_pano,
                               #           date (ISO)}

A top-level parquet is also produced at
    data/processed/streetlevel_ts_manifest.parquet
with one row per (tree_id, frame_index) ready to be loaded for feature
extraction.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

from src.utils import (
    LatLon,
    angular_diff,
    bearing_deg,
    ensure_dir,
    env,
    get_logger,
    haversine_m,
)

logger = get_logger(__name__)


def _bbox_around(lat: float, lon: float, radius_m: float) -> tuple[float, float, float, float]:
    dlat = radius_m / 111_320.0
    dlon = radius_m / (111_320.0 * max(0.1, math.cos(math.radians(lat))))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def _ms_to_date(ms: int | None) -> str | None:
    if ms is None:
        return None
    try:
        return dt.datetime.utcfromtimestamp(int(ms) / 1000.0).date().isoformat()
    except Exception:  # noqa: BLE001
        return None


class StreetLevelTimeseriesFetcher:
    def __init__(self, cfg: dict, k_frames: int = 4):
        self.cfg = cfg
        self.sl = cfg["streetlevel"]
        self.strict = cfg.get("streetlevel_strict") or {}
        self.k_frames = k_frames
        base = Path(cfg["paths"]["data_dir"]) / "raw" / "streetlevel_ts"
        self.out_dir = ensure_dir(base)
        self.token = env("MAPILLARY_TOKEN")
        if not self.token:
            logger.warning("MAPILLARY_TOKEN unset — timeseries fetch will no-op.")
        self.session = requests.Session()

    # ------------------------------------------------------------------ API
    def _query_candidates(self, lat: float, lon: float) -> list[dict[str, Any]]:
        if not self.token:
            return []
        west, south, east, north = _bbox_around(lat, lon, self.sl["search_radius_m"])
        params = {
            "access_token": self.token,
            "fields": "id,computed_geometry,computed_compass_angle,"
                      "thumb_1024_url,captured_at,is_pano",
            "bbox": f"{west},{south},{east},{north}",
            "limit": self.sl["max_candidates_per_tree"],
        }
        try:
            r = self.session.get(self.sl["mapillary_api"], params=params, timeout=30)
            r.raise_for_status()
        except Exception as e:  # noqa: BLE001
            logger.warning("Mapillary query failed at (%f,%f): %s", lat, lon, e)
            return []
        return r.json().get("data", [])

    # ---------------------------------------------------------------- filter
    def _pose_pass(self, cand: dict, tree: LatLon) -> dict | None:
        """Return a decorated record if pose-passes, else None."""
        geom = cand.get("computed_geometry") or {}
        coords = geom.get("coordinates")
        if not coords:
            return None
        dmin = self.strict.get("min_distance_m", self.sl["min_distance_m"])
        dmax = self.strict.get("max_distance_m", self.sl["max_distance_m"])
        tol = self.strict.get("heading_tolerance_deg", self.sl["heading_tolerance_deg"])
        cam = LatLon(lat=coords[1], lon=coords[0])
        d = haversine_m(cam, tree)
        if not (dmin <= d <= dmax):
            return None
        h = cand.get("computed_compass_angle")
        if h is None:
            return None
        bear = bearing_deg(cam, tree)
        bd = angular_diff(float(h), bear)
        if bd > tol:
            return None
        thumb = cand.get("thumb_1024_url")
        if not thumb:
            return None
        return {
            "mapillary_id": cand["id"],
            "captured_at": cand.get("captured_at"),
            "date": _ms_to_date(cand.get("captured_at")),
            "camera_lat": coords[1],
            "camera_lon": coords[0],
            "heading": float(h),
            "is_pano": bool(cand.get("is_pano", False)),
            "dist_m": d,
            "bearing_diff": bd,
            "thumb_url": thumb,
            "score": bd / tol + d / dmax,  # lower is better
        }

    def _select_top_k(self, passed: list[dict]) -> list[dict]:
        """Pick up to k frames, one per distinct date, newest date first,
        best-scoring image within each date."""
        by_date: dict[str, dict] = {}
        for rec in passed:
            d = rec.get("date") or "unknown"
            cur = by_date.get(d)
            if cur is None or rec["score"] < cur["score"]:
                by_date[d] = rec
        dated = [(d, by_date[d]) for d in by_date if d != "unknown"]
        dated.sort(key=lambda t: t[0], reverse=True)  # newest first
        picked = [r for _, r in dated[: self.k_frames]]
        if len(picked) < self.k_frames and "unknown" in by_date:
            picked.append(by_date["unknown"])
        return picked

    # ---------------------------------------------------------------- fetch
    def fetch_one(self, tree_id: str, lat: float, lon: float) -> list[dict]:
        tree_dir = self.out_dir / tree_id
        manifest_path = tree_dir / "manifest.json"
        if manifest_path.exists():
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:  # noqa: BLE001
                pass

        cands = self._query_candidates(lat, lon)
        tree = LatLon(lat=lat, lon=lon)
        passed: list[dict] = []
        for c in cands:
            rec = self._pose_pass(c, tree)
            if rec is not None:
                passed.append(rec)
        picks = self._select_top_k(passed)
        if not picks:
            return []

        ensure_dir(tree_dir)
        frames: list[dict] = []
        for i, p in enumerate(picks):
            frame_path = tree_dir / f"frame_{i:03d}.jpg"
            if not frame_path.exists():
                try:
                    r = self.session.get(p["thumb_url"], timeout=30)
                    r.raise_for_status()
                except Exception as e:  # noqa: BLE001
                    logger.warning("download fail %s/%d: %s", tree_id, i, e)
                    continue
                with open(frame_path, "wb") as f:
                    f.write(r.content)
                try:
                    Image.open(frame_path).verify()
                except Exception:  # noqa: BLE001
                    frame_path.unlink(missing_ok=True)
                    continue
            rec = {k: v for k, v in p.items() if k != "thumb_url"}
            rec["frame_index"] = i
            rec["path"] = str(frame_path)
            frames.append(rec)

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(frames, f)
        return frames

    def fetch_batch(self, trees: pd.DataFrame, max_workers: int = 8) -> pd.DataFrame:
        results: dict[str, list[dict]] = {}

        def _work(tid: str, lat: float, lon: float):
            try:
                return tid, self.fetch_one(tid, lat, lon)
            except Exception as e:  # noqa: BLE001
                logger.warning("ts fetch fail %s: %s", tid, e)
                return tid, []

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_work, r.tree_id, r.lat, r.lon)
                    for r in trees.itertuples(index=False)]
            for f in tqdm(as_completed(futs), total=len(futs), desc="streetlevel_ts"):
                tid, frames = f.result()
                results[tid] = frames

        rows: list[dict] = []
        for tid, frames in results.items():
            for fr in frames:
                rows.append({"tree_id": tid, **fr})
        df = pd.DataFrame(rows)
        return df


def write_manifest(df: pd.DataFrame, cfg: dict) -> Path:
    out = Path(cfg["paths"]["processed_dir"]) / "streetlevel_ts_manifest.parquet"
    df.to_parquet(out, index=False)
    logger.info("Wrote %s (%d rows)", out, len(df))
    return out
