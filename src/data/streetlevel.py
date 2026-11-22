"""Fetch Mapillary street-level imagery and pair with each tree.

Mapillary API v4 exposes images as a GeoJSON-like feature collection. For
each tree we:

 1. Query images within `search_radius_m` metres (via a bbox).
 2. Keep only images whose capture pose is roughly facing the tree
    (|camera_heading - bearing(camera -> tree)| < heading_tolerance_deg).
 3. Prefer images whose camera-to-tree distance is in a sensible range.
 4. Pick the best candidate; download the thumb URL.

If no candidate passes, we record `None` and the tree will be excluded
from street-only and fusion evaluation. This matching is deliberately
conservative — we are *not* trying to map every tree, we are trying to
avoid pairing a photo with the wrong tree.
"""
from __future__ import annotations

import math
import os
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
    """Return (west, south, east, north) a geographic bbox of ~radius_m."""
    # 1 degree lat ~ 111_320 m; 1 degree lon ~ 111_320 * cos(lat) m.
    dlat = radius_m / 111_320.0
    dlon = radius_m / (111_320.0 * max(0.1, math.cos(math.radians(lat))))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


class StreetLevelFetcher:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.sl = cfg["streetlevel"]
        self.out_dir = ensure_dir(cfg["paths"]["streetlevel_dir"])
        self.token = env("MAPILLARY_TOKEN")
        if not self.token:
            logger.warning(
                "MAPILLARY_TOKEN is not set — Mapillary queries will fail. "
                "Get a free token at https://www.mapillary.com/dashboard/developers "
                "and put it in .env"
            )
        self.session = requests.Session()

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
        data = r.json()
        return data.get("data", [])

    def _pick_best(
        self, tree: LatLon, candidates: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        tol = self.sl["heading_tolerance_deg"]
        dmin, dmax = self.sl["min_distance_m"], self.sl["max_distance_m"]
        scored: list[tuple[float, dict[str, Any]]] = []
        for c in candidates:
            geom = c.get("computed_geometry") or {}
            coords = geom.get("coordinates")
            if not coords:
                continue
            cam = LatLon(lat=coords[1], lon=coords[0])
            dist = haversine_m(cam, tree)
            if not (dmin <= dist <= dmax):
                continue
            heading = c.get("computed_compass_angle")
            if heading is None:
                continue
            bear = bearing_deg(cam, tree)
            dh = angular_diff(heading, bear)
            if dh > tol:
                continue
            thumb = c.get("thumb_1024_url")
            if not thumb:
                continue
            # Lower score is better: prefer closer AND straight-ahead.
            score = dh / tol + dist / dmax
            scored.append((score, c))
        if not scored:
            return None
        scored.sort(key=lambda t: t[0])
        return scored[0][1]

    def fetch_one(self, tree_id: str, lat: float, lon: float) -> tuple[Path | None, dict | None]:
        out = self.out_dir / f"{tree_id}.jpg"
        meta_path = self.out_dir / f"{tree_id}.json"
        if out.exists() and meta_path.exists():
            import json
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return out, meta
        cands = self._query_candidates(lat, lon)
        if not cands:
            return None, None
        pick = self._pick_best(LatLon(lat, lon), cands)
        if pick is None:
            return None, None
        url = pick["thumb_1024_url"]
        try:
            r = self.session.get(url, timeout=30)
            r.raise_for_status()
        except Exception as e:  # noqa: BLE001
            logger.warning("Image download failed for %s: %s", tree_id, e)
            return None, None
        with open(out, "wb") as f:
            f.write(r.content)
        # Validate the file by opening it.
        try:
            Image.open(out).verify()
        except Exception:  # noqa: BLE001
            out.unlink(missing_ok=True)
            return None, None
        import json
        meta = {
            "mapillary_id": pick["id"],
            "captured_at": pick.get("captured_at"),
            "camera_lat": pick["computed_geometry"]["coordinates"][1],
            "camera_lon": pick["computed_geometry"]["coordinates"][0],
            "heading": pick.get("computed_compass_angle"),
            "is_pano": pick.get("is_pano", False),
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        return out, meta

    def fetch_batch(self, trees: pd.DataFrame, max_workers: int = 8) -> pd.DataFrame:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        paths: dict[str, str | None] = {}
        ids: dict[str, str | None] = {}

        def _work(tid, lat, lon):
            try:
                p, m = self.fetch_one(tid, lat, lon)
                return tid, (str(p) if p is not None else None), (m["mapillary_id"] if m else None)
            except Exception as e:  # noqa: BLE001
                logger.warning("streetlevel fail %s: %s", tid, e)
                return tid, None, None

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_work, r.tree_id, r.lat, r.lon)
                    for r in trees.itertuples(index=False)]
            for f in tqdm(as_completed(futs), total=len(futs), desc="streetlevel"):
                tid, p, mid = f.result()
                paths[tid] = p
                ids[tid] = mid

        out = trees.copy()
        out["street_path"] = out["tree_id"].map(paths)
        out["mapillary_id"] = out["tree_id"].map(ids)
        return out
