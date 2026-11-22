"""Multi-temporal overhead fetcher (Track B).

Two sources per tree:

  * NAIP time series — every NAIP item that intersects the point, same
    windowed crop as single-time overhead.py. Cached per acquisition
    date.
  * Sentinel-2 monthly composites — one median composite per month over
    the last `s2_months_back` months, 10 m resolution, three visible
    bands + NIR mean. Pulled from `sentinel-2-l2a` on Planetary Computer.

Cached layout:
    data/raw/overhead_ts/<tree_id>/
        naip_<yyyymmdd>.png
        s2_<yyyymm>.png
        manifest.json
    data/processed/overhead_ts_manifest.parquet

The S2 composite is a cheap monthly median over cloud-filtered items in
a small 60 m window around the tree; the output image is 64×64 pixels.
If no S2 items are available in a given month, that month is skipped.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import rasterio
import rasterio.windows
from PIL import Image
from pyproj import Transformer
from rasterio.enums import Resampling
from tqdm import tqdm

from src.utils import ensure_dir, get_logger

logger = get_logger(__name__)

S2_COLLECTION = "sentinel-2-l2a"
S2_BANDS = ["B04", "B03", "B02"]  # R, G, B
S2_WIN_M = 60.0
S2_PIXELS = 64


class OverheadTimeseriesFetcher:
    def __init__(
        self,
        cfg: dict,
        s2_months_back: int = 24,
        max_naip_items: int = 5,
    ):
        self.cfg = cfg
        self.oh = cfg["overhead"]
        self.s2_months_back = s2_months_back
        self.max_naip_items = max_naip_items
        base = Path(cfg["paths"]["data_dir"]) / "raw" / "overhead_ts"
        self.out_dir = ensure_dir(base)
        self.catalog = pystac_client.Client.open(
            self.oh["stac_endpoint"],
            modifier=planetary_computer.sign_inplace,
        )

    # ------------------------------------------------------------ NAIP
    def _naip_items(self, lat: float, lon: float):
        search = self.catalog.search(
            collections=[self.oh["collection"]],
            intersects={"type": "Point", "coordinates": [lon, lat]},
            limit=self.max_naip_items,
        )
        items = list(search.items())
        items.sort(key=lambda it: it.datetime, reverse=True)
        return items[: self.max_naip_items]

    def _naip_crop(self, item, lat: float, lon: float) -> Image.Image | None:
        asset = item.assets.get("image") or next(iter(item.assets.values()))
        try:
            with rasterio.open(asset.href) as src:
                tf = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                x, y = tf.transform(lon, lat)
                px_per_m = 1.0 / abs(src.transform.a)
                half_px = (self.oh["crop_meters"] / 2.0) * px_per_m
                row, col = src.index(x, y)
                win = rasterio.windows.Window(
                    col_off=col - half_px, row_off=row - half_px,
                    width=2 * half_px, height=2 * half_px,
                ).round_offsets().round_lengths()
                data = src.read(
                    indexes=[1, 2, 3], window=win,
                    boundless=True, fill_value=0,
                    out_shape=(3, self.oh["crop_pixels"], self.oh["crop_pixels"]),
                    resampling=Resampling.bilinear,
                )
        except Exception as e:  # noqa: BLE001
            logger.warning("naip read fail at (%f,%f): %s", lat, lon, e)
            return None
        arr = np.transpose(data, (1, 2, 0))
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    # ----------------------------------------------------------- Sentinel-2
    def _s2_month_composite(
        self, lat: float, lon: float, year: int, month: int,
    ) -> Image.Image | None:
        start = dt.date(year, month, 1)
        if month == 12:
            end = dt.date(year + 1, 1, 1)
        else:
            end = dt.date(year, month + 1, 1)
        try:
            search = self.catalog.search(
                collections=[S2_COLLECTION],
                intersects={"type": "Point", "coordinates": [lon, lat]},
                datetime=f"{start.isoformat()}/{end.isoformat()}",
                query={"eo:cloud_cover": {"lt": 40}},
                limit=10,
            )
            items = list(search.items())
        except Exception as e:  # noqa: BLE001
            logger.warning("s2 search fail %04d-%02d: %s", year, month, e)
            return None
        if not items:
            return None
        stacks: list[np.ndarray] = []
        for it in items[:5]:
            try:
                bands = []
                for b in S2_BANDS:
                    asset = it.assets.get(b)
                    if asset is None:
                        bands = []
                        break
                    with rasterio.open(asset.href) as src:
                        tf = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                        x, y = tf.transform(lon, lat)
                        px_per_m = 1.0 / abs(src.transform.a)
                        half_px = (S2_WIN_M / 2.0) * px_per_m
                        row, col = src.index(x, y)
                        win = rasterio.windows.Window(
                            col_off=col - half_px, row_off=row - half_px,
                            width=2 * half_px, height=2 * half_px,
                        ).round_offsets().round_lengths()
                        arr = src.read(
                            1, window=win, boundless=True, fill_value=0,
                            out_shape=(S2_PIXELS, S2_PIXELS),
                            resampling=Resampling.bilinear,
                        ).astype(np.float32)
                    bands.append(arr)
                if len(bands) == 3:
                    stacks.append(np.stack(bands, axis=-1))
            except Exception as e:  # noqa: BLE001
                logger.warning("s2 item read fail: %s", e)
                continue
        if not stacks:
            return None
        arr = np.median(np.stack(stacks, axis=0), axis=0)
        # S2 reflectance scaled to ~[0, 10000]; map to 0-255 with a gentle gain.
        arr = np.clip(arr / 3000.0 * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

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
        ensure_dir(tree_dir)
        frames: list[dict] = []

        # NAIP series
        for item in self._naip_items(lat, lon):
            date = item.datetime.date().isoformat() if item.datetime else "unknown"
            tag = date.replace("-", "")
            out_path = tree_dir / f"naip_{tag}.png"
            if not out_path.exists():
                img = self._naip_crop(item, lat, lon)
                if img is None:
                    continue
                img.save(out_path, optimize=True)
            frames.append({
                "modality": "naip",
                "date": date,
                "path": str(out_path),
            })

        # Sentinel-2 monthly
        today = dt.date.today()
        year = today.year
        month = today.month
        for k in range(self.s2_months_back):
            m = month - k
            y = year
            while m <= 0:
                m += 12
                y -= 1
            tag = f"{y:04d}{m:02d}"
            out_path = tree_dir / f"s2_{tag}.png"
            if not out_path.exists():
                img = self._s2_month_composite(lat, lon, y, m)
                if img is None:
                    continue
                img.save(out_path, optimize=True)
            frames.append({
                "modality": "s2",
                "date": f"{y:04d}-{m:02d}-15",
                "path": str(out_path),
            })

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(frames, f)
        return frames

    def fetch_batch(self, trees: pd.DataFrame, max_workers: int = 4) -> pd.DataFrame:
        results: dict[str, list[dict]] = {}

        def _work(tid: str, lat: float, lon: float):
            try:
                return tid, self.fetch_one(tid, lat, lon)
            except Exception as e:  # noqa: BLE001
                logger.warning("overhead_ts fail %s: %s", tid, e)
                return tid, []

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_work, r.tree_id, r.lat, r.lon)
                    for r in trees.itertuples(index=False)]
            for f in tqdm(as_completed(futs), total=len(futs), desc="overhead_ts"):
                tid, frames = f.result()
                results[tid] = frames

        rows: list[dict] = []
        for tid, frames in results.items():
            for fr in frames:
                rows.append({"tree_id": tid, **fr})
        return pd.DataFrame(rows)


def write_manifest(df: pd.DataFrame, cfg: dict) -> Path:
    out = Path(cfg["paths"]["processed_dir"]) / "overhead_ts_manifest.parquet"
    df.to_parquet(out, index=False)
    logger.info("Wrote %s (%d rows)", out, len(df))
    return out
