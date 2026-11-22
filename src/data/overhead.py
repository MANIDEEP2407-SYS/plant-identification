"""Fetch overhead (aerial) imagery crops centred on each tree.

Primary source: USDA National Agriculture Imagery Program (NAIP) delivered
through Microsoft Planetary Computer's STAC endpoint. NAIP is US public
domain and widely used in remote-sensing research.

We fetch the most recent NAIP item intersecting each tree's coordinate,
extract a window of `crop_meters` metres around the tree, and resample it
to a square crop of `crop_pixels` pixels. The crop is saved as a PNG.

The batch path uses a thread pool to overlap HTTP latency: the STAC
query and the subsequent windowed read are both network-bound.
"""
from __future__ import annotations

import math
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


class OverheadFetcher:
    """Fetch NAIP crops via Planetary Computer STAC.

    One Fetcher instance per run. Opens one rasterio handle per NAIP item
    and reuses it across trees that fall inside the same item.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.oh = cfg["overhead"]
        self.out_dir = ensure_dir(cfg["paths"]["overhead_dir"])
        self.catalog = pystac_client.Client.open(
            self.oh["stac_endpoint"],
            modifier=planetary_computer.sign_inplace,
        )
        self._item_cache: dict[str, Any] = {}

    def _search_naip_item(self, lat: float, lon: float):
        search = self.catalog.search(
            collections=[self.oh["collection"]],
            intersects={"type": "Point", "coordinates": [lon, lat]},
            limit=5,
        )
        items = list(search.items())
        if not items:
            return None
        # Prefer most recent capture.
        items.sort(key=lambda it: it.datetime, reverse=True)
        return items[0]

    def _crop_from_item(
        self, item, lat: float, lon: float
    ) -> Image.Image | None:
        asset = item.assets.get("image") or next(iter(item.assets.values()))
        href = asset.href

        with rasterio.open(href) as src:
            # Transform point to raster CRS, then to pixel coords.
            tf = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            x, y = tf.transform(lon, lat)
            # Pixel-space window of crop_meters metres.
            px_per_m = 1.0 / abs(src.transform.a)  # a is x-pixel size
            half_px = (self.oh["crop_meters"] / 2.0) * px_per_m
            row, col = src.index(x, y)
            win = rasterio.windows.Window(
                col_off=col - half_px,
                row_off=row - half_px,
                width=2 * half_px,
                height=2 * half_px,
            )
            win = win.round_offsets().round_lengths()

            # Clip to bounds.
            try:
                data = src.read(
                    indexes=[1, 2, 3],
                    window=win,
                    boundless=True,
                    fill_value=0,
                    out_shape=(3, self.oh["crop_pixels"], self.oh["crop_pixels"]),
                    resampling=Resampling.bilinear,
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("Read failed at (%f, %f): %s", lat, lon, e)
                return None

        arr = np.transpose(data, (1, 2, 0))
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    def fetch_one(self, tree_id: str, lat: float, lon: float) -> Path | None:
        import time
        out = self.out_dir / f"{tree_id}.png"
        if out.exists():
            return out
        # Retry on transient STAC rate-limit / network errors.
        for attempt in range(5):
            try:
                item = self._search_naip_item(lat, lon)
                if item is None:
                    return None
                img = self._crop_from_item(item, lat, lon)
                if img is None:
                    return None
                img.save(out, optimize=True)
                return out
            except Exception as e:  # noqa: BLE001
                msg = str(e).lower()
                if "rate limit" in msg or "429" in msg or "503" in msg:
                    sleep = 2 ** attempt
                    logger.info("rate-limited on %s, sleep %ds", tree_id, sleep)
                    time.sleep(sleep)
                    continue
                raise
        return None

    def fetch_batch(self, trees: pd.DataFrame, max_workers: int = 8) -> pd.DataFrame:
        """Fetch an overhead crop for each row; returns df with 'overhead_path'.

        Thread-pooled: STAC and rasterio reads are IO-bound.
        """
        results: dict[str, str | None] = {}

        def _work(tid: str, lat: float, lon: float) -> tuple[str, str | None]:
            try:
                p = self.fetch_one(tid, lat, lon)
                return tid, (str(p) if p is not None else None)
            except Exception as e:  # noqa: BLE001
                logger.warning("overhead fail %s: %s", tid, e)
                return tid, None

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [
                ex.submit(_work, r.tree_id, r.lat, r.lon)
                for r in trees.itertuples(index=False)
            ]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="overhead"):
                tid, p = fut.result()
                results[tid] = p

        out = trees.copy()
        out["overhead_path"] = out["tree_id"].map(results)
        return out
