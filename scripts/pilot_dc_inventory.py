"""Pilot 3 — DC street-tree inventory source.

Washington DC's open-data portal publishes the Urban Forestry Street Trees
layer. The config.yaml note says the ArcGIS endpoint has been retired; the
replacement is the DC MAR2 feature service, exposed via opendata.dc.gov.
This script probes a short list of candidate CSV endpoints and prints which
ones work plus a sample of their columns, so we can wire up a loader.

Expected columns (last known good schema):
  OBJECTID, GENUS_SPECIES, COMMON_NAME, X, Y (or LONGITUDE/LATITUDE),
  TREE_HEIGHT, CONDITION, PLANTED_DATE, ...

Usage:  python scripts/pilot_dc_inventory.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import pandas as pd
import requests

CANDIDATES = [
    # DC Open Data - Street Trees (DDOT Urban Forestry)
    "https://opendata.arcgis.com/api/v3/datasets/f6c3c04113944f23a7993f2e603abaf2_23/downloads/data?format=csv&spatialRefId=4326",
    # ArcGIS Hub CSV download for the StreetTrees layer
    "https://maps2.dcgis.dc.gov/dcgis/rest/services/DDOT/Urban_Forestry_WebMercator/MapServer/0/query?where=1%3D1&outFields=*&f=csv",
    # Fallback: direct FeatureServer query (JSON, we read into pandas)
    "https://maps2.dcgis.dc.gov/dcgis/rest/services/DDOT/Urban_Forestry_WebMercator/MapServer/0/query?where=1%3D1&outFields=*&returnGeometry=true&f=geojson",
]


def _try(url: str) -> tuple[str, pd.DataFrame | None, str]:
    try:
        r = requests.get(url, timeout=60, stream=True)
        r.raise_for_status()
    except Exception as e:  # noqa: BLE001
        return url, None, f"HTTP error: {e}"
    try:
        if url.endswith("geojson"):
            data = r.json()
            feats = data.get("features", [])
            if not feats:
                return url, None, "0 features"
            rows = []
            for f in feats[:50_000]:
                props = f.get("properties") or {}
                geom = f.get("geometry") or {}
                coords = geom.get("coordinates") or [None, None]
                rows.append({**props, "lon": coords[0], "lat": coords[1]})
            return url, pd.DataFrame(rows), f"geojson, {len(feats)} features"
        buf = io.StringIO(r.text)
        df = pd.read_csv(buf, low_memory=False)
        return url, df, f"csv, {len(df)} rows"
    except Exception as e:  # noqa: BLE001
        return url, None, f"parse error: {e}"


def main() -> int:
    for url in CANDIDATES:
        print(f"\nTrying: {url}")
        _, df, status = _try(url)
        print(f"  -> {status}")
        if df is None:
            continue
        print(f"  columns ({len(df.columns)}): {list(df.columns)[:30]}")
        for col in ["GENUS_SPECIES", "SCIENTIFIC", "SPECIES", "COMMON_NAME", "CMMN_NM",
                    "LATITUDE", "LONGITUDE", "X", "Y", "lat", "lon"]:
            if col in df.columns:
                print(f"  sample {col}: {df[col].dropna().astype(str).head(3).tolist()}")
        print("  SUCCESS — wire this URL into config.yaml / inventories.py as the DC source.")
        return 0
    print("\nAll candidates failed. Open https://opendata.dc.gov/datasets/urban-forestry-street-trees")
    print("in a browser, grab the current CSV / FeatureServer URL, and update CANDIDATES.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
