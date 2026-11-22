"""Per-pair match-confidence features for Track A (match-aware fusion).

For every tree with a cached Mapillary pick, we compute a small vector of
geometric and semantic features that describe how plausible the
cross-view match is:

  * dist_m          : camera -> tree haversine distance (metres)
  * bearing_diff    : |camera_heading - bearing(camera -> tree)|  (deg)
  * is_pano        : 1.0 if a panoramic image, else 0.0
  * recency_years   : years between capture and reference date
  * clip_sim        : optional, cosine similarity between the street
                      image and the CLIP prompt
                      "a photograph of a street tree seen from the sidewalk"
                      (0.0 when CLIP is disabled)

These features are *inputs* to the learned gate in `src/models/matchaware.py`
and are also usable directly for ablations (hard-threshold gate on `dist_m`,
etc.).

The computation here is strictly from already-cached data on disk: no
Mapillary API calls are made. CLIP features are gated behind `--with-clip`
in the Track A training script to keep the base pipeline offline-safe.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.utils import LatLon, angular_diff, bearing_deg, get_logger, haversine_m

logger = get_logger(__name__)


FEATURE_NAMES: list[str] = [
    "dist_m",
    "bearing_diff",
    "is_pano",
    "recency_years",
    "clip_sim",
]


@dataclass
class MatchFeatures:
    tree_id: str
    dist_m: float
    bearing_diff: float
    is_pano: float
    recency_years: float
    clip_sim: float
    has_street: bool

    def as_vector(self) -> np.ndarray:
        return np.array(
            [self.dist_m, self.bearing_diff, self.is_pano, self.recency_years, self.clip_sim],
            dtype=np.float32,
        )


def _load_meta(meta_path: Path) -> dict | None:
    if not meta_path.exists():
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def _geometric_features(
    tree_lat: float,
    tree_lon: float,
    meta: dict,
    reference_year: float,
) -> tuple[float, float, float, float]:
    cam = LatLon(lat=float(meta["camera_lat"]), lon=float(meta["camera_lon"]))
    tree = LatLon(lat=float(tree_lat), lon=float(tree_lon))
    dist = haversine_m(cam, tree)
    heading = meta.get("heading")
    if heading is None:
        bear_diff = float("nan")
    else:
        bear = bearing_deg(cam, tree)
        bear_diff = angular_diff(float(heading), bear)
    is_pano = 1.0 if bool(meta.get("is_pano", False)) else 0.0
    captured_at = meta.get("captured_at")
    if captured_at is None:
        recency = float("nan")
    else:
        # Mapillary returns captured_at in milliseconds since epoch.
        try:
            cap_year = float(captured_at) / 1000.0 / (365.25 * 24 * 3600) + 1970.0
            recency = max(0.0, reference_year - cap_year)
        except Exception:  # noqa: BLE001
            recency = float("nan")
    return dist, bear_diff, is_pano, recency


def compute_features(
    manifest: pd.DataFrame,
    streetlevel_dir: str | Path,
    reference_year: float = 2026.0,
    clip_sims: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute per-tree match-confidence features.

    Parameters
    ----------
    manifest : rows with tree_id, lat, lon, street_path, mapillary_id.
    streetlevel_dir : directory holding `<tree_id>.json` metadata files.
    reference_year : year to measure recency against.
    clip_sims : optional {tree_id: clip similarity}. Missing entries get 0.
    """
    streetlevel_dir = Path(streetlevel_dir)
    rows: list[MatchFeatures] = []
    missing_meta = 0
    for r in manifest.itertuples(index=False):
        tid = r.tree_id
        has_street = bool(getattr(r, "street_path", None)) and not (
            isinstance(r.street_path, float) and math.isnan(r.street_path)
        )
        if not has_street:
            rows.append(MatchFeatures(tid, 0.0, 0.0, 0.0, 0.0, 0.0, has_street=False))
            continue
        meta = _load_meta(streetlevel_dir / f"{tid}.json")
        if meta is None:
            missing_meta += 1
            rows.append(MatchFeatures(tid, 0.0, 0.0, 0.0, 0.0, 0.0, has_street=False))
            continue
        dist, bear_diff, is_pano, recency = _geometric_features(
            r.lat, r.lon, meta, reference_year
        )
        clip_sim = 0.0 if clip_sims is None else float(clip_sims.get(tid, 0.0))
        rows.append(
            MatchFeatures(
                tree_id=tid,
                dist_m=dist,
                bearing_diff=bear_diff,
                is_pano=is_pano,
                recency_years=recency,
                clip_sim=clip_sim,
                has_street=True,
            )
        )
    if missing_meta:
        logger.warning("match_confidence: %d trees had street_path but no JSON meta", missing_meta)

    df = pd.DataFrame(
        {
            "tree_id": [r.tree_id for r in rows],
            "dist_m": [r.dist_m for r in rows],
            "bearing_diff": [r.bearing_diff for r in rows],
            "is_pano": [r.is_pano for r in rows],
            "recency_years": [r.recency_years for r in rows],
            "clip_sim": [r.clip_sim for r in rows],
            "has_street": [r.has_street for r in rows],
        }
    )
    return df


def features_to_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, mask). NaNs in features are replaced with the column mean
    computed over has_street=True rows; mask is has_street as bool array."""
    mask = df["has_street"].to_numpy(dtype=bool)
    X = df[FEATURE_NAMES].to_numpy(dtype=np.float32).copy()
    if mask.any():
        for j in range(X.shape[1]):
            col = X[mask, j]
            finite = np.isfinite(col)
            fill = float(col[finite].mean()) if finite.any() else 0.0
            bad = ~np.isfinite(X[:, j])
            X[bad, j] = fill
    else:
        X[~np.isfinite(X)] = 0.0
    # Rows without street get zero (match score is meaningless there).
    X[~mask, :] = 0.0
    return X, mask


def heuristic_confidence(df: pd.DataFrame) -> np.ndarray:
    """A simple unsupervised confidence in [0, 1] from geometric features.

    Useful as (a) a sanity-check baseline for the learned gate and (b) a
    hard-gate threshold input in the ablation.

    confidence = sigmoid(a1 * (1 - dist / dmax) + a2 * (1 - bear / 90) + a3 * pano)
    tuned so that a close, well-aligned pano scores near 0.9 and a far
    off-axis non-pano scores near 0.1.
    """
    X, mask = features_to_matrix(df)
    dist = X[:, 0]
    bear = X[:, 1]
    pano = X[:, 2]
    dmax = 20.0
    s = (
        1.0 * (1.0 - np.clip(dist / dmax, 0.0, 1.0))
        + 1.0 * (1.0 - np.clip(bear / 90.0, 0.0, 1.0))
        + 0.5 * pano
        - 1.2
    )
    c = 1.0 / (1.0 + np.exp(-s))
    c[~mask] = 0.0
    return c.astype(np.float32)


def compute_clip_similarity(
    manifest: pd.DataFrame,
    prompt: str = "a photograph of a street tree seen from the sidewalk",
    device: str = "auto",
    model_name: str = "openai/clip-vit-base-patch32",
) -> dict[str, float]:
    """Return {tree_id: cosine similarity} for all trees with a street_path.

    Requires `transformers` to be importable. If it is not, raises
    ImportError — the Track A training script catches this and continues
    with clip_sim=0.
    """
    import torch  # local import keeps this module importable in minimal envs
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    proc = CLIPProcessor.from_pretrained(model_name)

    with torch.no_grad():
        text_inp = proc(text=[prompt], return_tensors="pt", padding=True).to(device)
        text_feat = model.get_text_features(**text_inp)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)

    sims: dict[str, float] = {}
    for r in manifest.itertuples(index=False):
        p = r.street_path
        if not p or (isinstance(p, float) and math.isnan(p)):
            continue
        try:
            img = Image.open(p).convert("RGB")
        except Exception as e:  # noqa: BLE001
            logger.warning("CLIP skip %s: %s", r.tree_id, e)
            continue
        with torch.no_grad():
            img_inp = proc(images=img, return_tensors="pt").to(device)
            img_feat = model.get_image_features(**img_inp)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            sim = float((img_feat @ text_feat.T).squeeze().cpu().item())
        sims[r.tree_id] = sim
    return sims
