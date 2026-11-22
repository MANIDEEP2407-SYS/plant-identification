"""Training entry-point.

Reads the processed manifest, trains three heads, writes model artefacts
and the evaluation results JSON. All randomness is seeded.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import os

from src.evaluate import evaluate
from src.models.features import ResNetExtractor, mask_from_paths
from src.models.heads import fuse, train_fusion, train_single
from src.utils import ensure_dir, get_logger

logger = get_logger(__name__)


def _load_features(
    df: pd.DataFrame, extractor: ResNetExtractor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    overhead_paths = df["overhead_path"].tolist()
    street_paths = df["street_path"].tolist()
    overhead_mask = mask_from_paths(overhead_paths)
    street_mask = mask_from_paths(street_paths)
    X_oh = extractor.extract_batch(overhead_paths)
    X_st = extractor.extract_batch(street_paths)
    return X_oh, X_st, overhead_mask, street_mask


def _filter_both_present(df: pd.DataFrame) -> pd.DataFrame:
    m = df["overhead_path"].notna() & df["street_path"].notna()
    out = df[m].copy()
    logger.info("Trees with BOTH views present: %d (of %d total)",
                len(out), len(df))
    return out


def _detect_mode(df: pd.DataFrame) -> str:
    """Return 'full' (both views), 'aerial_only', or 'street_only'."""
    has_oh = df["overhead_path"].notna().any()
    has_st = df["street_path"].notna().any()
    if has_oh and has_st:
        return "full"
    if has_oh:
        return "aerial_only"
    return "street_only"


def run(manifest_path: str, cfg: dict) -> dict:
    df = pd.read_parquet(manifest_path) if manifest_path.endswith(".parquet") \
        else pd.read_csv(manifest_path)
    mode = _detect_mode(df)
    logger.info("Detected mode: %s", mode)

    if mode == "full":
        df = _filter_both_present(df)
    elif mode == "aerial_only":
        df = df[df["overhead_path"].notna()].copy()
        logger.warning("No street-level images found. Running AERIAL-ONLY. "
                       "Set MAPILLARY_TOKEN and re-run to enable fusion.")
    else:
        df = df[df["street_path"].notna()].copy()
        logger.warning("No overhead images found. Running STREET-ONLY.")

    extractor = ResNetExtractor(cfg)
    if mode == "full":
        X_oh, X_st, _, _ = _load_features(df, extractor)
    elif mode == "aerial_only":
        X_oh = extractor.extract_batch(df["overhead_path"].tolist())
        X_st = np.zeros((len(df), extractor.feat_dim), dtype=np.float32)
    else:
        X_st = extractor.extract_batch(df["street_path"].tolist())
        X_oh = np.zeros((len(df), extractor.feat_dim), dtype=np.float32)
    y = df["species_label"].to_numpy()
    split = df["split"].to_numpy()

    tr = split == "train"
    te = split == "test"
    labels = sorted(np.unique(y).tolist())
    logger.info("Classes: %s", labels)
    logger.info("Train size: %d  Test size: %d", tr.sum(), te.sum())

    heads: dict = {}
    results: list[dict] = []

    heads["aerial_only"] = train_single("aerial_only", X_oh[tr], y[tr], cfg)
    probs = heads["aerial_only"].predict_proba(X_oh[te])
    results.append(evaluate(
        "aerial_only", "full", probs, y[te], heads["aerial_only"].labels, cfg
    ).as_dict())

    if mode in ("full", "street_only"):
        heads["street_only"] = train_single("street_only", X_st[tr], y[tr], cfg)
        probs = heads["street_only"].predict_proba(X_st[te])
        results.append(evaluate(
            "street_only", "full", probs, y[te], heads["street_only"].labels, cfg
        ).as_dict())

    if mode == "full":
        heads["fusion_concat"] = train_fusion(
            "fusion_concat", X_oh[tr], X_st[tr], y[tr], cfg,
            modality_dropout=0.0,
        )
        heads["fusion_concat_dropped"] = train_fusion(
            "fusion_concat_dropped", X_oh[tr], X_st[tr], y[tr], cfg,
            modality_dropout=0.3,
        )
        X_fuse = fuse(X_oh[te], X_st[te])
        probs = heads["fusion_concat"].predict_proba(X_fuse)
        results.append(evaluate(
            "fusion_concat", "full", probs, y[te], heads["fusion_concat"].labels, cfg
        ).as_dict())
        for cond, do_oh, do_st in [("no_overhead", True, False),
                                   ("no_street", False, True)]:
            X_cond = fuse(X_oh[te], X_st[te], drop_overhead=do_oh, drop_street=do_st)
            probs = heads["fusion_concat_dropped"].predict_proba(X_cond)
            results.append(evaluate(
                "fusion_concat_dropped", cond, probs, y[te],
                heads["fusion_concat_dropped"].labels, cfg
            ).as_dict())
        X_cond = fuse(X_oh[te], X_st[te])
        probs = heads["fusion_concat_dropped"].predict_proba(X_cond)
        results.append(evaluate(
            "fusion_concat_dropped", "full", probs, y[te],
            heads["fusion_concat_dropped"].labels, cfg
        ).as_dict())

    out_dir = ensure_dir(cfg["paths"]["results_dir"])
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump({"labels": labels, "results": results}, f, indent=2)
    with open(out_dir / "heads.pkl", "wb") as f:
        pickle.dump(heads, f)
    logger.info("Wrote results to %s", out_dir / "results.json")

    # Per-tree test predictions for error analysis (fusion if available).
    pred_df = df[split == "test"][["tree_id", "city", "lat", "lon",
                                   "species_label", "overhead_path",
                                   "street_path"]].copy()
    pred_df["true"] = pred_df["species_label"]
    if mode == "full" and "fusion_concat" in heads:
        X_test = fuse(X_oh[te], X_st[te])
        pred_probs = heads["fusion_concat"].predict_proba(X_test)
        pred_df["pred"] = np.array(heads["fusion_concat"].labels)[pred_probs.argmax(axis=1)]
        pred_df["pred_confidence"] = pred_probs.max(axis=1)
        pred_df["model"] = "fusion_concat"
    else:
        pred_probs = heads["aerial_only"].predict_proba(X_oh[te])
        pred_df["pred"] = np.array(heads["aerial_only"].labels)[pred_probs.argmax(axis=1)]
        pred_df["pred_confidence"] = pred_probs.max(axis=1)
        pred_df["model"] = "aerial_only"
    pred_df["correct"] = pred_df["pred"] == pred_df["true"]
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False)
    logger.info("Wrote per-tree predictions to %s", out_dir / "test_predictions.csv")

    return {"labels": labels, "results": results}
