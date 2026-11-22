"""Track B — Multi-temporal multi-view fusion.

Trains the following on the SAME splits as Track A:

  C0_aerial_single      : current baseline, single NAIP + logreg
  C0_street_single      : current baseline, single street + logreg
  C1_fusion_dropout     : single-time multi-view (current GeoTree best)
  C2_naip_temporal      : NAIP-series + mean pool, naip only
  C2_street_temporal    : street-series + attn pool, street only
  B_mean                : full multi-view multi-temporal, mean pool
  B_attn                : full multi-view multi-temporal, attn pool
  B_txf                 : full multi-view multi-temporal, 2-layer txf

Falls back gracefully when timeseries manifests are missing:
if `--sl-ts` or `--oh-ts` is not provided (or is empty), the corresponding
"series" is populated with the single-time image already in the base
manifest; the script still runs end-to-end so the baselines table is
produced on day one.

Outputs:
  results/multitemporal_results.json
  results/multitemporal_predictions.csv
  results/multitemporal_phenology.csv    per-species per-season accuracy
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import datetime as dt

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.evaluate import evaluate
from src.models.features import ResNetExtractor, mask_from_paths
from src.models.heads import fuse, train_fusion, train_single
from src.models.temporal import (
    ModalitySpec,
    MultiModalTemporalHead,
    pack_sequences,
)
from src.utils import ensure_dir, get_logger, load_config

logger = get_logger("multitemporal")

REFERENCE_YEAR = 2026.0


# --------------------------------------------------------------------------- #
# Feature packing                                                             #
# --------------------------------------------------------------------------- #

def _series_from_manifest(
    ts_df: pd.DataFrame | None,
    tree_ids: list[str],
    modality_filter: str | None,
    extractor: ResNetExtractor,
    fallback_paths: list[str | None] | None = None,
    fallback_date: str = "2020-06-15",
) -> tuple[list[np.ndarray | None], list[np.ndarray | None]]:
    """Return per-tree (features, times) lists."""
    if ts_df is None or len(ts_df) == 0:
        logger.info("No timeseries manifest for '%s' — falling back to single frame.",
                    modality_filter or "all")
        feats_all: list[np.ndarray | None] = []
        times_all: list[np.ndarray | None] = []
        if fallback_paths is None:
            return [None] * len(tree_ids), [None] * len(tree_ids)
        X = extractor.extract_batch(fallback_paths)
        t_norm = _year_to_norm(float(fallback_date[:4]))
        for i in range(len(tree_ids)):
            if fallback_paths[i] is None:
                feats_all.append(None)
                times_all.append(None)
            else:
                feats_all.append(X[i:i + 1])
                times_all.append(np.array([t_norm], dtype=np.float32))
        return feats_all, times_all

    sub = ts_df if modality_filter is None else ts_df[ts_df["modality"] == modality_filter] \
        if "modality" in ts_df.columns else ts_df
    by_tree: dict[str, pd.DataFrame] = {t: g for t, g in sub.groupby("tree_id")}

    feats_all = []
    times_all = []
    for tid in tree_ids:
        g = by_tree.get(tid)
        if g is None or len(g) == 0:
            feats_all.append(None)
            times_all.append(None)
            continue
        paths = g["path"].tolist()
        X = extractor.extract_batch(paths)
        t_norm = np.array([_year_to_norm(_date_to_year(d)) for d in g["date"].tolist()],
                          dtype=np.float32)
        feats_all.append(X.astype(np.float32))
        times_all.append(t_norm)
    return feats_all, times_all


def _date_to_year(s: str | None) -> float:
    if not s:
        return REFERENCE_YEAR - 3
    try:
        return dt.date.fromisoformat(s).toordinal() / 365.25 + 1.0
    except Exception:  # noqa: BLE001
        try:
            return float(s[:4])
        except Exception:  # noqa: BLE001
            return REFERENCE_YEAR - 3


def _year_to_norm(y: float) -> float:
    # Normalise years to roughly [-1, 1] over a 10-year horizon.
    return float((y - REFERENCE_YEAR) / 10.0)


# --------------------------------------------------------------------------- #
# Training loop                                                               #
# --------------------------------------------------------------------------- #

def train_temporal(
    model: MultiModalTemporalHead,
    batches: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    y: np.ndarray,
    epochs: int = 80,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 128,
    val_frac: float = 0.1,
    device: str = "cpu",
    seed: int = 1337,
) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = y.shape[0]
    idx = rng.permutation(n)
    n_val = max(1, int(n * val_frac))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    ce = nn.CrossEntropyLoss()

    def _slice(b_dict, sel):
        out = {}
        for k, (f, t, m) in b_dict.items():
            out[k] = (
                torch.as_tensor(f[sel], device=device),
                torch.as_tensor(t[sel], device=device),
                torch.as_tensor(m[sel], device=device),
            )
        return out

    best_val = -1.0
    best = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(tr_idx))
        total = 0.0
        for i in range(0, len(tr_idx), batch_size):
            b = tr_idx[perm[i:i + batch_size]]
            batch = _slice(batches, b)
            tgt = torch.as_tensor(y[b], dtype=torch.long, device=device)
            logits = model(batch)
            loss = ce(logits, tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(b)

        model.eval()
        with torch.no_grad():
            batch = _slice(batches, val_idx)
            tgt = torch.as_tensor(y[val_idx], dtype=torch.long, device=device)
            logits = model(batch)
            acc = float((logits.argmax(-1) == tgt).float().mean().item())
        if acc > best_val:
            best_val = acc
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    return {"best_val_acc": best_val}


@torch.no_grad()
def predict_temporal(
    model: MultiModalTemporalHead,
    batches: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    sel: np.ndarray,
    device: str = "cpu",
    batch_size: int = 256,
) -> np.ndarray:
    model.eval().to(device)
    idx = np.where(sel)[0] if sel.dtype == bool else sel
    out: list[np.ndarray] = []
    for i in range(0, len(idx), batch_size):
        b = idx[i:i + batch_size]
        batch = {k: (
            torch.as_tensor(f[b], device=device),
            torch.as_tensor(t[b], device=device),
            torch.as_tensor(m[b], device=device),
        ) for k, (f, t, m) in batches.items()}
        logits = model(batch)
        out.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0)


# --------------------------------------------------------------------------- #
# Phenology breakdown                                                         #
# --------------------------------------------------------------------------- #

def _season_of(month: int) -> str:
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    return "fall"


def phenology_table(
    tree_ids: list[str],
    y_true: np.ndarray,
    correct: dict[str, np.ndarray],
    sl_ts: pd.DataFrame | None,
) -> pd.DataFrame:
    """Average per-image month → season per tree; join with per-model
    correctness; emit per-(species, season) accuracy for each model."""
    rows: list[dict] = []
    season_by_tree: dict[str, str] = {}
    if sl_ts is not None and len(sl_ts) > 0:
        for tid, g in sl_ts.groupby("tree_id"):
            months = []
            for d in g["date"].dropna():
                try:
                    months.append(dt.date.fromisoformat(d).month)
                except Exception:  # noqa: BLE001
                    continue
            if months:
                season_by_tree[tid] = _season_of(int(np.round(np.median(months))))
    for i, tid in enumerate(tree_ids):
        season = season_by_tree.get(tid, "unknown")
        for name, c in correct.items():
            rows.append({
                "tree_id": tid,
                "species": y_true[i],
                "season": season,
                "model": name,
                "correct": int(c[i]),
            })
    df = pd.DataFrame(rows)
    pivot = df.groupby(["species", "season", "model"])["correct"].mean().reset_index()
    return pivot


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_strict.parquet")
    ap.add_argument("--sl-ts", default="data/processed/streetlevel_ts_manifest.parquet",
                    help="Street-level timeseries manifest; optional.")
    ap.add_argument("--oh-ts", default="data/processed/overhead_ts_manifest.parquet",
                    help="Overhead (naip + s2) timeseries manifest; optional.")
    ap.add_argument("--max-T", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--out-tag", default="multitemporal")
    args = ap.parse_args()

    cfg = load_config("config.yaml")
    out_dir = ensure_dir(cfg["paths"]["results_dir"])

    df = pd.read_parquet(args.manifest)
    both = df["overhead_path"].notna() & df["street_path"].notna()
    df = df[both].reset_index(drop=True)
    tree_ids = df["tree_id"].tolist()

    def _load(path: str) -> pd.DataFrame | None:
        p = Path(path)
        if p.exists():
            try:
                tdf = pd.read_parquet(p)
                return tdf if len(tdf) else None
            except Exception as e:  # noqa: BLE001
                logger.warning("read %s: %s", p, e)
        return None

    sl_ts = _load(args.sl_ts)
    oh_ts = _load(args.oh_ts)
    naip_ts = None
    s2_ts = None
    if oh_ts is not None and "modality" in oh_ts.columns:
        naip_ts = oh_ts[oh_ts["modality"] == "naip"]
        s2_ts = oh_ts[oh_ts["modality"] == "s2"]

    # Feature extraction via existing extractor (frozen DINOv2).
    extractor = ResNetExtractor(cfg)
    X_a_single = extractor.extract_batch(df["overhead_path"].tolist())
    X_s_single = extractor.extract_batch(df["street_path"].tolist())

    sl_feats, sl_times = _series_from_manifest(
        sl_ts, tree_ids, modality_filter=None, extractor=extractor,
        fallback_paths=df["street_path"].tolist(),
    )
    naip_feats, naip_times = _series_from_manifest(
        naip_ts, tree_ids, modality_filter="naip", extractor=extractor,
        fallback_paths=df["overhead_path"].tolist(),
    )
    s2_feats, s2_times = _series_from_manifest(
        s2_ts, tree_ids, modality_filter="s2", extractor=extractor,
        fallback_paths=None,
    )

    d = extractor.feat_dim
    T = args.max_T
    sl_pack = pack_sequences(sl_feats, sl_times, d, T)
    naip_pack = pack_sequences(naip_feats, naip_times, d, T)
    s2_pack = pack_sequences(s2_feats, s2_times, d, T)

    y_str = df["species_label"].to_numpy()
    labels = sorted(np.unique(y_str).tolist())
    y_idx = np.array([labels.index(v) for v in y_str], dtype=np.int64)
    split = df["split"].to_numpy()
    tr = split == "train"
    te = split == "test"

    # ---------------------------------------------------------- baselines
    heads: dict = {}
    heads["C0_aerial_single"] = train_single("C0_aerial_single", X_a_single[tr], y_str[tr], cfg)
    heads["C0_street_single"] = train_single("C0_street_single", X_s_single[tr], y_str[tr], cfg)
    heads["C1_fusion_dropout"] = train_fusion(
        "C1_fusion_dropout", X_a_single[tr], X_s_single[tr], y_str[tr], cfg,
        modality_dropout=0.3,
    )

    results: list[dict] = []
    correct_by_model: dict[str, np.ndarray] = {}

    def _add(name: str, probs: np.ndarray):
        r = evaluate(name, "full", probs, y_str[te], labels, cfg).as_dict()
        results.append(r)
        preds = np.array(labels)[probs.argmax(axis=1)]
        correct_by_model[name] = (preds == y_str[te]).astype(np.int32)

    _add("C0_aerial_single", heads["C0_aerial_single"].predict_proba(X_a_single[te]))
    _add("C0_street_single", heads["C0_street_single"].predict_proba(X_s_single[te]))
    _add("C1_fusion_dropout",
         heads["C1_fusion_dropout"].predict_proba(fuse(X_a_single[te], X_s_single[te])))

    # -------------------------------------------- temporal variants
    def _packs_for(mods: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        reg = {"naip": naip_pack, "s2": s2_pack, "street": sl_pack}
        return {k: reg[k] for k in mods}

    def _train_eval(name: str, mods: list[str], encoder):
        specs = [ModalitySpec(name=m, feat_dim=d) for m in mods]
        model = MultiModalTemporalHead(specs, len(labels), encoder=encoder)
        packs = _packs_for(mods)
        # Build train/test slices.
        packs_tr = {k: (f[tr], t[tr], m[tr]) for k, (f, t, m) in packs.items()}
        packs_te = {k: (f[te], t[te], m[te]) for k, (f, t, m) in packs.items()}
        train_temporal(model, packs_tr, y_idx[tr], epochs=args.epochs)
        # Full-corpus prediction trick: pack idx = range(n_test).
        probs = predict_temporal(model, packs_te, np.ones(len(y_idx[te]), dtype=bool))
        _add(name, probs)

    _train_eval("C2_naip_temporal", ["naip"], encoder="mean")
    _train_eval("C2_street_temporal", ["street"], encoder="attn")
    _train_eval("B_mean", ["naip", "s2", "street"], encoder="mean")
    _train_eval("B_attn", ["naip", "s2", "street"], encoder="attn")
    _train_eval("B_txf", ["naip", "s2", "street"], encoder="txf")

    # ---------------------------------- paired bootstrap vs C1
    def _p(a, b, n_resamples=1000, seed=1337):
        rng = np.random.default_rng(seed)
        diffs = a.astype(np.int32) - b.astype(np.int32)
        boot = np.array([diffs[rng.integers(0, len(diffs), size=len(diffs))].mean()
                         for _ in range(n_resamples)])
        obs = diffs.mean()
        p = float(np.mean(boot <= 0.0)) if obs >= 0 else float(np.mean(boot >= 0.0))
        return min(1.0, 2.0 * p)

    base = correct_by_model["C1_fusion_dropout"]
    pvals = {name: _p(cor, base) for name, cor in correct_by_model.items() if name != "C1_fusion_dropout"}

    # ---------------------------------- phenology breakdown
    phen = phenology_table(df.loc[te, "tree_id"].tolist(), y_str[te], correct_by_model, sl_ts)
    phen.to_csv(out_dir / f"{args.out_tag}_phenology.csv", index=False)

    out = {
        "labels": labels,
        "n_train": int(tr.sum()),
        "n_test": int(te.sum()),
        "max_T": T,
        "has_sl_timeseries": sl_ts is not None,
        "has_oh_timeseries": oh_ts is not None,
        "results": results,
        "paired_bootstrap_pvalues_vs_C1": pvals,
    }
    with open(out_dir / f"{args.out_tag}_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    pred_df = df.loc[te, ["tree_id", "city", "species_label"]].copy()
    for name, c in correct_by_model.items():
        pred_df[f"correct_{name}"] = c
    pred_df.to_csv(out_dir / f"{args.out_tag}_predictions.csv", index=False)

    logger.info("Done. Wrote %s_results.json / %s_predictions.csv / %s_phenology.csv",
                args.out_tag, args.out_tag, args.out_tag)


if __name__ == "__main__":
    main()
