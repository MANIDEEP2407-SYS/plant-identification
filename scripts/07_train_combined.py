"""Combined A+B — match-aware soft gate over temporally-pooled features.

Runs on the same split as Tracks A and B, trains:
  * baseline_dropout     (reference)
  * soft_gate_single     (Track A best, for comparison)
  * B_attn               (Track B best, for comparison)
  * combined_softgate    (A+B headline)

Writes:
  results/combined_results.json
  results/combined_predictions.csv

Falls back to single-frame bundles when timeseries manifests are absent,
same as scripts/06_train_multitemporal.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.data.match_confidence import compute_features, features_to_matrix
from src.evaluate import evaluate
from src.models.combined import CombinedHead
from src.models.features import ResNetExtractor
from src.models.heads import fuse, train_fusion
from src.models.matchaware import SoftGateHead, TrainCfg, predict_proba, train_gated
from src.models.temporal import (
    ModalitySpec,
    MultiModalTemporalHead,
    pack_sequences,
)
from src.utils import ensure_dir, get_logger, load_config

logger = get_logger("combined")

REFERENCE_YEAR = 2026.0


def _year_to_norm(y: float) -> float:
    return float((y - REFERENCE_YEAR) / 10.0)


def _date_to_year(s: str | None) -> float:
    import datetime as dt
    if not s:
        return REFERENCE_YEAR - 3
    try:
        return dt.date.fromisoformat(s).toordinal() / 365.25 + 1.0
    except Exception:  # noqa: BLE001
        try:
            return float(s[:4])
        except Exception:  # noqa: BLE001
            return REFERENCE_YEAR - 3


def _series(
    ts_df: pd.DataFrame | None,
    tree_ids: list[str],
    modality_filter: str | None,
    extractor: ResNetExtractor,
    fallback_paths: list[str | None] | None = None,
):
    if ts_df is None or len(ts_df) == 0:
        if fallback_paths is None:
            return [None] * len(tree_ids), [None] * len(tree_ids)
        X = extractor.extract_batch(fallback_paths)
        feats_all, times_all = [], []
        t_norm = _year_to_norm(float(2020))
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
    by_tree = {t: g for t, g in sub.groupby("tree_id")}
    feats_all, times_all = [], []
    for tid in tree_ids:
        g = by_tree.get(tid)
        if g is None or len(g) == 0:
            feats_all.append(None); times_all.append(None); continue
        X = extractor.extract_batch(g["path"].tolist())
        t_norm = np.array([_year_to_norm(_date_to_year(d)) for d in g["date"].tolist()],
                          dtype=np.float32)
        feats_all.append(X.astype(np.float32))
        times_all.append(t_norm)
    return feats_all, times_all


def _train_combined(model, packs_aerial, packs_street, c, mask_street, y, cfg, epochs=80):
    rng = np.random.default_rng(cfg.seed)
    n = y.shape[0]
    idx = rng.permutation(n)
    n_val = max(1, int(n * 0.1))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ce = nn.CrossEntropyLoss()
    best = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_acc = -1.0
    device = cfg.device

    def _slice(packs, sel):
        return {k: (
            torch.as_tensor(f[sel], device=device),
            torch.as_tensor(t[sel], device=device),
            torch.as_tensor(m[sel], device=device),
        ) for k, (f, t, m) in packs.items()}

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(tr_idx))
        for i in range(0, len(tr_idx), cfg.batch_size):
            b = tr_idx[perm[i:i + cfg.batch_size]]
            pa = _slice(packs_aerial, b)
            ps = _slice(packs_street, b)
            cb = torch.as_tensor(c[b], device=device)
            mb = torch.as_tensor(mask_street[b], device=device)
            tgt = torch.as_tensor(y[b], dtype=torch.long, device=device)
            logits, _ = model(pa, ps, cb, mb)
            loss = ce(logits, tgt)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pa = _slice(packs_aerial, val_idx)
            ps = _slice(packs_street, val_idx)
            cb = torch.as_tensor(c[val_idx], device=device)
            mb = torch.as_tensor(mask_street[val_idx], device=device)
            tgt = torch.as_tensor(y[val_idx], dtype=torch.long, device=device)
            logits, _ = model(pa, ps, cb, mb)
            acc = float((logits.argmax(-1) == tgt).float().mean().item())
        if acc > best_acc:
            best_acc = acc
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)


@torch.no_grad()
def _predict_combined(model, packs_aerial, packs_street, c, mask_street, device="cpu", bs=256):
    model.eval().to(device)
    n = c.shape[0]
    probs, gates = [], []
    for i in range(0, n, bs):
        sl = slice(i, i + bs)
        pa = {k: (torch.as_tensor(f[sl], device=device),
                  torch.as_tensor(t[sl], device=device),
                  torch.as_tensor(m[sl], device=device))
              for k, (f, t, m) in packs_aerial.items()}
        ps = {k: (torch.as_tensor(f[sl], device=device),
                  torch.as_tensor(t[sl], device=device),
                  torch.as_tensor(m[sl], device=device))
              for k, (f, t, m) in packs_street.items()}
        cb = torch.as_tensor(c[sl], device=device)
        mb = torch.as_tensor(mask_street[sl], device=device)
        logits, g = model(pa, ps, cb, mb)
        probs.append(torch.softmax(logits, -1).cpu().numpy())
        gates.append(g.cpu().numpy())
    return np.concatenate(probs, 0), np.concatenate(gates, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_strict.parquet")
    ap.add_argument("--sl-ts", default="data/processed/streetlevel_ts_manifest.parquet")
    ap.add_argument("--oh-ts", default="data/processed/overhead_ts_manifest.parquet")
    ap.add_argument("--max-T", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--out-tag", default="combined")
    args = ap.parse_args()

    cfg = load_config("config.yaml")
    out_dir = ensure_dir(cfg["paths"]["results_dir"])

    df = pd.read_parquet(args.manifest)
    both = df["overhead_path"].notna() & df["street_path"].notna()
    df = df[both].reset_index(drop=True)
    tree_ids = df["tree_id"].tolist()

    def _load(path):
        p = Path(path)
        if p.exists():
            try:
                t = pd.read_parquet(p)
                return t if len(t) else None
            except Exception:  # noqa: BLE001
                return None
        return None

    sl_ts = _load(args.sl_ts)
    oh_ts = _load(args.oh_ts)
    naip_ts = oh_ts[oh_ts["modality"] == "naip"] if oh_ts is not None and "modality" in oh_ts.columns else None
    s2_ts = oh_ts[oh_ts["modality"] == "s2"] if oh_ts is not None and "modality" in oh_ts.columns else None

    extractor = ResNetExtractor(cfg)
    X_a_single = extractor.extract_batch(df["overhead_path"].tolist())
    X_s_single = extractor.extract_batch(df["street_path"].tolist())

    sl_feats, sl_times = _series(sl_ts, tree_ids, None, extractor,
                                 fallback_paths=df["street_path"].tolist())
    naip_feats, naip_times = _series(naip_ts, tree_ids, "naip", extractor,
                                     fallback_paths=df["overhead_path"].tolist())
    s2_feats, s2_times = _series(s2_ts, tree_ids, "s2", extractor, fallback_paths=None)

    d = extractor.feat_dim
    T = args.max_T
    sl_pack = pack_sequences(sl_feats, sl_times, d, T)
    naip_pack = pack_sequences(naip_feats, naip_times, d, T)
    s2_pack = pack_sequences(s2_feats, s2_times, d, T)

    # Match-confidence features
    feats_df = compute_features(df, streetlevel_dir=cfg["paths"]["streetlevel_dir"])
    X_c, street_mask = features_to_matrix(feats_df)

    y_str = df["species_label"].to_numpy()
    labels = sorted(np.unique(y_str).tolist())
    y_idx = np.array([labels.index(v) for v in y_str], dtype=np.int64)
    split = df["split"].to_numpy()
    tr = split == "train"
    te = split == "test"

    results: list[dict] = []
    correct_by_model: dict[str, np.ndarray] = {}

    def _add(name, probs):
        r = evaluate(name, "full", probs, y_str[te], labels, cfg).as_dict()
        results.append(r)
        preds = np.array(labels)[probs.argmax(axis=1)]
        correct_by_model[name] = (preds == y_str[te]).astype(np.int32)

    # Reference baseline
    head = train_fusion("baseline_dropout", X_a_single[tr], X_s_single[tr],
                        y_str[tr], cfg, modality_dropout=0.3)
    _add("baseline_dropout", head.predict_proba(fuse(X_a_single[te], X_s_single[te])))

    # Track A soft-gate single
    soft = SoftGateHead(d, d, X_c.shape[1], len(labels))
    train_gated(soft, X_a_single[tr], X_s_single[tr], X_c[tr], y_idx[tr],
                street_mask[tr], TrainCfg(epochs=args.epochs))
    p, _ = predict_proba(soft, X_a_single[te], X_s_single[te], X_c[te], street_mask[te])
    _add("A_soft_gate_single", p)

    # Track B best (attention pool)
    aerial_mods = [ModalitySpec("naip", d), ModalitySpec("s2", d)]
    street_mods = [ModalitySpec("street", d)]
    b_model = MultiModalTemporalHead(aerial_mods + street_mods, len(labels), encoder="attn")
    tcfg = TrainCfg(epochs=args.epochs)
    # Reuse the train loop via dict-batched calls
    import torch.optim as optim
    opt = optim.AdamW(b_model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    ce = nn.CrossEntropyLoss()
    rng = np.random.default_rng(1337)
    idx = rng.permutation(int(tr.sum()))
    tr_pos = np.where(tr)[0]
    for ep in range(args.epochs):
        b_model.train()
        perm = rng.permutation(len(idx))
        for i in range(0, len(idx), tcfg.batch_size):
            b = tr_pos[perm[i:i + tcfg.batch_size]]
            batch = {m.name: (torch.as_tensor(p_[b]), torch.as_tensor(t_[b]), torch.as_tensor(m_[b]))
                     for m, (p_, t_, m_) in zip(aerial_mods + street_mods,
                                                [naip_pack, s2_pack, sl_pack])}
            tgt = torch.as_tensor(y_idx[b], dtype=torch.long)
            logits = b_model(batch)
            loss = ce(logits, tgt)
            opt.zero_grad(); loss.backward(); opt.step()
    b_model.eval()
    with torch.no_grad():
        te_idx = np.where(te)[0]
        batch = {m.name: (torch.as_tensor(p_[te_idx]), torch.as_tensor(t_[te_idx]), torch.as_tensor(m_[te_idx]))
                 for m, (p_, t_, m_) in zip(aerial_mods + street_mods,
                                            [naip_pack, s2_pack, sl_pack])}
        probs = torch.softmax(b_model(batch), -1).numpy()
    _add("B_attn_multitemporal", probs)

    # Combined A+B
    combined = CombinedHead(
        aerial_mods=aerial_mods,
        street_mods=street_mods,
        c_dim=X_c.shape[1],
        n_classes=len(labels),
        encoder="attn",
    )
    _train_combined(
        combined,
        packs_aerial={m.name: (f[tr], t_[tr], mm[tr])
                      for m, (f, t_, mm) in zip(aerial_mods, [naip_pack, s2_pack])},
        packs_street={"street": (sl_pack[0][tr], sl_pack[1][tr], sl_pack[2][tr])},
        c=X_c[tr], mask_street=street_mask[tr], y=y_idx[tr],
        cfg=TrainCfg(epochs=args.epochs),
        epochs=args.epochs,
    )
    probs, gates = _predict_combined(
        combined,
        packs_aerial={m.name: (f[te], t_[te], mm[te]) for m, (f, t_, mm)
                      in zip(aerial_mods, [naip_pack, s2_pack])},
        packs_street={"street": (sl_pack[0][te], sl_pack[1][te], sl_pack[2][te])},
        c=X_c[te], mask_street=street_mask[te],
    )
    _add("Combined_softgate_temporal", probs)

    # Paired bootstrap vs baseline_dropout
    def _p(a, b, n_resamples=1000, seed=1337):
        rng = np.random.default_rng(seed)
        diffs = a.astype(np.int32) - b.astype(np.int32)
        boot = np.array([diffs[rng.integers(0, len(diffs), size=len(diffs))].mean()
                         for _ in range(n_resamples)])
        obs = diffs.mean()
        p = float(np.mean(boot <= 0.0)) if obs >= 0 else float(np.mean(boot >= 0.0))
        return min(1.0, 2.0 * p)

    base = correct_by_model["baseline_dropout"]
    pvals = {n: _p(c, base) for n, c in correct_by_model.items() if n != "baseline_dropout"}

    out = {
        "labels": labels,
        "n_train": int(tr.sum()),
        "n_test": int(te.sum()),
        "has_sl_timeseries": sl_ts is not None,
        "has_oh_timeseries": oh_ts is not None,
        "results": results,
        "paired_bootstrap_pvalues_vs_baseline_dropout": pvals,
    }
    with open(out_dir / f"{args.out_tag}_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    pred_df = df.loc[te, ["tree_id", "city", "species_label"]].copy()
    for name, c in correct_by_model.items():
        pred_df[f"correct_{name}"] = c
    pred_df["combined_gate"] = gates
    pred_df.to_csv(out_dir / f"{args.out_tag}_predictions.csv", index=False)

    logger.info("Done. Wrote %s_results.json and companion CSV.", args.out_tag)


if __name__ == "__main__":
    main()
