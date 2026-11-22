"""Track A — Match-aware fusion.

Trains and evaluates five fusion variants on the SAME splits:

  baseline_concat          : current GeoTree concat fusion
  baseline_dropout         : modality-dropout concat (current best)
  hard_gate                : threshold on heuristic confidence
  soft_gate                : learned soft gate (SoftGateHead)
  cross_attn               : CrossAttnHead
  oracle_gate              : SoftGateHead but gate forced to pair-correctness
                             labels at inference (upper bound; only when
                             --pair-labels is supplied).

Outputs:
  results/matchaware_results.json         full metric table + CIs
  results/matchaware_predictions.csv      per-tree preds for each variant
  results/matchaware_gates.csv            per-tree gate value per variant
  results/matchaware_quartile_table.csv   per-c-quartile fusion gain

Paired-bootstrap p-values vs baseline_dropout are included in the JSON.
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

from src.data.match_confidence import (
    FEATURE_NAMES,
    compute_features,
    features_to_matrix,
    heuristic_confidence,
)
from src.evaluate import evaluate
from src.models.features import ResNetExtractor, mask_from_paths
from src.models.heads import fuse, train_fusion, train_single
from src.models.matchaware import (
    CrossAttnHead,
    HardGateHead,
    SoftGateHead,
    TrainCfg,
    predict_proba,
    train_gated,
)
from src.utils import ensure_dir, get_logger, load_config

logger = get_logger("matchaware")


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

def _paired_bootstrap_pvalue(
    correct_a: np.ndarray,
    correct_b: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 1337,
) -> float:
    """Two-sided paired bootstrap: P(resampled mean(a-b) <= 0 | a-b observed > 0)."""
    rng = np.random.default_rng(seed)
    diffs = correct_a.astype(np.int32) - correct_b.astype(np.int32)
    n = len(diffs)
    boot = np.empty(n_resamples, dtype=np.float32)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boot[i] = diffs[idx].mean()
    obs = diffs.mean()
    if obs >= 0:
        p = float(np.mean(boot <= 0.0))
    else:
        p = float(np.mean(boot >= 0.0))
    return min(1.0, 2.0 * p)  # two-sided


def _correct_from_probs(probs: np.ndarray, y_true: np.ndarray, labels: list[str]) -> np.ndarray:
    preds = np.array(labels)[probs.argmax(axis=1)]
    return (preds == y_true).astype(np.int32)


def _label_to_idx(y: np.ndarray, labels: list[str]) -> np.ndarray:
    lut = {c: i for i, c in enumerate(labels)}
    return np.array([lut[v] for v in y], dtype=np.int64)


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_strict.parquet")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--with-clip", action="store_true",
                    help="Add CLIP prompt similarity as a confidence feature.")
    ap.add_argument("--pair-labels",
                    help="Optional CSV with (tree_id,pair_correct in {0,1}) for "
                         "oracle gate and auxiliary gate loss.")
    ap.add_argument("--aux-match-weight", type=float, default=0.0,
                    help="Weight for pair-correctness BCE loss on the gate.")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--out-tag", default="matchaware")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = ensure_dir(cfg["paths"]["results_dir"])

    # ------------------------------------------------------------------ data
    df = pd.read_parquet(args.manifest)
    both = df["overhead_path"].notna() & df["street_path"].notna()
    df = df[both].reset_index(drop=True)
    logger.info("Trees with both views: %d", len(df))

    extractor = ResNetExtractor(cfg)
    X_a = extractor.extract_batch(df["overhead_path"].tolist())
    X_s = extractor.extract_batch(df["street_path"].tolist())

    # Match-confidence features
    clip_sims = None
    if args.with_clip:
        try:
            from src.data.match_confidence import compute_clip_similarity
            clip_sims = compute_clip_similarity(df)
            logger.info("CLIP similarities computed for %d trees", len(clip_sims))
        except Exception as e:  # noqa: BLE001
            logger.warning("CLIP unavailable (%s); continuing with geometric-only features.", e)
    feats_df = compute_features(
        df,
        streetlevel_dir=cfg["paths"]["streetlevel_dir"],
        clip_sims=clip_sims,
    )
    X_c, street_mask = features_to_matrix(feats_df)
    logger.info("match-confidence features: shape=%s", X_c.shape)
    heur_c = heuristic_confidence(feats_df)

    # Pair-correctness labels (optional)
    pair_correct_vec = None
    pair_label_mask = None
    if args.pair_labels:
        pl = pd.read_csv(args.pair_labels)
        lut = dict(zip(pl["tree_id"].astype(str), pl["pair_correct"].astype(int)))
        pair_correct_vec = np.array([lut.get(t, -1) for t in df["tree_id"]], dtype=np.int32)
        pair_label_mask = pair_correct_vec >= 0
        logger.info("Pair labels: %d of %d trees labelled.", pair_label_mask.sum(), len(df))

    # Splits + labels
    y_str = df["species_label"].to_numpy()
    labels = sorted(np.unique(y_str).tolist())
    y_idx = _label_to_idx(y_str, labels)
    split = df["split"].to_numpy()
    tr = split == "train"
    te = split == "test"
    logger.info("Train %d  Test %d  Classes %d", tr.sum(), te.sum(), len(labels))

    # ---------------------------------------------------------- baselines
    heads: dict = {}
    heads["baseline_aerial"] = train_single("baseline_aerial", X_a[tr], y_str[tr], cfg)
    heads["baseline_street"] = train_single("baseline_street", X_s[tr], y_str[tr], cfg)
    heads["baseline_concat"] = train_fusion(
        "baseline_concat", X_a[tr], X_s[tr], y_str[tr], cfg, modality_dropout=0.0
    )
    heads["baseline_dropout"] = train_fusion(
        "baseline_dropout", X_a[tr], X_s[tr], y_str[tr], cfg, modality_dropout=0.3
    )

    # ------------------------------------------------------------ gated heads
    aerial_dim = X_a.shape[1]
    street_dim = X_s.shape[1]
    c_dim = X_c.shape[1]
    tcfg = TrainCfg(epochs=args.epochs, device="cpu",
                    aux_match_loss_weight=args.aux_match_weight)

    # Train each gated head
    gated_probs: dict[str, np.ndarray] = {}
    gated_gates: dict[str, np.ndarray] = {}

    # Soft gate
    soft = SoftGateHead(aerial_dim, street_dim, c_dim, len(labels))
    train_gated(
        soft, X_a[tr], X_s[tr], X_c[tr], y_idx[tr], street_mask[tr], tcfg,
        pair_correct=pair_correct_vec[tr].astype(np.float32)
        if pair_correct_vec is not None else None,
    )
    p, g = predict_proba(soft, X_a[te], X_s[te], X_c[te], street_mask[te])
    gated_probs["soft_gate"] = p
    gated_gates["soft_gate"] = g

    # Hard gate (threshold on learned gate at tau=0.5)
    hard = HardGateHead(aerial_dim, street_dim, c_dim, len(labels), tau=0.5)
    train_gated(hard, X_a[tr], X_s[tr], X_c[tr], y_idx[tr], street_mask[tr], tcfg)
    p, g = predict_proba(hard, X_a[te], X_s[te], X_c[te], street_mask[te])
    gated_probs["hard_gate"] = p
    gated_gates["hard_gate"] = g

    # Cross-attn
    xatt = CrossAttnHead(aerial_dim, street_dim, c_dim, len(labels))
    train_gated(xatt, X_a[tr], X_s[tr], X_c[tr], y_idx[tr], street_mask[tr], tcfg)
    p, g = predict_proba(xatt, X_a[te], X_s[te], X_c[te], street_mask[te])
    gated_probs["cross_attn"] = p
    gated_gates["cross_attn"] = g

    # Oracle (only if labels supplied for test)
    if pair_correct_vec is not None:
        oracle = SoftGateHead(aerial_dim, street_dim, c_dim, len(labels))
        train_gated(
            oracle, X_a[tr], X_s[tr], X_c[tr], y_idx[tr], street_mask[tr],
            TrainCfg(epochs=args.epochs, device="cpu",
                     aux_match_loss_weight=max(1.0, args.aux_match_weight)),
            pair_correct=pair_correct_vec[tr].astype(np.float32),
        )
        # At inference, substitute pair-correct label as c-overriding gate.
        pseudo_c = X_c[te].copy()
        with torch.no_grad():
            # Override the gate_mlp by feeding only pair-correct via a special path:
            # we simply post-blend predictions with the oracle weight.
            full_probs, _ = predict_proba(oracle, X_a[te], X_s[te], X_c[te], np.ones_like(street_mask[te]))
            aerial_only_probs, _ = predict_proba(
                oracle, X_a[te], X_s[te], X_c[te], np.zeros_like(street_mask[te]),
            )
        pc_te = pair_correct_vec[te]
        valid = pc_te >= 0
        w = np.where(valid, pc_te.astype(np.float32), 1.0)[:, None]
        gated_probs["oracle_gate"] = w * full_probs + (1.0 - w) * aerial_only_probs
        gated_gates["oracle_gate"] = w.squeeze(-1)

    # --------------------------------------------------------------- evaluate
    results: list[dict] = []
    all_correct: dict[str, np.ndarray] = {}

    # baselines on paired test set
    y_te = y_str[te]
    def _eval(name: str, probs: np.ndarray, cond: str = "full"):
        r = evaluate(name, cond, probs, y_te, labels, cfg).as_dict()
        results.append(r)
        all_correct[name] = _correct_from_probs(probs, y_te, labels)

    _eval("baseline_aerial", heads["baseline_aerial"].predict_proba(X_a[te]))
    _eval("baseline_street", heads["baseline_street"].predict_proba(X_s[te]))
    _eval("baseline_concat", heads["baseline_concat"].predict_proba(fuse(X_a[te], X_s[te])))
    _eval("baseline_dropout", heads["baseline_dropout"].predict_proba(fuse(X_a[te], X_s[te])))

    for name, probs in gated_probs.items():
        _eval(name, probs)

    # paired bootstrap vs baseline_dropout
    base_c = all_correct["baseline_dropout"]
    pvals: dict[str, float] = {}
    for name, cor in all_correct.items():
        if name == "baseline_dropout":
            continue
        pvals[name] = _paired_bootstrap_pvalue(cor, base_c)

    # --------------------------------------------------------- quartile table
    c_test = heur_c[te]
    quartiles = np.quantile(c_test[street_mask[te]], [0.25, 0.5, 0.75])
    bins = np.digitize(c_test, quartiles)
    q_rows: list[dict] = []
    for q in range(4):
        q_mask = (bins == q) & street_mask[te]
        if q_mask.sum() == 0:
            continue
        row = {"quartile": q, "n": int(q_mask.sum())}
        row["dropout_acc"] = float(all_correct["baseline_dropout"][q_mask].mean())
        row["soft_gate_acc"] = float(all_correct["soft_gate"][q_mask].mean())
        row["gain_soft_vs_dropout"] = row["soft_gate_acc"] - row["dropout_acc"]
        q_rows.append(row)
    quartile_df = pd.DataFrame(q_rows)

    # ---------------------------------------------------------------- outputs
    out = {
        "labels": labels,
        "n_train": int(tr.sum()),
        "n_test": int(te.sum()),
        "feature_names": FEATURE_NAMES,
        "clip_enabled": bool(args.with_clip),
        "pair_labels_supplied": pair_correct_vec is not None,
        "results": results,
        "paired_bootstrap_pvalues_vs_baseline_dropout": pvals,
    }
    with open(out_dir / f"{args.out_tag}_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    pred_df = df.loc[te, ["tree_id", "city", "species_label"]].copy()
    pred_df["true"] = pred_df["species_label"]
    for name in all_correct:
        pred_df[f"correct_{name}"] = all_correct[name]
    for name, g in gated_gates.items():
        pred_df[f"gate_{name}"] = g
    pred_df["heuristic_c"] = c_test
    pred_df.to_csv(out_dir / f"{args.out_tag}_predictions.csv", index=False)

    quartile_df.to_csv(out_dir / f"{args.out_tag}_quartile_table.csv", index=False)

    logger.info("Done. Wrote %s_results.json and companions.", args.out_tag)


if __name__ == "__main__":
    main()
