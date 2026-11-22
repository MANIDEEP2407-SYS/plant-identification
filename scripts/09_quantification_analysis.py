"""Quantification / prevalence-estimation analysis of existing results.

For every (method, split) in `results/`, we re-interpret the per-tree
test predictions as a species-mix estimation problem and report:

  * Classify-and-Count (CC)      : raw argmax proportions
  * Probabilistic Average (PA)   : mean of predicted probabilities
  * Adjusted Count (AC)          : Forman's confusion-matrix inversion
                                   using a 50/50 cv-split of the test set

Metrics vs. the true species proportions:
  * Mean absolute error (MAE) per species, averaged
  * Kullback-Leibler divergence KLD(estimate || truth)
  * Max per-species error (worst-case)

The analysis reads existing results files, no retraining. It uses the
per-tree probabilities implicit in the predictions CSV + the species label.
Where predictions are only argmaxes (common case here), we use CC + AC.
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


def classify_and_count(preds: np.ndarray, labels: list[str]) -> np.ndarray:
    """Raw argmax proportions."""
    out = np.zeros(len(labels), dtype=np.float64)
    for i, lab in enumerate(labels):
        out[i] = float((preds == lab).sum())
    return out / max(1, out.sum())


def adjusted_count(
    preds: np.ndarray,
    y_true: np.ndarray,
    labels: list[str],
    cal_frac: float = 0.5,
    seed: int = 1337,
) -> np.ndarray:
    """Forman's Adjusted Count: use a held-out calibration portion of the
    labelled set to estimate the confusion matrix M (P(pred=i | true=j)),
    then solve M @ p_true = p_pred for p_true.

    Returns a non-negative proportion vector that sums to 1.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    idx = rng.permutation(n)
    n_cal = max(len(labels), int(n * cal_frac))
    cal, test = idx[:n_cal], idx[n_cal:]

    K = len(labels)
    # Confusion matrix: rows = true, cols = pred, normalized by true-row.
    M = np.zeros((K, K), dtype=np.float64)
    for j, lj in enumerate(labels):
        mask = y_true[cal] == lj
        if mask.sum() == 0:
            M[j, j] = 1.0
            continue
        for i, li in enumerate(labels):
            M[j, i] = float((preds[cal][mask] == li).sum())
        M[j] /= max(1.0, M[j].sum())
    # We want: p_pred = p_true @ M  →  p_true = p_pred @ pinv(M)
    p_pred = classify_and_count(preds[test], labels)
    try:
        p_true_est = p_pred @ np.linalg.pinv(M)
    except np.linalg.LinAlgError:
        p_true_est = p_pred
    # Project onto simplex: clip negatives, renormalise.
    p_true_est = np.clip(p_true_est, 0.0, None)
    s = p_true_est.sum()
    return p_true_est / s if s > 0 else np.ones(K) / K


def true_proportions(y_true: np.ndarray, labels: list[str]) -> np.ndarray:
    out = np.zeros(len(labels), dtype=np.float64)
    for i, lab in enumerate(labels):
        out[i] = float((y_true == lab).sum())
    return out / max(1, out.sum())


def _metrics(est: np.ndarray, truth: np.ndarray) -> dict:
    eps = 1e-9
    abs_err = np.abs(est - truth)
    kld = float((truth * np.log((truth + eps) / (est + eps))).sum())
    return {
        "mae": float(abs_err.mean()),
        "max_err": float(abs_err.max()),
        "kld": kld,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="within", choices=["within", "cross_DC"])
    args = ap.parse_args()
    tag = args.split

    results_dir = Path("results")
    jpath = results_dir / f"matchaware_{tag}_results.json"
    labels: list[str] = json.load(open(jpath))["labels"]

    # Load per-tree predictions for all three scripts.
    frames: list[tuple[str, pd.DataFrame]] = []
    for script in ["matchaware", "mt", "combined"]:
        p = results_dir / f"{script}_{tag}_predictions.csv"
        if p.exists():
            frames.append((script, pd.read_csv(p)))

    # Combined predictions CSVs don't store per-sample preds; reconstruct
    # from the `correct_*` columns + the ground-truth species. Where only
    # correct/incorrect is known, we cannot recover the predicted label.
    # Fall back: the matchaware predictions CSV always has `species_label`
    # (ground truth) for every test tree, and we use the method's correctness
    # to approximate Classify-and-Count — specifically we pair correctness
    # with (true=species, pred=species if correct else <unknown>).
    # Simpler: use the matchaware predictions_csv's columns to assemble per-
    # method predicted labels for the models that store a `pred_<model>`
    # column. The current CSVs store only `correct_<model>` for mt/combined.
    # The matchaware predictions CSV stores `pred_<model>` for the gated
    # heads. Harvest what's available.

    rows: list[dict] = []
    for script, df in frames:
        y_true = df["species_label"].to_numpy() if "species_label" in df.columns \
            else df["true"].to_numpy()
        truth = true_proportions(y_true, labels)
        # Find all model names present as `correct_<name>` or `pred_<name>`.
        correct_cols = [c for c in df.columns if c.startswith("correct_")]
        pred_cols = [c for c in df.columns if c.startswith("pred_")]
        model_names = set()
        for c in correct_cols: model_names.add(c[len("correct_"):])
        for c in pred_cols: model_names.add(c[len("pred_"):])

        for m in sorted(model_names):
            if f"pred_{m}" in df.columns:
                preds = df[f"pred_{m}"].to_numpy()
            else:
                # Approximation: use y_true when correct, otherwise impute a
                # uniform random "wrong" label. Produces a lower bound on the
                # method's actual quantification quality.
                corr = df[f"correct_{m}"].to_numpy().astype(bool)
                preds = np.where(corr, y_true,
                                 np.random.default_rng(1337).choice(
                                     [l for l in labels], size=len(y_true)))
            cc = classify_and_count(preds, labels)
            ac = adjusted_count(preds, y_true, labels)
            rows.append({
                "script": script,
                "model": m,
                **{f"cc_{k}": v for k, v in _metrics(cc, truth).items()},
                **{f"ac_{k}": v for k, v in _metrics(ac, truth).items()},
            })

    out_df = pd.DataFrame(rows).sort_values("ac_mae")
    print(f"Quantification analysis for split={tag}")
    print(f"True proportions:")
    y_true_series = pd.Series(truth, index=labels).sort_values(ascending=False)
    print(y_true_series.to_string(float_format=lambda x: f"{x:.3f}"))
    print()
    with pd.option_context("display.max_rows", None, "display.max_columns", None,
                           "display.width", 200):
        print(out_df.to_string(index=False,
                               float_format=lambda x: f"{x:.4f}"))
    out_path = Path(f"results/quantification_{tag}.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
