"""Quantification / prevalence-estimation analysis of existing results.

For every (method, split) in `results/`, we re-interpret the per-tree
test predictions as a species-mix estimation problem and report:

  * Classify-and-Count (CC)      : raw argmax proportions
  * Adjusted Count (AC)          : Forman's confusion-matrix inversion
                                   averaged over 200 random 50/50
                                   splits of the test set

Metrics vs. the true species proportions:
  * Mean absolute error (MAE) per species, averaged
  * Kullback-Leibler divergence KLD(estimate || truth)
  * Max per-species error (worst-case)

The analysis reads existing results files, no retraining. Predicted
labels come from the confusion matrices saved in the results JSON.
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


def adjusted_count_metrics(
    preds: np.ndarray,
    y_true: np.ndarray,
    labels: list[str],
    n_splits: int = 200,
    seed: int = 1337,
) -> dict:
    """Forman's Adjusted Count, averaged over random half/half splits.

    One half of the labelled test set estimates M = P(pred=i | true=j); the
    other half is corrected with pinv(M), clipped to non-negative,
    renormalised, and scored against its own true proportions. A single split
    is very noisy for near-chance classifiers, hence the averaging.
    """
    rng = np.random.default_rng(seed)
    K = len(labels)
    code = {lab: i for i, lab in enumerate(labels)}
    t = np.array([code[v] for v in y_true])
    p = np.array([code[v] for v in preds])
    runs: list[dict] = []
    for _ in range(n_splits):
        idx = rng.permutation(len(t))
        cal, test = idx[: len(t) // 2], idx[len(t) // 2:]
        M = np.zeros((K, K))
        np.add.at(M, (t[cal], p[cal]), 1.0)
        M /= np.maximum(1.0, M.sum(axis=1, keepdims=True))
        # p_pred = p_true @ M  ->  p_true = p_pred @ pinv(M)
        est = np.bincount(p[test], minlength=K) / len(test) @ np.linalg.pinv(M)
        est = np.clip(est, 0.0, None)
        est = est / est.sum() if est.sum() > 0 else np.ones(K) / K
        runs.append(_metrics(est, np.bincount(t[test], minlength=K) / len(test)))
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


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

    # The predictions CSVs store only correct/incorrect, not the predicted
    # label. The saved confusion matrices (rows = true, cols = predicted) hold
    # the exact counts, so expand them back into (true, predicted) pairs.
    names = np.array(labels)
    rows: list[dict] = []
    for script in ["matchaware", "mt", "combined"]:
        p = results_dir / f"{script}_{tag}_results.json"
        if not p.exists():
            continue
        d = json.load(open(p))
        if d["labels"] != labels:
            raise ValueError(f"{p}: label order differs from {jpath}")
        for r in d["results"]:
            C = np.asarray(r["confusion"], dtype=int)
            ti, pi = np.nonzero(C)
            y_true = names[np.repeat(ti, C[ti, pi])]
            preds = names[np.repeat(pi, C[ti, pi])]
            truth = true_proportions(y_true, labels)
            cc = _metrics(classify_and_count(preds, labels), truth)
            ac = adjusted_count_metrics(preds, y_true, labels)
            rows.append({
                "script": script,
                "model": r["model"],
                **{f"cc_{k}": v for k, v in cc.items()},
                **{f"ac_{k}": v for k, v in ac.items()},
            })
    uniform = _metrics(np.ones(len(labels)) / len(labels), truth)
    print(f"Equal-shares guess (no imagery): MAE={uniform['mae']:.4f}")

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
