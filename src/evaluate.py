"""Metrics and bootstrap confidence intervals.

For every (model, condition) tuple we report:
  - top-1 accuracy
  - macro F1
  - per-class precision, recall, F1
  - confusion matrix
  - 95% bootstrap CI on top-1 and macro F1 (1000 resamples)

Conditions include:
  - full       : both views present
  - no_overhead: overhead features zeroed at test time
  - no_street  : street features zeroed at test time

We also compute "selective" top-1 accuracy at a few coverage levels using
max-softmax as the confidence score, so the abstract has a selective
prediction number to report.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.utils import get_logger

logger = get_logger(__name__)


@dataclass
class EvalResult:
    model: str
    condition: str
    n: int
    top1: float
    top1_ci: tuple[float, float]
    macro_f1: float
    macro_f1_ci: tuple[float, float]
    per_class: dict[str, dict[str, float]] = field(default_factory=dict)
    confusion: list[list[int]] = field(default_factory=list)
    selective: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "condition": self.condition,
            "n": self.n,
            "top1": self.top1,
            "top1_ci": list(self.top1_ci),
            "macro_f1": self.macro_f1,
            "macro_f1_ci": list(self.macro_f1_ci),
            "per_class": self.per_class,
            "confusion": self.confusion,
            "selective": self.selective,
        }


def _bootstrap_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_resamples: int,
    confidence: float,
    seed: int = 1337,
) -> tuple[float, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = np.empty(n_resamples, dtype=np.float32)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        values[i] = metric_fn(y_true[idx], y_pred[idx])
    lo = float(np.quantile(values, (1 - confidence) / 2))
    hi = float(np.quantile(values, 1 - (1 - confidence) / 2))
    point = float(metric_fn(y_true, y_pred))
    return point, (lo, hi)


def _selective_accuracy(
    probs: np.ndarray, y_true: np.ndarray, labels: list[str],
    coverages: list[float],
) -> dict[str, float]:
    conf = probs.max(axis=1)
    preds = np.array(labels)[probs.argmax(axis=1)]
    correct = (preds == y_true)
    order = np.argsort(-conf)
    out: dict[str, float] = {}
    n = len(y_true)
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        acc = correct[order[:k]].mean() if k > 0 else 0.0
        out[f"cov_{cov:.2f}"] = float(acc)
    return out


def evaluate(
    model_name: str,
    condition: str,
    probs: np.ndarray,
    y_true: np.ndarray,
    labels: list[str],
    cfg: dict,
) -> EvalResult:
    preds = np.array(labels)[probs.argmax(axis=1)]
    acc_pt, acc_ci = _bootstrap_metric(
        y_true, preds, accuracy_score,
        cfg["evaluation"]["bootstrap_resamples"],
        cfg["evaluation"]["confidence"],
    )
    f1_pt, f1_ci = _bootstrap_metric(
        y_true, preds,
        lambda a, b: f1_score(a, b, average="macro", labels=labels, zero_division=0),
        cfg["evaluation"]["bootstrap_resamples"],
        cfg["evaluation"]["confidence"],
    )
    p, r, f, support = precision_recall_fscore_support(
        y_true, preds, labels=labels, zero_division=0
    )
    per_class = {
        labels[i]: {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(support[i]),
        }
        for i in range(len(labels))
    }
    cm = confusion_matrix(y_true, preds, labels=labels).tolist()
    sel = _selective_accuracy(probs, y_true, labels,
                              coverages=[1.00, 0.80, 0.60, 0.40])
    return EvalResult(
        model=model_name, condition=condition, n=len(y_true),
        top1=acc_pt, top1_ci=acc_ci,
        macro_f1=f1_pt, macro_f1_ci=f1_ci,
        per_class=per_class, confusion=cm, selective=sel,
    )
