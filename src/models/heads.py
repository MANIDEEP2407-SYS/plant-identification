"""Classification heads over frozen features.

Three heads:
  * aerial_only  : features from overhead crops
  * street_only  : features from street-level images
  * fusion_concat: concatenated [aerial, street] features

Also:
  * fusion_concat_dropped: trained with per-sample modality dropout, so the
    same classifier can be evaluated with one view missing (zeroed out).

All heads are sklearn LogisticRegression by default. A small PyTorch MLP
head is available for the fusion model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils import get_logger

logger = get_logger(__name__)


@dataclass
class TrainedHead:
    name: str
    model: object
    labels: list[str]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


def _make_logreg(cfg: dict) -> Pipeline:
    c = cfg["classifier"]
    return Pipeline(steps=[
        ("scaler", StandardScaler(with_mean=True)),
        ("lr", LogisticRegression(C=c["C"], max_iter=c["max_iter"])),
    ])


def train_single(name: str, X: np.ndarray, y: np.ndarray, cfg: dict) -> TrainedHead:
    model = _make_logreg(cfg)
    model.fit(X, y)
    labels = list(model.named_steps["lr"].classes_)
    logger.info("Trained %s on X.shape=%s, %d classes", name, X.shape, len(labels))
    return TrainedHead(name=name, model=model, labels=labels)


def train_fusion(
    name: str,
    X_overhead: np.ndarray,
    X_street: np.ndarray,
    y: np.ndarray,
    cfg: dict,
    modality_dropout: float = 0.0,
    seed: int = 1337,
) -> TrainedHead:
    """Concatenate [overhead | street]; optionally zero a modality during fit."""
    rng = np.random.default_rng(seed)
    X = np.concatenate([X_overhead, X_street], axis=1)
    if modality_dropout > 0.0:
        X = X.copy()
        n = X.shape[0]
        d_oh = X_overhead.shape[1]
        drop = rng.random(n) < modality_dropout
        # Half of the dropped drop overhead, half drop street.
        drop_overhead = drop & (rng.random(n) < 0.5)
        drop_street = drop & ~drop_overhead
        X[drop_overhead, :d_oh] = 0.0
        X[drop_street, d_oh:] = 0.0
    model = _make_logreg(cfg)
    model.fit(X, y)
    labels = list(model.named_steps["lr"].classes_)
    logger.info("Trained %s on X.shape=%s (modality_dropout=%.2f)",
                name, X.shape, modality_dropout)
    return TrainedHead(name=name, model=model, labels=labels)


def fuse(X_overhead: np.ndarray, X_street: np.ndarray,
         drop_overhead: bool = False, drop_street: bool = False) -> np.ndarray:
    oh = np.zeros_like(X_overhead) if drop_overhead else X_overhead
    st = np.zeros_like(X_street) if drop_street else X_street
    return np.concatenate([oh, st], axis=1)
