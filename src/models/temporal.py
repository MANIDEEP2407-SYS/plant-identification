"""Temporal encoders for Track B (multi-temporal multi-view fusion).

All encoders consume a padded per-tree sequence
   feats  : (B, T, D)
   times  : (B, T)    normalised in [-1, 1] (centred on reference date)
   mask   : (B, T)    bool, True where the frame is valid
and return a pooled per-tree vector  (B, D_out).

Encoders:
  * MeanPool      : masked mean over valid frames (D_out = D).
  * MaxPool       : masked max over valid frames  (D_out = D).
  * AttnPool      : single-query attention pool
                    (query is a learned token).
  * TemporalTxf   : 2-layer transformer encoder over
                    (feats + sinusoidal_time_embed), followed by masked
                    mean pool. D_out = D.

A thin wrapper `MultiModalTemporalHead` runs one encoder per modality
and feeds the concatenated pooled vectors into a classifier MLP. It
accepts arbitrary modality names so it generalises to (naip, s2,
street) and to any subset.

Everything here is CPU-friendly and trained from frozen features.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import get_logger

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Time embeddings                                                             #
# --------------------------------------------------------------------------- #

def sinusoidal_time_embed(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard sinusoidal embedding for scalar `t`.

    t: (..., ) float; returns (..., dim).
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(10_000.0)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / max(1, half)
    )
    args = t.unsqueeze(-1) * freqs                      # (..., half)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if emb.shape[-1] < dim:  # odd dim
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    return emb


# --------------------------------------------------------------------------- #
# Encoders                                                                    #
# --------------------------------------------------------------------------- #

def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.float().unsqueeze(-1)
    s = (x * m).sum(dim=1)
    n = m.sum(dim=1).clamp(min=1.0)
    return s / n


def _masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    neg = torch.finfo(x.dtype).min
    x_m = x.masked_fill(~mask.unsqueeze(-1), neg)
    return x_m.max(dim=1).values


class MeanPool(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.out_dim = d

    def forward(self, feats, times, mask):
        return _masked_mean(feats, mask)


class MaxPool(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.out_dim = d

    def forward(self, feats, times, mask):
        return _masked_max(feats, mask)


class AttnPool(nn.Module):
    def __init__(self, d: int, time_dim: int = 32):
        super().__init__()
        self.q = nn.Parameter(torch.randn(d) * 0.02)
        self.proj_t = nn.Linear(time_dim, d)
        self.time_dim = time_dim
        self.out_dim = d

    def forward(self, feats, times, mask):
        t_emb = sinusoidal_time_embed(times, self.time_dim)
        x = feats + self.proj_t(t_emb)
        q = self.q[None, None, :].expand(feats.size(0), 1, -1)   # (B,1,D)
        attn = (q * x).sum(dim=-1) / (feats.size(-1) ** 0.5)      # (B,T)
        attn = attn.masked_fill(~mask, torch.finfo(attn.dtype).min)
        w = attn.softmax(dim=-1)                                   # (B,T)
        return (x * w.unsqueeze(-1)).sum(dim=1)                    # (B,D)


class TemporalTxf(nn.Module):
    def __init__(self, d: int, nlayers: int = 2, nheads: int = 4,
                 time_dim: int = 32, dropout: float = 0.1):
        super().__init__()
        self.proj_t = nn.Linear(time_dim, d)
        self.time_dim = time_dim
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=nheads, dim_feedforward=2 * d,
            dropout=dropout, batch_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.out_dim = d

    def forward(self, feats, times, mask):
        t_emb = sinusoidal_time_embed(times, self.time_dim)
        x = feats + self.proj_t(t_emb)
        # Transformer rejects sequences where every position is masked;
        # force one slot alive and let the outer wrapper zero the result.
        safe_mask = mask.clone()
        all_masked = ~safe_mask.any(dim=1)
        if all_masked.any():
            safe_mask[all_masked, 0] = True
        out = self.enc(x, src_key_padding_mask=~safe_mask)
        return _masked_mean(out, safe_mask)


EncoderName = Literal["mean", "max", "attn", "txf"]


def make_encoder(name: EncoderName, d: int) -> nn.Module:
    if name == "mean":
        return MeanPool(d)
    if name == "max":
        return MaxPool(d)
    if name == "attn":
        return AttnPool(d)
    if name == "txf":
        return TemporalTxf(d)
    raise ValueError(f"Unknown encoder: {name}")


# --------------------------------------------------------------------------- #
# Multi-modality wrapper                                                      #
# --------------------------------------------------------------------------- #

@dataclass
class ModalitySpec:
    name: str
    feat_dim: int


class MultiModalTemporalHead(nn.Module):
    """Pool each modality independently; concat; classify."""

    def __init__(
        self,
        modalities: list[ModalitySpec],
        n_classes: int,
        encoder: EncoderName = "attn",
        hidden: int = 512,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.modalities = modalities
        self.encoders = nn.ModuleDict({
            m.name: make_encoder(encoder, m.feat_dim) for m in modalities
        })
        total = sum(m.feat_dim for m in modalities)
        self.head = nn.Sequential(
            nn.Linear(total, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, batch: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
        """batch[m.name] = (feats, times, mask); any modality may be absent
        for a sample via mask.all(axis=1) == False, which collapses to a
        zero contribution via masked_mean on an all-false mask (clamped)."""
        pooled: list[torch.Tensor] = []
        for m in self.modalities:
            if m.name not in batch:
                raise KeyError(f"Missing modality '{m.name}' in batch")
            feats, times, mask = batch[m.name]
            z = self.encoders[m.name](feats, times, mask)
            # Zero out trees with no valid frame for this modality.
            any_valid = mask.any(dim=1).float().unsqueeze(-1)
            z = z * any_valid
            pooled.append(z)
        return self.head(torch.cat(pooled, dim=-1))


# --------------------------------------------------------------------------- #
# Batching utility                                                            #
# --------------------------------------------------------------------------- #

def pack_sequences(
    feature_lists: list[np.ndarray | None],
    time_lists: list[np.ndarray | None],
    feat_dim: int,
    max_T: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right-pad per-tree sequences into (N, T, D), (N, T), (N, T) tensors.

    feature_lists[i] : (T_i, D)  or None
    time_lists[i]    : (T_i,)    or None (floats, pre-normalised)
    """
    n = len(feature_lists)
    feats = np.zeros((n, max_T, feat_dim), dtype=np.float32)
    times = np.zeros((n, max_T), dtype=np.float32)
    mask = np.zeros((n, max_T), dtype=bool)
    for i, (f, t) in enumerate(zip(feature_lists, time_lists)):
        if f is None or len(f) == 0:
            continue
        T = min(len(f), max_T)
        feats[i, :T] = f[:T]
        if t is not None:
            times[i, :T] = t[:T]
        mask[i, :T] = True
    return feats, times, mask
