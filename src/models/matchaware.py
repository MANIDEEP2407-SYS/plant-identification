"""Match-aware (gated) fusion heads for Track A.

Three fusion heads over frozen DINOv2 features:

  * HardGateHead   : if c > tau use concat fusion, else aerial-only. One of
                     two internal classifiers is chosen per sample at
                     inference. Trained end-to-end with the same gate.
  * SoftGateHead   : g = sigmoid(h(c));  logits = g * f_full([a; s])
                                             + (1 - g) * f_aerial([a; 0])
                     h(c) is a small MLP over the match-confidence vector.
                     Trained jointly with the two classifiers.
  * CrossAttnHead  : aerial token queries over {street_token, zero_token}
                     with attention logits biased by c. Modest size.

All three operate on *pre-extracted* features (same contract as
src/models/heads.py) so they drop into the existing cache-based pipeline
and run on CPU.

Oracle-gate evaluation is a convenience method on SoftGateHead that lets
the caller substitute a known-good or known-bad `c` to get the upper
bound reported in the paper.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import get_logger

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Modules                                                                     #
# --------------------------------------------------------------------------- #

def _mlp(in_dim: int, hidden: int, out_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(hidden, out_dim),
    )


class GateMLP(nn.Module):
    """Scalar gate g in (0, 1) from the match-confidence feature vector."""

    def __init__(self, c_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(c_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(c)).squeeze(-1)


class SoftGateHead(nn.Module):
    """fused_logits = g * full([a;s]) + (1 - g) * aerial_only([a;0])."""

    def __init__(
        self,
        aerial_dim: int,
        street_dim: int,
        c_dim: int,
        n_classes: int,
        hidden: int = 512,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.aerial_dim = aerial_dim
        self.street_dim = street_dim
        self.gate = GateMLP(c_dim)
        self.full = _mlp(aerial_dim + street_dim, hidden, n_classes, dropout)
        self.aerial_only = _mlp(aerial_dim + street_dim, hidden, n_classes, dropout)

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        c: torch.Tensor,
        street_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_zero = torch.zeros_like(s)
        g = self.gate(c)
        if street_mask is not None:
            # If street is missing, force g = 0 so only the aerial branch
            # contributes (avoids leaking a zero vector through `full`).
            g = g * street_mask.float()
        x_full = torch.cat([a, s], dim=-1)
        x_aerial = torch.cat([a, s_zero], dim=-1)
        logits = g.unsqueeze(-1) * self.full(x_full) + (1.0 - g).unsqueeze(-1) * self.aerial_only(x_aerial)
        return logits, g


class HardGateHead(nn.Module):
    """Hard threshold on confidence; evaluated at a fixed tau at inference."""

    def __init__(
        self,
        aerial_dim: int,
        street_dim: int,
        c_dim: int,
        n_classes: int,
        hidden: int = 512,
        dropout: float = 0.3,
        tau: float = 0.5,
        c_index: int | None = None,
    ):
        super().__init__()
        self.tau = tau
        self.c_index = c_index  # if set, threshold on this component of c; else gate_mlp
        self.gate = GateMLP(c_dim) if c_index is None else None
        self.full = _mlp(aerial_dim + street_dim, hidden, n_classes, dropout)
        self.aerial_only = _mlp(aerial_dim + street_dim, hidden, n_classes, dropout)

    def _hard_gate(self, c: torch.Tensor) -> torch.Tensor:
        if self.c_index is not None:
            g_cont = c[:, self.c_index]
        else:
            g_cont = self.gate(c)
        return (g_cont > self.tau).float()

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        c: torch.Tensor,
        street_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_zero = torch.zeros_like(s)
        g = self._hard_gate(c)
        if street_mask is not None:
            g = g * street_mask.float()
        x_full = torch.cat([a, s], dim=-1)
        x_aerial = torch.cat([a, s_zero], dim=-1)
        logits = g.unsqueeze(-1) * self.full(x_full) + (1.0 - g).unsqueeze(-1) * self.aerial_only(x_aerial)
        return logits, g


class CrossAttnHead(nn.Module):
    """Aerial token attends over {street, zero}; attention biased by c.

    Kept intentionally small (one head, no layernorm bells) to behave on
    ~5k training samples with a frozen backbone.
    """

    def __init__(
        self,
        aerial_dim: int,
        street_dim: int,
        c_dim: int,
        n_classes: int,
        d: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.proj_a = nn.Linear(aerial_dim, d)
        self.proj_s = nn.Linear(street_dim, d)
        self.proj_z = nn.Parameter(torch.zeros(d))
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.c_bias = nn.Linear(c_dim, 1)
        self.head = _mlp(d, d, n_classes, dropout)
        self.d = d

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        c: torch.Tensor,
        street_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bs = a.size(0)
        a_tok = self.proj_a(a)                                    # (B, d)
        s_tok = self.proj_s(s)                                    # (B, d)
        z_tok = self.proj_z.unsqueeze(0).expand(bs, -1)          # (B, d)
        q = self.q(a_tok).unsqueeze(1)                           # (B, 1, d)
        kv = torch.stack([s_tok, z_tok], dim=1)                   # (B, 2, d)
        k = self.k(kv)
        v = self.v(kv)
        attn = (q @ k.transpose(-2, -1)) / (self.d ** 0.5)       # (B, 1, 2)
        bias = self.c_bias(c).unsqueeze(1)                        # (B, 1, 1)
        # Push attention on the street slot up when confidence is high.
        attn[..., 0:1] = attn[..., 0:1] + bias
        if street_mask is not None:
            mask = street_mask.float().unsqueeze(1).unsqueeze(2)  # (B, 1, 1)
            attn[..., 0:1] = attn[..., 0:1] + (mask - 1.0) * 1e4
        w = attn.softmax(dim=-1)
        out = (w @ v).squeeze(1)                                  # (B, d)
        logits = self.head(out)
        return logits, w[..., 0].squeeze(-1)                      # expose street-weight as "gate"


# --------------------------------------------------------------------------- #
# Training loop (small, CPU-friendly)                                         #
# --------------------------------------------------------------------------- #

@dataclass
class TrainCfg:
    epochs: int = 60
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "cpu"
    aux_match_loss_weight: float = 0.0   # supervise gate with pair-correctness labels
    seed: int = 1337


def _as_tensor(x: np.ndarray, device: str, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(x, dtype=dtype, device=device)


def train_gated(
    model: nn.Module,
    X_a: np.ndarray,
    X_s: np.ndarray,
    X_c: np.ndarray,
    y: np.ndarray,
    street_mask: np.ndarray,
    cfg: TrainCfg,
    pair_correct: np.ndarray | None = None,
    val_split: float = 0.1,
) -> dict:
    """Train a gated-fusion module. Returns a small history dict."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    n = X_a.shape[0]
    idx = rng.permutation(n)
    n_val = max(1, int(n * val_split))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    model = model.to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ce = nn.CrossEntropyLoss()
    bce = nn.BCELoss()

    best_val = -1.0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    history: list[dict] = []

    for ep in range(cfg.epochs):
        model.train()
        perm = rng.permutation(len(tr_idx))
        batches = [tr_idx[perm[i:i + cfg.batch_size]] for i in range(0, len(tr_idx), cfg.batch_size)]
        total = 0.0
        for b in batches:
            a = _as_tensor(X_a[b], cfg.device)
            s = _as_tensor(X_s[b], cfg.device)
            c = _as_tensor(X_c[b], cfg.device)
            m = _as_tensor(street_mask[b], cfg.device)
            tgt = _as_tensor(y[b], cfg.device, dtype=torch.long)
            logits, g = model(a, s, c, street_mask=m)
            loss = ce(logits, tgt)
            if cfg.aux_match_loss_weight > 0.0 and pair_correct is not None:
                g_clamped = g.clamp(1e-6, 1 - 1e-6)
                tgt_g = _as_tensor(pair_correct[b], cfg.device)
                valid = m.bool()
                if valid.any():
                    loss = loss + cfg.aux_match_loss_weight * bce(g_clamped[valid], tgt_g[valid])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(b)
        train_loss = total / max(1, len(tr_idx))

        # Validation.
        model.eval()
        with torch.no_grad():
            a = _as_tensor(X_a[val_idx], cfg.device)
            s = _as_tensor(X_s[val_idx], cfg.device)
            c = _as_tensor(X_c[val_idx], cfg.device)
            m = _as_tensor(street_mask[val_idx], cfg.device)
            tgt = _as_tensor(y[val_idx], cfg.device, dtype=torch.long)
            logits, _ = model(a, s, c, street_mask=m)
            pred = logits.argmax(-1)
            val_acc = float((pred == tgt).float().mean().item())
        history.append({"epoch": ep, "train_loss": train_loss, "val_acc": val_acc})
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    logger.info("train_gated: best_val_acc=%.4f over %d epochs", best_val, cfg.epochs)
    return {"best_val_acc": best_val, "history": history}


@torch.no_grad()
def predict_proba(
    model: nn.Module,
    X_a: np.ndarray,
    X_s: np.ndarray,
    X_c: np.ndarray,
    street_mask: np.ndarray,
    device: str = "cpu",
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (proba, gate) with proba shape (N, K)."""
    model.eval().to(device)
    probs: list[np.ndarray] = []
    gates: list[np.ndarray] = []
    for i in range(0, X_a.shape[0], batch_size):
        sl = slice(i, i + batch_size)
        a = _as_tensor(X_a[sl], device)
        s = _as_tensor(X_s[sl], device)
        c = _as_tensor(X_c[sl], device)
        m = _as_tensor(street_mask[sl], device)
        logits, g = model(a, s, c, street_mask=m)
        probs.append(F.softmax(logits, dim=-1).cpu().numpy())
        gates.append(g.cpu().numpy())
    return np.concatenate(probs, axis=0), np.concatenate(gates, axis=0)
