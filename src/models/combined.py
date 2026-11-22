"""Combined A+B head: match-aware soft gate over temporally-pooled features.

Takes per-tree multi-frame sequences for an "aerial" bundle (which can be
NAIP series + S2 monthly) and a "street" bundle, pools each with a chosen
temporal encoder, then applies the SoftGateHead-style soft gate over the
match-confidence feature vector. The headline paper number.

The pooled vector per modality is of dim == feat_dim (same as a single
image), so the downstream SoftGate reuses the same shape as Track A.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.matchaware import GateMLP, _mlp
from src.models.temporal import ModalitySpec, make_encoder


class CombinedHead(nn.Module):
    def __init__(
        self,
        aerial_mods: list[ModalitySpec],
        street_mods: list[ModalitySpec],
        c_dim: int,
        n_classes: int,
        encoder: str = "attn",
        hidden: int = 512,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.aerial_mods = aerial_mods
        self.street_mods = street_mods
        self.aerial_enc = nn.ModuleDict({
            m.name: make_encoder(encoder, m.feat_dim) for m in aerial_mods
        })
        self.street_enc = nn.ModuleDict({
            m.name: make_encoder(encoder, m.feat_dim) for m in street_mods
        })
        a_total = sum(m.feat_dim for m in aerial_mods)
        s_total = sum(m.feat_dim for m in street_mods)
        self.gate = GateMLP(c_dim)
        self.full = _mlp(a_total + s_total, hidden, n_classes, dropout)
        self.aerial_only = _mlp(a_total + s_total, hidden, n_classes, dropout)
        self.a_total = a_total
        self.s_total = s_total

    def _pool(
        self,
        enc_dict: nn.ModuleDict,
        packs: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        mods: list[ModalitySpec],
    ) -> torch.Tensor:
        pooled = []
        for m in mods:
            feats, times, mask = packs[m.name]
            z = enc_dict[m.name](feats, times, mask)
            any_valid = mask.any(dim=1).float().unsqueeze(-1)
            pooled.append(z * any_valid)
        return torch.cat(pooled, dim=-1)

    def forward(
        self,
        aerial_packs: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        street_packs: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        c: torch.Tensor,
        street_present: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a_vec = self._pool(self.aerial_enc, aerial_packs, self.aerial_mods)
        s_vec = self._pool(self.street_enc, street_packs, self.street_mods)
        s_zero = torch.zeros_like(s_vec)
        g = self.gate(c) * street_present.float()
        x_full = torch.cat([a_vec, s_vec], dim=-1)
        x_aerial = torch.cat([a_vec, s_zero], dim=-1)
        logits = g.unsqueeze(-1) * self.full(x_full) + (1.0 - g).unsqueeze(-1) * self.aerial_only(x_aerial)
        return logits, g
