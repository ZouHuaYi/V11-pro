from __future__ import annotations

import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        context = x.size(1)
        mask = torch.triu(
            torch.ones(context, context, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        attended, _ = self.attention(x, x, x, attn_mask=mask, need_weights=False)
        return self.dropout(attended)
