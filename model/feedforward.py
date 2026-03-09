from __future__ import annotations

import torch.nn as nn


class FeedForward(nn.Module):
    def __init__(self, embed_dim: int, multiplier: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        hidden_dim = embed_dim * multiplier
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)
