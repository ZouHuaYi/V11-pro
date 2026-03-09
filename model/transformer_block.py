from __future__ import annotations

from torch import nn

from model.attention import CausalSelfAttention
from model.feedforward import FeedForward
from model.layernorm import LayerNorm


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, heads: int, ff_multiplier: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = LayerNorm(embed_dim)
        self.attention = CausalSelfAttention(embed_dim, heads, dropout)
        self.norm2 = LayerNorm(embed_dim)
        self.feedforward = FeedForward(embed_dim, ff_multiplier, dropout)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feedforward(self.norm2(x))
        return x
