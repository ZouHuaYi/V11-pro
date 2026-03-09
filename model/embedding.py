from __future__ import annotations

import torch
import torch.nn as nn


class ByteEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, context: int) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(context, embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(tokens.size(1), device=tokens.device)
        return self.token_embedding(tokens) + self.position_embedding(positions)
