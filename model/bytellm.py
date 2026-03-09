from __future__ import annotations

from dataclasses import asdict, fields
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn

from evolution.dna import ModelDNA
from model.embedding import ByteEmbedding
from model.layernorm import LayerNorm
from model.transformer_block import TransformerBlock
from training.loss import language_model_loss


def _to_dna(candidate: ModelDNA | SimpleNamespace | dict[str, Any] | None, **overrides: Any) -> ModelDNA:
    if isinstance(candidate, ModelDNA):
        payload = candidate.to_dict()
    elif isinstance(candidate, dict):
        payload = dict(candidate)
    elif candidate is not None:
        payload = vars(candidate)
    else:
        payload = {}
    payload.update({key: value for key, value in overrides.items() if value is not None})

    alias_map = {
        "d_model": "embed_dim",
        "n_embd": "embed_dim",
        "num_layers": "layers",
        "n_layer": "layers",
        "num_heads": "heads",
        "n_head": "heads",
        "context_length": "context",
        "block_size": "context",
        "seq_len": "context",
        "ffn_multiplier": "ff_multiplier",
    }
    normalized: dict[str, Any] = {}
    for key, value in payload.items():
        normalized[alias_map.get(key, key)] = value

    allowed_keys = {field.name for field in fields(ModelDNA)}
    return ModelDNA(**{key: value for key, value in normalized.items() if key in allowed_keys})


class ByteLLM(nn.Module):
    def __init__(
        self,
        dna: ModelDNA | SimpleNamespace | dict[str, Any] | None = None,
        vocab_size: int | None = None,
        embed_dim: int | None = None,
        layers: int | None = None,
        heads: int | None = None,
        context: int | None = None,
        dropout: float | None = None,
        ff_multiplier: int | None = None,
    ) -> None:
        super().__init__()
        self.dna = _to_dna(
            dna,
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            layers=layers,
            heads=heads,
            context=context,
            dropout=dropout,
            ff_multiplier=ff_multiplier,
        )
        self.embedding = ByteEmbedding(self.dna.vocab_size, self.dna.embed_dim, self.dna.context)
        self.dropout = nn.Dropout(self.dna.dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=self.dna.embed_dim,
                    heads=self.dna.heads,
                    ff_multiplier=self.dna.ff_multiplier,
                    dropout=self.dna.dropout,
                )
                for _ in range(self.dna.layers)
            ]
        )
        self.norm = LayerNorm(self.dna.embed_dim)
        self.head = nn.Linear(self.dna.embed_dim, self.dna.vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.dropout(self.embedding(tokens))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.norm(x))
        if targets is None:
            return logits
        loss = language_model_loss(logits, targets)
        return {"logits": logits, "loss": loss}

    @classmethod
    def from_dict(cls, dna_dict: dict[str, Any]) -> "ByteLLM":
        return cls(ModelDNA(**dna_dict))

    @classmethod
    def from_dna(cls, dna: ModelDNA | SimpleNamespace | dict[str, Any]) -> "ByteLLM":
        return cls(dna=dna)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.dna)

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


ByteLanguageModel = ByteLLM
