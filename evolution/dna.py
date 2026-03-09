from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path


@dataclass
class ModelDNA:
    embed_dim: int = 128
    layers: int = 4
    heads: int = 4
    context: int = 128
    ff_multiplier: int = 4
    dropout: float = 0.1
    mutation_rate: float = 0.15
    vocab_size: int = 256
    min_layers: int = 2
    max_layers: int = 12
    min_embed_dim: int = 64
    max_embed_dim: int = 512
    min_heads: int = 1
    max_heads: int = 8
    expansion_step: int = 32

    def to_dict(self) -> dict:
        return asdict(self)

    def normalized(self) -> "ModelDNA":
        normalized = replace(self)
        normalized.layers = min(max(normalized.layers, normalized.min_layers), normalized.max_layers)
        normalized.embed_dim = min(max(normalized.embed_dim, normalized.min_embed_dim), normalized.max_embed_dim)
        normalized.heads = min(max(normalized.heads, normalized.min_heads), normalized.max_heads)
        normalized.heads = min(normalized.heads, normalized.embed_dim)
        while normalized.heads > 1 and normalized.embed_dim % normalized.heads != 0:
            normalized.heads -= 1
        if normalized.embed_dim % normalized.heads != 0:
            normalized.embed_dim += normalized.heads - (normalized.embed_dim % normalized.heads)
        normalized.embed_dim = min(max(normalized.embed_dim, normalized.min_embed_dim), normalized.max_embed_dim)
        while normalized.heads > 1 and normalized.embed_dim % normalized.heads != 0:
            normalized.heads -= 1
        return normalized

    def with_updates(self, **changes) -> "ModelDNA":
        return replace(self, **changes).normalized()

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.normalized().to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "ModelDNA":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8"))).normalized()


DNA = ModelDNA
