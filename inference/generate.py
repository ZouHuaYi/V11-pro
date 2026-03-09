from __future__ import annotations

import torch

from data.preprocess import bytes_to_text
from inference.sampler import sample_next_token


@torch.no_grad()
def generate_bytes(
    model,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.9,
    top_k: int = 16,
    top_p: float = 0.9,
) -> str:
    device = next(model.parameters()).device
    model.eval()
    token_ids = list(prompt.encode("utf-8"))
    context = model.dna.context
    tokens = torch.tensor([token_ids[-context:]], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        logits = model(tokens[:, -context:])
        next_token = sample_next_token(logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p)
        tokens = torch.cat([tokens, next_token], dim=1)
    return bytes_to_text(tokens[0].tolist())
