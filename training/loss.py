from __future__ import annotations

import torch.nn.functional as F


def language_model_loss(logits, targets):
    vocab_size = logits.size(-1)
    return F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))
