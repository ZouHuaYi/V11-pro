from __future__ import annotations

import torch.optim as optim


def build_optimizer(model, learning_rate: float, weight_decay: float = 0.0):
    return optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
