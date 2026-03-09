from __future__ import annotations

import torch.optim.lr_scheduler as lr_scheduler


def build_scheduler(optimizer, total_steps: int, min_lr_ratio: float = 0.1):
    return lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(total_steps, 1),
        eta_min=optimizer.param_groups[0]["lr"] * min_lr_ratio,
    )
