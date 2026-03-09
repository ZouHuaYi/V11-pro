from __future__ import annotations

from dataclasses import asdict

from core.device import resolve_device
from training.optimizer import build_optimizer
from training.scheduler import build_scheduler
from training.trainer import Trainer


def run_training(model, train_loader, eval_loader, learning_rate: float, weight_decay: float, max_steps: int):
    device = resolve_device()
    optimizer = build_optimizer(model, learning_rate=learning_rate, weight_decay=weight_decay)
    scheduler = build_scheduler(optimizer, total_steps=max_steps)
    trainer = Trainer(model=model, optimizer=optimizer, scheduler=scheduler, device=device)
    train_metrics = trainer.train_epoch(train_loader, max_steps=max_steps)
    eval_metrics = trainer.evaluate(eval_loader, max_steps=max(1, max_steps // 4))
    return {
        "train": asdict(train_metrics),
        "eval": asdict(eval_metrics),
        "model": trainer.model,
        "optimizer": optimizer,
    }
