from __future__ import annotations

from dataclasses import dataclass

import torch
from tqdm import tqdm

from training.loss import language_model_loss


@dataclass
class EpochMetrics:
    loss: float
    steps: int


class Trainer:
    def __init__(self, model, optimizer, device: torch.device, scheduler=None) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device

    def train_epoch(self, dataloader, max_steps: int | None = None) -> EpochMetrics:
        self.model.train()
        total_loss = 0.0
        steps = 0
        iterator = tqdm(dataloader, total=max_steps, leave=False, desc="train")
        for inputs, targets in iterator:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            output = self.model(inputs, targets=targets)
            loss = output["loss"] if isinstance(output, dict) else language_model_loss(output, targets)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()

            steps += 1
            total_loss += loss.item()
            iterator.set_postfix(loss=f"{total_loss / steps:.4f}")
            if max_steps is not None and steps >= max_steps:
                break
        return EpochMetrics(loss=total_loss / max(steps, 1), steps=steps)

    @torch.no_grad()
    def evaluate(self, dataloader, max_steps: int | None = None) -> EpochMetrics:
        self.model.eval()
        total_loss = 0.0
        steps = 0
        for inputs, targets in dataloader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            output = self.model(inputs, targets=targets)
            loss = output["loss"] if isinstance(output, dict) else language_model_loss(output, targets)
            total_loss += loss.item()
            steps += 1
            if max_steps is not None and steps >= max_steps:
                break
        return EpochMetrics(loss=total_loss / max(steps, 1), steps=steps)
