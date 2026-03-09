from __future__ import annotations

import torch
from torch.utils.data import Dataset

from data.preprocess import text_to_bytes


class ByteDataset(Dataset):
    def __init__(self, text: str, context: int, stride: int | None = None) -> None:
        self.context = context
        self.stride = stride or max(1, context // 2)
        self.tokens = text_to_bytes(text)
        if len(self.tokens) <= context:
            raise ValueError("Corpus must contain more tokens than the context window.")
        self.start_positions = list(range(0, len(self.tokens) - context, self.stride))

    def __len__(self) -> int:
        return len(self.start_positions)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.start_positions[index]
        chunk = self.tokens[start : start + self.context + 1]
        inputs = torch.tensor(chunk[:-1], dtype=torch.long)
        targets = torch.tensor(chunk[1:], dtype=torch.long)
        return inputs, targets


ByteSequenceDataset = ByteDataset
