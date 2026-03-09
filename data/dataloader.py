from __future__ import annotations

from torch.utils.data import DataLoader

from data.byte_dataset import ByteDataset


def build_dataloader(
    text: str,
    context: int,
    batch_size: int,
    stride: int | None = None,
    shuffle: bool = True,
) -> DataLoader:
    dataset = ByteDataset(text=text, context=context, stride=stride)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)
