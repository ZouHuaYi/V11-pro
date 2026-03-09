from __future__ import annotations

import torch

from model.bytellm import ByteLLM


def _copy_overlap(target: torch.Tensor, source: torch.Tensor) -> None:
    slices = tuple(slice(0, min(a, b)) for a, b in zip(target.shape, source.shape))
    target[slices] = source[slices]


@torch.no_grad()
def expand_model(old_model: ByteLLM, new_dna) -> ByteLLM:
    new_model = ByteLLM(new_dna)
    old_state = old_model.state_dict()
    new_state = new_model.state_dict()

    for key, new_tensor in new_state.items():
        old_tensor = old_state.get(key)
        if old_tensor is None:
            continue
        if old_tensor.shape == new_tensor.shape:
            new_tensor.copy_(old_tensor)
        else:
            _copy_overlap(new_tensor, old_tensor)

    new_model.load_state_dict(new_state)
    return new_model
