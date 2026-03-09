from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from tests.conftest import get_required_attr, import_required, instantiate_with_common_names


def _extract_logits(output):
    if isinstance(output, tuple):
        return output[0]
    if isinstance(output, dict):
        return output.get("logits")
    return output


def _extract_loss(output):
    if isinstance(output, tuple) and len(output) > 1:
        return output[1]
    if isinstance(output, dict):
        return output.get("loss")
    return None


def test_bytellm_forward_returns_vocab_sized_logits() -> None:
    module = import_required("model.bytellm")
    model_cls = get_required_attr(module, "ByteLLM")

    model = instantiate_with_common_names(
        model_cls,
        vocab_size=256,
        embed_dim=32,
        layers=2,
        heads=4,
        context=16,
        dropout=0.0,
    )
    model.eval()

    tokens = torch.randint(0, 256, (2, 16), dtype=torch.long)
    output = model(tokens)
    logits = _extract_logits(output)

    assert logits is not None
    assert tuple(logits.shape) == (2, 16, 256)


def test_bytellm_can_compute_training_loss_and_backpropagate() -> None:
    module = import_required("model.bytellm")
    model_cls = get_required_attr(module, "ByteLLM")

    model = instantiate_with_common_names(
        model_cls,
        vocab_size=256,
        embed_dim=32,
        layers=2,
        heads=4,
        context=12,
        dropout=0.0,
    )
    model.train()

    inputs = torch.randint(0, 256, (2, 12), dtype=torch.long)
    targets = torch.randint(0, 256, (2, 12), dtype=torch.long)
    output = model(inputs, targets=targets)
    loss = _extract_loss(output)

    if loss is None:
        logits = _extract_logits(output)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

    loss.backward()

    grads = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    assert any(grad is not None for grad in grads)
