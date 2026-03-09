from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def import_required(module_name: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:  # pragma: no cover - exercised via pytest output
        pytest.fail(f"Expected module '{module_name}' to exist: {exc}")


def get_required_attr(module: Any, attr_name: str) -> Any:
    if not hasattr(module, attr_name):
        pytest.fail(f"Expected '{module.__name__}' to define '{attr_name}'")
    return getattr(module, attr_name)


def build_namespace(**values: Any) -> SimpleNamespace:
    aliases = {
        "embed_dim": values.get("embed_dim"),
        "d_model": values.get("embed_dim"),
        "n_embd": values.get("embed_dim"),
        "layers": values.get("layers"),
        "num_layers": values.get("layers"),
        "n_layer": values.get("layers"),
        "heads": values.get("heads"),
        "num_heads": values.get("heads"),
        "n_head": values.get("heads"),
        "context": values.get("context"),
        "context_length": values.get("context"),
        "block_size": values.get("context"),
        "seq_len": values.get("context"),
        "vocab_size": values.get("vocab_size"),
        "dropout": values.get("dropout", 0.0),
        "bias": values.get("bias", False),
        "device": "cpu",
    }
    aliases.update(values)
    return SimpleNamespace(**aliases)


def instantiate_with_common_names(target: Any, **common_values: Any) -> Any:
    signature = inspect.signature(target)
    kwargs: dict[str, Any] = {}
    namespace = build_namespace(**common_values)
    common_aliases = {
        "text": common_values.get("text"),
        "raw_text": common_values.get("text"),
        "data": common_values.get("text"),
        "corpus": common_values.get("text"),
        "content": common_values.get("text"),
        "vocab_size": common_values.get("vocab_size"),
        "num_tokens": common_values.get("vocab_size"),
        "embed_dim": common_values.get("embed_dim"),
        "d_model": common_values.get("embed_dim"),
        "n_embd": common_values.get("embed_dim"),
        "layers": common_values.get("layers"),
        "num_layers": common_values.get("layers"),
        "n_layer": common_values.get("layers"),
        "heads": common_values.get("heads"),
        "num_heads": common_values.get("heads"),
        "n_head": common_values.get("heads"),
        "context": common_values.get("context"),
        "context_length": common_values.get("context"),
        "block_size": common_values.get("context"),
        "seq_len": common_values.get("context"),
        "dropout": common_values.get("dropout", 0.0),
        "config": namespace,
        "cfg": namespace,
        "dna": namespace,
    }
    for name, parameter in signature.parameters.items():
        if name == "self":
            continue
        if name in common_aliases and common_aliases[name] is not None:
            kwargs[name] = common_aliases[name]
        elif parameter.default is inspect._empty:
            pytest.fail(f"Do not know how to satisfy required parameter '{name}' for {target}")
    return target(**kwargs)


@pytest.fixture()
def tiny_text() -> str:
    return "V11-Pro evolves byte-level language models from small seeds."


@pytest.fixture()
def tiny_text_file(tmp_path: Path, tiny_text: str) -> Path:
    file_path = tmp_path / "tiny.txt"
    file_path.write_text(tiny_text, encoding="utf-8")
    return file_path
