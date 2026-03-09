from __future__ import annotations

import inspect
from collections.abc import Sequence
from pathlib import Path

import pytest

from tests.conftest import get_required_attr, import_required, instantiate_with_common_names


def _assert_sequence_like(value, expected_length: int) -> None:
    if hasattr(value, "shape"):
        assert value.shape[-1] == expected_length
        return
    if isinstance(value, Sequence):
        assert len(value) == expected_length
        return
    pytest.fail(f"Expected tensor or sequence-like item, got {type(value)!r}")


def test_byte_dataset_yields_aligned_input_target_pairs(tiny_text: str) -> None:
    module = import_required("data.byte_dataset")
    dataset_cls = get_required_attr(module, "ByteDataset")

    dataset = instantiate_with_common_names(
        dataset_cls,
        text=tiny_text,
        context=12,
    )

    assert len(dataset) > 0
    sample = dataset[0]
    assert isinstance(sample, tuple)
    assert len(sample) >= 2

    inputs, targets = sample[:2]
    _assert_sequence_like(inputs, expected_length=12)
    _assert_sequence_like(targets, expected_length=12)


def test_preprocess_module_exposes_byte_encoding_contract(tiny_text: str) -> None:
    module = import_required("data.preprocess")

    encode = None
    for candidate in ("text_to_bytes", "encode_text", "encode_bytes"):
        if hasattr(module, candidate):
            encode = getattr(module, candidate)
            break

    if encode is None:
        pytest.fail("Expected data.preprocess to expose a text-to-byte encoding function")

    values = encode(tiny_text)
    assert len(values) == len(tiny_text.encode("utf-8"))
    assert all(isinstance(v, int) for v in values)
    assert all(0 <= v <= 255 for v in values)


def _import_dataset_catalog_module():
    for module_name in ("data.catalog", "data.sources", "data.registry"):
        try:
            return import_required(module_name)
        except BaseException:
            continue
    pytest.fail(
        "Expected a dataset metadata module such as 'data.catalog', "
        "'data.sources', or 'data.registry' for real corpus handling"
    )


def _to_mapping(candidate):
    if isinstance(candidate, dict):
        return candidate
    if hasattr(candidate, "__dict__"):
        return dict(candidate.__dict__)
    pytest.fail(f"Expected a mapping-like metadata object, got {type(candidate)!r}")


def _call_with_common_dataset_kwargs(func, dataset_name: str):
    signature = inspect.signature(func)
    kwargs = {}
    for name, parameter in signature.parameters.items():
        if name in {"name", "dataset", "dataset_name", "corpus"}:
            kwargs[name] = dataset_name
        elif name in {"output_dir", "root_dir", "target_dir", "download_dir"}:
            kwargs[name] = Path("data") / "raw"
        elif parameter.default is inspect._empty:
            pytest.fail(f"Do not know how to satisfy required dataset parameter '{name}'")
    return func(**kwargs)


def test_real_corpus_metadata_and_download_plan_contract_exists() -> None:
    module = _import_dataset_catalog_module()

    metadata_fn = None
    for candidate in ("get_dataset_metadata", "get_corpus_metadata", "get_dataset_info", "get_corpus_info"):
        if hasattr(module, candidate):
            metadata_fn = getattr(module, candidate)
            break
    if metadata_fn is None:
        pytest.fail("Expected dataset metadata function in the real corpus module")

    dataset_name = "tiny_shakespeare"
    metadata = _to_mapping(_call_with_common_dataset_kwargs(metadata_fn, dataset_name))
    assert metadata.get("name")
    assert metadata.get("url") or metadata.get("download_url")
    assert metadata.get("filename") or metadata.get("target_path") or metadata.get("path")

    planner_fn = None
    for candidate in ("plan_dataset_download", "build_download_plan", "get_download_plan"):
        if hasattr(module, candidate):
            planner_fn = getattr(module, candidate)
            break
    if planner_fn is None:
        pytest.fail("Expected a download planning function for real corpus retrieval")

    plan = _to_mapping(_call_with_common_dataset_kwargs(planner_fn, dataset_name))
    assert plan.get("url") or plan.get("download_url")
    assert plan.get("output_path") or plan.get("target_path") or plan.get("path")
