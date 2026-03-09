from __future__ import annotations

import inspect

import pytest

from tests.conftest import import_required


def _to_mapping(candidate):
    if isinstance(candidate, dict):
        return candidate
    if hasattr(candidate, "__dict__"):
        return dict(candidate.__dict__)
    pytest.fail(f"Expected a mapping-like benchmark result, got {type(candidate)!r}")


def _call_summary(summary_fn):
    signature = inspect.signature(summary_fn)
    kwargs = {}
    for name, parameter in signature.parameters.items():
        if name == "eval_loss":
            kwargs[name] = 2.0
        elif name == "train_loss":
            kwargs[name] = 1.5
        elif name in {"metrics", "result", "values"}:
            kwargs[name] = {"eval_loss": 2.0, "train_loss": 1.5}
        elif parameter.default is inspect._empty:
            pytest.fail(f"Do not know how to satisfy benchmark summary parameter '{name}'")
    return summary_fn(**kwargs)


def test_benchmark_summary_reports_loss_and_perplexity() -> None:
    module = import_required("evaluation.benchmark")

    summary_fn = None
    for candidate in ("summarize_benchmark", "benchmark_summary", "summarize_metrics"):
        if hasattr(module, candidate):
            summary_fn = getattr(module, candidate)
            break
    if summary_fn is None:
        pytest.fail("Expected evaluation.benchmark to expose a benchmark summary function")

    summary = _to_mapping(_call_summary(summary_fn))
    assert "train_loss" in summary
    assert "eval_loss" in summary
    assert "perplexity" in summary
    assert summary["perplexity"] > 0


def test_benchmark_comparison_is_consistent_when_available() -> None:
    module = import_required("evaluation.benchmark")

    compare_fn = None
    for candidate in ("compare_benchmarks", "compare_runs", "rank_benchmarks", "pick_best_run"):
        if hasattr(module, candidate):
            compare_fn = getattr(module, candidate)
            break
    if compare_fn is None:
        pytest.skip("Benchmark comparison helper is optional at this stage")

    baseline = {"name": "baseline", "eval_loss": 2.3, "perplexity": 9.97}
    candidate = {"name": "candidate", "eval_loss": 1.9, "perplexity": 6.69}
    signature = inspect.signature(compare_fn)
    kwargs = {}
    for name, parameter in signature.parameters.items():
        if name in {"baseline", "left", "a", "first"}:
            kwargs[name] = baseline
        elif name in {"candidate", "right", "b", "second", "current"}:
            kwargs[name] = candidate
        elif name in {"runs", "benchmarks", "results"}:
            kwargs[name] = [baseline, candidate]
        elif parameter.default is inspect._empty:
            pytest.fail(f"Do not know how to satisfy comparison parameter '{name}'")

    result = compare_fn(**kwargs)
    values = _to_mapping(result) if not isinstance(result, list | tuple | str) else result
    assert values
