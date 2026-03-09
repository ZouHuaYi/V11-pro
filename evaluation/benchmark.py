from __future__ import annotations

from typing import Any

from core.utils import count_parameters
from evaluation.perplexity import perplexity_from_loss


def summarize_benchmark(eval_loss: float, train_loss: float) -> dict[str, float]:
    return {
        "train_loss": train_loss,
        "eval_loss": eval_loss,
        "perplexity": perplexity_from_loss(eval_loss),
    }


def build_benchmark_report(
    *,
    corpus_name: str,
    corpus_stats: dict[str, int],
    train_metrics: dict[str, float],
    eval_metrics: dict[str, float],
    dna: dict[str, Any],
    training_config: dict[str, Any],
    model=None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "corpus": {
            "name": corpus_name,
            **corpus_stats,
        },
        "dna": dna,
        "training": training_config,
        "metrics": {
            "train_loss": train_metrics["loss"],
            "eval_loss": eval_metrics["loss"],
            "perplexity": perplexity_from_loss(eval_metrics["loss"]),
            "train_steps": train_metrics["steps"],
            "eval_steps": eval_metrics["steps"],
        },
    }
    if model is not None:
        report["model"] = {"parameters": count_parameters(model)}
    return report


def _metrics_view(report: dict[str, Any]) -> dict[str, float]:
    if "metrics" in report:
        return report["metrics"]
    return report


def compare_benchmarks(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float]:
    current_metrics = _metrics_view(current)
    baseline_metrics = _metrics_view(baseline)
    deltas: dict[str, float] = {}
    if "train_loss" in current_metrics and "train_loss" in baseline_metrics:
        deltas["train_loss_delta"] = current_metrics["train_loss"] - baseline_metrics["train_loss"]
    if "eval_loss" in current_metrics and "eval_loss" in baseline_metrics:
        deltas["eval_loss_delta"] = current_metrics["eval_loss"] - baseline_metrics["eval_loss"]
    if "perplexity" in current_metrics and "perplexity" in baseline_metrics:
        deltas["perplexity_delta"] = current_metrics["perplexity"] - baseline_metrics["perplexity"]
    return deltas
