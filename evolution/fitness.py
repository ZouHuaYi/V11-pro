from __future__ import annotations


def compute_fitness(
    *,
    eval_loss: float,
    train_loss: float,
    parameter_count: int,
    size_penalty: float = 0.02,
    instability_penalty: float = 0.1,
) -> dict[str, float]:
    parameters_in_millions = parameter_count / 1_000_000
    generalization_gap = max(eval_loss - train_loss, 0.0)
    size_cost = parameters_in_millions * size_penalty
    instability_cost = generalization_gap * instability_penalty
    score = eval_loss + size_cost + instability_cost
    return {
        "score": score,
        "eval_loss": eval_loss,
        "train_loss": train_loss,
        "parameter_count": float(parameter_count),
        "size_cost": size_cost,
        "instability_cost": instability_cost,
        "generalization_gap": generalization_gap,
    }


def is_improvement(candidate_score: float, baseline_score: float, min_improvement: float = 0.0) -> bool:
    return candidate_score < (baseline_score - min_improvement)
