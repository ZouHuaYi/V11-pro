from __future__ import annotations

import json
from pathlib import Path

from tests.conftest import import_required


def test_evolution_matrix_builds_run_rows_and_summary() -> None:
    module = import_required("evaluation.evolution_matrix")
    row_a = module.build_run_overview(
        "baseline",
        {
            "generations": 3,
            "accepted_generations": 2,
            "rollback_generations": 0,
            "final_fitness": 4.2,
            "best_fitness": 4.2,
            "final_perplexity": 60.0,
            "final_parameter_count": 900000,
            "final_dna": {"layers": 4, "embed_dim": 128, "heads": 4},
        },
        {"candidate_count": 4, "size_penalty": 0.02, "instability_penalty": 0.1, "min_improvement": 0.01},
    )
    row_b = module.build_run_overview(
        "exploratory",
        {
            "generations": 3,
            "accepted_generations": 3,
            "rollback_generations": 0,
            "final_fitness": 3.9,
            "best_fitness": 3.9,
            "final_perplexity": 48.0,
            "final_parameter_count": 1200000,
            "final_dna": {"layers": 6, "embed_dim": 128, "heads": 4},
        },
        {"candidate_count": 5, "size_penalty": 0.01, "instability_penalty": 0.15, "min_improvement": 0.0},
    )
    summary = module.summarize_matrix([row_a, row_b])

    assert row_a["run_name"] == "baseline"
    assert summary["runs"] == 2
    assert summary["best_final_fitness_run"] == "exploratory"
    assert summary["best_final_perplexity_run"] == "exploratory"


def test_evolution_matrix_writes_outputs() -> None:
    module = import_required("evaluation.evolution_matrix")
    rows = [
        {
            "run_name": "baseline",
            "final_fitness": 4.2,
            "final_perplexity": 60.0,
            "final_parameter_count": 900000,
        },
        {
            "run_name": "exploratory",
            "final_fitness": 3.9,
            "final_perplexity": 48.0,
            "final_parameter_count": 1200000,
        },
    ]
    summary = module.summarize_matrix(rows)
    output_dir = Path("checkpoints") / "test_evolution_matrix"

    csv_path = module.write_matrix_csv(rows, output_dir / "matrix.csv")
    summary_path = module.write_matrix_summary(summary, output_dir / "matrix_summary.json")
    svg_path = module.render_matrix_svg(rows, output_dir / "matrix.svg")

    assert csv_path.exists()
    assert summary_path.exists()
    assert svg_path.exists()
    assert "<svg" in svg_path.read_text(encoding="utf-8")
    assert json.loads(summary_path.read_text(encoding="utf-8"))["runs"] == 2

    csv_path.unlink(missing_ok=True)
    summary_path.unlink(missing_ok=True)
    svg_path.unlink(missing_ok=True)
    output_dir.rmdir()
