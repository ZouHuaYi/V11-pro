from __future__ import annotations

import json
from pathlib import Path

from tests.conftest import import_required


def test_ablation_rows_capture_changed_knobs() -> None:
    module = import_required("evaluation.evolution_ablation")
    run_rows = [
        {
            "run_name": "control",
            "final_fitness": 4.0,
            "final_perplexity": 50.0,
            "final_parameter_count": 1000,
            "candidate_count": 4,
            "candidate_train_steps": 6,
            "size_penalty": 0.02,
            "instability_penalty": 0.1,
            "min_improvement": 0.01,
        },
        {
            "run_name": "variant",
            "final_fitness": 3.8,
            "final_perplexity": 45.0,
            "final_parameter_count": 1200,
            "candidate_count": 5,
            "candidate_train_steps": 6,
            "size_penalty": 0.02,
            "instability_penalty": 0.1,
            "min_improvement": 0.01,
        },
    ]
    rows = module.build_ablation_rows(
        [{"name": "candidate_count", "control": "control", "runs": ["control", "variant"]}],
        run_rows,
    )
    summary = module.summarize_ablation(rows)

    assert len(rows) == 2
    assert rows[1]["changed_knob"] == "candidate_count"
    assert rows[1]["fitness_delta_vs_control"] < 0
    assert summary["best_variant_run"] == "variant"


def test_ablation_writers_create_outputs() -> None:
    module = import_required("evaluation.evolution_ablation")
    rows = [
        {
            "experiment": "candidate_count",
            "run_name": "variant",
            "is_control": False,
            "changed_knob": "candidate_count",
            "final_fitness": 3.8,
            "final_perplexity": 45.0,
            "final_parameter_count": 1200,
            "fitness_delta_vs_control": -0.2,
            "perplexity_delta_vs_control": -5.0,
            "parameter_delta_vs_control": 200,
        }
    ]
    summary = module.summarize_ablation(rows)
    report = module.build_ablation_markdown(summary, rows)
    output_dir = Path("checkpoints") / "test_evolution_ablation"
    csv_path = module.write_ablation_csv(rows, output_dir / "ablation.csv")
    summary_path = module.write_ablation_summary(summary, output_dir / "ablation_summary.json")
    report_path = module.write_ablation_report(report, output_dir / "ablation_report.md")

    assert csv_path.exists()
    assert summary_path.exists()
    assert report_path.exists()
    assert json.loads(summary_path.read_text(encoding="utf-8"))["rows"] == 1

    csv_path.unlink(missing_ok=True)
    summary_path.unlink(missing_ok=True)
    report_path.unlink(missing_ok=True)
    output_dir.rmdir()
