from __future__ import annotations

import json
from pathlib import Path

from tests.conftest import import_required


def _sample_history() -> list[dict]:
    return [
        {
            "generation": 0,
            "stage": "baseline",
            "dna": {"layers": 4, "embed_dim": 128, "heads": 4},
            "train": {"loss": 5.0, "steps": 2},
            "eval": {"loss": 4.7, "steps": 1},
            "perplexity": 110.0,
            "fitness": {"score": 4.8},
            "model": {"parameters": 800000},
            "selection": {
                "accepted": True,
                "rollback": False,
                "best_candidate": {
                    "dna": {"layers": 5, "embed_dim": 160, "heads": 4},
                    "fitness": {"score": 4.2},
                }
            },
        },
        {
            "generation": 1,
            "stage": "baseline",
            "dna": {"layers": 5, "embed_dim": 160, "heads": 4},
            "train": {"loss": 4.1, "steps": 2},
            "eval": {"loss": 3.9, "steps": 1},
            "perplexity": 50.0,
            "fitness": {"score": 4.0},
            "model": {"parameters": 1200000},
        },
    ]


def test_evolution_analysis_flattens_and_summarizes_history() -> None:
    module = import_required("evaluation.evolution_analysis")
    rows = module.flatten_history(_sample_history())
    summary = module.summarize_history(_sample_history())

    assert len(rows) == 2
    assert rows[0]["generation"] == 0
    assert rows[0]["accepted"] is True
    assert summary["generations"] == 2
    assert summary["accepted_generations"] == 1
    assert summary["final_parameter_count"] == 1200000


def test_evolution_analysis_writes_csv_json_and_svg() -> None:
    module = import_required("evaluation.evolution_analysis")
    rows = module.flatten_history(_sample_history())
    summary = module.summarize_history(_sample_history())
    output_dir = Path("checkpoints") / "test_evolution_analysis"

    csv_path = module.write_history_csv(rows, output_dir / "generations.csv")
    summary_path = module.write_summary_json(summary, output_dir / "summary.json")
    svg_path = module.render_history_svg(rows, output_dir / "trajectory.svg")

    assert csv_path.exists()
    assert summary_path.exists()
    assert svg_path.exists()
    assert "<svg" in svg_path.read_text(encoding="utf-8")
    assert json.loads(summary_path.read_text(encoding="utf-8"))["generations"] == 2

    csv_path.unlink(missing_ok=True)
    summary_path.unlink(missing_ok=True)
    svg_path.unlink(missing_ok=True)
    output_dir.rmdir()
