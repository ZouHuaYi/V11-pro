from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import load_config, merge_configs
from core.seed import set_seed
from evaluation.evolution_analysis import (
    build_markdown_report,
    flatten_history,
    render_history_svg,
    summarize_history,
    write_history_csv,
    write_markdown_report,
    write_summary_json,
)
from evaluation.evolution_matrix import (
    build_run_overview,
    render_matrix_svg,
    summarize_matrix,
    write_matrix_csv,
    write_matrix_summary,
)
from evolution.dna import ModelDNA
from evolution.evolution_engine import EvolutionEngine


def _build_dna(model_cfg: dict, evolution_cfg: dict) -> ModelDNA:
    dna_field_names = {field.name for field in fields(ModelDNA)}
    dna_overrides = {key: value for key, value in evolution_cfg.items() if key in dna_field_names}
    return ModelDNA(**model_cfg, **dna_overrides).normalized()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an evolution experiment matrix and aggregate the results.")
    parser.add_argument("--corpus", default=str(ROOT / "experiments" / "sample_corpus.txt"))
    parser.add_argument("--model-config", default=str(ROOT / "configs" / "model" / "bytellm_small.yaml"))
    parser.add_argument("--training-config", default=str(ROOT / "configs" / "training" / "default.yaml"))
    parser.add_argument("--evolution-config", default=str(ROOT / "configs" / "evolution" / "dna_default.yaml"))
    parser.add_argument("--matrix-config", default=str(ROOT / "configs" / "evolution" / "matrix_small.json"))
    parser.add_argument("--output-dir", default=str(ROOT / "checkpoints" / "evolution_matrix"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    set_seed(args.seed)
    text = Path(args.corpus).read_text(encoding="utf-8")
    model_cfg = load_config(args.model_config)
    training_cfg = load_config(args.training_config)
    evolution_cfg = load_config(args.evolution_config)
    matrix_cfg = load_config(args.matrix_config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_rows: list[dict] = []
    for index, run_cfg in enumerate(matrix_cfg.get("runs", [])):
        run_name = run_cfg["name"]
        training_override = run_cfg.get("training", {})
        evolution_override = run_cfg.get("evolution", {})
        model_override = run_cfg.get("model", {})

        run_model_cfg = merge_configs(model_cfg, model_override)
        run_training_cfg = merge_configs(training_cfg, training_override)
        run_evolution_cfg = merge_configs(evolution_cfg, evolution_override)
        dna = _build_dna(run_model_cfg, run_evolution_cfg)

        engine = EvolutionEngine(
            text=text,
            dna=dna,
            batch_size=run_training_cfg["batch_size"],
            stride=run_training_cfg["stride"],
            learning_rate=run_training_cfg["learning_rate"],
            weight_decay=run_training_cfg["weight_decay"],
            train_steps=run_training_cfg["train_steps"],
            generations=run_evolution_cfg["generations"],
            checkpoint_dir=output_dir / run_name / "checkpoints",
            candidate_count=run_evolution_cfg.get("candidate_count", 4),
            candidate_train_steps=run_evolution_cfg.get("candidate_train_steps"),
            size_penalty=run_evolution_cfg.get("size_penalty", 0.02),
            instability_penalty=run_evolution_cfg.get("instability_penalty", 0.1),
            min_improvement=run_evolution_cfg.get("min_improvement", 0.0),
            eval_ratio=run_evolution_cfg.get("eval_ratio", 0.1),
            seed=args.seed + index,
        )
        history = engine.run()
        history_path = output_dir / run_name / "history.json"
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        rows = flatten_history(history)
        summary = summarize_history(history)
        write_history_csv(rows, output_dir / run_name / "generations.csv")
        write_summary_json(summary, output_dir / run_name / "summary.json")
        render_history_svg(rows, output_dir / run_name / "trajectory.svg")
        report = build_markdown_report(summary, rows, svg_name="trajectory.svg")
        write_markdown_report(report, output_dir / run_name / "report.md")
        run_rows.append(build_run_overview(run_name, summary, run_evolution_cfg))

    matrix_summary = summarize_matrix(run_rows)
    write_matrix_csv(run_rows, output_dir / "matrix.csv")
    write_matrix_summary(matrix_summary, output_dir / "matrix_summary.json")
    render_matrix_svg(run_rows, output_dir / "matrix.svg")
    print(json.dumps({"summary": matrix_summary, "runs": run_rows}, indent=2))


if __name__ == "__main__":
    main()
