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
from evaluation.evolution_ablation import (
    build_ablation_markdown,
    build_ablation_rows,
    summarize_ablation,
    write_ablation_csv,
    write_ablation_report,
    write_ablation_summary,
)
from evaluation.evolution_analysis import (
    build_markdown_report,
    flatten_history,
    render_history_svg,
    summarize_history,
    write_history_csv,
    write_markdown_report,
    write_summary_json,
)
from evolution.dna import ModelDNA
from evolution.evolution_engine import EvolutionEngine


def _build_dna(model_cfg: dict, evolution_cfg: dict) -> ModelDNA:
    dna_field_names = {field.name for field in fields(ModelDNA)}
    dna_overrides = {key: value for key, value in evolution_cfg.items() if key in dna_field_names}
    return ModelDNA(**model_cfg, **dna_overrides).normalized()


def _run_single(
    *,
    run_name: str,
    text: str,
    model_cfg: dict,
    training_cfg: dict,
    evolution_cfg: dict,
    output_dir: Path,
    seed: int,
) -> dict:
    dna = _build_dna(model_cfg, evolution_cfg)
    engine = EvolutionEngine(
        text=text,
        dna=dna,
        batch_size=training_cfg["batch_size"],
        stride=training_cfg["stride"],
        learning_rate=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
        train_steps=training_cfg["train_steps"],
        generations=evolution_cfg["generations"],
        checkpoint_dir=output_dir / run_name / "checkpoints",
        candidate_count=evolution_cfg.get("candidate_count", 4),
        candidate_train_steps=evolution_cfg.get("candidate_train_steps"),
        size_penalty=evolution_cfg.get("size_penalty", 0.02),
        instability_penalty=evolution_cfg.get("instability_penalty", 0.1),
        min_improvement=evolution_cfg.get("min_improvement", 0.0),
        eval_ratio=evolution_cfg.get("eval_ratio", 0.1),
        seed=seed,
    )
    history = engine.run()
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    rows = flatten_history(history)
    summary = summarize_history(history)
    write_history_csv(rows, run_dir / "generations.csv")
    write_summary_json(summary, run_dir / "summary.json")
    render_history_svg(rows, run_dir / "trajectory.svg")
    report = build_markdown_report(summary, rows, svg_name="trajectory.svg")
    write_markdown_report(report, run_dir / "report.md")
    return {
        "run_name": run_name,
        "summary": summary,
        "config": evolution_cfg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled ablations for evolution hyperparameters.")
    parser.add_argument("--corpus", default=str(ROOT / "experiments" / "sample_corpus.txt"))
    parser.add_argument("--model-config", default=str(ROOT / "configs" / "model" / "bytellm_small.yaml"))
    parser.add_argument("--training-config", default=str(ROOT / "configs" / "training" / "default.yaml"))
    parser.add_argument("--evolution-config", default=str(ROOT / "configs" / "evolution" / "dna_default.yaml"))
    parser.add_argument("--ablation-config", default=str(ROOT / "configs" / "evolution" / "ablation_small.json"))
    parser.add_argument("--output-dir", default=str(ROOT / "checkpoints" / "evolution_ablation"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    set_seed(args.seed)
    text = Path(args.corpus).read_text(encoding="utf-8")
    model_cfg = load_config(args.model_config)
    training_cfg = load_config(args.training_config)
    evolution_cfg = load_config(args.evolution_config)
    ablation_cfg = load_config(args.ablation_config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_results: list[dict] = []
    run_index = 0
    for experiment in ablation_cfg["experiments"]:
        for run in experiment["runs"]:
            run_name = run["name"]
            run_model_cfg = merge_configs(model_cfg, run.get("model", {}))
            run_training_cfg = merge_configs(training_cfg, run.get("training", {}))
            run_evolution_cfg = merge_configs(evolution_cfg, run.get("evolution", {}))
            result = _run_single(
                run_name=run_name,
                text=text,
                model_cfg=run_model_cfg,
                training_cfg=run_training_cfg,
                evolution_cfg=run_evolution_cfg,
                output_dir=output_dir,
                seed=args.seed + run_index,
            )
            run_results.append(
                {
                    "run_name": result["run_name"],
                    "summary": result["summary"],
                    "config": run_evolution_cfg,
                }
            )
            run_index += 1

    run_rows = [
        {
            "run_name": result["run_name"],
            **result["summary"],
            **{
                key: result["config"].get(key)
                for key in [
                    "candidate_count",
                    "candidate_train_steps",
                    "size_penalty",
                    "instability_penalty",
                    "min_improvement",
                ]
            },
        }
        for result in run_results
    ]
    experiments = [
        {
            "name": experiment["name"],
            "control": experiment["control"],
            "runs": [run["name"] for run in experiment["runs"]],
        }
        for experiment in ablation_cfg["experiments"]
    ]
    ablation_rows = build_ablation_rows(experiments, run_rows)
    ablation_summary = summarize_ablation(ablation_rows)
    write_ablation_csv(ablation_rows, output_dir / "ablation.csv")
    write_ablation_summary(ablation_summary, output_dir / "ablation_summary.json")
    report = build_ablation_markdown(ablation_summary, ablation_rows)
    write_ablation_report(report, output_dir / "ablation_report.md")
    print(json.dumps({"summary": ablation_summary, "rows": ablation_rows}, indent=2))


if __name__ == "__main__":
    main()
