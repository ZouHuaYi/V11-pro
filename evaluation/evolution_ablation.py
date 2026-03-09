from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from core.utils import ensure_dir

TRACKED_KNOBS = [
    "candidate_count",
    "candidate_train_steps",
    "size_penalty",
    "instability_penalty",
    "min_improvement",
]


def identify_changed_knob(control: dict[str, Any], variant: dict[str, Any]) -> str:
    changed = [knob for knob in TRACKED_KNOBS if control.get(knob) != variant.get(knob)]
    if not changed:
        return "none"
    if len(changed) == 1:
        return changed[0]
    return "+".join(changed)


def build_ablation_rows(
    experiments: list[dict[str, Any]],
    run_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_name = {row["run_name"]: row for row in run_rows}
    rows: list[dict[str, Any]] = []
    for experiment in experiments:
        control = by_name[experiment["control"]]
        for run_name in experiment["runs"]:
            row = by_name[run_name]
            changed_knob = identify_changed_knob(control, row)
            rows.append(
                {
                    "experiment": experiment["name"],
                    "run_name": run_name,
                    "is_control": run_name == experiment["control"],
                    "changed_knob": changed_knob,
                    "final_fitness": row["final_fitness"],
                    "final_perplexity": row["final_perplexity"],
                    "final_parameter_count": row["final_parameter_count"],
                    "fitness_delta_vs_control": row["final_fitness"] - control["final_fitness"],
                    "perplexity_delta_vs_control": row["final_perplexity"] - control["final_perplexity"],
                    "parameter_delta_vs_control": row["final_parameter_count"] - control["final_parameter_count"],
                }
            )
    return rows


def summarize_ablation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"experiments": 0}
    experiments = sorted({row["experiment"] for row in rows})
    non_controls = [row for row in rows if not row["is_control"]]
    best_variant = min(non_controls, key=lambda row: row["final_fitness"]) if non_controls else None
    strongest_improvement = min(
        non_controls,
        key=lambda row: row["fitness_delta_vs_control"],
    ) if non_controls else None
    return {
        "experiments": len(experiments),
        "rows": len(rows),
        "best_variant_run": best_variant["run_name"] if best_variant else None,
        "best_variant_fitness": best_variant["final_fitness"] if best_variant else None,
        "strongest_improvement_run": (
            strongest_improvement["run_name"] if strongest_improvement else None
        ),
        "strongest_improvement_delta": (
            strongest_improvement["fitness_delta_vs_control"] if strongest_improvement else None
        ),
    }


def build_ablation_markdown(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Ablation Report",
        "",
        f"- Experiments: {summary.get('experiments')}",
        f"- Rows: {summary.get('rows')}",
        f"- Best variant run: {summary.get('best_variant_run')}",
        f"- Best variant fitness: {summary.get('best_variant_fitness')}",
        f"- Strongest improvement run: {summary.get('strongest_improvement_run')}",
        f"- Strongest improvement delta: {summary.get('strongest_improvement_delta')}",
        "",
        "## Rows",
        "",
    ]
    for row in rows:
        lines.extend(
            [
                f"- {row['experiment']} / {row['run_name']}: "
                f"fitness={row['final_fitness']}, "
                f"delta_vs_control={row['fitness_delta_vs_control']}, "
                f"changed_knob={row['changed_knob']}",
            ]
        )
    return "\n".join(lines) + "\n"


def write_ablation_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    fieldnames = list(rows[0].keys()) if rows else ["experiment"]
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return target


def write_ablation_summary(summary: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return target


def write_ablation_report(content: str, path: str | Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    target.write_text(content, encoding="utf-8")
    return target
