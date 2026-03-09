from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from core.utils import ensure_dir


def load_history(path: str | Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def flatten_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in history:
        dna = record.get("dna", {})
        fitness = record.get("fitness", {})
        model = record.get("model", {})
        selection = record.get("selection", {})
        best_candidate = selection.get("best_candidate", {})
        rows.append(
            {
                "generation": record.get("generation"),
                "stage": record.get("stage"),
                "fitness_score": fitness.get("score"),
                "eval_loss": record.get("eval", {}).get("loss"),
                "train_loss": record.get("train", {}).get("loss"),
                "perplexity": record.get("perplexity"),
                "parameter_count": model.get("parameters"),
                "layers": dna.get("layers"),
                "embed_dim": dna.get("embed_dim"),
                "heads": dna.get("heads"),
                "accepted": selection.get("accepted"),
                "rollback": selection.get("rollback"),
                "best_candidate_layers": best_candidate.get("dna", {}).get("layers"),
                "best_candidate_embed_dim": best_candidate.get("dna", {}).get("embed_dim"),
                "best_candidate_heads": best_candidate.get("dna", {}).get("heads"),
                "best_candidate_fitness": best_candidate.get("fitness", {}).get("score"),
            }
        )
    return rows


def summarize_history(history: list[dict[str, Any]]) -> dict[str, Any]:
    rows = flatten_history(history)
    if not rows:
        return {"generations": 0, "accepted_generations": 0, "rollback_generations": 0}

    accepted = sum(1 for row in rows if row.get("accepted") is True)
    rollbacks = sum(1 for row in rows if row.get("rollback") is True)
    first = rows[0]
    last = rows[-1]
    best = min(rows, key=lambda row: row.get("fitness_score", float("inf")))
    return {
        "generations": len(rows),
        "accepted_generations": accepted,
        "rollback_generations": rollbacks,
        "initial_fitness": first.get("fitness_score"),
        "final_fitness": last.get("fitness_score"),
        "best_generation": best.get("generation"),
        "best_fitness": best.get("fitness_score"),
        "initial_perplexity": first.get("perplexity"),
        "final_perplexity": last.get("perplexity"),
        "final_parameter_count": last.get("parameter_count"),
        "final_dna": {
            "layers": last.get("layers"),
            "embed_dim": last.get("embed_dim"),
            "heads": last.get("heads"),
        },
    }


def write_history_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    fieldnames = list(rows[0].keys()) if rows else ["generation"]
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return target


def write_summary_json(summary: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return target


def _points(rows: list[dict[str, Any]], key: str, width: int, height: int, padding: int) -> str:
    values = [row.get(key) for row in rows if row.get(key) is not None]
    if len(values) < 2:
        return ""
    min_value = min(values)
    max_value = max(values)
    span = max(max_value - min_value, 1e-6)
    step_x = (width - padding * 2) / max(len(values) - 1, 1)
    points = []
    for index, value in enumerate(values):
        x = padding + index * step_x
        y = height - padding - ((value - min_value) / span) * (height - padding * 2)
        points.append(f"{x:.1f},{y:.1f}")
    return " ".join(points)


def render_history_svg(rows: list[dict[str, Any]], path: str | Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    width = 960
    panel_height = 220
    total_height = panel_height * 3
    metrics = [
        ("fitness_score", "#0f766e", "Fitness"),
        ("perplexity", "#2563eb", "Perplexity"),
        ("parameter_count", "#b45309", "Parameters"),
    ]
    panels: list[str] = []
    for index, (key, color, label) in enumerate(metrics):
        top = index * panel_height
        points = _points(rows, key, width, panel_height, 36)
        panels.append(
            f"""
            <g transform="translate(0,{top})">
              <rect x="0" y="0" width="{width}" height="{panel_height}" fill="white" stroke="#d4d4d8"/>
              <text x="24" y="28" font-size="16" font-family="Arial, sans-serif" fill="#111827">{label}</text>
              <line x1="36" y1="{panel_height - 36}" x2="{width - 24}" y2="{panel_height - 36}" stroke="#a1a1aa"/>
              <line x1="36" y1="36" x2="36" y2="{panel_height - 36}" stroke="#a1a1aa"/>
              <polyline fill="none" stroke="{color}" stroke-width="3" points="{points}"/>
            </g>
            """
        )
    svg = f"""<svg
    xmlns="http://www.w3.org/2000/svg"
    width="{width}"
    height="{total_height}"
    viewBox="0 0 {width} {total_height}">
    <rect width="{width}" height="{total_height}" fill="#f8fafc"/>
    <text x="24" y="24" font-size="18" font-family="Arial, sans-serif" fill="#0f172a">
      V11-Pro Evolution Trajectory
    </text>
    {''.join(panels)}
    </svg>"""
    target.write_text(svg, encoding="utf-8")
    return target


def build_markdown_report(summary: dict[str, Any], rows: list[dict[str, Any]], svg_name: str) -> str:
    final = rows[-1] if rows else {}
    return f"""# Evolution Report

- Generations: {summary.get("generations")}
- Accepted generations: {summary.get("accepted_generations")}
- Rollbacks: {summary.get("rollback_generations")}
- Initial fitness: {summary.get("initial_fitness")}
- Final fitness: {summary.get("final_fitness")}
- Best generation: {summary.get("best_generation")}
- Final perplexity: {summary.get("final_perplexity")}
- Final parameters: {summary.get("final_parameter_count")}

## Final DNA

- layers: {final.get("layers")}
- embed_dim: {final.get("embed_dim")}
- heads: {final.get("heads")}

## Chart

![Evolution trajectory]({svg_name})
"""


def write_markdown_report(content: str, path: str | Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    target.write_text(content, encoding="utf-8")
    return target
