from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from core.utils import ensure_dir


def build_run_overview(run_name: str, summary: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    final_dna = summary.get("final_dna", {})
    return {
        "run_name": run_name,
        "generations": summary.get("generations"),
        "accepted_generations": summary.get("accepted_generations"),
        "rollback_generations": summary.get("rollback_generations"),
        "final_fitness": summary.get("final_fitness"),
        "best_fitness": summary.get("best_fitness"),
        "final_perplexity": summary.get("final_perplexity"),
        "final_parameter_count": summary.get("final_parameter_count"),
        "candidate_count": config.get("candidate_count"),
        "candidate_train_steps": config.get("candidate_train_steps"),
        "size_penalty": config.get("size_penalty"),
        "instability_penalty": config.get("instability_penalty"),
        "min_improvement": config.get("min_improvement"),
        "final_layers": final_dna.get("layers"),
        "final_embed_dim": final_dna.get("embed_dim"),
        "final_heads": final_dna.get("heads"),
    }


def summarize_matrix(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"runs": 0}
    best_by_fitness = min(rows, key=lambda row: row.get("final_fitness", float("inf")))
    best_by_perplexity = min(rows, key=lambda row: row.get("final_perplexity", float("inf")))
    return {
        "runs": len(rows),
        "best_final_fitness_run": best_by_fitness.get("run_name"),
        "best_final_fitness": best_by_fitness.get("final_fitness"),
        "best_final_perplexity_run": best_by_perplexity.get("run_name"),
        "best_final_perplexity": best_by_perplexity.get("final_perplexity"),
    }


def write_matrix_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    fieldnames = list(rows[0].keys()) if rows else ["run_name"]
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return target


def write_matrix_summary(summary: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return target


def render_matrix_svg(rows: list[dict[str, Any]], path: str | Path) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    width = 960
    height = 360
    padding = 48
    if not rows:
        empty_svg = '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="360"></svg>'
        target.write_text(empty_svg, encoding="utf-8")
        return target

    max_value = max(max(row.get("final_fitness", 0), row.get("final_perplexity", 0)) for row in rows)
    scale = max(max_value, 1e-6)
    bar_group_width = (width - padding * 2) / max(len(rows), 1)
    bars: list[str] = []
    for index, row in enumerate(rows):
        x = padding + index * bar_group_width
        fitness_height = ((row.get("final_fitness") or 0) / scale) * (height - padding * 2)
        perplexity_height = ((row.get("final_perplexity") or 0) / scale) * (height - padding * 2)
        base_y = height - padding
        fitness_bar = (
            f'<rect x="{x:.1f}" y="{base_y - fitness_height:.1f}" '
            f'width="{bar_group_width * 0.32:.1f}" height="{fitness_height:.1f}" fill="#0f766e"/>'
        )
        perplexity_bar = (
            f'<rect x="{x + bar_group_width * 0.4:.1f}" y="{base_y - perplexity_height:.1f}" '
            f'width="{bar_group_width * 0.32:.1f}" height="{perplexity_height:.1f}" fill="#2563eb"/>'
        )
        run_label = (
            f'<text x="{x:.1f}" y="{height - 16}" font-size="11" '
            f'font-family="Arial, sans-serif" fill="#111827">{row.get("run_name")}</text>'
        )
        bars.append(
            f"""
            <g>
              {fitness_bar}
              {perplexity_bar}
              {run_label}
            </g>
            """
        )
    subtitle = "Green: final fitness, Blue: final perplexity"
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
    <rect width="{width}" height="{height}" fill="#f8fafc"/>
    <text x="24" y="24" font-size="18" font-family="Arial, sans-serif" fill="#0f172a">V11-Pro Evolution Matrix</text>
    <text x="24" y="44" font-size="12" font-family="Arial, sans-serif" fill="#334155">{subtitle}</text>
    <line x1="{padding}" y1="{height - padding}" x2="{width - padding}" y2="{height - padding}" stroke="#94a3b8"/>
    {''.join(bars)}
    </svg>"""
    target.write_text(svg, encoding="utf-8")
    return target
