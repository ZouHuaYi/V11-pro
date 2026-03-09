from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.evolution_analysis import (
    build_markdown_report,
    flatten_history,
    load_history,
    render_history_svg,
    summarize_history,
    write_history_csv,
    write_markdown_report,
    write_summary_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate analysis artifacts from an evolution history JSON file.")
    parser.add_argument("--history", default=str(ROOT / "checkpoints" / "evolution_history.json"))
    parser.add_argument("--output-dir", default=str(ROOT / "checkpoints" / "evolution_report"))
    args = parser.parse_args()

    history = load_history(args.history)
    rows = flatten_history(history)
    summary = summarize_history(history)

    output_dir = Path(args.output_dir)
    csv_path = write_history_csv(rows, output_dir / "generations.csv")
    summary_path = write_summary_json(summary, output_dir / "summary.json")
    svg_path = render_history_svg(rows, output_dir / "trajectory.svg")
    report = build_markdown_report(summary, rows, svg_name=svg_path.name)
    report_path = write_markdown_report(report, output_dir / "report.md")

    print(
        "\n".join(
            [
                f"summary={summary_path}",
                f"csv={csv_path}",
                f"svg={svg_path}",
                f"report={report_path}",
            ]
        )
    )


if __name__ == "__main__":
    main()
