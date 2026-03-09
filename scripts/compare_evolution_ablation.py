from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_summary(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare_ablation_summaries(baseline: dict, candidate: dict) -> dict[str, float]:
    return {
        "experiments_delta": candidate["experiments"] - baseline["experiments"],
        "rows_delta": candidate["rows"] - baseline["rows"],
        "best_variant_fitness_delta": candidate["best_variant_fitness"] - baseline["best_variant_fitness"],
        "strongest_improvement_delta_change": (
            candidate["strongest_improvement_delta"] - baseline["strongest_improvement_delta"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two evolution ablation summary JSON files.")
    parser.add_argument("--baseline", required=True, help="Path to the published ablation summary.")
    parser.add_argument("--candidate", required=True, help="Path to the candidate ablation summary.")
    args = parser.parse_args()

    baseline = load_summary(args.baseline)
    candidate = load_summary(args.candidate)
    deltas = compare_ablation_summaries(baseline, candidate)
    print(json.dumps({"baseline": args.baseline, "candidate": args.candidate, "deltas": deltas}, indent=2))


if __name__ == "__main__":
    main()
