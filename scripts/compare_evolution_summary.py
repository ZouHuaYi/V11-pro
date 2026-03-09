from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_summary(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare_summaries(baseline: dict, candidate: dict) -> dict[str, float]:
    return {
        "final_fitness_delta": candidate["final_fitness"] - baseline["final_fitness"],
        "final_perplexity_delta": candidate["final_perplexity"] - baseline["final_perplexity"],
        "final_parameter_count_delta": candidate["final_parameter_count"] - baseline["final_parameter_count"],
        "rollback_generations_delta": candidate["rollback_generations"] - baseline["rollback_generations"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two evolution summary JSON files.")
    parser.add_argument("--baseline", required=True, help="Path to the published evolution summary.")
    parser.add_argument("--candidate", required=True, help="Path to the candidate evolution summary.")
    args = parser.parse_args()

    baseline = load_summary(args.baseline)
    candidate = load_summary(args.candidate)
    deltas = compare_summaries(baseline, candidate)
    print(json.dumps({"baseline": args.baseline, "candidate": args.candidate, "deltas": deltas}, indent=2))


if __name__ == "__main__":
    main()
