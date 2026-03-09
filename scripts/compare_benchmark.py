from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.benchmark import compare_benchmarks


def load_report(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two V11-Pro benchmark reports.")
    parser.add_argument("--baseline", required=True, help="Path to the baseline JSON report.")
    parser.add_argument("--candidate", required=True, help="Path to the candidate JSON report.")
    args = parser.parse_args()

    baseline = load_report(args.baseline)
    candidate = load_report(args.candidate)
    deltas = compare_benchmarks(candidate, baseline)
    print(json.dumps({"baseline": args.baseline, "candidate": args.candidate, "deltas": deltas}, indent=2))


if __name__ == "__main__":
    main()
