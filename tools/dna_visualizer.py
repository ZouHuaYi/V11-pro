from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolution.dna import ModelDNA


def main() -> None:
    parser = argparse.ArgumentParser(description="Print DNA in a visualization-friendly shape.")
    parser.add_argument("--path", help="Optional dna.json path.")
    args = parser.parse_args()

    dna = ModelDNA.load(args.path) if args.path else ModelDNA()
    payload = dna.to_dict()
    payload["model_scale_hint"] = payload["embed_dim"] * payload["layers"]
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
