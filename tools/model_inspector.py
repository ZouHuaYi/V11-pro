from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.utils import count_parameters
from evolution.dna import ModelDNA
from model.bytellm import ByteLLM


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a ByteLLM profile.")
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--context", type=int, default=64)
    args = parser.parse_args()

    dna = ModelDNA(embed_dim=args.embed_dim, layers=args.layers, heads=args.heads, context=args.context)
    model = ByteLLM(dna)
    summary = dna.to_dict()
    summary["parameters"] = count_parameters(model)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
