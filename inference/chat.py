from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from evolution.dna import ModelDNA
from inference.generate import generate_bytes
from model.bytellm import ByteLLM


def load_model(checkpoint: str | None) -> ByteLLM:
    if not checkpoint:
        return ByteLLM(ModelDNA())

    payload = torch.load(checkpoint, map_location="cpu")
    model = ByteLLM(payload.get("dna", ModelDNA().to_dict()))
    model.load_state_dict(payload["model_state"])
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive generation entry point.")
    parser.add_argument("--prompt", default="V11-Pro is", help="Prompt seed.")
    parser.add_argument("--tokens", type=int, default=64, help="Number of new tokens to sample.")
    parser.add_argument("--checkpoint", help="Optional checkpoint path produced by training or evolution.")
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    print(generate_bytes(model=model, prompt=args.prompt, max_new_tokens=args.tokens))


if __name__ == "__main__":
    main()
