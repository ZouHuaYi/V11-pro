from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import load_config, merge_configs
from core.seed import set_seed
from data.dataloader import build_dataloader
from evolution.dna import ModelDNA
from model.bytellm import ByteLLM
from training.checkpoint import save_checkpoint
from training.train_loop import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the small ByteLLM baseline.")
    parser.add_argument("--corpus", default=str(ROOT / "experiments" / "sample_corpus.txt"))
    parser.add_argument("--model-config", default=str(ROOT / "configs" / "model" / "bytellm_small.yaml"))
    parser.add_argument("--training-config", default=str(ROOT / "configs" / "training" / "default.yaml"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    set_seed(args.seed)
    model_cfg = load_config(args.model_config)
    training_cfg = merge_configs(load_config(args.training_config), {"seed": args.seed})
    dna = ModelDNA(**model_cfg)
    text = Path(args.corpus).read_text(encoding="utf-8")
    train_loader = build_dataloader(
        text=text,
        context=dna.context,
        batch_size=training_cfg["batch_size"],
        stride=training_cfg["stride"],
    )
    eval_loader = build_dataloader(
        text=text,
        context=dna.context,
        batch_size=training_cfg["batch_size"],
        stride=max(dna.context, training_cfg["stride"]),
        shuffle=False,
    )
    model = ByteLLM(dna)
    result = run_training(
        model=model,
        train_loader=train_loader,
        eval_loader=eval_loader,
        learning_rate=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
        max_steps=training_cfg["train_steps"],
    )
    save_checkpoint(
        ROOT / "checkpoints" / "train_small.pt",
        result["model"],
        result["optimizer"],
        metadata=result["eval"],
    )
    print(json.dumps({"train": result["train"], "eval": result["eval"], "dna": dna.to_dict()}, indent=2))


if __name__ == "__main__":
    main()
