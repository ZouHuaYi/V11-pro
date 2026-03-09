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
from data.download import download_corpus
from data.text_loader import corpus_stats, load_text, split_text
from evaluation.benchmark import build_benchmark_report
from evolution.dna import ModelDNA
from model.bytellm import ByteLLM
from training.train_loop import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a minimal reproducible benchmark on a small public corpus.")
    parser.add_argument("--corpus", default=str(ROOT / "data" / "corpora" / "tiny_shakespeare.txt"))
    parser.add_argument("--corpus-name", default="tiny_shakespeare")
    parser.add_argument("--download-corpus", action="store_true")
    parser.add_argument("--model-config", default=str(ROOT / "configs" / "model" / "bytellm_small.yaml"))
    parser.add_argument("--training-config", default=str(ROOT / "configs" / "training" / "benchmark.yaml"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", help="Optional JSON report path.")
    args = parser.parse_args()

    if args.download_corpus:
        download_corpus(args.corpus_name, output_path=args.corpus)

    set_seed(args.seed)
    text = load_text(args.corpus)
    train_text, eval_text = split_text(text, eval_ratio=0.1, min_eval_chars=512)
    model_cfg = load_config(args.model_config)
    training_cfg = merge_configs(load_config(args.training_config), {"seed": args.seed})
    dna = ModelDNA(**model_cfg)

    train_loader = build_dataloader(
        text=train_text,
        context=dna.context,
        batch_size=training_cfg["batch_size"],
        stride=training_cfg["stride"],
    )
    eval_loader = build_dataloader(
        text=eval_text,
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

    report = build_benchmark_report(
        corpus_name=args.corpus_name,
        corpus_stats=corpus_stats(text),
        train_metrics=result["train"],
        eval_metrics=result["eval"],
        dna=dna.to_dict(),
        training_config=training_cfg,
        model=result["model"],
    )
    rendered = json.dumps(report, indent=2)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
