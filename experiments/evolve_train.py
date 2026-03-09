from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import load_config
from core.seed import set_seed
from evolution.dna import ModelDNA
from evolution.evolution_engine import EvolutionEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V11-Pro's end-to-end evolution loop.")
    parser.add_argument("--corpus", default=str(ROOT / "experiments" / "sample_corpus.txt"))
    parser.add_argument("--model-config", default=str(ROOT / "configs" / "model" / "bytellm_small.yaml"))
    parser.add_argument("--training-config", default=str(ROOT / "configs" / "training" / "default.yaml"))
    parser.add_argument("--evolution-config", default=str(ROOT / "configs" / "evolution" / "dna_default.yaml"))
    parser.add_argument("--output", default=str(ROOT / "checkpoints" / "evolution_history.json"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    set_seed(args.seed)
    model_cfg = load_config(args.model_config)
    training_cfg = load_config(args.training_config)
    evolution_cfg = load_config(args.evolution_config)

    text = Path(args.corpus).read_text(encoding="utf-8")
    dna_field_names = {field.name for field in fields(ModelDNA)}
    dna_overrides = {key: value for key, value in evolution_cfg.items() if key in dna_field_names}
    dna = ModelDNA(**model_cfg, **dna_overrides).normalized()
    engine = EvolutionEngine(
        text=text,
        dna=dna,
        batch_size=training_cfg["batch_size"],
        stride=training_cfg["stride"],
        learning_rate=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
        train_steps=training_cfg["train_steps"],
        generations=evolution_cfg["generations"],
        checkpoint_dir=evolution_cfg["checkpoint_dir"],
        candidate_count=evolution_cfg.get("candidate_count", 4),
        candidate_train_steps=evolution_cfg.get("candidate_train_steps"),
        size_penalty=evolution_cfg.get("size_penalty", 0.02),
        instability_penalty=evolution_cfg.get("instability_penalty", 0.1),
        min_improvement=evolution_cfg.get("min_improvement", 0.0),
        eval_ratio=evolution_cfg.get("eval_ratio", 0.1),
        seed=args.seed,
    )
    history = engine.run()
    rendered = json.dumps(history, indent=2)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
