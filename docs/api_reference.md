# API Reference

## Key Objects

- `evolution.dna.DNA`: architecture and mutation schema
- `model.bytellm.ByteLLM`: byte-level causal Transformer
- `training.trainer.Trainer`: local training runner
- `evolution.evolution_engine.EvolutionEngine`: train/evaluate/mutate loop

## Core Entrypoints

- `experiments/train_small.py`
- `experiments/train_base.py`
- `experiments/evolve_train.py`
- `inference/chat.py`
