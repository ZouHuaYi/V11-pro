# Architecture

V11-Pro separates responsibilities into layers that can evolve independently.

## Module Layout

- `core/`: shared infrastructure such as config loading, logging, device selection, and seed control
- `model/`: byte-level Transformer implementation
- `data/`: raw text loading, byte encoding, datasets, and dataloaders
- `training/`: optimizer, scheduler, loss, checkpointing, and trainer loop
- `evolution/`: DNA schema, mutation policies, model expansion, and evolution engine
- `evaluation/`: loss, perplexity, and generation-oriented checks
- `inference/`: text generation, sampling, and CLI chat interface
- `tools/`: developer utilities for datasets, model inspection, and DNA visualization
- `experiments/`: runnable entrypoints

## End-to-End Flow

1. Load configs and DNA.
2. Read raw text and convert to byte tokens.
3. Build a `ByteLLM`.
4. Train for one or more epochs.
5. Evaluate the current fitness.
6. Mutate DNA and optionally expand the model.
7. Save checkpoints and continue the loop.

## Design Constraints

- Byte vocabulary is fixed at 256 for simplicity and portability.
- DNA fields are intentionally explicit so checkpoint migration stays tractable.
- Expansion preserves matching weights and initializes only genuinely new capacity.
