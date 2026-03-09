# DNA System

The DNA layer is the contract between evolution and model construction.

## Core Fields

- `embed_dim`
- `layers`
- `heads`
- `ff_multiplier`
- `dropout`
- `context`
- `mutation_rate`
- `min_layers` / `max_layers`
- `min_embed_dim` / `max_embed_dim`
- `min_heads` / `max_heads`
- `expansion_step`

## Responsibilities

- serialize and deserialize architecture state
- provide deterministic mutation bounds
- feed the model builder with a stable schema
- preserve evolution metadata in checkpoints

## Mutation Strategy

The default strategy uses bounded random changes:

- increase or decrease layers
- increase or decrease embedding width
- adjust attention head count while keeping divisibility valid

Each mutation is clamped to configured limits to avoid invalid architectures.
