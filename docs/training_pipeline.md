# Training Pipeline

The training system is intentionally small but production-shaped.

## Training Steps

1. sample fixed-length byte windows
2. run forward pass
3. compute next-token cross entropy
4. backpropagate gradients
5. step optimizer
6. optionally step scheduler
7. checkpoint metrics and state

## Checkpoints

Each checkpoint stores:

- model state dict
- optimizer state dict
- scheduler state dict when present
- DNA snapshot
- training metadata and metrics

## Practical Note

The included experiment scripts are designed for local verification. They are not tuned for throughput and should be treated as a baseline implementation.
