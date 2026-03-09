# Evolution Matrix

V11-Pro can now run multiple evolution strategies in one batch and compare their outcomes.

## Matrix Command

```bash
python scripts/run_evolution_matrix.py
```

## Outputs

The matrix runner creates:

- one subdirectory per run with `history.json`, `generations.csv`, and `summary.json`
- `matrix.csv` with one row per run
- `matrix_summary.json` with the best run summary
- `matrix.svg` with a compact comparison chart

## Default Strategies

The default matrix is defined in:

- `configs/evolution/matrix_small.json`

It currently compares:

- `baseline`
- `size_aware`
- `conservative`
- `exploratory`

Use this to evaluate how candidate count, improvement thresholds, and fitness penalties change the final evolution result.

## Published Baseline

The repository tracks the first matrix baseline in:

- `docs/baselines/evolution_matrix_small_summary.json`
- `docs/baselines/evolution_matrix_small.csv`

Compare a fresh run against it with:

```bash
python scripts/run_evolution_matrix.py --output-dir checkpoints/evolution_matrix
python scripts/compare_evolution_matrix.py --baseline docs/baselines/evolution_matrix_small_summary.json --candidate checkpoints/evolution_matrix/matrix_summary.json
```
