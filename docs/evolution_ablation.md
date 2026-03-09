# Evolution Ablation

V11-Pro can run controlled ablations where one evolution knob changes and the others stay fixed.

## Ablation Command

```bash
python scripts/run_evolution_ablation.py
```

## Default Ablations

The default setup is defined in:

- `configs/evolution/ablation_small.json`

It isolates:

- `candidate_count`
- `size_penalty`
- `min_improvement`

## Outputs

The ablation runner writes:

- one directory per run with the standard evolution artifacts
- `ablation.csv`
- `ablation_summary.json`
- `ablation_report.md`

Use this when you want an evidence-backed answer to which hyperparameter change actually improved the evolution process.

## Published Baseline

The repository tracks the first ablation baseline in:

- `docs/baselines/evolution_ablation_small_summary.json`
- `docs/baselines/evolution_ablation_small.csv`

Compare a fresh run against it with:

```bash
python scripts/run_evolution_ablation.py --output-dir checkpoints/evolution_ablation
python scripts/compare_evolution_ablation.py --baseline docs/baselines/evolution_ablation_small_summary.json --candidate checkpoints/evolution_ablation/ablation_summary.json
```
