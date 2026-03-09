# Evolution Analysis

V11-Pro can now turn raw evolution history into reusable analysis artifacts.

## Generate History

```bash
python experiments/evolve_train.py --output checkpoints/evolution_history.json
```

## Build Analysis Artifacts

```bash
python tools/evolution_visualizer.py --history checkpoints/evolution_history.json
```

This produces:

- `summary.json`
- `generations.csv`
- `trajectory.svg`
- `report.md`

## Published Baseline

The repository tracks a first reference summary at:

- `docs/baselines/sample_corpus_evolution_summary.json`

Compare a fresh run against it with:

```bash
python experiments/evolve_train.py --output checkpoints/evolution_history.json
python tools/evolution_visualizer.py --history checkpoints/evolution_history.json --output-dir checkpoints/evolution_report
python scripts/compare_evolution_summary.py --baseline docs/baselines/sample_corpus_evolution_summary.json --candidate checkpoints/evolution_report/summary.json
```

## Why This Matters

- GitHub users can inspect the evolution trajectory without reading raw JSON
- researchers can diff generations and rollback decisions
- future papers or showcase pages can reuse the generated SVG and summary report

In CI, the report directory is uploaded as the `evolution-report` artifact.
