# Benchmarking

V11-Pro now includes a minimal benchmark path intended for public reproducibility rather than absolute model quality.

## Purpose

- verify the repository can train on a real public corpus
- produce a structured JSON report
- let contributors compare future changes against a shared small baseline

## Baseline Corpus

- `tiny_shakespeare`
- downloaded with `python scripts/download_data.py --corpus tiny_shakespeare`

## Benchmark Command

```bash
python experiments/benchmark_small.py --download-corpus
```

## Report Shape

The benchmark output includes:

- corpus metadata and size statistics
- DNA configuration
- training configuration
- train loss
- eval loss
- perplexity
- parameter count

Use the JSON output as a lightweight regression baseline for PRs that change training, mutation, or evaluation behavior.

## Published Baseline

The repository publishes a first reference report at:

- `docs/baselines/tiny_shakespeare_benchmark_small.json`

Compare a fresh run against it with:

```bash
python experiments/benchmark_small.py --download-corpus --output checkpoints/benchmark_small.json
python scripts/compare_benchmark.py --baseline docs/baselines/tiny_shakespeare_benchmark_small.json --candidate checkpoints/benchmark_small.json
```

In CI, the benchmark report is uploaded as the `benchmark-small-report` artifact.
