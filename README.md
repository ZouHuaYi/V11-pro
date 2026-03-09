# V11-Pro: Self-Evolving Language Model

V11-Pro is a runnable research engineering scaffold for a byte-level language model that can train, evaluate, mutate its DNA, and expand its architecture over time.

The project is positioned as an **AI Evolution Engine**, not just another small LLM demo. The repository is organized to support open-source collaboration, reproducible experiments, and future extension into larger-scale infrastructure.

## Project Introduction

V11-Pro combines a compact byte-level Transformer with a DNA-driven evolution loop:

- train a model on raw text bytes
- evaluate fitness with loss and perplexity
- mutate DNA to change architectural hyperparameters
- expand the model while preserving compatible weights
- continue training from the evolved state

## Core Features

- Byte-level language modeling with a causal Transformer
- DNA schema for architecture and mutation parameters
- Automatic model expansion with partial weight transfer
- Training, evaluation, inference, and tooling modules separated by responsibility
- Config-driven experiments with a clean industrial repository layout

## Architecture

```text
configs -> DNA/config loaders -> model builder -> trainer -> evaluator
                                                -> evolution engine -> checkpoints
                                                -> inference + tools
```

See [docs/architecture.md](docs/architecture.md) for the detailed module map.

## Quick Start

1. Create a virtual environment and install the package:

```bash
pip install -r requirements-dev.txt
```

2. Run a small training job:

```bash
python experiments/train_small.py
```

3. Download a real public small corpus and run the minimal benchmark:

```bash
python scripts/download_data.py --corpus tiny_shakespeare
python experiments/benchmark_small.py
```

4. Run the evolution loop:

```bash
python experiments/evolve_train.py
```

5. Generate an evolution analysis report:

```bash
python tools/evolution_visualizer.py --history checkpoints/evolution_history.json
```

6. Run the evolution strategy matrix:

```bash
python scripts/run_evolution_matrix.py
```

7. Start the terminal chat interface with a saved checkpoint:

```bash
python inference/chat.py --checkpoint checkpoints/generation_2.pt
```

8. Enable local checks before you commit:

```bash
pre-commit install
pytest -q
```

## Published Baseline

The first public small-corpus baseline is tracked in [docs/baselines/tiny_shakespeare_benchmark_small.json](docs/baselines/tiny_shakespeare_benchmark_small.json).

- corpus: `tiny_shakespeare`
- parameters: `867,072`
- train loss: `4.1703`
- eval loss: `3.6466`
- perplexity: `38.3454`

Reproduce and compare it locally with:

```bash
python experiments/benchmark_small.py --download-corpus --output checkpoints/benchmark_small.json
python scripts/compare_benchmark.py --baseline docs/baselines/tiny_shakespeare_benchmark_small.json --candidate checkpoints/benchmark_small.json
```

The first sample-corpus evolution baseline is tracked in [docs/baselines/sample_corpus_evolution_summary.json](docs/baselines/sample_corpus_evolution_summary.json).

- generations: `3`
- final fitness: `3.9589`
- final perplexity: `50.2225`
- final parameters: `1,263,616`

Reproduce and compare it locally with:

```bash
python experiments/evolve_train.py --output checkpoints/evolution_history.json
python tools/evolution_visualizer.py --history checkpoints/evolution_history.json --output-dir checkpoints/evolution_report
python scripts/compare_evolution_summary.py --baseline docs/baselines/sample_corpus_evolution_summary.json --candidate checkpoints/evolution_report/summary.json
```

The first evolution matrix baseline is tracked in [docs/baselines/evolution_matrix_small_summary.json](docs/baselines/evolution_matrix_small_summary.json).

- runs: `4`
- best final fitness run: `exploratory`
- best final fitness: `3.8430`
- best final perplexity: `44.1966`

Reproduce and compare it locally with:

```bash
python scripts/run_evolution_matrix.py --output-dir checkpoints/evolution_matrix
python scripts/compare_evolution_matrix.py --baseline docs/baselines/evolution_matrix_small_summary.json --candidate checkpoints/evolution_matrix/matrix_summary.json
```

The first controlled ablation baseline is tracked in [docs/baselines/evolution_ablation_small_summary.json](docs/baselines/evolution_ablation_small_summary.json).

- experiments: `3`
- best variant run: `size_penalty_high`
- best variant fitness: `3.7826`
- strongest improvement delta: `-0.1817`

Reproduce and compare it locally with:

```bash
python scripts/run_evolution_ablation.py --output-dir checkpoints/evolution_ablation
python scripts/compare_evolution_ablation.py --baseline docs/baselines/evolution_ablation_small_summary.json --candidate checkpoints/evolution_ablation/ablation_summary.json
```

## Example Code

```python
from evolution.dna import DNA
from model.bytellm import ByteLanguageModel

dna = DNA()
model = ByteLanguageModel.from_dna(dna)
print(model.count_parameters())
```

## Roadmap

The current focus is the first proof point:

- 20M-scale-ready ByteLLM architecture path
- DNA mutation
- automatic expansion
- evolution training loop

See [ROADMAP.md](ROADMAP.md) for the staged plan.

## Contributing

Start with [CONTRIBUTING.md](CONTRIBUTING.md). The repository is organized for contributors to work independently on data, training, evolution, or inference subsystems.

## Release Workflow

- GitHub Actions runs the repository test suite on pushes and pull requests.
- GitHub Actions also runs a smoke training job to catch regressions in the runnable path.
- GitHub Actions runs the public tiny Shakespeare benchmark and uploads the JSON report as an artifact.
- GitHub Actions runs an evolution experiment and uploads CSV, SVG, JSON, and Markdown analysis artifacts.
- `pre-commit` enforces formatting and lightweight hygiene checks locally.
- Issue and PR templates under `.github/` define the expected contribution path for bugs, features, and research proposals.
- Evolution runs can be turned into CSV, SVG, and Markdown reports for showcase or research use.
- Evolution strategies can be compared in batch with a matrix runner and aggregated reports.
