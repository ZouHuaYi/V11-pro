# Contributing

## Development Setup

```bash
pip install -r requirements-dev.txt
pre-commit install
pytest -q
ruff check .
```

## Repository Conventions

- Keep modules focused by directory responsibility.
- Add or update tests for behavior changes.
- Prefer config-driven experiments over hard-coded parameters.
- Preserve checkpoint compatibility when modifying DNA or expansion logic.

## Pull Request Workflow

1. Open an issue or discussion first for non-trivial changes.
2. Create a focused branch.
3. Run `pre-commit run --all-files` and `pytest -q`.
4. Include validation details in the PR template.

## Pull Request Expectations

- explain the problem and scope clearly
- include verification steps
- note configuration or checkpoint compatibility changes
- keep unrelated refactors out of the same PR

## First Good Contributions

- improve docs in `docs/`
- add benchmark datasets and evaluation coverage
- extend mutation policies with explicit constraints
- improve checkpoint migration and reproducibility

## Areas Open for Contribution

- larger model variants and training efficiency
- richer mutation policies and fitness functions
- dataset tooling and evaluation benchmarks
- inference UX and deployment paths
