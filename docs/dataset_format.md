# Dataset Format

V11-Pro trains directly on raw text.

## Input

- plain `.txt` files
- UTF-8 text is encoded and then converted to raw bytes

## Sequence Construction

For a context length `N`:

- input sequence: bytes `[t0, t1, ..., tN-1]`
- target sequence: bytes `[t1, t2, ..., tN]`

## Expected Corpus Layout

You can point experiment scripts to a text file or rely on the built-in sample corpus for smoke testing.

## Public Small Corpus Baseline

V11-Pro includes a first reproducible public-corpus path:

- corpus key: `tiny_shakespeare`
- source: Karpathy `char-rnn` tiny Shakespeare text
- default download target: `data/corpora/tiny_shakespeare.txt`

Download it with:

```bash
python scripts/download_data.py --corpus tiny_shakespeare
```

Use it for the benchmark entrypoint:

```bash
python experiments/benchmark_small.py --download-corpus
```
