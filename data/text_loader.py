from __future__ import annotations

from pathlib import Path


def load_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def split_text(text: str, eval_ratio: float = 0.1, min_eval_chars: int = 256) -> tuple[str, str]:
    if not 0 < eval_ratio < 0.5:
        raise ValueError("eval_ratio must be between 0 and 0.5 for a practical split.")

    eval_chars = max(int(len(text) * eval_ratio), min_eval_chars)
    if len(text) <= eval_chars + 1:
        midpoint = max(len(text) // 2, 1)
        return text[:midpoint], text[midpoint:]
    return text[:-eval_chars], text[-eval_chars:]


def corpus_stats(text: str) -> dict[str, int]:
    encoded = text.encode("utf-8")
    return {
        "characters": len(text),
        "bytes": len(encoded),
        "lines": text.count("\n") + (1 if text else 0),
    }
