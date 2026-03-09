from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class CorpusSpec:
    name: str
    description: str
    url: str
    sha256: str
    default_path: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


AVAILABLE_CORPORA: dict[str, CorpusSpec] = {
    "tiny_shakespeare": CorpusSpec(
        name="tiny_shakespeare",
        description="A compact Shakespeare corpus widely used for character and byte-level language model smoke tests.",
        url="https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        sha256="86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
        default_path=str(Path("data") / "corpora" / "tiny_shakespeare.txt"),
    ),
}


def list_corpora() -> list[CorpusSpec]:
    return list(AVAILABLE_CORPORA.values())


def get_corpus_spec(name: str) -> CorpusSpec:
    try:
        return AVAILABLE_CORPORA[name]
    except KeyError as exc:
        known = ", ".join(sorted(AVAILABLE_CORPORA))
        raise KeyError(f"Unknown corpus '{name}'. Available corpora: {known}") from exc
