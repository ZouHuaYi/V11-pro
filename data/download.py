from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from core.utils import ensure_dir
from data.corpus_registry import CorpusSpec, get_corpus_spec


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def download_corpus(name: str, output_path: str | Path | None = None, timeout: int = 30) -> Path:
    spec = get_corpus_spec(name)
    target = Path(output_path or spec.default_path)
    ensure_dir(target.parent)
    with urllib.request.urlopen(spec.url, timeout=timeout) as response:
        payload = response.read()
    digest = _sha256_bytes(payload)
    if digest != spec.sha256:
        raise ValueError(
            f"Checksum mismatch for {name}: expected {spec.sha256}, got {digest}"
        )
    target.write_bytes(payload)
    return target


def describe_corpus(name: str) -> dict[str, str]:
    spec: CorpusSpec = get_corpus_spec(name)
    return spec.to_dict()
