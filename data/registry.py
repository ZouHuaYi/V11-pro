from __future__ import annotations

from pathlib import Path
from typing import Any

from data.corpus_registry import get_corpus_spec, list_corpora


def get_corpus_metadata(name: str) -> dict[str, Any]:
    spec = get_corpus_spec(name)
    payload = spec.to_dict()
    payload["path"] = spec.default_path
    payload["filename"] = Path(spec.default_path).name
    return payload


def plan_dataset_download(dataset_name: str, output_dir: str | Path | None = None) -> dict[str, str]:
    spec = get_corpus_spec(dataset_name)
    if output_dir is None:
        output_path = Path(spec.default_path)
    else:
        output_path = Path(output_dir) / Path(spec.default_path).name
    return {
        "name": spec.name,
        "url": spec.url,
        "output_path": str(output_path),
    }


def available_datasets() -> list[dict[str, Any]]:
    return [spec.to_dict() for spec in list_corpora()]
