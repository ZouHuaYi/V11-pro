from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.corpus_registry import list_corpora
from data.download import describe_corpus, download_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a supported public corpus for V11-Pro.")
    parser.add_argument("--corpus", default="tiny_shakespeare", help="Corpus key to download.")
    parser.add_argument("--output", help="Optional output file path.")
    parser.add_argument("--list", action="store_true", help="List available corpora and exit.")
    args = parser.parse_args()

    if args.list:
        print(json.dumps([spec.to_dict() for spec in list_corpora()], indent=2))
        return

    target = download_corpus(args.corpus, output_path=args.output)
    summary = describe_corpus(args.corpus)
    summary["saved_to"] = str(target)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
