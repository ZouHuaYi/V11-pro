from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.utils import ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy and normalize a plain-text corpus file.")
    parser.add_argument("--input", required=True, help="Input text file.")
    parser.add_argument("--output", required=True, help="Output corpus path.")
    args = parser.parse_args()

    text = Path(args.input).read_text(encoding="utf-8")
    output = Path(args.output)
    ensure_dir(output.parent)
    output.write_text(text.strip() + "\n", encoding="utf-8")
    print(f"saved corpus to {output}")


if __name__ == "__main__":
    main()
