from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.train_small import main as train_small_main


def main() -> None:
    sys.argv = [
        "train_base",
        "--model-config",
        str(ROOT / "configs" / "model" / "bytellm_base.yaml"),
        "--training-config",
        str(ROOT / "configs" / "training" / "long_train.yaml"),
    ]
    train_small_main()


if __name__ == "__main__":
    main()
