"""Score a checkpoint on validation data.

python scripts/evaluate.py --checkpoint checkpoints/run1/best.pt \\
    --data data/processed/tinystories/val.bin
"""

import argparse
import json
from pathlib import Path

from gpt20m.data.prepare import open_tokens
from gpt20m.evaluation import evaluate
from gpt20m.training import load_model, pick_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    model = load_model(args.checkpoint, pick_device(args.device))
    print(json.dumps(evaluate(model, open_tokens(args.data)), indent=2))


if __name__ == "__main__":
    main()
